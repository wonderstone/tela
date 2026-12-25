#include "models/drama3/moe_offload.h"

#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)

#include "core/bump.h"
#include "core/check.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/ring.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::drama3 {
namespace {

constexpr std::size_t k_host_ram_reserve_bytes = std::size_t(2) << 30;
constexpr int k_warp_size = 32;

inline cudaStream_t as_cuda_stream(StreamHandle h) noexcept {
  return static_cast<cudaStream_t>(h);
}

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("drama3 cuda: size overflow in ") + what);
  }
  return a * b;
}

std::size_t checked_add_size(std::size_t a, std::size_t b, const char* what) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::overflow_error(std::string("drama3 cuda: size overflow in ") + what);
  }
  return a + b;
}

// C++17 RAII device buffer wrapper (avoids C++20 std::span in core/arena.h).
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() noexcept { release(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void release() noexcept {
    if (base_ != nullptr) {
      cudaFree(base_);  // perf-lint-ok: cold-path buffer release/teardown
      base_ = nullptr;
      capacity_ = 0;
    }
  }

  void resize(std::size_t bytes) {
    if (bytes <= capacity_) return;
    release();
    void* fresh = nullptr;
    CUDA_CHECK(cudaMalloc(&fresh, bytes));  // perf-lint-ok: cold-path buffer init/grow
    base_ = static_cast<std::byte*>(fresh);
    capacity_ = bytes;
  }

  std::byte* at(std::size_t offset) const noexcept { return base_ + offset; }
  std::size_t capacity() const noexcept { return capacity_; }

 private:
  std::byte* base_ = nullptr;
  std::size_t capacity_ = 0;
};

inline int blocks_for(std::size_t n, int threads = 256) noexcept {
  return static_cast<int>((n + static_cast<std::size_t>(threads) - 1) /
                          static_cast<std::size_t>(threads));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = k_warp_size / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
  for (int offset = k_warp_size / 2; offset > 0; offset >>= 1) {
    val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
  }
  return val;
}

// One block (256 threads) per token; handles up to k_max_experts (512) with deterministic tie-breaks.
__global__ void router_softmax_topk_kernel(const float* __restrict__ logits, int num_tokens,
                                           int num_experts, int top_k, float inv_temp,
                                           bool normalize_weights, float route_scale,
                                           std::int32_t* __restrict__ out_ids,
                                           float* __restrict__ out_weights) {
  const int tok = blockIdx.x;
  if (tok >= num_tokens) return;

  __shared__ float s_probs[k_max_experts];
  __shared__ float s_warp[8];
  __shared__ float s_max;
  __shared__ float s_sum;

  const float* row = logits + static_cast<std::size_t>(tok) * static_cast<std::size_t>(num_experts);
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;

  float local_max = -INFINITY;
  for (int e = tid; e < num_experts; e += blockDim.x) {
    const float v = row[e] * inv_temp;
    s_probs[e] = v;
    local_max = fmaxf(local_max, v);
  }
  local_max = warp_reduce_max(local_max);
  if (lane == 0) s_warp[warp] = local_max;
  __syncthreads();

  if (warp == 0) {
    float bmax = (lane < 8) ? s_warp[lane] : -INFINITY;
    bmax = warp_reduce_max(bmax);
    if (lane == 0) s_max = bmax;
  }
  __syncthreads();
  const float max_val = s_max;

  float local_sum = 0.0f;
  for (int e = tid; e < num_experts; e += blockDim.x) {
    const float ex = isfinite(max_val) ? expf(s_probs[e] - max_val) : 1.0f;
    s_probs[e] = ex;
    local_sum += ex;
  }
  local_sum = warp_reduce_sum(local_sum);
  if (lane == 0) s_warp[warp] = local_sum;
  __syncthreads();

  if (warp == 0) {
    float bsum = (lane < 8) ? s_warp[lane] : 0.0f;
    bsum = warp_reduce_sum(bsum);
    if (lane == 0) s_sum = bsum;
  }
  __syncthreads();

  const float sum_exp = s_sum;
  const float inv_sum = (sum_exp > 0.0f && isfinite(sum_exp)) ? (1.0f / sum_exp) : 0.0f;
  const float uniform = 1.0f / static_cast<float>(num_experts);
  for (int e = tid; e < num_experts; e += blockDim.x) {
    s_probs[e] = inv_sum > 0.0f ? (s_probs[e] * inv_sum) : uniform;
  }
  __syncthreads();

  if (tid == 0) {
    float top_scores[k_max_top_k];
    std::int32_t top_ids[k_max_top_k];
    for (int k = 0; k < top_k; ++k) {
      top_scores[k] = -1.0f;
      top_ids[k] = -1;
    }
    for (int e = 0; e < num_experts; ++e) {
      const float p = s_probs[e];
      int pos = top_k;
      while (pos > 0) {
        const float prev_p = top_scores[pos - 1];
        const std::int32_t prev_id = top_ids[pos - 1];
        if (!(p > prev_p || (p == prev_p && (prev_id < 0 || e < prev_id)))) break;
        --pos;
      }
      if (pos < top_k) {
        for (int s = top_k - 1; s > pos; --s) {
          top_scores[s] = top_scores[s - 1];
          top_ids[s] = top_ids[s - 1];
        }
        top_scores[pos] = p;
        top_ids[pos] = e;
      }
    }

    float top_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) top_sum += top_scores[k];
    const std::size_t base = static_cast<std::size_t>(tok) * static_cast<std::size_t>(top_k);
    for (int k = 0; k < top_k; ++k) {
      float w = top_scores[k];
      if (normalize_weights) {
        w = top_sum > 0.0f ? (w / top_sum) : (1.0f / static_cast<float>(top_k));
      }
      out_ids[base + static_cast<std::size_t>(k)] = top_ids[k];
      out_weights[base + static_cast<std::size_t>(k)] = w * route_scale;
    }
  }
}

// One warp per output element Y[row, col] = dot(X[row, :], W[col, :]).
__global__ void row_major_gemm_f32_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                          float* __restrict__ y, int m, int n, int k) {
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int col = warp_global;
  const int row = blockIdx.y;
  if (row >= m || col >= n) return;

  const float* x_row = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(k);
  const float* w_row = w + static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
  float acc = 0.0f;
  for (int i = lane; i < k; i += k_warp_size) {
    acc = fmaf(x_row[i], w_row[i], acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    y[static_cast<std::size_t>(row) * static_cast<std::size_t>(n) + static_cast<std::size_t>(col)] =
        acc;
  }
}

__global__ void row_major_gemm_bf16_kernel(const __nv_bfloat16* __restrict__ w,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int m, int n, int k) {
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int col = warp_global;
  const int row = blockIdx.y;
  if (row >= m || col >= n) return;

  const float* x_row = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(k);
  const __nv_bfloat16* w_row = w + static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
  float acc = 0.0f;
  for (int i = lane; i < k; i += k_warp_size) {
    acc = fmaf(x_row[i], __bfloat162float(w_row[i]), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    y[static_cast<std::size_t>(row) * static_cast<std::size_t>(n) + static_cast<std::size_t>(col)] =
        acc;
  }
}

__global__ void row_major_gemm_fp16_kernel(const __half* __restrict__ w,
                                           const float* __restrict__ x, float* __restrict__ y,
                                           int m, int n, int k) {
  const int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  const int col = warp_global;
  const int row = blockIdx.y;
  if (row >= m || col >= n) return;

  const float* x_row = x + static_cast<std::size_t>(row) * static_cast<std::size_t>(k);
  const __half* w_row = w + static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
  float acc = 0.0f;
  for (int i = lane; i < k; i += k_warp_size) {
    acc = fmaf(x_row[i], __half2float(w_row[i]), acc);
  }
  acc = warp_reduce_sum(acc);
  if (lane == 0) {
    y[static_cast<std::size_t>(row) * static_cast<std::size_t>(n) + static_cast<std::size_t>(col)] =
        acc;
  }
}

__global__ void swiglu_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                  float* __restrict__ act, std::size_t count) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float g = gate[idx];
  const float silu = g / (1.0f + expf(-g));
  act[idx] = silu * up[idx];
}

__global__ void gather_rows_f32_kernel(const float* __restrict__ src,
                                       const std::int32_t* __restrict__ indices, int num_rows,
                                       int dim, float* __restrict__ dst) {
  const std::size_t total = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(dim);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<std::size_t>(dim));
  const int c = static_cast<int>(idx % static_cast<std::size_t>(dim));
  const int src_row = indices[r];
  dst[idx] = src[static_cast<std::size_t>(src_row) * static_cast<std::size_t>(dim) +
                 static_cast<std::size_t>(c)];
}

__global__ void weighted_scatter_add_f32_kernel(const float* __restrict__ src,
                                                const std::int32_t* __restrict__ indices,
                                                const float* __restrict__ weights, int num_rows,
                                                int dim, float* __restrict__ dst) {
  const std::size_t total = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(dim);
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / static_cast<std::size_t>(dim));
  const int c = static_cast<int>(idx % static_cast<std::size_t>(dim));
  const int dst_row = indices[r];
  const float val = weights[r] * src[idx];
  atomicAdd(dst + static_cast<std::size_t>(dst_row) * static_cast<std::size_t>(dim) +
                static_cast<std::size_t>(c),
            val);
}

struct CudaCacheStateImpl {
  int slot_count = 0;
  std::size_t aligned_slot_bytes = 0;
  int staging_slots = 2;
  int staging_cursor = 0;

  bool stream_bound = false;
  cudaStream_t bound_compute_stream = nullptr;

  DeviceBuffer vram_buffer;
  std::unique_ptr<Pinned> host_backing;
  std::unique_ptr<Pinned> staging_ring;
  std::size_t host_backing_cap_bytes = 0;

  cudaStream_t copy_stream = nullptr;
  std::vector<cudaEvent_t> copied_events;
  std::vector<cudaEvent_t> freed_events;
  std::vector<cudaEvent_t> staging_events;
  std::vector<std::uint8_t> slot_ever_freed;
  std::vector<std::uint8_t> staging_in_flight;

  void bind_or_check_stream(cudaStream_t cu_stream) {
    if (!stream_bound) {
      bound_compute_stream = cu_stream;
      stream_bound = true;
    } else if (bound_compute_stream != cu_stream) {
      throw std::invalid_argument(
          "drama3::ExpertCache: cross-stream reuse is not supported; bind cache to one CUDA compute stream");
    }
  }

  ~CudaCacheStateImpl() {
    if (stream_bound) {
      gpu::drain_teardown(bound_compute_stream);
    }
    gpu::drain_teardown(copy_stream);
    for (cudaEvent_t ev : copied_events) {
      if (ev != nullptr) cudaEventDestroy(ev);
    }
    for (cudaEvent_t ev : freed_events) {
      if (ev != nullptr) cudaEventDestroy(ev);
    }
    for (cudaEvent_t ev : staging_events) {
      if (ev != nullptr) cudaEventDestroy(ev);
    }
    if (copy_stream != nullptr) cudaStreamDestroy(copy_stream);
  }
};

struct CudaEngineWorkspaceImpl {
  int hidden_dim = 0;
  int inter_dim = 0;
  int max_experts = 0;
  int top_k = 0;
  int max_tokens_alloc = 0;

  bool stream_bound = false;
  cudaStream_t bound_stream = nullptr;

  DeviceBuffer scratch_buffer;
  std::int32_t* d_route_ids = nullptr;
  float* d_route_weights = nullptr;
  std::int32_t* d_group_tokens = nullptr;
  float* d_group_weights = nullptr;
  float* d_grouped_in = nullptr;
  float* d_gate = nullptr;
  float* d_up = nullptr;
  float* d_grouped_out = nullptr;
  float* d_dequant = nullptr;
  std::size_t dequant_elems = 0;

  std::vector<std::int32_t> h_route_ids;
  std::vector<float> h_route_weights;
  std::vector<std::int32_t> h_grouped_tokens;
  std::vector<float> h_grouped_weights;
  std::vector<float> h_dequant_tmp;
  std::vector<std::byte> h_quant_tmp;

  ~CudaEngineWorkspaceImpl() {
    if (stream_bound) {
      gpu::drain_teardown(bound_stream);
    }
  }

  void bind_or_check_stream(cudaStream_t cu_stream) {
    if (!stream_bound) {
      bound_stream = cu_stream;
      stream_bound = true;
    } else if (bound_stream != cu_stream) {
      throw std::invalid_argument(
          "drama3::MoeOffloadEngine: cross-stream reuse is not supported; bind engine to one CUDA compute stream");
    }
  }

  void invalidate_device_ptrs() noexcept {
    max_tokens_alloc = 0;
    dequant_elems = 0;
    d_route_ids = nullptr;
    d_route_weights = nullptr;
    d_group_tokens = nullptr;
    d_group_weights = nullptr;
    d_grouped_in = nullptr;
    d_gate = nullptr;
    d_up = nullptr;
    d_grouped_out = nullptr;
    d_dequant = nullptr;
  }

  void ensure_tokens(int num_tokens, cudaStream_t cu_stream) {
    if (num_tokens <= max_tokens_alloc && scratch_buffer.capacity() > 0 && d_route_ids != nullptr) {
      return;
    }
    const int new_cap = std::max(num_tokens, 64);

    const std::size_t assign = checked_mul_size(static_cast<std::size_t>(new_cap),
                                                static_cast<std::size_t>(top_k),
                                                "ensure_tokens assign");
    const std::size_t mat_elems = checked_mul_size(static_cast<std::size_t>(hidden_dim),
                                                   static_cast<std::size_t>(inter_dim),
                                                   "ensure_tokens mat_elems");
    const std::size_t tok_h_elems = checked_mul_size(static_cast<std::size_t>(new_cap),
                                                     static_cast<std::size_t>(hidden_dim),
                                                     "ensure_tokens tok_h_elems");
    const std::size_t tok_i_elems = checked_mul_size(static_cast<std::size_t>(new_cap),
                                                     static_cast<std::size_t>(inter_dim),
                                                     "ensure_tokens tok_i_elems");

    std::size_t total = 0;
    auto bump_size = [&](std::size_t bytes) {
      total = checked_add_size(checked_align_up_bytes(total, k_slot_align_bytes), bytes,
                               "ensure_tokens bump_size");
    };
    bump_size(checked_mul_size(assign, sizeof(std::int32_t), "d_route_ids"));
    bump_size(checked_mul_size(assign, sizeof(float), "d_route_weights"));
    bump_size(checked_mul_size(assign, sizeof(std::int32_t), "d_group_tokens"));
    bump_size(checked_mul_size(assign, sizeof(float), "d_group_weights"));
    bump_size(checked_mul_size(tok_h_elems, sizeof(float), "d_grouped_in"));
    bump_size(checked_mul_size(tok_i_elems, sizeof(float), "d_gate"));
    bump_size(checked_mul_size(tok_i_elems, sizeof(float), "d_up"));
    bump_size(checked_mul_size(tok_h_elems, sizeof(float), "d_grouped_out"));
    bump_size(checked_mul_size(mat_elems, sizeof(float), "d_dequant"));
    total = checked_align_up_bytes(total, k_slot_align_bytes);

    // Drain any in-flight work on the bound compute stream before releasing old scratch storage.
    if (scratch_buffer.capacity() > 0) {
      gpu::sync_setup(cu_stream);
    }
    invalidate_device_ptrs();
    scratch_buffer.resize(total);

    Bump b = Bump::over(scratch_buffer.at(0), scratch_buffer.capacity());
    auto* p_route_ids = b.alloc<std::int32_t>(assign);
    auto* p_route_weights = b.alloc<float>(assign);
    auto* p_group_tokens = b.alloc<std::int32_t>(assign);
    auto* p_group_weights = b.alloc<float>(assign);
    auto* p_grouped_in = b.alloc<float>(tok_h_elems);
    auto* p_gate = b.alloc<float>(tok_i_elems);
    auto* p_up = b.alloc<float>(tok_i_elems);
    auto* p_grouped_out = b.alloc<float>(tok_h_elems);
    auto* p_dequant = b.alloc<float>(mat_elems);

    // Publish pointers and capacity atomically only after allocation and suballocation succeed.
    d_route_ids = p_route_ids;
    d_route_weights = p_route_weights;
    d_group_tokens = p_group_tokens;
    d_group_weights = p_group_weights;
    d_grouped_in = p_grouped_in;
    d_gate = p_gate;
    d_up = p_up;
    d_grouped_out = p_grouped_out;
    d_dequant = p_dequant;
    dequant_elems = mat_elems;
    max_tokens_alloc = new_cap;
  }
};

void expert_linear_cuda(const TensorSlice& slice_dev, const WeightProvider& provider,
                        const float* d_x_mk, int m, int expected_rows, int expected_cols,
                        float* d_y_mn, CudaEngineWorkspaceImpl& ws, cudaStream_t stream) {
  if (slice_dev.data == nullptr || d_x_mk == nullptr || d_y_mn == nullptr || m <= 0) {
    throw std::invalid_argument("drama3: invalid arguments to expert_linear_cuda");
  }
  if (slice_dev.rows != expected_rows || slice_dev.cols != expected_cols || slice_dev.rows <= 0 ||
      slice_dev.cols <= 0) {
    throw std::invalid_argument("drama3: CUDA expert weight slice dimensions mismatch");
  }
  if (dtype_elem_bytes(slice_dev.dtype) > 0) {
    validate_dense_slice_for_backend(slice_dev, expected_rows, expected_cols);
  }
  if (provider.try_expert_gemm_cuda(slice_dev, d_x_mk, m, d_y_mn, stream)) {
    return;
  }
  if (slice_dev.dtype == WeightDtype::fp32) {
    cuda_ops::row_major_gemm_f32(d_x_mk, reinterpret_cast<const float*>(slice_dev.data), d_y_mn, m,
                                 slice_dev.rows, slice_dev.cols, stream);
    return;
  }
  if (slice_dev.dtype == WeightDtype::bf16) {
    cuda_ops::row_major_gemm_bf16_to_f32(reinterpret_cast<const std::uint16_t*>(slice_dev.data),
                                         d_x_mk, d_y_mn, m, slice_dev.rows, slice_dev.cols, stream);
    return;
  }
  if (slice_dev.dtype == WeightDtype::fp16) {
    cuda_ops::row_major_gemm_fp16_to_f32(reinterpret_cast<const std::uint16_t*>(slice_dev.data),
                                         d_x_mk, d_y_mn, m, slice_dev.rows, slice_dev.cols, stream);
    return;
  }

  // Fallback for quantized formats without a custom CUDA GEMM hook: host dequant + upload.
  perf::state().note("drama3_quant_host_dequant",
                     "WeightProvider has no try_expert_gemm_cuda; dequantizing on host");
  const std::size_t elems = checked_mul_size(static_cast<std::size_t>(slice_dev.rows),
                                             static_cast<std::size_t>(slice_dev.cols),
                                             "expert_linear_cuda quantized elems");
  if (slice_dev.bytes == 0 || ws.d_dequant == nullptr || elems > ws.dequant_elems) {
    throw std::runtime_error("drama3: CUDA fallback dequant workspace bounds mismatch");
  }
  if (ws.h_quant_tmp.size() < slice_dev.bytes) ws.h_quant_tmp.resize(slice_dev.bytes);
  if (ws.h_dequant_tmp.size() < elems) ws.h_dequant_tmp.resize(elems);
  CUDA_CHECK(cudaMemcpyAsync(ws.h_quant_tmp.data(), slice_dev.data, slice_dev.bytes,
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  TensorSlice host_slice = slice_dev;
  host_slice.data = ws.h_quant_tmp.data();
  if (!provider.dequantize_matrix_f32(host_slice, ws.h_dequant_tmp.data(), elems)) {
    throw std::runtime_error("drama3: CUDA fallback dequantize_matrix_f32 failed");
  }
  CUDA_CHECK(cudaMemcpyAsync(ws.d_dequant, ws.h_dequant_tmp.data(), elems * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  cuda_ops::row_major_gemm_f32(d_x_mk, ws.d_dequant, d_y_mn, m, slice_dev.rows, slice_dev.cols,
                               stream);
}

}  // namespace

namespace cuda_ops {

void route_topk_f32(const float* d_logits, int num_tokens, const RouterConfig& cfg,
                    std::int32_t* d_expert_ids, float* d_expert_weights, StreamHandle stream) {
  validate_router_config(cfg);
  if (d_logits == nullptr || d_expert_ids == nullptr || d_expert_weights == nullptr ||
      num_tokens <= 0) {
    throw std::invalid_argument("drama3::cuda_ops::route_topk_f32: invalid args");
  }
  const float inv_temp = 1.0f / cfg.temperature;
  router_softmax_topk_kernel<<<num_tokens, 256, 0, as_cuda_stream(stream)>>>(
      d_logits, num_tokens, cfg.num_experts, cfg.top_k, inv_temp, cfg.normalize_weights,
      cfg.route_scale, d_expert_ids, d_expert_weights);
  CUDA_CHECK(cudaGetLastError());
}

void row_major_gemm_f32(const float* d_x_mk, const float* d_w_nk, float* d_y_mn, int m, int n,
                        int k, StreamHandle stream) {
  constexpr int warps_per_block = 8;
  const dim3 grid((n + warps_per_block - 1) / warps_per_block, m);
  const dim3 block(warps_per_block * k_warp_size);
  row_major_gemm_f32_kernel<<<grid, block, 0, as_cuda_stream(stream)>>>(d_x_mk, d_w_nk, d_y_mn, m,
                                                                        n, k);
  CUDA_CHECK(cudaGetLastError());
}

void row_major_gemm_bf16_to_f32(const std::uint16_t* d_w_nk_bf16, const float* d_x_mk,
                                float* d_y_mn, int m, int n, int k, StreamHandle stream) {
  constexpr int warps_per_block = 8;
  const dim3 grid((n + warps_per_block - 1) / warps_per_block, m);
  const dim3 block(warps_per_block * k_warp_size);
  row_major_gemm_bf16_kernel<<<grid, block, 0, as_cuda_stream(stream)>>>(
      reinterpret_cast<const __nv_bfloat16*>(d_w_nk_bf16), d_x_mk, d_y_mn, m, n, k);
  CUDA_CHECK(cudaGetLastError());
}

void row_major_gemm_fp16_to_f32(const std::uint16_t* d_w_nk_fp16, const float* d_x_mk,
                                float* d_y_mn, int m, int n, int k, StreamHandle stream) {
  constexpr int warps_per_block = 8;
  const dim3 grid((n + warps_per_block - 1) / warps_per_block, m);
  const dim3 block(warps_per_block * k_warp_size);
  row_major_gemm_fp16_kernel<<<grid, block, 0, as_cuda_stream(stream)>>>(
      reinterpret_cast<const __half*>(d_w_nk_fp16), d_x_mk, d_y_mn, m, n, k);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_f32(const float* d_gate, const float* d_up, float* d_act, std::size_t count,
                StreamHandle stream) {
  if (count == 0) return;
  swiglu_f32_kernel<<<blocks_for(count), 256, 0, as_cuda_stream(stream)>>>(d_gate, d_up, d_act,
                                                                           count);
  CUDA_CHECK(cudaGetLastError());
}

void gather_rows_f32(const float* d_src, const std::int32_t* d_row_indices, int num_rows, int dim,
                     float* d_dst, StreamHandle stream) {
  const std::size_t total = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(dim);
  if (total == 0) return;
  gather_rows_f32_kernel<<<blocks_for(total), 256, 0, as_cuda_stream(stream)>>>(
      d_src, d_row_indices, num_rows, dim, d_dst);
  CUDA_CHECK(cudaGetLastError());
}

void weighted_scatter_add_f32(const float* d_src, const std::int32_t* d_row_indices,
                              const float* d_weights, int num_rows, int dim, float* d_dst,
                              StreamHandle stream) {
  const std::size_t total = static_cast<std::size_t>(num_rows) * static_cast<std::size_t>(dim);
  if (total == 0) return;
  weighted_scatter_add_f32_kernel<<<blocks_for(total), 256, 0, as_cuda_stream(stream)>>>(
      d_src, d_row_indices, d_weights, num_rows, dim, d_dst);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace cuda_ops

namespace cuda_detail {

void* create_cache_state(int slot_count, std::size_t aligned_slot_bytes, int prefetch_depth,
                         std::size_t pinned_host_budget_bytes, std::size_t& out_vram_bytes,
                         std::size_t& out_host_pinned_bytes) {
  auto state = std::make_unique<CudaCacheStateImpl>();
  state->slot_count = slot_count;
  state->aligned_slot_bytes = aligned_slot_bytes;
  state->staging_slots = std::max(2, prefetch_depth);

  const std::size_t vram_bytes = checked_mul_size(static_cast<std::size_t>(slot_count),
                                                  aligned_slot_bytes, "create_cache_state vram");
  state->vram_buffer.resize(vram_bytes);
  out_vram_bytes = state->vram_buffer.capacity();

  const std::size_t avail_host = os::host_mem_available_bytes();
  const std::size_t safe_host_cap =
      avail_host > k_host_ram_reserve_bytes ? (avail_host - k_host_ram_reserve_bytes) : 0;

  const std::size_t stage_bytes = checked_mul_size(static_cast<std::size_t>(state->staging_slots),
                                                   aligned_slot_bytes,
                                                   "create_cache_state staging_ring");
  if (stage_bytes <= safe_host_cap) {
    state->staging_ring = try_pin(stage_bytes);
  }
  if (!state->staging_ring) {
    throw std::runtime_error("drama3: insufficient host RAM for pinned H2D staging ring");
  }

  std::size_t backing_bytes = pinned_host_budget_bytes;
  const std::size_t rem_host = safe_host_cap > stage_bytes ? (safe_host_cap - stage_bytes) : 0;
  if (backing_bytes > rem_host) {
    backing_bytes = (rem_host / aligned_slot_bytes) * aligned_slot_bytes;
    perf::state().note("drama3_pinned_backing_clamped",
                       "host RAM headroom clamped pinned expert backing store");
  }
  if (backing_bytes >= aligned_slot_bytes) {
    state->host_backing = try_pin(backing_bytes);
    state->host_backing_cap_bytes = backing_bytes;
  }

  out_host_pinned_bytes =
      (state->staging_ring ? state->staging_ring->size() : 0) +
      (state->host_backing ? state->host_backing->size() : 0);

  CUDA_CHECK(cudaStreamCreateWithFlags(&state->copy_stream, cudaStreamNonBlocking));
  state->copied_events.assign(static_cast<std::size_t>(slot_count), nullptr);
  state->freed_events.assign(static_cast<std::size_t>(slot_count), nullptr);
  state->slot_ever_freed.assign(static_cast<std::size_t>(slot_count), 0);
  state->staging_events.assign(static_cast<std::size_t>(state->staging_slots), nullptr);
  state->staging_in_flight.assign(static_cast<std::size_t>(state->staging_slots), 0);

  for (int i = 0; i < slot_count; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&state->copied_events[static_cast<std::size_t>(i)],
                                        cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&state->freed_events[static_cast<std::size_t>(i)],
                                        cudaEventDisableTiming));
  }
  for (int i = 0; i < state->staging_slots; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&state->staging_events[static_cast<std::size_t>(i)],
                                        cudaEventDisableTiming));
  }
  return state.release();
}

void destroy_cache_state(void* state) noexcept {
  delete static_cast<CudaCacheStateImpl*>(state);
}

const std::byte* cache_slot_device_ptr(const void* state, int slot_idx) noexcept {
  const auto* impl = static_cast<const CudaCacheStateImpl*>(state);
  return impl->vram_buffer.at(static_cast<std::size_t>(slot_idx) * impl->aligned_slot_bytes);
}

std::byte* cache_host_backing_ptr(void* state, std::size_t offset_bytes) noexcept {
  auto* impl = static_cast<CudaCacheStateImpl*>(state);
  return impl->host_backing ? impl->host_backing->data() + offset_bytes : nullptr;
}

const std::byte* cache_host_backing_ptr(const void* state, std::size_t offset_bytes) noexcept {
  const auto* impl = static_cast<const CudaCacheStateImpl*>(state);
  return impl->host_backing ? impl->host_backing->data() + offset_bytes : nullptr;
}

std::size_t cache_host_backing_cap_bytes(const void* state) noexcept {
  return static_cast<const CudaCacheStateImpl*>(state)->host_backing_cap_bytes;
}

void cache_bind_or_check_stream(void* state, StreamHandle compute_stream) {
  auto* impl = static_cast<CudaCacheStateImpl*>(state);
  impl->bind_or_check_stream(as_cuda_stream(compute_stream));
}

std::byte* cache_next_staging_ptr(void* state, StreamHandle compute_stream) {
  auto* impl = static_cast<CudaCacheStateImpl*>(state);
  impl->bind_or_check_stream(as_cuda_stream(compute_stream));
  const int idx = impl->staging_cursor;
  impl->staging_cursor = (impl->staging_cursor + 1) % impl->staging_slots;
  if (impl->staging_in_flight[static_cast<std::size_t>(idx)] != 0) {
    CUDA_CHECK(cudaEventSynchronize(impl->staging_events[static_cast<std::size_t>(idx)]));
    impl->staging_in_flight[static_cast<std::size_t>(idx)] = 0;
  }
  return impl->staging_ring->data() + static_cast<std::size_t>(idx) * impl->aligned_slot_bytes;
}

void cache_async_h2d_slot(void* state, int slot_idx, const std::byte* host_src,
                          std::size_t payload_bytes, StreamHandle compute_stream) {
  auto* impl = static_cast<CudaCacheStateImpl*>(state);
  impl->bind_or_check_stream(as_cuda_stream(compute_stream));
  const std::size_t idx = static_cast<std::size_t>(slot_idx);
  if (impl->slot_ever_freed[idx] != 0) {
    CUDA_CHECK(cudaStreamWaitEvent(impl->copy_stream, impl->freed_events[idx], 0));
  }
  std::byte* dst = impl->vram_buffer.at(idx * impl->aligned_slot_bytes);
  CUDA_CHECK(cudaMemcpyAsync(dst, host_src, payload_bytes, cudaMemcpyHostToDevice,
                             impl->copy_stream));
  CUDA_CHECK(cudaEventRecord(impl->copied_events[idx], impl->copy_stream));

  if (impl->staging_ring != nullptr) {
    const std::byte* ring_begin = impl->staging_ring->data();
    const std::size_t ring_bytes =
        static_cast<std::size_t>(impl->staging_slots) * impl->aligned_slot_bytes;
    if (host_src >= ring_begin && host_src < ring_begin + ring_bytes) {
      const std::size_t stage_idx =
          static_cast<std::size_t>(host_src - ring_begin) / impl->aligned_slot_bytes;
      CUDA_CHECK(cudaEventRecord(impl->staging_events[stage_idx], impl->copy_stream));
      impl->staging_in_flight[stage_idx] = 1;
    }
  }
}

void cache_wait_slot_ready(void* state, int slot_idx, StreamHandle compute_stream) {
  auto* impl = static_cast<CudaCacheStateImpl*>(state);
  const cudaStream_t cu_stream = as_cuda_stream(compute_stream);
  impl->bind_or_check_stream(cu_stream);
  CUDA_CHECK(cudaStreamWaitEvent(cu_stream,
                                 impl->copied_events[static_cast<std::size_t>(slot_idx)], 0));
}

void cache_record_slot_freed(void* state, int slot_idx, StreamHandle compute_stream) noexcept {
  auto* impl = static_cast<CudaCacheStateImpl*>(state);
  const std::size_t idx = static_cast<std::size_t>(slot_idx);
  if (cudaEventRecord(impl->freed_events[idx], as_cuda_stream(compute_stream)) == cudaSuccess) {
    impl->slot_ever_freed[idx] = 1;
  }
}

void* create_engine_workspace(int hidden_dim, int inter_dim, int max_experts, int top_k) {
  auto ws = std::make_unique<CudaEngineWorkspaceImpl>();
  ws->hidden_dim = hidden_dim;
  ws->inter_dim = inter_dim;
  ws->max_experts = max_experts;
  ws->top_k = top_k;
  return ws.release();
}

void destroy_engine_workspace(void* ws) noexcept {
  delete static_cast<CudaEngineWorkspaceImpl*>(ws);
}

void engine_forward_cuda(void* ws_opaque, ExpertCache& cache, int layer_idx,
                         const MoeEngineConfig& cfg, const float* d_hidden_states,
                         const float* d_router_logits, int num_tokens,
                         const WeightProvider& provider, float* d_out_hidden, StreamHandle stream,
                         RouteOutput* out_route, RouterLoadStats* out_load_stats) {
  if (layer_idx < 0 || d_hidden_states == nullptr || d_router_logits == nullptr ||
      d_out_hidden == nullptr || num_tokens <= 0) {
    throw std::invalid_argument("drama3::engine_forward_cuda: invalid arguments");
  }

  auto* ws = static_cast<CudaEngineWorkspaceImpl*>(ws_opaque);
  validate_router_config(cfg.router);
  if (cfg.hidden_dim != ws->hidden_dim || cfg.inter_dim != ws->inter_dim) {
    throw std::invalid_argument("drama3::engine_forward_cuda: workspace dims mismatch config");
  }
  cudaStream_t cu_stream = as_cuda_stream(stream);
  ws->bind_or_check_stream(cu_stream);
  ws->ensure_tokens(num_tokens, cu_stream);

  cuda_ops::route_topk_f32(d_router_logits, num_tokens, cfg.router, ws->d_route_ids,
                           ws->d_route_weights, stream);

  const std::size_t assign =
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(cfg.router.top_k);
  ws->h_route_ids.resize(assign);
  ws->h_route_weights.resize(assign);
  CUDA_CHECK(cudaMemcpyAsync(ws->h_route_ids.data(), ws->d_route_ids, assign * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, cu_stream));
  CUDA_CHECK(cudaMemcpyAsync(ws->h_route_weights.data(), ws->d_route_weights,
                             assign * sizeof(float), cudaMemcpyDeviceToHost, cu_stream));
  CUDA_CHECK(cudaMemsetAsync(d_out_hidden, 0,
                             static_cast<std::size_t>(num_tokens) *
                                 static_cast<std::size_t>(cfg.hidden_dim) * sizeof(float),
                             cu_stream));
  gpu::sync_download(cu_stream);

  if (out_route != nullptr) {
    out_route->num_tokens = num_tokens;
    out_route->top_k = cfg.router.top_k;
    out_route->expert_ids = ws->h_route_ids;
    out_route->expert_weights = ws->h_route_weights;
  }
  if (out_load_stats != nullptr) {
    if (out_load_stats->num_experts != cfg.router.num_experts) {
      out_load_stats->reset(cfg.router.num_experts);
    }
    for (std::size_t i = 0; i < assign; ++i) {
      const int eid = ws->h_route_ids[i];
      if (eid >= 0 && eid < cfg.router.num_experts) {
        ++out_load_stats->token_counts[static_cast<std::size_t>(eid)];
      }
    }
    out_load_stats->total_tokens += static_cast<std::uint64_t>(num_tokens);
    std::uint64_t max_cnt = 0;
    int active = 0;
    for (int e = 0; e < cfg.router.num_experts; ++e) {
      const std::uint64_t cnt = out_load_stats->token_counts[static_cast<std::size_t>(e)];
      if (cnt > 0) ++active;
      if (cnt > max_cnt) max_cnt = cnt;
    }
    const double mean_load =
        (static_cast<double>(out_load_stats->total_tokens) * static_cast<double>(cfg.router.top_k)) /
        static_cast<double>(cfg.router.num_experts);
    out_load_stats->active_experts = active;
    out_load_stats->max_over_mean_load =
        mean_load > 0.0 ? static_cast<double>(max_cnt) / mean_load : 0.0;
  }

  std::array<int, k_max_experts> counts{};
  std::array<int, k_max_experts> pos{};
  pos.fill(-1);
  std::vector<int> unique_experts;
  unique_experts.reserve(assign);
  for (std::size_t i = 0; i < assign; ++i) {
    const int eid = ws->h_route_ids[i];
    if (pos[static_cast<std::size_t>(eid)] < 0) {
      pos[static_cast<std::size_t>(eid)] = static_cast<int>(unique_experts.size());
      unique_experts.push_back(eid);
    }
    ++counts[static_cast<std::size_t>(eid)];
  }

  const std::size_t u_count = unique_experts.size();
  std::vector<int> offsets(u_count + 1, 0);
  for (std::size_t u = 0; u < u_count; ++u) {
    offsets[u + 1] = offsets[u] + counts[static_cast<std::size_t>(unique_experts[u])];
  }
  ws->h_grouped_tokens.resize(assign);
  ws->h_grouped_weights.resize(assign);
  std::vector<int> cursor(offsets.begin(), offsets.begin() + static_cast<std::ptrdiff_t>(u_count));
  for (int t = 0; t < num_tokens; ++t) {
    for (int k = 0; k < cfg.router.top_k; ++k) {
      const std::size_t idx =
          static_cast<std::size_t>(t) * static_cast<std::size_t>(cfg.router.top_k) +
          static_cast<std::size_t>(k);
      const int u = pos[static_cast<std::size_t>(ws->h_route_ids[idx])];
      const std::size_t dst = static_cast<std::size_t>(cursor[static_cast<std::size_t>(u)]++);
      ws->h_grouped_tokens[dst] = t;
      ws->h_grouped_weights[dst] = ws->h_route_weights[idx];
    }
  }

  CUDA_CHECK(cudaMemcpyAsync(ws->d_group_tokens, ws->h_grouped_tokens.data(),
                             assign * sizeof(std::int32_t), cudaMemcpyHostToDevice, cu_stream));
  CUDA_CHECK(cudaMemcpyAsync(ws->d_group_weights, ws->h_grouped_weights.data(),
                             assign * sizeof(float), cudaMemcpyHostToDevice, cu_stream));

  const bool allow_prefetch = cfg.enable_prefetch && cache.capacity_slots() > 1;
  const int prefetch_window = std::min(cfg.cache.prefetch_depth, cache.capacity_slots() - 1);

  for (std::size_t u = 0; u < u_count; ++u) {
    const ExpertKey key{layer_idx, unique_experts[u]};
    ExpertCache::Lease lease = cache.acquire(key, provider, stream);
    validate_expert_view_for_engine(lease.view, cfg.hidden_dim, cfg.inter_dim);

    if (allow_prefetch) {
      for (int p = 1; p <= prefetch_window && (u + static_cast<std::size_t>(p)) < u_count; ++p) {
        cache.prefetch(ExpertKey{layer_idx, unique_experts[u + static_cast<std::size_t>(p)]},
                       provider, stream);
      }
    }

    const int begin = offsets[u];
    const int end = offsets[u + 1];
    const int group_n = end - begin;
    const std::int32_t* d_tok_slice = ws->d_group_tokens + begin;
    const float* d_w_slice = ws->d_group_weights + begin;

    const float* d_x = nullptr;
    if (group_n == 1) {
      d_x = d_hidden_states +
            static_cast<std::size_t>(ws->h_grouped_tokens[static_cast<std::size_t>(begin)]) *
                static_cast<std::size_t>(cfg.hidden_dim);
    } else {
      cuda_ops::gather_rows_f32(d_hidden_states, d_tok_slice, group_n, cfg.hidden_dim,
                                ws->d_grouped_in, stream);
      d_x = ws->d_grouped_in;
    }

    expert_linear_cuda(lease.view.gate_slice(), provider, d_x, group_n, cfg.inter_dim,
                       cfg.hidden_dim, ws->d_gate, *ws, cu_stream);
    expert_linear_cuda(lease.view.up_slice(), provider, d_x, group_n, cfg.inter_dim,
                       cfg.hidden_dim, ws->d_up, *ws, cu_stream);
    cuda_ops::swiglu_f32(ws->d_gate, ws->d_up, ws->d_gate,
                         static_cast<std::size_t>(group_n) * static_cast<std::size_t>(cfg.inter_dim),
                         stream);
    expert_linear_cuda(lease.view.down_slice(), provider, ws->d_gate, group_n, cfg.hidden_dim,
                       cfg.inter_dim, ws->d_grouped_out, *ws, cu_stream);
    cuda_ops::weighted_scatter_add_f32(ws->d_grouped_out, d_tok_slice, d_w_slice, group_n,
                                       cfg.hidden_dim, d_out_hidden, stream);
  }
}

}  // namespace cuda_detail
}  // namespace h3::drama3

#endif
