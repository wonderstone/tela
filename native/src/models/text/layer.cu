#include "models/text/layer.h"

#include "core/check.h"
#include "core/math.h"
#include "models/text/config.h"

namespace h3::text_encoder {

namespace {

constexpr int block_threads = 256;

template <Scatter Op>
__global__ void scatter_rows(float* h, const __nv_bfloat16* features, const std::int32_t* rows, int hidden_dim) {
  const int i = blockIdx.x;
  const int row = rows[i];
  if (row < 0) return;
  auto* dst = reinterpret_cast<float2*>(h + std::size_t(row) * hidden_dim);
  const auto* src = reinterpret_cast<const __nv_bfloat162*>(features + std::size_t(i) * hidden_dim);
  for (int c = threadIdx.x; c < hidden_dim / 2; c += blockDim.x) {
    const float2 b = __bfloat1622float2(src[c]);
    if constexpr (Op == Scatter::copy) {
      dst[c] = b;
    } else {
      float2 a = dst[c];
      dst[c] = make_float2(a.x + b.x, a.y + b.y);
    }
  }
}

template <int Hidden>
__global__ void __launch_bounds__(block_threads)
    rms_norm_kernel(const float* x, const __nv_bfloat16* weight, float eps, __nv_bfloat16* out) {
  constexpr int vecs = Hidden / 4;
  constexpr int per_thread = vecs / block_threads;
  __shared__ float smem[block_threads / 32];

  const auto* row_in = reinterpret_cast<const float4*>(x + std::size_t(blockIdx.x) * Hidden);
  auto* row_out = reinterpret_cast<uint2*>(out + std::size_t(blockIdx.x) * Hidden);
  const auto* w4 = reinterpret_cast<const uint2*>(weight);

  float4 vals[per_thread];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int idx = threadIdx.x + i * block_threads;
    const float4 v = row_in[idx];
    vals[i] = v;
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    ss = fmaf(v.w, v.w, ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = (threadIdx.x < (block_threads >> 5)) ? smem[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(s * (1.0f / float(Hidden)) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int idx = threadIdx.x + i * block_threads;
    const uint2 wu = w4[idx];
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
    uint2 packed;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
    op[0] = __floats2bfloat162_rn(vals[i].x * inv * w0.x, vals[i].y * inv * w0.y);
    op[1] = __floats2bfloat162_rn(vals[i].z * inv * w1.x, vals[i].w * inv * w1.y);
    row_out[idx] = packed;
  }
}

__global__ void __launch_bounds__(block_threads)
    rms_norm_kernel_generic(const float* x, const __nv_bfloat16* weight, int hidden_dim, float eps, __nv_bfloat16* out) {
  __shared__ float smem[block_threads / 32];
  const int vecs = hidden_dim / 4;
  const auto* row_in = reinterpret_cast<const float4*>(x + std::size_t(blockIdx.x) * hidden_dim);
  auto* row_out = reinterpret_cast<uint2*>(out + std::size_t(blockIdx.x) * hidden_dim);
  const auto* w4 = reinterpret_cast<const uint2*>(weight);
  float ss = 0.0f;
  for (int idx = threadIdx.x; idx < vecs; idx += block_threads) {
    const float4 v = row_in[idx];
    ss = fmaf(v.x, v.x, ss);
    ss = fmaf(v.y, v.y, ss);
    ss = fmaf(v.z, v.z, ss);
    ss = fmaf(v.w, v.w, ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = (threadIdx.x < (block_threads >> 5)) ? smem[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(s * (1.0f / float(hidden_dim)) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int idx = threadIdx.x; idx < vecs; idx += block_threads) {
    const float4 v = row_in[idx];
    const uint2 wu = w4[idx];
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
    uint2 packed;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
    op[0] = __floats2bfloat162_rn(v.x * inv * w0.x, v.y * inv * w0.y);
    op[1] = __floats2bfloat162_rn(v.z * inv * w1.x, v.w * inv * w1.y);
    row_out[idx] = packed;
  }
}

__global__ void add_residual_kernel(float* h, const __nv_bfloat16* delta, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= vecs) return;
  auto* hp = reinterpret_cast<float4*>(h);
  const auto* dp = reinterpret_cast<const uint2*>(delta);
  float4 a = hp[i];
  const uint2 du = dp[i];
  const auto* b = reinterpret_cast<const __nv_bfloat162*>(&du);
  const float2 d0 = __bfloat1622float2(b[0]), d1 = __bfloat1622float2(b[1]);
  a.x += d0.x;
  a.y += d0.y;
  a.z += d1.x;
  a.w += d1.y;
  hp[i] = a;
}

__global__ void to_bf16_kernel(const float* h, __nv_bfloat16* out, std::size_t vecs) {
  const std::size_t i = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (i >= vecs) return;
  const float4 a = reinterpret_cast<const float4*>(h)[i];
  uint2 packed;
  auto* op = reinterpret_cast<__nv_bfloat162*>(&packed);
  op[0] = __floats2bfloat162_rn(a.x, a.y);
  op[1] = __floats2bfloat162_rn(a.z, a.w);
  reinterpret_cast<uint2*>(out)[i] = packed;
}

__global__ void __launch_bounds__(block_threads)
    unpack_w4g32_kernel(const std::uint32_t* __restrict__ codes, const std::uint16_t* __restrict__ params,
                        std::size_t chunks, uint2* __restrict__ out) {
  const std::size_t tid = std::size_t(blockIdx.x) * block_threads + threadIdx.x;
  if (tid >= chunks) return;
  const std::uint32_t packed = codes[tid];
  const std::uint16_t prm = params[tid >> 2];
  const float lo = float(static_cast<std::int8_t>(prm & 0xFFu));
  const float step = float(prm >> 8) * (1.0f / 15.0f);

  auto deq = [&](int shift) -> std::uint32_t {
    const float q = float((packed >> shift) & 0xFu);
    int v = __float2int_rn(fmaf(q, step, lo));
    v = max(-127, min(127, v));
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(v)));
  };
  const std::uint32_t w0 = deq(0) | (deq(4) << 8) | (deq(8) << 16) | (deq(12) << 24);
  const std::uint32_t w1 = deq(16) | (deq(20) << 8) | (deq(24) << 16) | (deq(28) << 24);
  out[tid] = make_uint2(w0, w1);
}

__global__ void __launch_bounds__(head_dim)
    reduce_prompt_attn_kernel(const __nv_bfloat16* __restrict__ clip_qkv, const __nv_bfloat16* __restrict__ prefix_k,
                              int cached_rows, int prompt_begin, int q_stride, int q_samples,
                              int n_q_heads, int n_kv_heads, int n_head_dim, int n_qkv_rows,
                              float* __restrict__ out_attn) {
  const int q_idx = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  const int q_row = prompt_begin + q_idx * q_stride;
  const int kv_h = h / (n_q_heads / n_kv_heads);
  const int max_k = cached_rows + q_row;

  const float scale = rsqrtf(float(n_head_dim));
  const float qv = __bfloat162float(clip_qkv[std::size_t(q_row) * n_qkv_rows + h * n_head_dim + d]) * scale;
  const __nv_bfloat16* pk_head = prefix_k + std::size_t(kv_h) * cached_rows * n_head_dim;
  const __nv_bfloat16* ck_base = clip_qkv + (n_q_heads + kv_h) * n_head_dim;

  __shared__ float warp_sum[4];
  auto dot_key = [&](int k) -> float {
    const float kv = (k < cached_rows)
                         ? __bfloat162float(pk_head[std::size_t(k) * n_head_dim + d])
                         : __bfloat162float(ck_base[std::size_t(k - cached_rows) * n_qkv_rows + d]);
    float s = qv * kv;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if ((d & 31) == 0) warp_sum[d >> 5] = s;
    __syncthreads();
    float tot = 0.0f;
    if (d < 4) tot = warp_sum[d];
    if (d < 32) {
      tot += __shfl_xor_sync(0xffffffffu, tot, 2);
      tot += __shfl_xor_sync(0xffffffffu, tot, 1);
      if (d == 0) warp_sum[0] = tot;
    }
    __syncthreads();
    return warp_sum[0];
  };

  float m = -1e30f, l = 0.0f;
  for (int k = 0; k <= max_k; ++k) {
    const float s = dot_key(k);
    const float m_new = fmaxf(m, s);
    l = l * expf(m - m_new) + expf(s - m_new);
    m = m_new;
  }
  const float inv_norm = (l > 0.0f) ? (1.0f / (l * float(q_samples * n_q_heads))) : 0.0f;
  for (int k = 0; k <= max_k; ++k) {
    const float s = dot_key(k);
    if (d == 0) atomicAdd(&out_attn[k], expf(s - m) * inv_norm);
  }
}

}

void scatter(Scatter op, float* h, const __nv_bfloat16* features, const std::int32_t* rows, int count,
             cudaStream_t stream, int hidden_dim) {
  if (count == 0) return;
  if (op == Scatter::copy) scatter_rows<Scatter::copy><<<count, block_threads, 0, stream>>>(h, features, rows, hidden_dim);
  else scatter_rows<Scatter::add><<<count, block_threads, 0, stream>>>(h, features, rows, hidden_dim);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_bf16(const float* h, const __nv_bfloat16* weight, int rows, float eps, __nv_bfloat16* out,
                   cudaStream_t stream, int hidden_dim) {
  if (rows == 0) return;
  if (hidden_dim == 5120) rms_norm_kernel<5120><<<rows, block_threads, 0, stream>>>(h, weight, eps, out);
  else if (hidden_dim == 4096) rms_norm_kernel<4096><<<rows, block_threads, 0, stream>>>(h, weight, eps, out);
  else rms_norm_kernel_generic<<<rows, block_threads, 0, stream>>>(h, weight, hidden_dim, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t vecs = count / 4;
  add_residual_kernel<<<blocks_for(vecs, block_threads), block_threads, 0, stream>>>(h, delta, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t vecs = count / 4;
  to_bf16_kernel<<<blocks_for(vecs, block_threads), block_threads, 0, stream>>>(h, out, vecs);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream) {
  const std::size_t chunks = std::size_t(rows) * cols / 8;
  if (chunks == 0) return;
  unpack_w4g32_kernel<<<blocks_for(chunks, block_threads), block_threads, 0, stream>>>(
      reinterpret_cast<const std::uint32_t*>(codes), params, chunks, reinterpret_cast<uint2*>(out));
  CUDA_CHECK(cudaGetLastError());
}

void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, float* out_attn, cudaStream_t stream, const Config& cfg) {
  const int prompt_len = clip_rows - prompt_begin;
  if (prompt_len <= 0 || !out_attn) return;

  const int q_stride = div_up(prompt_len, 64);
  const int q_samples = (prompt_len + q_stride - 1) / q_stride;
  dim3 grid(q_samples, cfg.q_heads);
  reduce_prompt_attn_kernel<<<grid, cfg.head_dim, 0, stream>>>(clip_qkv, prefix_k, cached_rows, prompt_begin,
                                                               q_stride, q_samples, cfg.q_heads, cfg.kv_heads,
                                                               cfg.head_dim, cfg.qkv_rows(), out_attn);
  CUDA_CHECK(cudaGetLastError());
}

}
