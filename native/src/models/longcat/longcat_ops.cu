#include "models/longcat/longcat_ops.h"

#include "core/check.h"

#include <cmath>

namespace h3::longcat {
namespace {

__global__ void dequant_i8_kernel(const std::int8_t* __restrict__ w_i8, const float* __restrict__ w_scale,
                                  float* __restrict__ out_f32, int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * cols;
  if (idx >= total) return;
  const int r = int(idx / cols);
  out_f32[idx] = float(w_i8[idx]) * w_scale[r];
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void silu_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = __bfloat162float(src[i]);
    dst[i] = __float2bfloat16_rn(v / (1.f + expf(-v)));
  }
}

__global__ void silu_f32_kernel(const float* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = src[i];
    dst[i] = v / (1.f + expf(-v));
  }
}

__global__ void gelu_tanh_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float x = __bfloat162float(src[i]);
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * (x + 0.044715f * x * x * x);
    dst[i] = __float2bfloat16_rn(0.5f * x * (1.f + tanhf(inner)));
  }
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                   __nv_bfloat16* __restrict__ out, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float g = __bfloat162float(gate[i]);
    const float u = __bfloat162float(up[i]);
    out[i] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
  }
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
  if (lane == 0) smem[warp] = val;
  __syncthreads();
  val = (threadIdx.x < (blockDim.x >> 5)) ? smem[threadIdx.x] : 0.f;
  if (warp == 0) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
  }
  if (threadIdx.x == 0) smem[0] = val;
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

__global__ void layernorm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                      const __nv_bfloat16* __restrict__ bias, __nv_bfloat16* __restrict__ out,
                                      int rows, int dim, float eps) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  if (r >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(r) * dim;
  __nv_bfloat16* yr = out + std::size_t(r) * dim;

  float sum = 0.f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) sum += __bfloat162float(xr[c]);
  const float mean = block_reduce_sum(sum, smem) / float(dim);

  float vsum = 0.f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float d = __bfloat162float(xr[c]) - mean;
    vsum += d * d;
  }
  const float inv = rsqrtf(block_reduce_sum(vsum, smem) / float(dim) + eps);

  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    float v = (__bfloat162float(xr[c]) - mean) * inv;
    if (weight != nullptr) v *= __bfloat162float(weight[c]);
    if (bias != nullptr) v += __bfloat162float(bias[c]);
    yr[c] = __float2bfloat16_rn(v);
  }
}

__global__ void adaln_mod_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ mod,
                                      int mod_stride, int shift_off, int scale_off, __nv_bfloat16* __restrict__ out,
                                      int T_lat, int HW, int dim, float eps) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  const int total_rows = T_lat * HW;
  if (r >= total_rows) return;
  const int t = r / HW;
  const __nv_bfloat16* xr = x + std::size_t(r) * dim;
  __nv_bfloat16* yr = out + std::size_t(r) * dim;
  const float* shift = mod + std::size_t(t) * mod_stride + shift_off;
  const float* scale = mod + std::size_t(t) * mod_stride + scale_off;

  float sum = 0.f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) sum += __bfloat162float(xr[c]);
  const float mean = block_reduce_sum(sum, smem) / float(dim);

  float vsum = 0.f;
  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float d = __bfloat162float(xr[c]) - mean;
    vsum += d * d;
  }
  const float inv = rsqrtf(block_reduce_sum(vsum, smem) / float(dim) + eps);

  for (int c = threadIdx.x; c < dim; c += blockDim.x) {
    const float norm_v = (__bfloat162float(xr[c]) - mean) * inv;
    yr[c] = __float2bfloat16_rn(norm_v * (1.f + scale[c]) + shift[c]);
  }
}

__global__ void gated_residual_add_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                          const float* __restrict__ mod, int mod_stride, int gate_off,
                                          int T_lat, int HW, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(T_lat) * HW * dim;
  if (idx >= total) return;
  const int d = int(idx % dim);
  const int r = int(idx / dim);
  const int t = r / HW;
  const float g = mod[std::size_t(t) * mod_stride + gate_off + d];
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + g * __bfloat162float(y[idx]));
}

__global__ void residual_add_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}

__global__ void add_bias_kernel(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias, int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * cols;
  if (idx >= total) return;
  const int c = int(idx % cols);
  y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(bias[c]));
}

__global__ void rms_norm_heads_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ weight,
                                      int rows, int heads, int head_dim, long long row_stride, float eps) {
  // 1 warp per (row, head)
  const int warp_id = int((std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  const int total = rows * heads;
  if (warp_id >= total) return;
  const int r = warp_id / heads;
  const int h = warp_id - r * heads;
  __nv_bfloat16* ptr = x + std::size_t(r) * row_stride + std::size_t(h) * head_dim;

  float ss = 0.f;
  for (int d = lane; d < head_dim; d += 32) {
    const float v = __bfloat162float(ptr[d]);
    ss += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss / float(head_dim) + eps);
  for (int d = lane; d < head_dim; d += 32) {
    const float v = __bfloat162float(ptr[d]) * inv;
    const float w = (weight != nullptr) ? __bfloat162float(weight[d]) : 1.f;
    ptr[d] = __float2bfloat16_rn(v * w);
  }
}

__global__ void apply_rope_3d_interleaved_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                                                 const float2* __restrict__ rope_cos_sin,
                                                 int rows, int heads, int head_dim, long long row_stride) {
  const int pairs = head_dim >> 1;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * heads * pairs;
  if (idx >= total) return;
  const int p = int(idx % pairs);
  const std::size_t rh = idx / pairs;
  const int r = int(rh / heads);
  const int h = int(rh - std::size_t(r) * heads);

  const float2 cs = rope_cos_sin[std::size_t(r) * pairs + p];
  const float cos_v = cs.x;
  const float sin_v = cs.y;
  const std::size_t off = std::size_t(r) * row_stride + std::size_t(h) * head_dim + 2 * p;

  if (q != nullptr) {
    const float x0 = __bfloat162float(q[off]);
    const float x1 = __bfloat162float(q[off + 1]);
    q[off] = __float2bfloat16_rn(x0 * cos_v - x1 * sin_v);
    q[off + 1] = __float2bfloat16_rn(x1 * cos_v + x0 * sin_v);
  }
  if (k != nullptr) {
    const float x0 = __bfloat162float(k[off]);
    const float x1 = __bfloat162float(k[off + 1]);
    k[off] = __float2bfloat16_rn(x0 * cos_v - x1 * sin_v);
    k[off + 1] = __float2bfloat16_rn(x1 * cos_v + x0 * sin_v);
  }
}

__global__ void patchify_3d_kernel(const float* __restrict__ latents_cthw, __nv_bfloat16* __restrict__ patches_n64,
                                   int C, int T, int H, int W) {
  const int N_h = H / 2;
  const int N_w = W / 2;
  const int patch_dim = C * 4;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(T) * N_h * N_w * patch_dim;
  if (idx >= total) return;

  const int pd = int(idx % patch_dim);
  const std::size_t tok = idx / patch_dim;
  const int nw = int(tok % N_w);
  const std::size_t th = tok / N_w;
  const int nh = int(th % N_h);
  const int t = int(th / N_h);

  const int c = pd / 4;
  const int rem = pd % 4;
  const int ph = rem / 2;
  const int pw = rem % 2;

  const std::size_t src_off = ((std::size_t(c) * T + t) * H + (nh * 2 + ph)) * W + (nw * 2 + pw);
  patches_n64[idx] = __float2bfloat16_rn(latents_cthw[src_off]);
}

__global__ void unpatchify_3d_kernel(const __nv_bfloat16* __restrict__ patches_n64, float* __restrict__ out_cthw,
                                     int C, int T, int H, int W) {
  const int N_h = H / 2;
  const int N_w = W / 2;
  const int patch_dim = 4 * C;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(T) * N_h * N_w * patch_dim;
  if (idx >= total) return;

  const int pd = int(idx % patch_dim);
  const std::size_t tok = idx / patch_dim;
  const int nw = int(tok % N_w);
  const std::size_t th = tok / N_w;
  const int nh = int(th % N_h);
  const int t = int(th / N_h);

  // Order: (T_p=1, H_p=2, W_p=2, C_out=16)
  const int c = pd % C;
  const int sp = pd / C;
  const int ph = sp / 2;
  const int pw = sp % 2;

  const std::size_t dst_off = ((std::size_t(c) * T + t) * H + (nh * 2 + ph)) * W + (nw * 2 + pw);
  out_cthw[dst_off] = __bfloat162float(patches_n64[idx]);
}

// LongCat AudioProjModel slicing:
// audio_embs: [T_vid, 5, 5, 1280] -> each video frame has 5 windows of [5, 1280] = 6400 elems (total 32000 per frame).
// Latent frame 0: takes video frame 0 all 5 windows -> 32000 elems.
// Latent frame 1 + i (i in 0..T_lat-2): takes 4 video frames [1 + 4i .. 4 + 4i]:
//   - vf 0: windows 0, 1, 2 (3 windows)
//   - vf 1: window 2        (1 window)
//   - vf 2: window 2        (1 window)
//   - vf 3: windows 2, 3, 4 (3 windows)
//   Total 8 windows * 5 * 1280 = 51200 elems!
__global__ void slice_audio_windows_kernel(const __nv_bfloat16* __restrict__ audio_embs,
                                           __nv_bfloat16* __restrict__ frame0_in,
                                           __nv_bfloat16* __restrict__ vf_in, int T_vid, int T_lat) {
  constexpr int kWinElems = 5 * 1280;  // 6400
  constexpr int kFrameElems = 5 * kWinElems;  // 32000
  constexpr int kVfElems = 8 * kWinElems;  // 51200

  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t f0_total = kFrameElems;
  const std::size_t vf_total = std::size_t(T_lat > 1 ? T_lat - 1 : 0) * kVfElems;
  if (idx < f0_total) {
    frame0_in[idx] = audio_embs[idx];
    return;
  }
  const std::size_t vidx = idx - f0_total;
  if (vidx >= vf_total) return;

  const int lat_i = int(vidx / kVfElems);
  const int rem = int(vidx % kVfElems);
  const int out_w = rem / kWinElems;  // 0..7
  const int elem = rem % kWinElems;

  int vf_rel = 0, src_w = 0;
  if (out_w < 3) {
    vf_rel = 0; src_w = out_w;       // 0, 1, 2
  } else if (out_w == 3) {
    vf_rel = 1; src_w = 2;
  } else if (out_w == 4) {
    vf_rel = 2; src_w = 2;
  } else {
    vf_rel = 3; src_w = out_w - 3;   // 2, 3, 4
  }
  int vf = 1 + 4 * lat_i + vf_rel;
  if (vf >= T_vid) vf = T_vid - 1;
  const std::size_t src_off = std::size_t(vf) * kFrameElems + std::size_t(src_w) * kWinElems + elem;
  vf_in[vidx] = audio_embs[src_off];
}

__global__ void euler_step_latents_kernel(float* __restrict__ latents, const float* __restrict__ v_pred,
                                          float dt, int C, int T, int H, int W, int num_cond_latents) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t hw = std::size_t(H) * W;
  const std::size_t total = std::size_t(C) * T * hw;
  if (idx >= total) return;
  const int t = int((idx / hw) % T);
  if (t < num_cond_latents) return;
  latents[idx] += dt * v_pred[idx];
}

__global__ void zero_masked_rows_kernel(__nv_bfloat16* __restrict__ x, const std::int32_t* __restrict__ mask,
                                        int rows, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * dim;
  if (idx >= total) return;
  const int r = int(idx / dim);
  if (mask[r] == 0) x[idx] = __float2bfloat16_rn(0.f);
}

}  // namespace

void dequant_i8_per_channel_to_f32(const std::int8_t* w_i8, const float* w_scale, float* out_f32,
                                   int rows, int cols, cudaStream_t stream) {
  const std::size_t total = std::size_t(rows) * cols;
  if (total == 0) return;
  constexpr int kBlk = 256;
  dequant_i8_kernel<<<unsigned((total + kBlk - 1) / kBlk), kBlk, 0, stream>>>(w_i8, w_scale, out_f32, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f32_to_bf16_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_to_f32_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void silu_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  silu_bf16_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void silu_f32(const float* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  silu_f32_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  gelu_tanh_bf16_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                 std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  swiglu_bf16_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(gate, up, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                    __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  layernorm_bf16_kernel<<<rows, 256, 0, stream>>>(x, weight, bias, out, rows, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void adaln_mod_bf16(const __nv_bfloat16* x, const float* mod, int mod_stride, int shift_off, int scale_off,
                    __nv_bfloat16* out, int T_lat, int HW, int dim, float eps, cudaStream_t stream) {
  const int rows = T_lat * HW;
  if (rows <= 0) return;
  adaln_mod_bf16_kernel<<<rows, 256, 0, stream>>>(x, mod, mod_stride, shift_off, scale_off, out, T_lat, HW, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void gated_residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const float* mod,
                             int mod_stride, int gate_off, int T_lat, int HW, int dim, cudaStream_t stream) {
  const std::size_t total = std::size_t(T_lat) * HW * dim;
  if (total == 0) return;
  gated_residual_add_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(x, y, mod, mod_stride, gate_off, T_lat, HW, dim);
  CUDA_CHECK(cudaGetLastError());
}

void residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  residual_add_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(x, y, n);
  CUDA_CHECK(cudaGetLastError());
}

void add_bias_bf16(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream) {
  const std::size_t total = std::size_t(rows) * cols;
  if (total == 0) return;
  add_bias_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(y, bias, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void rms_norm_heads_bf16(__nv_bfloat16* x, const __nv_bfloat16* weight, int rows, int heads, int head_dim,
                         long long row_stride, float eps, cudaStream_t stream) {
  const std::size_t total_warps = std::size_t(rows) * heads;
  if (total_warps == 0) return;
  constexpr int kWarpsPerBlock = 8;
  rms_norm_heads_kernel<<<unsigned((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock), kWarpsPerBlock * 32, 0, stream>>>(
      x, weight, rows, heads, head_dim, row_stride, eps);
  CUDA_CHECK(cudaGetLastError());
}

void apply_rope_3d_interleaved_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const float2* rope_cos_sin,
                                    int rows, int heads, int head_dim, long long row_stride, cudaStream_t stream) {
  const std::size_t total = std::size_t(rows) * heads * (head_dim / 2);
  if (total == 0) return;
  apply_rope_3d_interleaved_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
      q, k, rope_cos_sin, rows, heads, head_dim, row_stride);
  CUDA_CHECK(cudaGetLastError());
}

void patchify_3d_f32_to_bf16(const float* latents_cthw, __nv_bfloat16* patches_n64,
                             int C, int T, int H, int W, cudaStream_t stream) {
  const std::size_t total = std::size_t(T) * (H / 2) * (W / 2) * C * 4;
  if (total == 0) return;
  patchify_3d_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(latents_cthw, patches_n64, C, T, H, W);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_3d_bf16_to_f32(const __nv_bfloat16* patches_n64, float* out_cthw,
                               int C, int T, int H, int W, cudaStream_t stream) {
  const std::size_t total = std::size_t(T) * (H / 2) * (W / 2) * C * 4;
  if (total == 0) return;
  unpatchify_3d_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(patches_n64, out_cthw, C, T, H, W);
  CUDA_CHECK(cudaGetLastError());
}

void slice_audio_windows_bf16(const __nv_bfloat16* audio_embs, __nv_bfloat16* frame0_in, __nv_bfloat16* vf_in,
                              int T_vid, int T_lat, cudaStream_t stream) {
  const std::size_t total = 32000 + std::size_t(T_lat > 1 ? T_lat - 1 : 0) * 51200;
  slice_audio_windows_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(audio_embs, frame0_in, vf_in, T_vid, T_lat);
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_latents_f32(float* latents, const float* v_pred, float dt,
                            int C, int T, int H, int W, int num_cond_latents, cudaStream_t stream) {
  const std::size_t total = std::size_t(C) * T * H * W;
  if (total == 0) return;
  euler_step_latents_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
      latents, v_pred, dt, C, T, H, W, num_cond_latents);
  CUDA_CHECK(cudaGetLastError());
}

void zero_masked_rows_bf16(__nv_bfloat16* x, const std::int32_t* mask, int rows, int dim, cudaStream_t stream) {
  const std::size_t total = std::size_t(rows) * dim;
  if (total == 0) return;
  zero_masked_rows_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(x, mask, rows, dim);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::longcat
