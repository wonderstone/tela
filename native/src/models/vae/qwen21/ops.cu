#include "models/vae/qwen21/ops.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cmath>

namespace h3::qwen21_vae::ops {

namespace {

constexpr int k_block = 256;

__device__ __forceinline__ float silu_f(float v) { return v / (1.0f + __expf(-v)); }

__global__ void rms_norm_kernel(const float* __restrict__ x, const __nv_bfloat16* __restrict__ gamma,
                                int channels, bool apply_silu, float* __restrict__ out) {
  __shared__ float smem[k_block / 32];
  const int row = blockIdx.x;
  const float* src = x + std::size_t(row) * channels;
  float* dst = out + std::size_t(row) * channels;

  float ss = 0.0f;
  for (int c = threadIdx.x; c < channels; c += k_block) {
    const float v = src[c];
    ss = fmaf(v, v, ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = (threadIdx.x < (k_block >> 5)) ? smem[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (threadIdx.x == 0) {
      const float norm = fmaxf(sqrtf(s), 1e-12f);
      smem[0] = sqrtf(float(channels)) / norm;
    }
  }
  __syncthreads();
  const float inv = smem[0];

  for (int c = threadIdx.x; c < channels; c += k_block) {
    float v = src[c] * inv * __bfloat162float(gamma[c]);
    if (apply_silu) v = silu_f(v);
    dst[c] = v;
  }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                   std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < count) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void add_bias_bf16_kernel(float* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                                     std::size_t total, int channels) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < total) y[i] += __bfloat162float(bias[i % std::size_t(channels)]);
}

__global__ void add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < count) dst[i] += src[i];
}

__global__ void im2col_3x3_strip_kernel(const float* __restrict__ x, int h_in, int w_in, int c_in,
                                        int y_out_begin, int strip_h, int w_out, int stride,
                                        __nv_bfloat16* __restrict__ col_out) {
  const std::size_t k_dim = std::size_t(9) * c_in;
  const std::size_t total = std::size_t(strip_h) * w_out * k_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const std::size_t row = idx / k_dim;
  const std::size_t col = idx % k_dim;
  const int ci = int(col % std::size_t(c_in));
  const int k_pos = int(col / std::size_t(c_in));
  const int ky = k_pos / 3;
  const int kx = k_pos % 3;

  const int oy = y_out_begin + int(row / std::size_t(w_out));
  const int ox = int(row % std::size_t(w_out));
  const int pad = (stride == 1) ? 1 : 0;
  const int iy = oy * stride - pad + ky;
  const int ix = ox * stride - pad + kx;

  float v = 0.0f;
  if (iy >= 0 && iy < h_in && ix >= 0 && ix < w_in) {
    v = x[(std::size_t(iy) * w_in + ix) * c_in + ci];
  }
  col_out[idx] = __float2bfloat16_rn(v);
}

__global__ void upsample_nearest_2x_kernel(const float* __restrict__ x, float* __restrict__ out,
                                           int h, int w, int c) {
  const int h2 = h * 2, w2 = w * 2;
  const std::size_t total = std::size_t(h2) * w2 * c;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const int ci = int(idx % std::size_t(c));
  const std::size_t pix = idx / std::size_t(c);
  const int oy = int(pix / std::size_t(w2));
  const int ox = int(pix % std::size_t(w2));
  out[idx] = x[(std::size_t(oy >> 1) * w + (ox >> 1)) * c + ci];
}

__global__ void avg_down_3d_t1_add_kernel(const float* __restrict__ x, float* __restrict__ dst,
                                          int h_in, int w_in, int c_in, int c_out,
                                          int factor_t, int factor_s, int group_size) {
  const int h_out = h_in / factor_s;
  const int w_out = w_in / factor_s;
  const std::size_t total = std::size_t(h_out) * w_out * c_out;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const int co = int(idx % std::size_t(c_out));
  const std::size_t pix = idx / std::size_t(c_out);
  const int oy = int(pix / std::size_t(w_out));
  const int ox = int(pix % std::size_t(w_out));

  const int fs2 = factor_s * factor_s;
  const int factor = factor_t * fs2;
  float sum = 0.0f;
  for (int g = 0; g < group_size; ++g) {
    const int flat = co * group_size + g;
    const int ci = flat / factor;
    const int rem = flat % factor;
    const int dt = rem / fs2;
    const int srem = rem % fs2;
    const int dy = srem / factor_s;
    const int dx = srem % factor_s;
    // When factor_t == 2 and T == 1, pad_t = 1 prepends a zero frame at dt == 0.
    if (factor_t == 1 || dt == 1) {
      const int iy = oy * factor_s + dy;
      const int ix = ox * factor_s + dx;
      sum += x[(std::size_t(iy) * w_in + ix) * c_in + ci];
    }
  }
  dst[idx] += sum / float(group_size);
}

__global__ void dup_up_3d_t1_add_kernel(const float* __restrict__ x, float* __restrict__ dst,
                                        int h_in, int w_in, int c_in, int c_out,
                                        int factor_t, int factor_s, int repeats) {
  const int h_out = h_in * factor_s;
  const int w_out = w_in * factor_s;
  const std::size_t total = std::size_t(h_out) * w_out * c_out;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;

  const int co = int(idx % std::size_t(c_out));
  const std::size_t pix = idx / std::size_t(c_out);
  const int oy = int(pix / std::size_t(w_out));
  const int ox = int(pix % std::size_t(w_out));

  const int iy = oy / factor_s, dy = oy % factor_s;
  const int ix = ox / factor_s, dx = ox % factor_s;
  const int dt = factor_t - 1;  // first_chunk=true selects the last temporal sub-slot
  const int flat = ((co * factor_t + dt) * factor_s + dy) * factor_s + dx;
  const int ci = flat / repeats;
  dst[idx] += x[(std::size_t(iy) * w_in + ix) * c_in + ci];
}

__global__ void split_qkv_to_bf16_kernel(const float* __restrict__ qkv, __nv_bfloat16* __restrict__ q,
                                         __nv_bfloat16* __restrict__ k, __nv_bfloat16* __restrict__ v,
                                         int n, int c) {
  const std::size_t total = std::size_t(n) * c;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;
  const int row = int(idx / std::size_t(c));
  const int col = int(idx % std::size_t(c));
  const float* base = qkv + std::size_t(row) * std::size_t(3 * c);
  q[idx] = __float2bfloat16_rn(base[col]);
  k[idx] = __float2bfloat16_rn(base[c + col]);
  v[idx] = __float2bfloat16_rn(base[2 * c + col]);
}

__global__ void scale_softmax_to_bf16_kernel(const float* __restrict__ scores,
                                             __nv_bfloat16* __restrict__ probs, int n, float scale) {
  __shared__ float smem[k_block / 32];
  const int row = blockIdx.x;
  const float* src = scores + std::size_t(row) * n;
  __nv_bfloat16* dst = probs + std::size_t(row) * n;

  float mx = -1e30f;
  for (int j = threadIdx.x; j < n; j += k_block) mx = fmaxf(mx, src[j] * scale);
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = mx;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (k_block >> 5)) ? smem[threadIdx.x] : -1e30f;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (threadIdx.x == 0) smem[0] = v;
  }
  __syncthreads();
  const float row_max = smem[0];

  float sum = 0.0f;
  for (int j = threadIdx.x; j < n; j += k_block) sum += __expf(src[j] * scale - row_max);
  for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (k_block >> 5)) ? smem[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) smem[0] = 1.0f / fmaxf(v, 1e-30f);
  }
  __syncthreads();
  const float inv_sum = smem[0];

  for (int j = threadIdx.x; j < n; j += k_block) {
    dst[j] = __float2bfloat16_rn(__expf(src[j] * scale - row_max) * inv_sum);
  }
}

__global__ void slice_first_half_kernel(const float* __restrict__ src, float* __restrict__ dst,
                                        int n, int out_c) {
  const std::size_t total = std::size_t(n) * out_c;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= total) return;
  const int row = int(idx / std::size_t(out_c));
  const int col = int(idx % std::size_t(out_c));
  dst[idx] = src[std::size_t(row) * std::size_t(2 * out_c) + col];
}

}  // namespace

void rms_norm(const float* x, const __nv_bfloat16* gamma, int pixels, int channels, bool apply_silu,
              float* out, cudaStream_t stream) {
  if (pixels <= 0) return;
  rms_norm_kernel<<<pixels, k_block, 0, stream>>>(x, gamma, channels, apply_silu, out);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  f32_to_bf16_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(src, dst, count);
  CUDA_CHECK(cudaGetLastError());
}

void add_bias_bf16(float* y, const __nv_bfloat16* bias, int rows, int channels, cudaStream_t stream) {
  const std::size_t total = std::size_t(rows) * channels;
  if (total == 0) return;
  add_bias_bf16_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(y, bias, total, channels);
  CUDA_CHECK(cudaGetLastError());
}

void add_inplace(float* dst, const float* src, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  add_inplace_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(dst, src, count);
  CUDA_CHECK(cudaGetLastError());
}

void im2col_3x3_strip(const float* x, int h_in, int w_in, int c_in, int y_out_begin, int strip_h,
                      int w_out, int stride, __nv_bfloat16* col_out, cudaStream_t stream) {
  const std::size_t total = std::size_t(strip_h) * w_out * 9 * c_in;
  if (total == 0) return;
  im2col_3x3_strip_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
      x, h_in, w_in, c_in, y_out_begin, strip_h, w_out, stride, col_out);
  CUDA_CHECK(cudaGetLastError());
}

void upsample_nearest_2x(const float* x, float* out, int h, int w, int c, cudaStream_t stream) {
  const std::size_t total = std::size_t(h * 2) * (w * 2) * c;
  if (total == 0) return;
  upsample_nearest_2x_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(x, out, h, w, c);
  CUDA_CHECK(cudaGetLastError());
}

void avg_down_3d_t1_add(const float* x, float* dst, int h_in, int w_in, int c_in, int c_out,
                        int factor_t, int factor_s, cudaStream_t stream) {
  const int group_size = (c_in * factor_t * factor_s * factor_s) / c_out;
  const std::size_t total = std::size_t(h_in / factor_s) * (w_in / factor_s) * c_out;
  if (total == 0) return;
  avg_down_3d_t1_add_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
      x, dst, h_in, w_in, c_in, c_out, factor_t, factor_s, group_size);
  CUDA_CHECK(cudaGetLastError());
}

void dup_up_3d_t1_add(const float* x, float* dst, int h_in, int w_in, int c_in, int c_out,
                      int factor_t, int factor_s, cudaStream_t stream) {
  const int repeats = (c_out * factor_t * factor_s * factor_s) / c_in;
  const std::size_t total = std::size_t(h_in * factor_s) * (w_in * factor_s) * c_out;
  if (total == 0) return;
  dup_up_3d_t1_add_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
      x, dst, h_in, w_in, c_in, c_out, factor_t, factor_s, repeats);
  CUDA_CHECK(cudaGetLastError());
}

void split_qkv_to_bf16(const float* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                       int n, int c, cudaStream_t stream) {
  const std::size_t total = std::size_t(n) * c;
  if (total == 0) return;
  split_qkv_to_bf16_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(qkv, q, k, v, n, c);
  CUDA_CHECK(cudaGetLastError());
}

void scale_softmax_to_bf16(const float* scores, __nv_bfloat16* probs, int n, float scale, cudaStream_t stream) {
  if (n <= 0) return;
  scale_softmax_to_bf16_kernel<<<n, k_block, 0, stream>>>(scores, probs, n, scale);
  CUDA_CHECK(cudaGetLastError());
}

void slice_first_half_channels(const float* src, float* dst, int n, int out_c, cudaStream_t stream) {
  const std::size_t total = std::size_t(n) * out_c;
  if (total == 0) return;
  slice_first_half_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(src, dst, n, out_c);
  CUDA_CHECK(cudaGetLastError());
}

}
