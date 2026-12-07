#include "models/audio_codec/ops.h"

#include "core/check.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace h3::audio_codec::ops {

namespace {

inline int blocks_for(std::size_t n, int threads = 256) {
  return static_cast<int>((n + threads - 1) / threads);
}

__device__ inline float philox_normal(std::uint64_t seed, std::uint64_t idx) {
  // Deterministic 2-sample Box-Muller using splitmix64/mulhi hash for clean standalone sampling.
  auto next_u32 = [](std::uint64_t s) -> std::uint32_t {
    s += 0x9E3779B97F4A7C15ull;
    s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull;
    s = (s ^ (s >> 27)) * 0x94D049BB133111EBull;
    s ^= (s >> 31);
    return static_cast<std::uint32_t>(s >> 32);
  };
  const std::uint64_t key = seed ^ (idx * 0xD2B74407B1CE6E93ull);
  const float u1 = fmaxf((float(next_u32(key)) + 0.5f) * (1.0f / 4294967296.0f), 1e-7f);
  const float u2 = (float(next_u32(key ^ 0xA5A5A5A55A5A5A5Aull)) + 0.5f) * (1.0f / 4294967296.0f);
  return sqrtf(-2.0f * logf(u1)) * cosf(6.283185307179586f * u2);
}

__device__ inline int reflect_index(int idx, int n) {
  if (n <= 1) return 0;
  while (idx < 0 || idx >= n) {
    if (idx < 0) idx = -idx;
    if (idx >= n) idx = 2 * n - 2 - idx;
  }
  return idx;
}

__global__ void conv1d_pad_im2col_f32_kernel(const float* __restrict__ x_ct, int in_c, int t_in,
                                             int t_out_start, int t_out_count, int kernel_size,
                                             int stride, int dilation, int left_pad, int mode,
                                             float* __restrict__ col_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(in_c) * kernel_size * t_out_count;
  if (idx >= total) return;

  const int t_rel = static_cast<int>(idx % t_out_count);
  const int ck = static_cast<int>(idx / t_out_count);
  const int c = ck / kernel_size;
  const int k = ck % kernel_size;
  const int src_t = (t_out_start + t_rel) * stride - left_pad + k * dilation;

  float v = 0.0f;
  if (src_t >= 0 && src_t < t_in) {
    v = x_ct[std::size_t(c) * t_in + src_t];
  } else if (mode == static_cast<int>(PadMode::reflect)) {
    v = x_ct[std::size_t(c) * t_in + reflect_index(src_t, t_in)];
  } else if (mode == static_cast<int>(PadMode::replicate)) {
    const int clamped = (src_t < 0) ? 0 : (t_in - 1);
    v = x_ct[std::size_t(c) * t_in + clamped];
  }
  col_out[idx] = v;
}

__global__ void transconv1d_overlap_add_f32_kernel(const float* __restrict__ col_ckt,
                                                   const float* __restrict__ bias_c, int out_c,
                                                   int kernel_size, int stride, int left_pad,
                                                   int t_in, int tin_lo, int tin_count,
                                                   int t_out_total, int t_out_start, int t_out_count,
                                                   float* __restrict__ out_ct) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(out_c) * t_out_count;
  if (idx >= total) return;

  const int c = static_cast<int>(idx / t_out_count);
  const int t = t_out_start + static_cast<int>(idx % t_out_count);
  const int t_raw = t + left_pad;
  float acc = bias_c ? bias_c[c] : 0.0f;
  const int k0 = t_raw % stride;
  for (int k = k0; k < kernel_size; k += stride) {
    const int tin = (t_raw - k) / stride;
    if (tin >= 0 && tin < t_in) {
      acc += col_ckt[(std::size_t(c) * kernel_size + k) * tin_count + (tin - tin_lo)];
    }
  }
  out_ct[std::size_t(c) * t_out_total + t] = acc;
}

__global__ void add_bias_ct_f32_kernel(float* __restrict__ x_ct, const float* __restrict__ bias_c,
                                       int channels, int t_len) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  x_ct[idx] += bias_c[c];
}

__global__ void f32_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] += src[idx];
}

__global__ void snake1d_inplace_f32_kernel(float* __restrict__ x_ct, const float* __restrict__ alpha_c,
                                           const float* __restrict__ inv_beta_c, int channels, int t_len) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  const float x = x_ct[idx];
  const float s = sinf(x * alpha_c[c]);
  x_ct[idx] = fmaf(s * s, inv_beta_c[c], x);
}

__global__ void clamp_f32_kernel(float* __restrict__ x, float lo, float hi, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = fminf(fmaxf(x[idx], lo), hi);
}

__global__ void softplus_std_sample_f32_kernel(const float* __restrict__ mean_ct, const float* __restrict__ scale_ct,
                                               float* __restrict__ out_ct, int channels, int t_len,
                                               float min_std, std::uint64_t seed) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const float sc = scale_ct[idx];
  const float sp = (sc > 20.0f) ? sc : log1pf(expf(sc));
  const float std_v = sp + min_std;
  out_ct[idx] = mean_ct[idx] + std_v * philox_normal(seed, idx);
}

}  // namespace

int conv1d_out_len(int t_in, const Conv1dF32& conv) {
  const int num = t_in + conv.left_pad + conv.right_pad - conv.dilation * (conv.kernel_size - 1) - 1;
  if (num < 0) return 0;
  return num / conv.stride + 1;
}

int transconv1d_out_len(int t_in, const TransConv1dF32& tc) {
  if (t_in <= 0) return 0;
  return (t_in - 1) * tc.stride - tc.left_pad - tc.right_pad + tc.kernel_size + tc.out_pad;
}

void conv1d_pad_im2col_f32(const float* x_ct, int in_c, int t_in, int t_out_start, int t_out_count,
                           int kernel_size, int stride, int dilation, int left_pad, PadMode mode,
                           float* col_out, cudaStream_t stream) {
  if (t_out_count <= 0) return;
  const std::size_t total = std::size_t(in_c) * kernel_size * t_out_count;
  conv1d_pad_im2col_f32_kernel<<<blocks_for(total), 256, 0, stream>>>(
      x_ct, in_c, t_in, t_out_start, t_out_count, kernel_size, stride, dilation, left_pad,
      static_cast<int>(mode), col_out);
  CUDA_CHECK(cudaGetLastError());
}

void transconv1d_overlap_add_f32(const float* col_ckt, const float* bias_c,
                                 int out_c, int kernel_size, int stride, int left_pad,
                                 int t_in, int tin_lo, int tin_count,
                                 int t_out_total, int t_out_start, int t_out_count,
                                 float* out_ct, cudaStream_t stream) {
  if (t_out_count <= 0) return;
  const std::size_t total = std::size_t(out_c) * t_out_count;
  transconv1d_overlap_add_f32_kernel<<<blocks_for(total), 256, 0, stream>>>(
      col_ckt, bias_c, out_c, kernel_size, stride, left_pad, t_in, tin_lo, tin_count,
      t_out_total, t_out_start, t_out_count, out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void add_bias_ct_f32(float* x_ct, const float* bias_c, int channels, int t_len, cudaStream_t stream) {
  if (!bias_c || t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  add_bias_ct_f32_kernel<<<blocks_for(total), 256, 0, stream>>>(x_ct, bias_c, channels, t_len);
  CUDA_CHECK(cudaGetLastError());
}

void f32_add_inplace(float* dst, const float* src, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f32_add_inplace_kernel<<<blocks_for(n), 256, 0, stream>>>(dst, src, n);
  CUDA_CHECK(cudaGetLastError());
}

void snake1d_inplace_f32(float* x_ct, const Snake1dF32& snake, int t_len, cudaStream_t stream) {
  if (t_len <= 0) return;
  const std::size_t total = std::size_t(snake.channels) * t_len;
  snake1d_inplace_f32_kernel<<<blocks_for(total), 256, 0, stream>>>(
      x_ct, snake.alpha, snake.inv_beta, snake.channels, t_len);
  CUDA_CHECK(cudaGetLastError());
}

void clamp_f32(float* x, float lo, float hi, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  clamp_f32_kernel<<<blocks_for(n), 256, 0, stream>>>(x, lo, hi, n);
  CUDA_CHECK(cudaGetLastError());
}

void softplus_std_sample_f32(const float* mean_ct, const float* scale_ct, float* out_ct,
                             int channels, int t_len, float min_std, std::uint64_t seed,
                             cudaStream_t stream) {
  if (t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  softplus_std_sample_f32_kernel<<<blocks_for(total), 256, 0, stream>>>(
      mean_ct, scale_ct, out_ct, channels, t_len, min_std, seed);
  CUDA_CHECK(cudaGetLastError());
}

void run_conv1d(const float* x_ct, int t_in, const Conv1dF32& conv, float* out_ct,
                float* col_buf, std::size_t col_cap_floats, void* blas_ws, std::size_t blas_ws_bytes,
                bool use_tf32, cudaStream_t stream) {
  const int t_out = conv1d_out_len(t_in, conv);
  if (t_out <= 0) return;

  if (conv.kernel_size == 1 && conv.stride == 1 && conv.left_pad == 0 && conv.right_pad == 0) {
    if (t_in != t_out) throw std::runtime_error("audio_codec: unexpected pointwise conv length");
    linear::sgemm_rm(false, false, conv.out_c, t_out, conv.in_c, 1.0f,
                     conv.weight, conv.in_c, x_ct, t_in, 0.0f,
                     out_ct, t_out, use_tf32, blas_ws, blas_ws_bytes, stream);
  } else {
    const std::size_t k_dim = std::size_t(conv.in_c) * conv.kernel_size;
    if (col_cap_floats < k_dim) {
      throw std::runtime_error("audio_codec: conv1d scratch col buffer too small for k_dim");
    }
    const int max_t_strip = std::max(1, static_cast<int>(col_cap_floats / k_dim));
    for (int t0 = 0; t0 < t_out; t0 += max_t_strip) {
      const int tc = std::min(max_t_strip, t_out - t0);
      conv1d_pad_im2col_f32(x_ct, conv.in_c, t_in, t0, tc, conv.kernel_size, conv.stride,
                            conv.dilation, conv.left_pad, conv.pad_mode, col_buf, stream);
      linear::sgemm_rm(false, false, conv.out_c, tc, static_cast<int>(k_dim), 1.0f,
                       conv.weight, static_cast<int>(k_dim), col_buf, tc, 0.0f,
                       out_ct + t0, t_out, use_tf32, blas_ws, blas_ws_bytes, stream);
    }
  }

  if (conv.bias != nullptr) {
    add_bias_ct_f32(out_ct, conv.bias, conv.out_c, t_out, stream);
  }
}

void run_transconv1d(const float* x_ct, int t_in, const TransConv1dF32& tc, float* out_ct,
                     float* col_buf, std::size_t col_cap_floats, void* blas_ws, std::size_t blas_ws_bytes,
                     bool use_tf32, cudaStream_t stream) {
  const int t_out = transconv1d_out_len(t_in, tc);
  if (t_out <= 0) return;

  const std::size_t col_per_tin = std::size_t(tc.out_c) * tc.kernel_size;
  const int min_tin_cap = (tc.kernel_size + tc.stride - 1) / tc.stride + 2;
  const int max_tin_cap = static_cast<int>(col_cap_floats / col_per_tin);
  if (max_tin_cap < min_tin_cap) {
    throw std::runtime_error("audio_codec: transconv1d scratch col buffer too small");
  }
  const int max_tout_strip = std::max(tc.stride, (max_tin_cap - min_tin_cap + 1) * tc.stride);

  for (int to0 = 0; to0 < t_out; to0 += max_tout_strip) {
    const int to_count = std::min(max_tout_strip, t_out - to0);
    const int to1 = to0 + to_count;
    const int raw_lo = to0 + tc.left_pad - (tc.kernel_size - 1);
    const int tin_lo = (raw_lo <= 0) ? 0 : (raw_lo / tc.stride);
    const int tin_hi = std::min(t_in, (to1 - 1 + tc.left_pad) / tc.stride + 1);
    const int tin_count = std::max(1, tin_hi - tin_lo);

    linear::sgemm_rm(true, false, tc.out_c * tc.kernel_size, tin_count, tc.in_c, 1.0f,
                     tc.weight, tc.out_c * tc.kernel_size, x_ct + tin_lo, t_in, 0.0f,
                     col_buf, tin_count, use_tf32, blas_ws, blas_ws_bytes, stream);
    transconv1d_overlap_add_f32(col_buf, tc.bias, tc.out_c, tc.kernel_size, tc.stride, tc.left_pad,
                                t_in, tin_lo, tin_count, t_out, to0, to_count, out_ct, stream);
  }
}

}  // namespace h3::audio_codec::ops
