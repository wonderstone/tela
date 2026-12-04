#include "models/vae/longcat/wan_vae.h"

#include "core/check.h"

#include <cmath>

namespace h3::longcat_vae {
namespace {

__constant__ float d_latents_mean[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f,
};
__constant__ float d_latents_std[16] = {
     2.8184f,  1.4541f,  2.3275f,  2.6558f,  1.2196f,  1.7708f,  2.6052f,  2.0743f,
     3.2687f,  2.1526f,  2.8652f,  1.5579f,  1.6382f,  1.1253f,  2.8251f,  1.9160f,
};

// WanRMS_norm: F.normalize(x, dim=1) * sqrt(C) * gamma, layout [C, T, H, W]
__global__ void wan_rms_norm_silu_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                         float* __restrict__ out, int C, int N, bool apply_silu) {
  const int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= N) return;
  float ss = 0.f;
  for (int c = 0; c < C; ++c) {
    const float v = x[std::size_t(c) * N + pos];
    ss += v * v;
  }
  const float inv = rsqrtf(ss + 1e-12f) * sqrtf(float(C));
  for (int c = 0; c < C; ++c) {
    float v = x[std::size_t(c) * N + pos] * inv * gamma[c];
    if (apply_silu) v = v / (1.f + expf(-v));
    out[std::size_t(c) * N + pos] = v;
  }
}

// Causal 3D im2col: input x [C, T, H, W], optional cache [C, cache_t, H, W] placed before t=0.
// Virtual temporal sequence has length cache_t + T, with left zero padding = pad_t_left - cache_t (clamped >= 0).
// Output col: [C * kt * kh * kw, T_out * H * W] (row-major, K x N for SGEMM: W[C_out, K] @ col[K, N] = Y[C_out, N]).
__global__ void wan_f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void wan_im2col_3d_causal_bf16_kernel(const float* __restrict__ x, const float* __restrict__ cache,
                                                 int cache_t, __nv_bfloat16* __restrict__ col,
                                                 int C, int T, int H, int W, int kt, int kh, int kw,
                                                 int pad_t_left, int pad_h, int pad_w, int stride_t,
                                                 int n_begin, int n_count) {
  const int K_spatial = kt * kh * kw;
  const int K = C * K_spatial;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(K) * n_count;
  if (idx >= total) return;

  const int k = int(idx / n_count);
  const std::size_t n = std::size_t(n_begin) + (idx % n_count);
  const int ow = int(n % W);
  const std::size_t th = n / W;
  const int oh = int(th % H);
  const int ot = int(th / H);

  const int c = k / K_spatial;
  const int rem0 = k % K_spatial;
  const int dt = rem0 / (kh * kw);
  const int rem1 = rem0 % (kh * kw);
  const int dh = rem1 / kw;
  const int dw = rem1 % kw;

  const int ih = oh + dh - pad_h;
  const int iw = ow + dw - pad_w;
  if (ih < 0 || ih >= H || iw < 0 || iw >= W) {
    col[idx] = __float2bfloat16_rn(0.f);
    return;
  }
  const int vt = ot * stride_t + dt;
  const int it = vt - pad_t_left;
  float v = 0.f;
  if (it >= 0 && it < T) {
    v = x[((std::size_t(c) * T + it) * H + ih) * W + iw];
  } else if (it < 0 && cache != nullptr && (it + cache_t) >= 0) {
    const int ct = it + cache_t;
    v = cache[((std::size_t(c) * cache_t + ct) * H + ih) * W + iw];
  }
  col[idx] = __float2bfloat16_rn(v);
}

// 2D im2col over [C, T, H, W] -> [C * kh * kw, n_count] BF16 for output slice [n_begin .. n_begin + n_count)
__global__ void wan_im2col_2d_bf16_kernel(const float* __restrict__ x, __nv_bfloat16* __restrict__ col,
                                          int C, int T, int H, int W, int kh, int kw,
                                          int pad_l, int pad_t, int stride, int H_out, int W_out,
                                          int n_begin, int n_count) {
  const int K = C * kh * kw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(K) * n_count;
  if (idx >= total) return;

  const int k = int(idx / n_count);
  const std::size_t n = std::size_t(n_begin) + (idx % n_count);
  const int ow = int(n % W_out);
  const std::size_t th = n / W_out;
  const int oh = int(th % H_out);
  const int ot = int(th / H_out);

  const int c = k / (kh * kw);
  const int rem = k % (kh * kw);
  const int dh = rem / kw;
  const int dw = rem % kw;

  const int ih = oh * stride + dh - pad_t;
  const int iw = ow * stride + dw - pad_l;
  const float v = (ih < 0 || ih >= H || iw < 0 || iw >= W) ? 0.f : x[((std::size_t(c) * T + ot) * H + ih) * W + iw];
  col[idx] = __float2bfloat16_rn(v);
}

__global__ void wan_add_bias_kernel(float* __restrict__ y, const float* __restrict__ bias, int C, int N) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(C) * N;
  if (idx >= total) return;
  y[idx] += bias[idx / N];
}

__global__ void wan_add_kernel(float* __restrict__ a, const float* __restrict__ b, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) a[i] += b[i];
}

__global__ void wan_upsample_2d_nearest_kernel(const float* __restrict__ x, float* __restrict__ out,
                                               int C, int T, int H, int W) {
  const int H2 = H * 2;
  const int W2 = W * 2;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(C) * T * H2 * W2;
  if (idx >= total) return;
  const int ow = int(idx % W2);
  const std::size_t t0 = idx / W2;
  const int oh = int(t0 % H2);
  const std::size_t t1 = t0 / H2;
  const int t = int(t1 % T);
  const int c = int(t1 / T);
  out[idx] = x[((std::size_t(c) * T + t) * H + (oh >> 1)) * W + (ow >> 1)];
}

// Matches WanResample upsample3d:
// x_2c is [2*C, T, H, W] -> reshape [2, C, T, H, W] -> stack along time [C, T, 2, H, W] -> [C, 2*T, H, W]
__global__ void wan_time_upsample_interleave_kernel(const float* __restrict__ x_2c, float* __restrict__ out_c_2t,
                                                    int C, int T, int H, int W) {
  const std::size_t hw = std::size_t(H) * W;
  const std::size_t total = std::size_t(C) * (2 * T) * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t sp = idx % hw;
  const std::size_t ct = idx / hw;
  const int ot = int(ct % (2 * T));
  const int c = int(ct / (2 * T));
  const int t = ot >> 1;
  const int half = ot & 1;  // 0 or 1
  const int src_c = half * C + c;
  out_c_2t[idx] = x_2c[(std::size_t(src_c) * T + t) * hw + sp];
}

__global__ void wan_normalize_latents_kernel(float* __restrict__ z, int T, int H, int W, bool inverse) {
  const std::size_t thw = std::size_t(T) * H * W;
  const std::size_t total = 16 * thw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx / thw);
  if (inverse) {
    z[idx] = z[idx] * d_latents_std[c] + d_latents_mean[c];
  } else {
    z[idx] = (z[idx] - d_latents_mean[c]) / d_latents_std[c];
  }
}

__global__ void wan_rgb_u8_to_f32_cthw_kernel(const std::uint8_t* __restrict__ rgb, float* __restrict__ cthw,
                                              int T, int H, int W) {
  const std::size_t hw = std::size_t(H) * W;
  const std::size_t total = std::size_t(3) * T * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t sp = idx % hw;
  const std::size_t ct = idx / hw;
  const int t = int(ct % T);
  const int c = int(ct / T);
  const float v = float(rgb[(std::size_t(t) * hw + sp) * 3 + c]) * (2.f / 255.f) - 1.f;
  cthw[idx] = v;
}

__global__ void wan_cthw_f32_to_rgb_u8_kernel(const float* __restrict__ cthw, std::uint8_t* __restrict__ rgb,
                                              int T, int H, int W) {
  const std::size_t hw = std::size_t(H) * W;
  const std::size_t total = std::size_t(T) * hw * 3;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % 3);
  const std::size_t tsp = idx / 3;
  const std::size_t sp = tsp % hw;
  const int t = int(tsp / hw);
  float v = cthw[(std::size_t(c) * T + t) * hw + sp];
  v = fminf(fmaxf(v, -1.f), 1.f);
  rgb[idx] = static_cast<std::uint8_t>(lrintf((v + 1.f) * 127.5f));
}

__global__ void wan_softmax_rows_kernel(float* __restrict__ x, int rows, int cols) {
  __shared__ float smem[32];
  const int r = blockIdx.x;
  if (r >= rows) return;
  float* row = x + std::size_t(r) * cols;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int nwarps = blockDim.x >> 5;

  float mx = -1e30f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) mx = fmaxf(mx, row[c]);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  if (lane == 0) smem[warp] = mx;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < nwarps) ? smem[lane] : -1e30f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  mx = smem[0];
  __syncthreads();

  float sm = 0.f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float e = expf(row[c] - mx);
    row[c] = e;
    sm += e;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
  if (lane == 0) smem[warp] = sm;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < nwarps) ? smem[lane] : 0.f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) smem[0] = v;
  }
  __syncthreads();
  const float inv = 1.f / smem[0];
  for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] *= inv;
}

}  // namespace

void wan_rms_norm_silu_f32(const float* x, const float* gamma, float* out, int C, int T, int H, int W,
                           bool apply_silu, cudaStream_t stream) {
  const int N = T * H * W;
  if (N <= 0) return;
  wan_rms_norm_silu_kernel<<<(N + 255) / 256, 256, 0, stream>>>(x, gamma, out, C, N, apply_silu);
  CUDA_CHECK(cudaGetLastError());
}

void wan_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  wan_f32_to_bf16_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void wan_im2col_3d_causal_bf16(const float* x, const float* cache, int cache_t, __nv_bfloat16* col,
                               int C, int T, int H, int W, int kt, int kh, int kw,
                               int pad_t_left, int pad_h, int pad_w, int stride_t,
                               int n_begin, int n_count, cudaStream_t stream) {
  const std::size_t total = std::size_t(C) * kt * kh * kw * n_count;
  if (total == 0) return;
  wan_im2col_3d_causal_bf16_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
      x, cache, cache_t, col, C, T, H, W, kt, kh, kw, pad_t_left, pad_h, pad_w, stride_t, n_begin, n_count);
  CUDA_CHECK(cudaGetLastError());
}

void wan_im2col_2d_bf16(const float* x, __nv_bfloat16* col, int C, int T, int H, int W,
                        int kh, int kw, int pad_l, int pad_r, int pad_t, int pad_b, int stride,
                        int n_begin, int n_count, cudaStream_t stream) {
  const int H_out = (H + pad_t + pad_b - kh) / stride + 1;
  const int W_out = (W + pad_l + pad_r - kw) / stride + 1;
  const std::size_t total = std::size_t(C) * kh * kw * n_count;
  if (total == 0) return;
  wan_im2col_2d_bf16_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
      x, col, C, T, H, W, kh, kw, pad_l, pad_t, stride, H_out, W_out, n_begin, n_count);
  CUDA_CHECK(cudaGetLastError());
}

void wan_add_bias_f32(float* y, const float* bias, int C, int N, cudaStream_t stream) {
  const std::size_t total = std::size_t(C) * N;
  if (total == 0) return;
  wan_add_bias_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(y, bias, C, N);
  CUDA_CHECK(cudaGetLastError());
}

void wan_add_f32(float* a, const float* b, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  wan_add_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(a, b, n);
  CUDA_CHECK(cudaGetLastError());
}

void wan_upsample_2d_nearest_f32(const float* x, float* out, int C, int T, int H, int W, cudaStream_t stream) {
  const std::size_t total = std::size_t(C) * T * (H * 2) * (W * 2);
  if (total == 0) return;
  wan_upsample_2d_nearest_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(x, out, C, T, H, W);
  CUDA_CHECK(cudaGetLastError());
}

void wan_time_upsample_interleave_f32(const float* x_2c, float* out_c_2t, int C, int T, int H, int W, cudaStream_t stream) {
  const std::size_t total = std::size_t(C) * (2 * T) * H * W;
  if (total == 0) return;
  wan_time_upsample_interleave_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(x_2c, out_c_2t, C, T, H, W);
  CUDA_CHECK(cudaGetLastError());
}

void wan_normalize_latents_f32(float* z, int T, int H, int W, bool inverse, cudaStream_t stream) {
  const std::size_t total = std::size_t(16) * T * H * W;
  if (total == 0) return;
  wan_normalize_latents_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(z, T, H, W, inverse);
  CUDA_CHECK(cudaGetLastError());
}

void wan_rgb_u8_to_f32_cthw(const std::uint8_t* rgb_dev, float* cthw_dev, int T, int H, int W, cudaStream_t stream) {
  const std::size_t total = std::size_t(3) * T * H * W;
  if (total == 0) return;
  wan_rgb_u8_to_f32_cthw_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(rgb_dev, cthw_dev, T, H, W);
  CUDA_CHECK(cudaGetLastError());
}

void wan_cthw_f32_to_rgb_u8(const float* cthw_dev, std::uint8_t* rgb_dev, int T, int H, int W, cudaStream_t stream) {
  const std::size_t total = std::size_t(T) * H * W * 3;
  if (total == 0) return;
  wan_cthw_f32_to_rgb_u8_kernel<<<unsigned((total + 255) / 256), 256, 0, stream>>>(cthw_dev, rgb_dev, T, H, W);
  CUDA_CHECK(cudaGetLastError());
}

void wan_softmax_rows_f32(float* x, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  wan_softmax_rows_kernel<<<rows, 256, 0, stream>>>(x, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::longcat_vae
