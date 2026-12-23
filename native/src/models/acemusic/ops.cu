#include "models/acemusic/ops.h"

#include "core/check.h"
#include "core/math.h"

#include <algorithm>
#include <stdexcept>

namespace h3::acemusic::ops {

namespace {

constexpr int k_threads = 256;
constexpr int k_fft_threads = 1024;
constexpr int k_fft_log2 = 12;
static_assert((1 << k_fft_log2) == k_fft_size, "irfft kernel is radix-2 over 4096 points");
static_assert(k_fft_size % (2 * k_fft_threads) == 0, "each thread owns whole butterflies");

constexpr int k_head_rows = 8;
constexpr int k_head_cols = 32;
constexpr int k_head_inputs = 8;
constexpr int k_head_halo = k_head_kernel / 2;
constexpr int k_head_patch_rows = k_head_rows + 2 * k_head_halo;
constexpr int k_head_patch_cols = k_head_cols + 2 * k_head_halo;
constexpr int k_head_taps = k_head_kernel * k_head_kernel;
static_assert(k_head_rows * k_head_cols == k_threads, "one head thread per output pixel");

__global__ void snake_channels_kernel(float* __restrict__ x, const float* __restrict__ alpha,
                                      const float* __restrict__ inverse_beta, int channels, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * cols) return;
  const int c = int(idx / cols);
  const float v = x[idx];
  const float s = sinf(v * alpha[c]);
  x[idx] = fmaf(s * s, inverse_beta[c], v);
}

__global__ void snake_bins_kernel(float* __restrict__ x, const float* __restrict__ alpha,
                                  const float* __restrict__ inverse_beta, std::size_t total, int bins) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int f = int(idx % bins);
  const float v = x[idx];
  const float s = sinf(v * alpha[f]);
  x[idx] = fmaf(s * s, inverse_beta[f], v);
}

__global__ void add_bias_kernel(float* __restrict__ y, const float* __restrict__ bias, int channels,
                                std::size_t cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * cols) return;
  y[idx] += bias[idx / cols];
}

__global__ void unfold_bins_kernel(const float* __restrict__ z, int channels, int bins, int frames,
                                   float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * frames * bins) return;
  const int f = int(idx % bins);
  const int t = int((idx / bins) % frames);
  const int c = int(idx / (std::size_t(bins) * frames));
  out[idx] = z[(std::size_t(c) * bins + f) * frames + t];
}

__global__ void im2col3x3_kernel(const float* __restrict__ x, int channels, int rows, int cols, std::size_t p0,
                                 int count, float* __restrict__ col) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(9) * channels * count) return;
  const std::size_t p = p0 + idx % count;
  const int k = int(idx / count);
  const int tap = k / channels;
  const int c = k % channels;
  const int r = int(p / cols) + tap / 3 - 1;
  const int f = int(p % cols) + tap % 3 - 1;
  float v = 0.0f;
  if (r >= 0 && r < rows && f >= 0 && f < cols) v = x[(std::size_t(c) * rows + r) * cols + f];
  col[idx] = v;
}

__global__ void spread_kernel(const float* __restrict__ s, const float* __restrict__ bias_a,
                              const float* __restrict__ bias_b, int channels, int rows, int cols, int stride_rows,
                              int stride_cols, float* __restrict__ y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t plane = std::size_t(rows) * cols;
  if (idx >= std::size_t(channels) * plane) return;
  const int c = int(idx / plane);
  const int r = int((idx % plane) / cols);
  const int f = int(idx % cols);
  const int in_rows = rows / stride_rows;
  const int in_cols = cols / stride_cols;
  float v = s[(std::size_t(c) * in_rows + r / stride_rows) * in_cols + f / stride_cols];
  if (bias_a) v += bias_a[c];
  if (bias_b) v += bias_b[c];
  y[idx] = v;
}

__global__ void gather_transposed_kernel(const float* __restrict__ col, Transposed t, int in_row0, int in_row_count,
                                         int in_cols, int out_row0, int out_row_count, int out_rows, int out_cols,
                                         float* __restrict__ y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(t.out_channels) * out_row_count * out_cols) return;
  const int fo = int(idx % out_cols);
  const int ro = out_row0 + int((idx / out_cols) % out_row_count);
  const int co = int(idx / (std::size_t(out_cols) * out_row_count));
  const std::size_t strip = std::size_t(in_row_count) * in_cols;
  float acc = 0.0f;
  for (int ky = 0; ky < t.kernel_rows; ++ky) {
    const int rn = ro + t.pad_rows - ky;
    if (rn < 0 || rn % t.stride_rows != 0) continue;
    const int ri = rn / t.stride_rows - in_row0;
    if (ri < 0 || ri >= in_row_count) continue;
    for (int kx = 0; kx < t.kernel_cols; ++kx) {
      const int fn = fo + t.pad_cols - kx;
      if (fn < 0 || fn % t.stride_cols != 0) continue;
      const int fi = fn / t.stride_cols;
      if (fi >= in_cols) continue;
      const std::size_t k = (std::size_t(co) * t.kernel_rows + ky) * t.kernel_cols + kx;
      acc += col[k * strip + std::size_t(ri) * in_cols + fi];
    }
  }
  y[(std::size_t(co) * out_rows + ro) * out_cols + fo] += acc;
}

__global__ void __launch_bounds__(k_threads) head_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                                                         const float* __restrict__ bias, int channels, int rows,
                                                         int cols, float* __restrict__ y) {
  __shared__ float patch[k_head_inputs][k_head_patch_rows][k_head_patch_cols];
  __shared__ float taps[k_head_inputs][k_head_outputs][k_head_taps];
  const int tc = threadIdx.x;
  const int tr = threadIdx.y;
  const int tid = tr * k_head_cols + tc;
  const int r0 = blockIdx.y * k_head_rows;
  const int f0 = blockIdx.x * k_head_cols;
  float acc0 = 0.0f, acc1 = 0.0f;
  for (int c0 = 0; c0 < channels; c0 += k_head_inputs) {
    constexpr int patch_elems = k_head_inputs * k_head_patch_rows * k_head_patch_cols;
    for (int i = tid; i < patch_elems; i += k_threads) {
      const int ci = i / (k_head_patch_rows * k_head_patch_cols);
      const int pr = (i / k_head_patch_cols) % k_head_patch_rows;
      const int pc = i % k_head_patch_cols;
      const int c = c0 + ci;
      const int r = r0 + pr - k_head_halo;
      const int f = f0 + pc - k_head_halo;
      float v = 0.0f;
      if (c < channels && r >= 0 && r < rows && f >= 0 && f < cols) v = x[(std::size_t(c) * rows + r) * cols + f];
      patch[ci][pr][pc] = v;
    }
    constexpr int tap_elems = k_head_inputs * k_head_outputs * k_head_taps;
    for (int i = tid; i < tap_elems; i += k_threads) {
      const int ci = i / (k_head_outputs * k_head_taps);
      const int ok = i % (k_head_outputs * k_head_taps);
      const int c = c0 + ci;
      taps[ci][ok / k_head_taps][ok % k_head_taps] = c < channels ? weight[std::size_t(ok) * channels + c] : 0.0f;
    }
    __syncthreads();
    for (int ci = 0; ci < k_head_inputs; ++ci) {
      for (int ky = 0; ky < k_head_kernel; ++ky) {
        for (int kx = 0; kx < k_head_kernel; ++kx) {
          const float v = patch[ci][tr + ky][tc + kx];
          acc0 = fmaf(v, taps[ci][0][ky * k_head_kernel + kx], acc0);
          acc1 = fmaf(v, taps[ci][1][ky * k_head_kernel + kx], acc1);
        }
      }
    }
    __syncthreads();
  }
  const int r = r0 + tr;
  const int f = f0 + tc;
  if (r >= rows || f >= cols) return;
  const std::size_t plane = std::size_t(rows) * cols;
  const std::size_t at = std::size_t(r) * cols + f;
  y[at] = acc0 + (bias ? bias[0] : 0.0f);
  y[plane + at] = acc1 + (bias ? bias[1] : 0.0f);
}

__global__ void __launch_bounds__(k_fft_threads) irfft_window_kernel(const float* __restrict__ spec,
                                                                     const float2* __restrict__ twiddle,
                                                                     const float* __restrict__ window, int frames,
                                                                     float* __restrict__ frames_out) {
  __shared__ float2 buf[k_fft_size];
  const int frame = blockIdx.x;
  const int s = blockIdx.y;
  const float* re = spec + (std::size_t(s) * 2 * frames + frame) * k_fft_bins;
  const float* im = re + std::size_t(frames) * k_fft_bins;
  for (int k = threadIdx.x; k < k_fft_size; k += k_fft_threads) {
    float2 v;
    if (k == 0) {
      v = make_float2(re[0], 0.0f);
    } else if (k < k_fft_bins) {
      v = make_float2(re[k], im[k]);
    } else if (k == k_fft_bins) {
      v = make_float2(0.0f, 0.0f);
    } else {
      v = make_float2(re[k_fft_size - k], -im[k_fft_size - k]);
    }
    buf[__brev(unsigned(k)) >> (32 - k_fft_log2)] = v;
  }
  __syncthreads();
  for (int len = 2; len <= k_fft_size; len <<= 1) {
    const int half = len >> 1;
    const int step = k_fft_size / len;
    for (int b = threadIdx.x; b < k_fft_size / 2; b += k_fft_threads) {
      const int j = b % half;
      const int i0 = (b / half) * len + j;
      const int i1 = i0 + half;
      const float2 w = twiddle[j * step];
      const float2 u = buf[i0];
      const float2 v = buf[i1];
      const float2 vw = make_float2(v.x * w.x - v.y * w.y, v.x * w.y + v.y * w.x);
      buf[i0] = make_float2(u.x + vw.x, u.y + vw.y);
      buf[i1] = make_float2(u.x - vw.x, u.y - vw.y);
    }
    __syncthreads();
  }
  float* out = frames_out + (std::size_t(s) * frames + frame) * k_fft_size;
  constexpr float scale = 1.0f / float(k_fft_size);
  for (int n = threadIdx.x; n < k_fft_size; n += k_fft_threads) out[n] = buf[n].x * scale * window[n];
}

__global__ void overlap_add_kernel(const float* __restrict__ frames, const float* __restrict__ window, int streams,
                                   int frame_count, int hop, int length, float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(length) * streams) return;
  const int s = int(idx % streams);
  const int q = int(idx / streams) + k_fft_size / 2;
  const int m_lo = q >= k_fft_size ? (q - k_fft_size) / hop + 1 : 0;
  const int m_hi = min(frame_count - 1, q / hop);
  const float* base = frames + std::size_t(s) * frame_count * k_fft_size;
  float sum = 0.0f, envelope = 0.0f;
  for (int m = m_lo; m <= m_hi; ++m) {
    const int n = q - m * hop;
    sum += base[std::size_t(m) * k_fft_size + n];
    envelope += window[n] * window[n];
  }
  out[idx] = sum / envelope;
}

void check_launch() { CUDA_CHECK(cudaGetLastError()); }

}  // namespace

void snake_channels(float* x, const Snake& snake, int channels, int cols, cudaStream_t stream) {
  if (snake.size != channels) throw std::invalid_argument("acemusic: snake size != channels");
  const std::size_t total = std::size_t(channels) * cols;
  if (total == 0) return;
  snake_channels_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, snake.alpha, snake.inverse_beta,
                                                                                channels, cols);
  check_launch();
}

void snake_bins(float* x, const Snake& snake, std::size_t rows, int bins, cudaStream_t stream) {
  if (snake.size != bins) throw std::invalid_argument("acemusic: snake size != bins");
  const std::size_t total = rows * bins;
  if (total == 0) return;
  snake_bins_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, snake.alpha, snake.inverse_beta, total,
                                                                            bins);
  check_launch();
}

void add_bias(float* y, const float* bias, int channels, std::size_t cols, cudaStream_t stream) {
  const std::size_t total = std::size_t(channels) * cols;
  if (bias == nullptr || total == 0) return;
  add_bias_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(y, bias, channels, cols);
  check_launch();
}

void unfold_bins(const float* z, int channels, int bins, int frames, float* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(channels) * bins * frames;
  if (total == 0) return;
  unfold_bins_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(z, channels, bins, frames, out);
  check_launch();
}

void im2col3x3(const float* x, int channels, int rows, int cols, std::size_t p0, int count, float* col,
               cudaStream_t stream) {
  const std::size_t total = std::size_t(9) * channels * count;
  if (total == 0) return;
  im2col3x3_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, channels, rows, cols, p0, count, col);
  check_launch();
}

void spread(const float* s, const float* bias_a, const float* bias_b, int channels, int rows, int cols,
            int stride_rows, int stride_cols, float* y, cudaStream_t stream) {
  if (rows % stride_rows != 0 || cols % stride_cols != 0) throw std::invalid_argument("acemusic: spread stride");
  const std::size_t total = std::size_t(channels) * rows * cols;
  if (total == 0) return;
  spread_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(s, bias_a, bias_b, channels, rows, cols,
                                                                        stride_rows, stride_cols, y);
  check_launch();
}

void gather_transposed(const float* col, const Transposed& t, int in_row0, int in_row_count, int in_cols,
                       int out_rows, int out_cols, float* y, cudaStream_t stream) {
  const int lo = std::max(0, in_row0 * t.stride_rows - t.pad_rows);
  const int hi = std::min(out_rows, (in_row0 + in_row_count - 1) * t.stride_rows - t.pad_rows + t.kernel_rows);
  if (hi <= lo) return;
  const std::size_t total = std::size_t(t.out_channels) * (hi - lo) * out_cols;
  gather_transposed_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(
      col, t, in_row0, in_row_count, in_cols, lo, hi - lo, out_rows, out_cols, y);
  check_launch();
}

void head(const float* x, const float* weight, const float* bias, int channels, int rows, int cols, float* y,
          cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return;
  const dim3 block(k_head_cols, k_head_rows);
  const dim3 grid(div_up(cols, k_head_cols), div_up(rows, k_head_rows));
  head_kernel<<<grid, block, 0, stream>>>(x, weight, bias, channels, rows, cols, y);
  check_launch();
}

void irfft_window(const float* spec, const float2* twiddle, const float* window, int streams, int frames,
                  float* frames_out, cudaStream_t stream) {
  if (frames <= 0 || streams <= 0) return;
  irfft_window_kernel<<<dim3(frames, streams), k_fft_threads, 0, stream>>>(spec, twiddle, window, frames, frames_out);
  check_launch();
}

void overlap_add(const float* frames, const float* window, int streams, int frame_count, int hop, int length,
                 float* out, cudaStream_t stream) {
  if (std::size_t(k_fft_size) + std::size_t(frame_count - 1) * hop < std::size_t(length) + k_fft_size / 2)
    throw std::invalid_argument("acemusic: overlap_add length exceeds the frames' span");
  const std::size_t total = std::size_t(length) * streams;
  if (total == 0) return;
  overlap_add_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(frames, window, streams, frame_count, hop,
                                                                             length, out);
  check_launch();
}

}  // namespace h3::acemusic::ops
