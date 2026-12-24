#include "models/soulxsinger/ops.h"

#include "core/check.h"

#include <cstddef>
#include <stdexcept>
#include <string>

namespace h3::soulxsinger::ops {

namespace {

constexpr int k_threads = 256;
constexpr int k_max_gru_hidden = 256;

unsigned blocks_for(std::size_t n) { return unsigned((n + k_threads - 1) / k_threads); }

void launched() { CUDA_CHECK(cudaGetLastError()); }

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("soulxsinger::ops: ") + what);
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__global__ void frame_reflect_kernel(const float* __restrict__ pcm, int samples, int frames, int hop, int n_fft,
                                     float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(frames) * n_fft) return;
  const int t = int(idx / n_fft), n = int(idx % n_fft);
  long long i = (long long)t * hop + n - n_fft / 2;
  if (i < 0) i = -i;
  if (i >= samples) i = 2LL * (samples - 1) - i;
  out[idx] = pcm[i];
}

__global__ void magnitude_kernel(const float* __restrict__ spec, int frames, int bins, float* __restrict__ mag) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(frames) * bins) return;
  const std::size_t t = idx / bins, k = idx % bins;
  const float re = spec[t * 2 * bins + k], im = spec[t * 2 * bins + bins + k];
  mag[idx] = sqrtf(__fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im)));
}

__global__ void log_clamp_kernel(float* __restrict__ x, std::size_t n, float clamp) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = logf(fmaxf(x[idx], clamp));
}

__global__ void pad_rows_kernel(float* __restrict__ x, int rows, int rows_padded, int cols, bool reflect) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t extra = std::size_t(rows_padded - rows) * cols;
  if (idx >= extra) return;
  const int j = int(idx / cols), c = int(idx % cols);
  const std::size_t dst = std::size_t(rows + j) * cols + c;
  x[dst] = reflect ? x[std::size_t(rows - 2 - j) * cols + c] : 0.0f;
}

__global__ void affine_kernel(float* __restrict__ x, const float* __restrict__ scale, const float* __restrict__ shift,
                              int channels, int plane) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * plane) return;
  const int c = int(idx / plane);
  x[idx] = __fadd_rn(__fmul_rn(x[idx], scale[c]), shift[c]);
}

// No __restrict__: out may alias y or residual (each element is read before it is written by the same thread).
__global__ void bias_relu_add_kernel(const float* y, const float* __restrict__ bias, const float* residual, float* out,
                                     int channels, int plane) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * plane) return;
  const int c = int(idx / plane);
  float v = fmaxf(y[idx] + bias[c], 0.0f);
  if (residual) v += residual[idx];
  out[idx] = v;
}

__global__ void add_bias_rows_kernel(float* __restrict__ y, const float* __restrict__ bias, int channels, int plane) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < std::size_t(channels) * plane) y[idx] += bias[idx / plane];
}

__global__ void im2col3_kernel(const float* __restrict__ x, int channels, int height, int width, int row0, int rows,
                               float* __restrict__ col) {
  const std::size_t positions = std::size_t(rows) * width;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * 9 * positions) return;
  const std::size_t p = idx % positions;
  const int k = int((idx / positions) % 9), c = int(idx / (positions * 9));
  const int y = row0 + int(p / width) + k / 3 - 1, xx = int(p % width) + k % 3 - 1;
  col[idx] = (y >= 0 && y < height && xx >= 0 && xx < width) ? x[(std::size_t(c) * height + y) * width + xx] : 0.0f;
}

__global__ void col2im_up2_kernel(const float* __restrict__ col, int channels, int in_h, int in_w,
                                  float* __restrict__ out) {
  const int out_h = 2 * in_h, out_w = 2 * in_w;
  const std::size_t in_plane = std::size_t(in_h) * in_w;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * out_h * out_w) return;
  const int x = int(idx % out_w), y = int((idx / out_w) % out_h), c = int(idx / (std::size_t(out_w) * out_h));
  float acc = 0.0f;
  for (int ky = 0; ky < 3; ++ky) {
    const int ny = y + 1 - ky;
    if (ny < 0 || (ny & 1) || (ny >> 1) >= in_h) continue;
    for (int kx = 0; kx < 3; ++kx) {
      const int nx = x + 1 - kx;
      if (nx < 0 || (nx & 1) || (nx >> 1) >= in_w) continue;
      acc += col[(std::size_t(c) * 9 + ky * 3 + kx) * in_plane + std::size_t(ny >> 1) * in_w + (nx >> 1)];
    }
  }
  out[idx] = acc;
}

__global__ void avg_pool2_kernel(const float* __restrict__ x, int channels, int height, int width,
                                 float* __restrict__ out) {
  const int oh = height / 2, ow = width / 2;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * oh * ow) return;
  const int ox = int(idx % ow), oy = int((idx / ow) % oh), c = int(idx / (std::size_t(ow) * oh));
  const float* p = x + (std::size_t(c) * height + 2 * oy) * width + 2 * ox;
  out[idx] = (((p[0] + p[1]) + p[width]) + p[width + 1]) * 0.25f;
}

__global__ void swap_outer_kernel(const float* __restrict__ x, int channels, int height, int width,
                                  float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * height * width) return;
  const int w = int(idx % width), c = int((idx / width) % channels), h = int(idx / (std::size_t(width) * channels));
  out[idx] = x[(std::size_t(c) * height + h) * width + w];
}

// One block per direction, 3 hidden threads: thread j owns gate row j of W_hh.
__global__ void bigru_kernel(GruDirection fwd, GruDirection back, int steps, int hidden, float* __restrict__ out) {
  __shared__ float h[k_max_gru_hidden];
  __shared__ float gh[3 * k_max_gru_hidden];
  const bool rev = blockIdx.x == 1;
  const GruDirection& d = rev ? back : fwd;
  const float* __restrict__ gates = d.gates;
  const float* __restrict__ bih = d.bih;
  const float* __restrict__ whh_t = d.whh_t;
  const float* __restrict__ bhh = d.bhh;
  const int j = threadIdx.x, rows = 3 * hidden;
  if (j < hidden) h[j] = 0.0f;
  __syncthreads();
  for (int s = 0; s < steps; ++s) {
    const int t = rev ? steps - 1 - s : s;
    if (j < rows) {
      float acc = 0.0f;
      for (int k = 0; k < hidden; ++k) acc = fmaf(whh_t[std::size_t(k) * rows + j], h[k], acc);
      gh[j] = acc + bhh[j];
    }
    __syncthreads();
    if (j < hidden) {
      const float* g = gates + std::size_t(t) * rows;
      const float r = sigmoid((g[j] + bih[j]) + gh[j]);
      const float z = sigmoid((g[hidden + j] + bih[hidden + j]) + gh[hidden + j]);
      const float n = tanhf((g[2 * hidden + j] + bih[2 * hidden + j]) + r * gh[2 * hidden + j]);
      const float hn = (1.0f - z) * n + z * h[j];
      h[j] = hn;
      out[std::size_t(t) * 2 * hidden + (rev ? hidden : 0) + j] = hn;
    }
    __syncthreads();
  }
}

__global__ void bias_sigmoid_kernel(float* __restrict__ y, const float* __restrict__ bias, int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < std::size_t(rows) * cols) y[idx] = sigmoid(y[idx] + bias[idx % cols]);
}

}  // namespace

void frame_reflect(const float* pcm, int samples, int frames, int hop, int n_fft, float* out, cudaStream_t stream) {
  require(samples > n_fft / 2, "reflect padding needs more samples than n_fft / 2");
  const std::size_t n = std::size_t(frames) * n_fft;
  frame_reflect_kernel<<<blocks_for(n), k_threads, 0, stream>>>(pcm, samples, frames, hop, n_fft, out);
  launched();
}

void magnitude(const float* spec, int frames, int bins, float* mag, cudaStream_t stream) {
  const std::size_t n = std::size_t(frames) * bins;
  magnitude_kernel<<<blocks_for(n), k_threads, 0, stream>>>(spec, frames, bins, mag);
  launched();
}

void log_clamp(float* x, std::size_t n, float clamp, cudaStream_t stream) {
  log_clamp_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, n, clamp);
  launched();
}

void pad_rows(float* x, int rows, int rows_padded, int cols, bool reflect, cudaStream_t stream) {
  if (rows_padded <= rows) return;
  require(!reflect || rows_padded - rows < rows, "reflect padding must be shorter than the rows");
  const std::size_t n = std::size_t(rows_padded - rows) * cols;
  pad_rows_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, rows, rows_padded, cols, reflect);
  launched();
}

void affine(float* x, const float* scale, const float* shift, int channels, int plane, cudaStream_t stream) {
  const std::size_t n = std::size_t(channels) * plane;
  affine_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, scale, shift, channels, plane);
  launched();
}

void bias_relu_add(const float* y, const float* bias, const float* residual, float* out, int channels, int plane,
                   cudaStream_t stream) {
  const std::size_t n = std::size_t(channels) * plane;
  bias_relu_add_kernel<<<blocks_for(n), k_threads, 0, stream>>>(y, bias, residual, out, channels, plane);
  launched();
}

void add_bias_rows(float* y, const float* bias, int channels, int plane, cudaStream_t stream) {
  const std::size_t n = std::size_t(channels) * plane;
  add_bias_rows_kernel<<<blocks_for(n), k_threads, 0, stream>>>(y, bias, channels, plane);
  launched();
}

void im2col3(const float* x, int channels, int height, int width, int row0, int rows, float* col,
             cudaStream_t stream) {
  require(row0 >= 0 && rows > 0 && row0 + rows <= height, "im2col rows outside the map");
  const std::size_t n = std::size_t(channels) * 9 * rows * width;
  im2col3_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, channels, height, width, row0, rows, col);
  launched();
}

void col2im_up2(const float* col, int channels, int in_h, int in_w, float* out, cudaStream_t stream) {
  const std::size_t n = std::size_t(channels) * 4 * in_h * in_w;
  col2im_up2_kernel<<<blocks_for(n), k_threads, 0, stream>>>(col, channels, in_h, in_w, out);
  launched();
}

void avg_pool2(const float* x, int channels, int height, int width, float* out, cudaStream_t stream) {
  require(height % 2 == 0 && width % 2 == 0, "avg_pool2 needs even height and width");
  const std::size_t n = std::size_t(channels) * (height / 2) * (width / 2);
  avg_pool2_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, channels, height, width, out);
  launched();
}

void swap_outer(const float* x, int channels, int height, int width, float* out, cudaStream_t stream) {
  const std::size_t n = std::size_t(channels) * height * width;
  swap_outer_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, channels, height, width, out);
  launched();
}

void bigru(const GruDirection& fwd, const GruDirection& rev, int steps, int hidden, float* out, cudaStream_t stream) {
  require(hidden > 0 && hidden <= k_max_gru_hidden, "bigru hidden must be in (0, 256]");
  const int threads = (3 * hidden + 31) / 32 * 32;
  bigru_kernel<<<2, threads, 0, stream>>>(fwd, rev, steps, hidden, out);
  launched();
}

void bias_sigmoid(float* y, const float* bias, int rows, int cols, cudaStream_t stream) {
  const std::size_t n = std::size_t(rows) * cols;
  bias_sigmoid_kernel<<<blocks_for(n), k_threads, 0, stream>>>(y, bias, rows, cols);
  launched();
}

}  // namespace h3::soulxsinger::ops
