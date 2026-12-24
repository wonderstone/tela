#include "models/soulxsinger/ops.h"

#include "core/check.h"

#include <cuda_bf16.h>

#include <cmath>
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

// ---- SVC stages ----

constexpr int k_row_threads = 256;
constexpr int k_reduce_threads = 1024;

__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

template <class T, class Op>
__device__ T block_reduce(T v, Op op) {
  __shared__ T lanes[32];
  for (int o = 16; o > 0; o >>= 1) v = op(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = (blockDim.x + 31) / 32;
  __syncthreads();
  if (lane == 0) lanes[warp] = v;
  __syncthreads();
  v = lanes[0];
  for (int w = 1; w < warps; ++w) v = op(v, lanes[w]);
  return v;
}

struct Sum {
  template <class T>
  __device__ T operator()(T a, T b) const { return a + b; }
};
struct Max {
  __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

__global__ void frame_kernel(const float* __restrict__ pcm, int samples, int frames, int hop, int n_fft, int left,
                             float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(frames) * n_fft) return;
  const int t = int(idx / n_fft), n = int(idx % n_fft);
  long long i = (long long)t * hop + n - left;
  if (i < 0) i = -i;
  if (i >= samples) i = 2LL * (samples - 1) - i;
  out[idx] = pcm[i];
}

__global__ void power_kernel(const float* __restrict__ spec, int frames, int bins, float floor, bool root,
                             float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(frames) * bins) return;
  const std::size_t t = idx / bins, k = idx % bins;
  const float re = spec[t * 2 * bins + k], im = spec[t * 2 * bins + bins + k];
  const float p = __fadd_rn(__fadd_rn(__fmul_rn(re, re), __fmul_rn(im, im)), floor);
  out[idx] = root ? sqrtf(p) : p;
}

__global__ void log_norm_kernel(float* __restrict__ x, std::size_t n, float clamp, float mean, float div) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = (logf(fmaxf(x[idx], clamp)) - mean) / div;
}

__global__ void log10_clamp_kernel(float* __restrict__ x, std::size_t n, float clamp) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = log10f(fmaxf(x[idx], clamp));
}

__global__ void peak_kernel(const float* __restrict__ x, std::size_t n, float* __restrict__ out) {
  float m = -INFINITY;
  for (std::size_t i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
  m = block_reduce(m, Max{});
  if (threadIdx.x == 0) out[0] = m;
}

__global__ void whisper_scale_kernel(float* __restrict__ x, std::size_t n, const float* __restrict__ peak) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = (fmaxf(x[idx], peak[0] - 8.0f) + 4.0f) / 4.0f;
}

__global__ void bias_act_kernel(float* __restrict__ y, int ld, int rows, int cols, const float* __restrict__ bias,
                                Act act) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const std::size_t r = idx / cols, c = idx % cols;
  float& v = y[r * ld + c];
  float x = bias ? v + bias[c] : v;
  if (act == Act::silu) x = x * sigmoid(x);
  else if (act == Act::gelu) x = gelu(x);
  v = x;
}

__global__ void add_kernel(float* __restrict__ y, const float* __restrict__ x, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] += x[idx];
}

__global__ void add_scaled_kernel(float* __restrict__ y, const float* __restrict__ x, const float* __restrict__ gamma,
                                  int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < std::size_t(rows) * cols) y[idx] += gamma[idx % cols] * x[idx];
}

// No __restrict__ on x / y: in place is allowed, every element is read for the statistics before any is written.
__global__ void layer_norm_kernel(const float* x, float* y, const float* __restrict__ w, const float* __restrict__ b,
                                  int cols, float eps) {
  const float* in = x + std::size_t(blockIdx.x) * cols;
  float* out = y + std::size_t(blockIdx.x) * cols;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) sum += in[i];
  const float mean = block_reduce(sum, Sum{}) / float(cols);
  float sq = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    const float d = in[i] - mean;
    sq += d * d;
  }
  const float inv = rsqrtf(block_reduce(sq, Sum{}) / float(cols) + eps);
  for (int i = threadIdx.x; i < cols; i += blockDim.x) out[i] = (in[i] - mean) * inv * w[i] + b[i];
}

__global__ void im2col1d_kernel(const float* __restrict__ x, int len, int channels, int kernel, int stride, int pad,
                                int out_len, float* __restrict__ col) {
  const std::size_t width = std::size_t(channels) * kernel;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(out_len) * width) return;
  const int t = int(idx / width), c = int((idx % width) / kernel), j = int(idx % kernel);
  const int s = t * stride + j - pad;
  col[idx] = (s >= 0 && s < len) ? x[std::size_t(s) * channels + c] : 0.0f;
}

__global__ void depthwise_kernel(const float* __restrict__ x, int len, int channels, const float* __restrict__ w,
                                 const float* __restrict__ b, int kernel, float* __restrict__ y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(len) * channels) return;
  const int t = int(idx / channels), c = int(idx % channels), pad = (kernel - 1) / 2;
  float acc = 0.0f;
  for (int j = 0; j < kernel; ++j) {
    const int s = t + j - pad;
    if (s >= 0 && s < len) acc = fmaf(w[std::size_t(c) * kernel + j], x[std::size_t(s) * channels + c], acc);
  }
  y[idx] = acc + b[c];
}

__global__ void sinusoid_kernel(float t, const float* __restrict__ freqs, int half, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= half) return;
  const float a = __fmul_rn(t, freqs[i]);
  out[i] = sinf(a);
  out[half + i] = cosf(a);
}

__global__ void polar_kernel(const float* __restrict__ x, int frames, int bins, float* __restrict__ spec) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(frames) * bins) return;
  const std::size_t t = idx / bins, k = idx % bins, row = t * 2 * bins;
  const float mag = fminf(expf(x[row + k]), 100.0f), p = x[row + bins + k];
  spec[row + k] = mag * cosf(p);
  spec[row + bins + k] = mag * sinf(p);
}

__global__ void overlap_add_kernel(const float* __restrict__ frames, int count, int hop, int n_fft, int trim,
                                   const float* __restrict__ window_sq, float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(count) * hop) return;
  const long long p = (long long)idx + trim;
  const long long hi = min((long long)count - 1, p / hop);
  const long long lo = max(0LL, (p - n_fft + hop) / hop);
  float acc = 0.0f, env = 0.0f;
  for (long long t = lo; t <= hi; ++t) {
    const long long n = p - t * hop;
    if (n < 0 || n >= n_fft) continue;
    acc += frames[std::size_t(t) * n_fft + std::size_t(n)];
    env += window_sq[n];
  }
  out[idx] = acc / env;
}

__global__ void moments_kernel(const float* __restrict__ x, int n, float* __restrict__ out) {
  double sum = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sum += double(x[i]);
  const double mean = block_reduce(sum, Sum{}) / double(n);
  double sq = 0.0;
  for (int i = threadIdx.x; i < n; i += blockDim.x) {
    const double d = double(x[i]) - mean;
    sq += d * d;
  }
  sq = block_reduce(sq, Sum{});
  if (threadIdx.x == 0) {
    out[0] = float(mean);
    out[1] = float(sqrt(sq / double(n - 1)));
  }
}

__global__ void guide_kernel(const float* __restrict__ c, float* __restrict__ u, int n, float scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) u[idx] = c[idx] + scale * (c[idx] - u[idx]);
}

__global__ void cfg_step_kernel(float* __restrict__ xt, const float* __restrict__ g, int n,
                                const float* __restrict__ std_c, const float* __restrict__ std_g, float rescale,
                                float h) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = g[idx], r = v * std_c[0] / std_g[0];
  xt[idx] += (rescale * r + (1.0f - rescale) * v) * h;
}

__global__ void axpy_kernel(float* __restrict__ y, const float* __restrict__ x, std::size_t n, float a) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] += x[idx] * a;
}

__global__ void narrow_kernel(const float* __restrict__ x, int ldx, int rows, int cols, __nv_bfloat16* __restrict__ y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const std::size_t r = idx / std::size_t(cols), c = idx % std::size_t(cols);
  y[idx] = __float2bfloat16_rn(x[r * std::size_t(ldx) + c]);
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

void frame(const float* pcm, int samples, int frames, int hop, int n_fft, int left, float* out, cudaStream_t stream) {
  const long long last = (long long)(frames - 1) * hop + n_fft - 1 - left;
  require(frames > 0 && left < samples && last <= 2LL * (samples - 1), "reflect padding needs more samples than the pad");
  const std::size_t n = std::size_t(frames) * n_fft;
  frame_kernel<<<blocks_for(n), k_threads, 0, stream>>>(pcm, samples, frames, hop, n_fft, left, out);
  launched();
}

void power(const float* spec, int frames, int bins, float floor, bool root, float* out, cudaStream_t stream) {
  const std::size_t n = std::size_t(frames) * bins;
  if (n == 0) return;
  power_kernel<<<blocks_for(n), k_threads, 0, stream>>>(spec, frames, bins, floor, root, out);
  launched();
}

void log_norm(float* x, std::size_t n, float clamp, float mean, float div, cudaStream_t stream) {
  if (n == 0) return;
  log_norm_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, n, clamp, mean, div);
  launched();
}

void log10_clamp(float* x, std::size_t n, float clamp, cudaStream_t stream) {
  if (n == 0) return;
  log10_clamp_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, n, clamp);
  launched();
}

void peak(const float* x, std::size_t n, float* out, cudaStream_t stream) {
  require(n > 0, "peak of an empty range");
  peak_kernel<<<1, k_reduce_threads, 0, stream>>>(x, n, out);
  launched();
}

void whisper_scale(float* x, std::size_t n, const float* peak, cudaStream_t stream) {
  if (n == 0) return;
  whisper_scale_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, n, peak);
  launched();
}

void bias_act(float* y, int ld, int rows, int cols, const float* bias, Act act, cudaStream_t stream) {
  require(ld >= cols && cols > 0, "bias_act needs 0 < cols <= ld");
  const std::size_t n = std::size_t(rows) * cols;
  if (n == 0 || (!bias && act == Act::none)) return;
  bias_act_kernel<<<blocks_for(n), k_threads, 0, stream>>>(y, ld, rows, cols, bias, act);
  launched();
}

void add(float* y, const float* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  add_kernel<<<blocks_for(n), k_threads, 0, stream>>>(y, x, n);
  launched();
}

void add_scaled(float* y, const float* x, const float* gamma, int rows, int cols, cudaStream_t stream) {
  const std::size_t n = std::size_t(rows) * cols;
  if (n == 0) return;
  add_scaled_kernel<<<blocks_for(n), k_threads, 0, stream>>>(y, x, gamma, rows, cols);
  launched();
}

void layer_norm(const float* x, float* y, const float* w, const float* b, int rows, int cols, float eps,
                cudaStream_t stream) {
  require(w && b && cols > 0, "layer_norm needs w, b and cols > 0");
  if (rows <= 0) return;
  layer_norm_kernel<<<rows, k_row_threads, 0, stream>>>(x, y, w, b, cols, eps);
  launched();
}

void im2col1d(const float* x, int len, int channels, int kernel, int stride, int pad, int out_len, float* col,
              cudaStream_t stream) {
  require(kernel > 0 && stride > 0 && pad >= 0 && out_len > 0, "im2col1d needs a positive kernel, stride, length");
  const std::size_t n = std::size_t(out_len) * channels * kernel;
  im2col1d_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, len, channels, kernel, stride, pad, out_len, col);
  launched();
}

void depthwise(const float* x, int len, int channels, const float* w, const float* b, int kernel, float* y,
               cudaStream_t stream) {
  require(x != y && kernel % 2 == 1, "depthwise needs distinct x, y and an odd kernel");
  const std::size_t n = std::size_t(len) * channels;
  if (n == 0) return;
  depthwise_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, len, channels, w, b, kernel, y);
  launched();
}

void sinusoid(float t, const float* freqs, int half, float* out, cudaStream_t stream) {
  sinusoid_kernel<<<blocks_for(std::size_t(half)), k_threads, 0, stream>>>(t, freqs, half, out);
  launched();
}

void polar(const float* x, int frames, int bins, float* spec, cudaStream_t stream) {
  require(x != spec, "polar needs distinct x and spec");
  const std::size_t n = std::size_t(frames) * bins;
  if (n == 0) return;
  polar_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, frames, bins, spec);
  launched();
}

void overlap_add(const float* frames, int count, int hop, int n_fft, int trim, const float* window_sq, float* out,
                 cudaStream_t stream) {
  require(hop > 0 && n_fft >= hop && trim >= 0 && trim < n_fft, "overlap_add needs 0 < hop <= n_fft, trim < n_fft");
  const std::size_t n = std::size_t(count) * hop;
  if (n == 0) return;
  overlap_add_kernel<<<blocks_for(n), k_threads, 0, stream>>>(frames, count, hop, n_fft, trim, window_sq, out);
  launched();
}

void moments(const float* x, int n, float* out, cudaStream_t stream) {
  require(n > 1, "moments needs at least two values");
  moments_kernel<<<1, k_reduce_threads, 0, stream>>>(x, n, out);
  launched();
}

void guide(const float* c, float* u, int n, float scale, cudaStream_t stream) {
  if (n <= 0) return;
  guide_kernel<<<blocks_for(std::size_t(n)), k_threads, 0, stream>>>(c, u, n, scale);
  launched();
}

void cfg_step(float* xt, const float* g, int n, const float* std_c, const float* std_g, float rescale, float h,
              cudaStream_t stream) {
  if (n <= 0) return;
  cfg_step_kernel<<<blocks_for(std::size_t(n)), k_threads, 0, stream>>>(xt, g, n, std_c, std_g, rescale, h);
  launched();
}

void axpy(float* y, const float* x, std::size_t n, float a, cudaStream_t stream) {
  if (n == 0) return;
  axpy_kernel<<<blocks_for(n), k_threads, 0, stream>>>(y, x, n, a);
  launched();
}

void narrow(const float* x, int ldx, int rows, int cols, std::uint16_t* y, cudaStream_t stream) {
  require(rows > 0 && cols > 0 && ldx >= cols, "narrow needs rows, cols > 0 and ldx >= cols");
  const std::size_t n = std::size_t(rows) * cols;
  narrow_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, ldx, rows, cols, reinterpret_cast<__nv_bfloat16*>(y));
  launched();
}

}  // namespace h3::soulxsinger::ops
