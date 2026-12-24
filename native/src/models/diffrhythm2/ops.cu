#include "models/diffrhythm2/ops.h"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace h3::diffrhythm2::ops {

namespace {

constexpr int k_threads = 256;
constexpr int k_up_pad = 5;     // UpSample1d: kernel / ratio - 1 replicate rows each side
constexpr int k_up_crop = 15;   // UpSample1d: pad * ratio + (kernel - ratio) / 2 leading rows dropped
constexpr int k_down_pad = 5;   // LowPassFilter1d (even kernel): kernel / 2 - 1 leading replicate rows
constexpr float k_up_gain = 2;  // UpSample1d multiplies by its ratio

void launched() { CUDA_CHECK(cudaGetLastError()); }

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("diffrhythm2::ops: ") + what);
}

__device__ __forceinline__ int clamp_index(int i, int hi) { return i < 0 ? 0 : (i > hi ? hi : i); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// blockDim.x a multiple of 32, at most 1024.
__device__ float block_sum(float v) {
  __shared__ float part[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  v = warp_sum(v);
  __syncthreads();
  if (lane == 0) part[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < warps ? part[lane] : 0.0f;
    v = warp_sum(v);
    if (lane == 0) part[0] = v;
  }
  __syncthreads();
  return part[0];
}

__global__ void embed_kernel(const float* __restrict__ table, const std::int32_t* __restrict__ ids, int rows, int dim,
                             float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * dim) return;
  const int r = int(idx / dim), c = int(idx % dim);
  const int id = ids ? ids[r] : 0;
  out[idx] = table[std::size_t(id) * dim + c];
}

__global__ void add_bias_kernel(float* __restrict__ y, int ld, int rows, int cols, const float* __restrict__ bias) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const int r = int(idx / cols), c = int(idx % cols);
  y[std::size_t(r) * ld + c] += bias[c];
}

__global__ void add_kernel(float* __restrict__ y, const float* __restrict__ x, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] += x[idx];
}

__global__ void silu_kernel(const float* x, float* y, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = x[idx];
  y[idx] = v / (1.0f + expf(-v));
}

__global__ void timestep_kernel(float t, const float* __restrict__ freqs, int half, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= half) return;
  const float arg = __fmul_rn(__fmul_rn(1000.0f, t), freqs[i]);
  out[i] = sinf(arg);
  out[half + i] = cosf(arg);
}

__global__ void inputs_kernel(const float* __restrict__ x, const float* __restrict__ style,
                              const float* __restrict__ time, int rows, int cols, float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const int c = int(idx % cols);
  out[idx] = __fadd_rn(__fadd_rn(x[idx], style[c]), time[c]);
}

__global__ void modulate_kernel(const float* __restrict__ x, const float* __restrict__ mod, int cols, float eps,
                                float* __restrict__ out) {
  const float* row = x + std::size_t(blockIdx.x) * cols;
  float* dst = out + std::size_t(blockIdx.x) * cols;
  float sum = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) sum += row[c];
  const float mean = block_sum(sum) / float(cols);
  float sq = 0.0f;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float d = row[c] - mean;
    sq += d * d;
  }
  const float rstd = rsqrtf(block_sum(sq) / float(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float normed = (row[c] - mean) * rstd;
    dst[c] = __fadd_rn(__fmul_rn(normed, __fadd_rn(1.0f, mod[c])), mod[cols + c]);
  }
}

__global__ void widen_kernel(const std::uint16_t* __restrict__ x, std::size_t n, bool half, float* __restrict__ y) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
    y[i] = half ? __half2float(__ushort_as_half(x[i])) : __uint_as_float(std::uint32_t(x[i]) << 16);
}

__global__ void euler_kernel(float* __restrict__ x, const float* __restrict__ pred, const float* __restrict__ null,
                             float cfg, float dt, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float f = pred[idx];
  if (null) f = __fadd_rn(f, __fmul_rn(__fsub_rn(f, null[idx]), cfg));
  x[idx] = __fadd_rn(x[idx], __fmul_rn(dt, f));
}

__global__ void im2col_kernel(const float* __restrict__ x, Taps taps, int t0, int count, float* __restrict__ col) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(taps.channels) * taps.kernel * count) return;
  const int i = int(idx % count);
  const int row = int(idx / count);
  const int c = row / taps.kernel, j = row % taps.kernel;
  const int t = t0 + i + j * taps.dilation - taps.pad;
  col[idx] = (t >= 0 && t < taps.frames) ? x[std::size_t(c) * taps.frames + t] : 0.0f;
}

__global__ void gather_kernel(const float* __restrict__ col, Transposed t, int t0, int count, int lo, int span,
                              float* __restrict__ y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(t.out_channels) * span) return;
  const int to = lo + int(idx % span);
  const int co = int(idx / span);
  float acc = 0.0f;
  for (int j = 0; j < t.kernel; ++j) {
    const int tn = to + t.pad - j;
    if (tn < 0 || tn % t.stride != 0) continue;
    const int ti = tn / t.stride - t0;
    if (ti < 0 || ti >= count) continue;
    acc += col[(std::size_t(co) * t.kernel + j) * count + ti];
  }
  y[std::size_t(co) * t.out_frames + to] += acc;
}

__global__ void fill_bias_kernel(float* __restrict__ y, const float* __restrict__ bias, int channels, int frames) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * frames) return;
  y[idx] = bias ? bias[idx / frames] : 0.0f;
}

__global__ void snake_kernel(const float* __restrict__ x, Snake s, int channels, int frames, float* __restrict__ y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(channels) * frames) return;
  const int c = int(idx / frames), i = int(idx % frames);
  const float* row = x + std::size_t(c) * frames;
  const float alpha = s.alpha[c], inv_beta = s.inv_beta[c];
  const int up_last = 2 * frames - 1;
  float acc = 0.0f;
  for (int j = 0; j < k_filter_taps; ++j) {
    const int n = clamp_index(2 * i + j - k_down_pad, up_last) + k_up_crop;
    float sum = 0.0f;
    for (int m = (n - (k_filter_taps - 1) + 1) >> 1; m <= (n >> 1); ++m)
      sum += row[clamp_index(m - k_up_pad, frames - 1)] * s.up[n - 2 * m];
    const float u = k_up_gain * sum;
    const float sn = sinf(u * alpha);
    acc += (u + inv_beta * (sn * sn)) * s.down[j];
  }
  y[idx] = acc;
}

__global__ void divide_kernel(float* __restrict__ x, float divisor, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) x[idx] = x[idx] / divisor;
}

__global__ void bound_kernel(float* __restrict__ x, int n, bool tanh_final) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  x[idx] = tanh_final ? tanhf(x[idx]) : fminf(fmaxf(x[idx], -1.0f), 1.0f);
}

}  // namespace

void embed(const float* table, const std::int32_t* ids, int rows, int dim, float* out, cudaStream_t stream) {
  require(table && out && dim > 0, "embed needs table, out and dim > 0");
  if (rows <= 0) return;
  embed_kernel<<<blocks_for(std::size_t(rows) * dim, k_threads), k_threads, 0, stream>>>(table, ids, rows, dim, out);
  launched();
}

void add_bias(float* y, int ld, int rows, int cols, const float* bias, cudaStream_t stream) {
  require(y && bias && cols > 0 && ld >= cols, "add_bias needs y, bias and ld >= cols > 0");
  if (rows <= 0) return;
  add_bias_kernel<<<blocks_for(std::size_t(rows) * cols, k_threads), k_threads, 0, stream>>>(y, ld, rows, cols, bias);
  launched();
}

void add(float* y, const float* x, std::size_t n, cudaStream_t stream) {
  require(y && x && y != x, "add needs distinct y and x");
  if (n == 0) return;
  add_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(y, x, n);
  launched();
}

void silu(const float* x, float* y, int n, cudaStream_t stream) {
  require(x && y, "silu needs x and y");
  if (n <= 0) return;
  silu_kernel<<<blocks_for(std::size_t(n), k_threads), k_threads, 0, stream>>>(x, y, n);
  launched();
}

void timestep(float t, const float* freqs, int half, float* out, cudaStream_t stream) {
  require(freqs && out && half > 0, "timestep needs freqs, out and half > 0");
  timestep_kernel<<<blocks_for(std::size_t(half), k_threads), k_threads, 0, stream>>>(t, freqs, half, out);
  launched();
}

void inputs(const float* x, const float* style, const float* time, int rows, int cols, float* out,
            cudaStream_t stream) {
  require(x && style && time && out && x != out && cols > 0, "inputs needs x, style, time and a distinct out");
  if (rows <= 0) return;
  inputs_kernel<<<blocks_for(std::size_t(rows) * cols, k_threads), k_threads, 0, stream>>>(x, style, time, rows, cols,
                                                                                          out);
  launched();
}

void modulate(const float* x, const float* mod, int rows, int cols, float eps, float* out, cudaStream_t stream) {
  require(x && mod && out && x != out && cols > 0, "modulate needs x, mod and a distinct out");
  if (rows <= 0) return;
  modulate_kernel<<<rows, k_threads, 0, stream>>>(x, mod, cols, eps, out);
  launched();
}

void widen(const std::uint16_t* x, std::size_t n, bool half, float* y, cudaStream_t stream) {
  require(x && y, "widen needs x and y");
  if (n == 0) return;
  const unsigned blocks = std::min(blocks_for(n, k_threads), 4096u);
  widen_kernel<<<blocks, k_threads, 0, stream>>>(x, n, half, y);
  launched();
}

void euler(float* x, const float* pred, const float* null, float cfg, float dt, int n, cudaStream_t stream) {
  require(x && pred && x != pred && x != null, "euler needs x and a distinct pred");
  if (n <= 0) return;
  euler_kernel<<<blocks_for(std::size_t(n), k_threads), k_threads, 0, stream>>>(x, pred, null, cfg, dt, n);
  launched();
}

void im2col(const float* x, const Taps& taps, int t0, int count, float* col, cudaStream_t stream) {
  require(x && col && taps.channels > 0 && taps.kernel > 0 && taps.dilation > 0, "im2col needs x, col and a geometry");
  require(t0 >= 0 && count >= 0 && t0 + count <= taps.frames, "im2col strip outside the input");
  if (count == 0) return;
  const std::size_t total = std::size_t(taps.channels) * taps.kernel * count;
  im2col_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(x, taps, t0, count, col);
  launched();
}

void gather(const float* col, const Transposed& t, int t0, int count, float* y, cudaStream_t stream) {
  require(col && y && t.out_channels > 0 && t.kernel > 0 && t.stride > 0, "gather needs col, y and a geometry");
  require(t0 >= 0 && count >= 0 && t0 + count <= t.in_frames, "gather strip outside the input");
  if (count == 0) return;
  const int lo = std::max(0, t0 * t.stride - t.pad);
  const int hi = std::min(t.out_frames, (t0 + count - 1) * t.stride - t.pad + t.kernel);
  if (hi <= lo) return;
  const std::size_t total = std::size_t(t.out_channels) * (hi - lo);
  gather_kernel<<<blocks_for(total, k_threads), k_threads, 0, stream>>>(col, t, t0, count, lo, hi - lo, y);
  launched();
}

void fill_bias(float* y, const float* bias, int channels, int frames, cudaStream_t stream) {
  require(y && channels > 0, "fill_bias needs y and channels > 0");
  if (frames <= 0) return;
  fill_bias_kernel<<<blocks_for(std::size_t(channels) * frames, k_threads), k_threads, 0, stream>>>(y, bias, channels,
                                                                                                   frames);
  launched();
}

void snake(const float* x, const Snake& s, int channels, int frames, float* y, cudaStream_t stream) {
  require(x && y && x != y && s.alpha && s.inv_beta && s.up && s.down, "snake needs x, distinct y and its tensors");
  require(channels > 0, "snake needs channels > 0");
  if (frames <= 0) return;
  snake_kernel<<<blocks_for(std::size_t(channels) * frames, k_threads), k_threads, 0, stream>>>(x, s, channels, frames,
                                                                                               y);
  launched();
}

void divide(float* x, float divisor, std::size_t n, cudaStream_t stream) {
  require(x && divisor != 0.0f, "divide needs x and a nonzero divisor");
  if (n == 0) return;
  divide_kernel<<<blocks_for(n, k_threads), k_threads, 0, stream>>>(x, divisor, n);
  launched();
}

void bound(float* x, int n, bool tanh_final, cudaStream_t stream) {
  require(x != nullptr, "bound needs x");
  if (n <= 0) return;
  bound_kernel<<<blocks_for(std::size_t(n), k_threads), k_threads, 0, stream>>>(x, n, tanh_final);
  launched();
}

}  // namespace h3::diffrhythm2::ops
