#include "models/acemusic_dit/ops.h"

#include "core/check.h"

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace h3::acemusic::dit {

namespace {

constexpr int k_threads = 256;
constexpr int k_max_keys = 64;
constexpr int k_max_width = 256;

unsigned blocks_for(std::size_t n) { return unsigned((n + k_threads - 1) / k_threads); }

void launched() { CUDA_CHECK(cudaGetLastError()); }

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("acemusic::dit: ") + what);
}

__device__ __forceinline__ float blend(float a, float first, float b, float second) {
  return __fadd_rn(__fmul_rn(a, first), __fmul_rn(b, second));
}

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

__global__ void silu_kernel(float* x, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = x[idx];
  x[idx] = v / (1.0f + expf(-v));
}

__global__ void timestep_kernel(float t, const float* __restrict__ freqs, int half, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= half) return;
  const float arg = __fmul_rn(t, freqs[i]);
  out[i] = cosf(arg);
  out[half + i] = sinf(arg);
}

__global__ void refine_kernel(Query q, const float* __restrict__ key, const float* __restrict__ value, int keys,
                              float scale, float gain, float* __restrict__ y, int ld_y) {
  __shared__ float score[k_max_keys];
  const int a = blockIdx.x / q.heads, h = blockIdx.x % q.heads, d = threadIdx.x;
  const int row_width = q.heads * q.width;
  const bool lane = d < q.width;
  const float qd = lane ? q.base[std::size_t(a) * q.ld + std::size_t(h) * q.head_stride + d] : 0.0f;
  for (int j = 0; j < keys; ++j) {
    const float part = lane ? qd * key[std::size_t(j) * row_width + std::size_t(h) * q.width + d] : 0.0f;
    const float dot = block_sum(part);
    if (d == 0) score[j] = dot * scale;
  }
  __syncthreads();
  float top = -INFINITY;
  for (int j = 0; j < keys; ++j) top = fmaxf(top, score[j]);
  float total = 0.0f;
  for (int j = 0; j < keys; ++j) total += expf(score[j] - top);
  if (!lane) return;
  float acc = 0.0f;
  for (int j = 0; j < keys; ++j)
    acc += expf(score[j] - top) * value[std::size_t(j) * row_width + std::size_t(h) * q.width + d];
  y[std::size_t(a) * ld_y + std::size_t(h) * q.width + d] += gain * (acc / total);
}

__global__ void select_kernel(Select v, float a, float b, float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(v.rows) * v.cols) return;
  const int r = int(idx / v.cols);
  if (r < v.locked) out[idx] = blend(a, v.reference[idx], b, v.noise[idx]);
  else if (r < v.frames) out[idx] = blend(a, v.x0[idx], b, v.eps[idx]);
  else out[idx] = v.source[idx];
}

__global__ void advance_kernel(const float* x0, const float* eps, const float* __restrict__ v, float a, float b,
                               std::size_t n, float* x0_out, float* eps_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float state = blend(a, x0[idx], b, eps[idx]);
  const float vel = v[idx];
  x0_out[idx] = __fsub_rn(state, __fmul_rn(b, vel));
  eps_out[idx] = __fadd_rn(state, __fmul_rn(a, vel));
}

__global__ void combine_kernel(const float* __restrict__ v0, const float* __restrict__ v1,
                               const float* __restrict__ v2, float w0, float w1, float w2, int count, std::size_t n,
                               float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float acc = __fmul_rn(w0, v0[idx]);
  if (count > 1) acc = __fadd_rn(acc, __fmul_rn(w1, v1[idx]));
  if (count > 2) acc = __fadd_rn(acc, __fmul_rn(w2, v2[idx]));
  out[idx] = acc;
}

}  // namespace

void add_bias(float* y, int ld, int rows, int cols, const float* bias, cudaStream_t stream) {
  require(y && bias && cols > 0 && ld >= cols, "add_bias needs y, bias and ld >= cols > 0");
  if (rows <= 0) return;
  add_bias_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(y, ld, rows, cols, bias);
  launched();
}

void add(float* y, const float* x, std::size_t n, cudaStream_t stream) {
  require(y && x && y != x, "add needs distinct y and x");
  if (n == 0) return;
  add_kernel<<<blocks_for(n), k_threads, 0, stream>>>(y, x, n);
  launched();
}

void silu(float* x, int n, cudaStream_t stream) {
  require(x != nullptr, "silu needs x");
  if (n <= 0) return;
  silu_kernel<<<blocks_for(std::size_t(n)), k_threads, 0, stream>>>(x, n);
  launched();
}

void timestep(float t, const float* freqs, int half, float* out, cudaStream_t stream) {
  require(freqs && out && half > 0, "timestep needs freqs, out and half > 0");
  timestep_kernel<<<blocks_for(std::size_t(half)), k_threads, 0, stream>>>(t, freqs, half, out);
  launched();
}

void refine(const Query& q, int rows, const float* key, const float* value, int keys, float gain, float* y, int ld_y,
            cudaStream_t stream) {
  require(q.base && key && value && y, "refine needs q, key, value and y");
  require(q.heads > 0 && q.width > 0 && q.width <= k_max_width, "refine head width outside (0, 256]");
  require(keys > 0 && keys <= k_max_keys, "refine keys outside (0, 64]");
  require(ld_y >= q.heads * q.width, "refine output narrower than heads * width");
  if (rows <= 0) return;
  const float scale = float(1.0 / std::sqrt(double(q.width)));
  refine_kernel<<<unsigned(rows) * unsigned(q.heads), k_max_width, 0, stream>>>(q, key, value, keys, scale, gain, y,
                                                                                ld_y);
  launched();
}

void select(const Select& v, float a, float b, float* out, cudaStream_t stream) {
  require(v.x0 && v.eps && v.source && out && v.cols > 0, "select needs x0, eps, source, out and cols > 0");
  require(v.locked == 0 || (v.reference && v.noise), "select needs reference and noise for locked rows");
  require(0 <= v.locked && v.locked <= v.frames && v.frames <= v.rows, "select needs locked <= frames <= rows");
  if (v.rows <= 0) return;
  select_kernel<<<blocks_for(std::size_t(v.rows) * v.cols), k_threads, 0, stream>>>(v, a, b, out);
  launched();
}

void advance(const float* x0, const float* eps, const float* v, float a, float b, std::size_t n, float* x0_out,
             float* eps_out, cudaStream_t stream) {
  require(x0 && eps && v && x0_out && eps_out, "advance needs x0, eps, v and outputs");
  if (n == 0) return;
  advance_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x0, eps, v, a, b, n, x0_out, eps_out);
  launched();
}

void combine(const float* v0, const float* v1, const float* v2, float w0, float w1, float w2, int count, std::size_t n,
             float* out, cudaStream_t stream) {
  require(count >= 1 && count <= 3 && v0 && out, "combine needs 1 to 3 terms and an output");
  require((count < 2 || v1) && (count < 3 || v2), "combine term missing");
  if (n == 0) return;
  combine_kernel<<<blocks_for(n), k_threads, 0, stream>>>(v0, v1, v2, w0, w1, w2, count, n, out);
  launched();
}

}  // namespace h3::acemusic::dit
