#include "models/songgen/ops.h"

#include "core/check.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::songgen::ops {

namespace {

constexpr int k_threads = 256;
constexpr int k_attn_threads = 128;
constexpr int k_max_head_dim = 256;

void launched() { CUDA_CHECK(cudaGetLastError()); }

unsigned blocks_for(std::size_t n) { return unsigned((n + k_threads - 1) / k_threads); }

template <int Threads>
__device__ __forceinline__ float block_sum(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < Threads / 32 ? red[lane] : 0.0f;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float total = red[0];
  __syncthreads();
  return total;
}

template <int Threads>
__device__ __forceinline__ float block_max(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) red[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < Threads / 32 ? red[lane] : -INFINITY;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float total = red[0];
  __syncthreads();
  return total;
}

__global__ void rms_norm_kernel(const float* x, const float* __restrict__ w, int cols, float eps, float* y) {
  __shared__ float red[k_threads / 32];
  const float* xr = x + std::size_t(blockIdx.x) * cols;
  float* yr = y + std::size_t(blockIdx.x) * cols;
  float ss = 0.0f;
  for (int c = threadIdx.x; c < cols; c += k_threads) ss += xr[c] * xr[c];
  const float inv = rsqrtf(block_sum<k_threads>(ss, red) / float(cols) + eps);
  for (int c = threadIdx.x; c < cols; c += k_threads) yr[c] = w[c] * (xr[c] * inv);
}

__global__ void rope_kernel(float* x, int ld, int rows, int heads, int head_dim, int pos0,
                            const float* __restrict__ inv_freq) {
  const int half = head_dim / 2;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * heads * half) return;
  const int i = int(idx % half);
  const int h = int((idx / half) % heads);
  const int r = int(idx / (std::size_t(half) * heads));
  float* p = x + std::size_t(r) * ld + std::size_t(h) * head_dim;
  const float angle = float(pos0 + r) * inv_freq[i];
  const float c = cosf(angle), s = sinf(angle);
  const float a = p[i], b = p[i + half];
  p[i] = a * c - b * s;
  p[i + half] = b * c + a * s;
}

__global__ void attend_kernel(Attention a, float scale) {
  extern __shared__ float scores[];
  __shared__ float q[k_max_head_dim];
  __shared__ float red[k_attn_threads / 32];
  const int r = blockIdx.x, h = blockIdx.y;
  const int kvh = h / (a.heads / a.kv_heads);
  const int kv_ld = a.kv_heads * a.head_dim;
  const int limit = a.causal ? min(a.context, a.pos0 + r + 1) : a.context;
  for (int d = threadIdx.x; d < a.head_dim; d += k_attn_threads)
    q[d] = a.q[std::size_t(r) * a.ld_q + std::size_t(h) * a.head_dim + d];
  __syncthreads();
  float local_max = -INFINITY;
  for (int j = threadIdx.x; j < limit; j += k_attn_threads) {
    const float* k = a.keys + std::size_t(j) * kv_ld + std::size_t(kvh) * a.head_dim;
    float s = 0.0f;
    for (int d = 0; d < a.head_dim; ++d) s += q[d] * k[d];
    s = s * scale + (a.key_bias ? a.key_bias[j] : 0.0f);
    scores[j] = s;
    local_max = fmaxf(local_max, s);
  }
  const float m = block_max<k_attn_threads>(local_max, red);
  float local_sum = 0.0f;
  for (int j = threadIdx.x; j < limit; j += k_attn_threads) {
    const float e = m == -INFINITY ? 0.0f : expf(scores[j] - m);
    scores[j] = e;
    local_sum += e;
  }
  const float total = block_sum<k_attn_threads>(local_sum, red);
  const float inv = total > 0.0f ? 1.0f / total : 0.0f;
  for (int d = threadIdx.x; d < a.head_dim; d += k_attn_threads) {
    const float* v = a.values + std::size_t(kvh) * a.head_dim + d;
    float acc = 0.0f;
    for (int j = 0; j < limit; ++j) acc += scores[j] * v[std::size_t(j) * kv_ld];
    a.out[std::size_t(r) * a.heads * a.head_dim + std::size_t(h) * a.head_dim + d] = acc * inv;
  }
}

__global__ void silu_mul_kernel(const float* __restrict__ gu, int rows, int cols, float* __restrict__ y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const std::size_t r = idx / cols, c = idx % cols;
  const float g = gu[r * 2 * cols + c], u = gu[r * 2 * cols + cols + c];
  y[idx] = (g / (1.0f + expf(-g))) * u;
}

__global__ void bias_act_kernel(float* y, const float* __restrict__ bias, int rows, int cols, bool gelu) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  float v = y[idx] + (bias ? bias[idx % cols] : 0.0f);
  if (gelu) v = 0.5f * v * (1.0f + erff(v * 0.70710678118654752f));
  y[idx] = v;
}

__global__ void embed_kernel(const float* __restrict__ table, int table_rows, int cols,
                             const std::int32_t* __restrict__ ids, int rows, bool accumulate, float* out, int* bad) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const int r = int(idx / cols), c = int(idx % cols);
  const int id = ids[r];
  const bool ok = id >= 0 && id < table_rows;
  if (!ok && bad && c == 0) atomicExch(bad, 1);
  const float v = ok ? table[std::size_t(id) * cols + c] : 0.0f;
  out[idx] = accumulate ? out[idx] + v : v;
}

__global__ void gather_codes_kernel(const float* __restrict__ tables, int n_q, int table_rows, int dim,
                                    const std::int32_t* __restrict__ codes, int frames, float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(frames) * dim) return;
  const int t = int(idx / dim), c = int(idx % dim);
  float acc = 0.0f;
  for (int q = 0; q < n_q; ++q) {
    const int id = codes[std::size_t(q) * frames + t];
    if (id >= 0 && id < table_rows) acc += tables[(std::size_t(q) * table_rows + id) * dim + c];
  }
  out[idx] = acc;
}

__global__ void ada_layer_norm_kernel(AdaNorm n) {
  __shared__ float red[k_threads / 32];
  const float* xr = n.x + std::size_t(blockIdx.x) * n.cols;
  float* yr = n.y + std::size_t(blockIdx.x) * n.cols;
  float s = 0.0f;
  for (int c = threadIdx.x; c < n.cols; c += k_threads) s += xr[c];
  const float mean = block_sum<k_threads>(s, red) / float(n.cols);
  float ss = 0.0f;
  for (int c = threadIdx.x; c < n.cols; c += k_threads) {
    const float e = xr[c] - mean;
    ss += e * e;
  }
  const float inv = rsqrtf(block_sum<k_threads>(ss, red) / float(n.cols) + n.eps);
  for (int c = threadIdx.x; c < n.cols; c += k_threads) {
    float v = (xr[c] - mean) * inv * n.w[c] + n.b[c];
    if (n.scale_a) v = v * (1.0f + (n.scale_a[c] + n.scale_b[c])) + (n.shift_a[c] + n.shift_b[c]);
    yr[c] = v;
  }
}

__global__ void rope_pairs_kernel(float* x, int ld, int rows, int heads, int head_dim, int pos0,
                                  const float* __restrict__ freq) {
  const int half = head_dim / 2;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * heads * half) return;
  const int i = int(idx % half);
  const int h = int((idx / half) % heads);
  const int r = int(idx / (std::size_t(half) * heads));
  float* p = x + std::size_t(r) * ld + std::size_t(h) * head_dim + 2 * i;
  const float angle = float(pos0 + r) * freq[i];
  const float c = cosf(angle), s = sinf(angle);
  const float a = p[0], b = p[1];
  p[0] = a * c - b * s;
  p[1] = a * s + b * c;
}

__global__ void add_positions_kernel(float* h, const float* __restrict__ x, const float* __restrict__ table, int rows,
                                     int period, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const std::size_t r = idx / cols, c = idx % cols;
  h[idx] = x[idx] + table[(r % std::size_t(period)) * cols + c];
}

__global__ void bias_silu_kernel(float* y, const float* __restrict__ bias, int rows, int cols, float* silu_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const float v = y[idx] + bias[idx % cols];
  y[idx] = v;
  silu_out[idx] = v / (1.0f + expf(-v));
}

__global__ void bias_gelu_tanh_kernel(float* y, const float* __restrict__ bias, int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const float v = y[idx] + bias[idx % cols];
  y[idx] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v * v * v)));
}

__global__ void gated_residual_kernel(float* h, const float* __restrict__ y, const float* __restrict__ bias,
                                      const float* __restrict__ gate_a, const float* __restrict__ gate_b, int rows,
                                      int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const std::size_t c = idx % cols;
  h[idx] = (y[idx] + bias[c]) * (gate_a[c] + gate_b[c]) + h[idx];
}

__global__ void euler_cfg_kernel(float* x, const float* __restrict__ v, int ld, int frames, int channels, int batches,
                                 float guidance, float dt) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(frames) * channels) return;
  const std::size_t t = idx / channels, c = idx % channels;
  float vel = v[t * ld + c];
  if (batches == 2) {
    const float vc = v[(std::size_t(frames) + t) * ld + c];
    vel = vel + guidance * (vc - vel);
  }
  x[idx] = x[idx] + dt * vel;
}

__global__ void incontext_mix_kernel(float* x, const float* __restrict__ noise, const float* __restrict__ target,
                                     int frames, int channels, float t_now, float sigma_min) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(frames) * channels) return;
  x[idx] = (1.0f - (1.0f - sigma_min) * t_now) * noise[idx] + t_now * target[idx];
}

__device__ __forceinline__ float widen_one(std::uint32_t bits16, bool half) {
  return half ? __half2float(__ushort_as_half(static_cast<unsigned short>(bits16))) : __uint_as_float(bits16 << 16);
}

__global__ void widen_kernel(const std::uint16_t* __restrict__ x, std::size_t n, bool half, float* __restrict__ y) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride)
    y[i] = widen_one(x[i], half);
}

// One warp per output column: lanes stride the row in weight pairs (one 32-bit load = two 16-bit weights, 128 bytes
// per warp step), every input row accumulates in a register, then a warp reduction.
__global__ void gemv16_kernel(const std::uint32_t* __restrict__ w, bool half, const float* __restrict__ x, int rows,
                              int out, int in, float* __restrict__ y, float beta) {
  const int col = int((std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  if (col >= out) return;  // the whole warp shares col
  const int pairs = in / 2;
  const std::uint32_t* row = w + std::size_t(col) * pairs;
  float acc[k_gemv16_rows] = {};
  for (int p = lane; p < pairs; p += 32) {
    const std::uint32_t bits = row[p];
    const float w0 = widen_one(bits & 0xffffu, half), w1 = widen_one(bits >> 16, half);
#pragma unroll
    for (int r = 0; r < k_gemv16_rows; ++r) {
      if (r < rows) {
        const float2 xv = reinterpret_cast<const float2*>(x + std::size_t(r) * in)[p];
        acc[r] = fmaf(w1, xv.y, fmaf(w0, xv.x, acc[r]));
      }
    }
  }
#pragma unroll
  for (int r = 0; r < k_gemv16_rows; ++r) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
  }
  if (lane != 0) return;
  for (int r = 0; r < rows; ++r) {
    float* dst = y + std::size_t(r) * out + col;
    *dst = beta == 0.0f ? acc[r] : fmaf(beta, *dst, acc[r]);
  }
}

void require(bool ok, const char* what) {
  if (!ok) throw std::runtime_error(std::string("songgen ops: ") + what);
}

bool aligned(const void* p, std::uintptr_t bytes) { return (reinterpret_cast<std::uintptr_t>(p) & (bytes - 1)) == 0; }

}  // namespace

void widen(const std::uint16_t* x, std::size_t n, bool half, float* y, cudaStream_t stream) {
  require(x && y, "widen: null pointer");
  if (n == 0) return;
  const unsigned blocks = unsigned(std::min<std::size_t>(blocks_for(n), 4096));
  widen_kernel<<<blocks, k_threads, 0, stream>>>(x, n, half, y);
  launched();
}

void gemv16(const std::uint16_t* w, bool half, const float* x, int rows, int out, int in, float* y, float beta,
            cudaStream_t stream) {
  require(w && x && y && rows > 0 && rows <= k_gemv16_rows && out > 0 && in > 0, "gemv16: bad arguments");
  require(in % 2 == 0 && aligned(w, 4) && aligned(x, 8), "gemv16: needs an even width, 4-byte w and 8-byte x");
  const std::size_t threads = std::size_t(out) * 32;
  gemv16_kernel<<<blocks_for(threads), k_threads, 0, stream>>>(reinterpret_cast<const std::uint32_t*>(w), half, x,
                                                               rows, out, in, y, beta);
  launched();
}

void rms_norm(const float* x, const float* w, int rows, int cols, float eps, float* y, cudaStream_t stream) {
  require(x && w && y && rows > 0 && cols > 0, "rms_norm: bad arguments");
  rms_norm_kernel<<<rows, k_threads, 0, stream>>>(x, w, cols, eps, y);
  launched();
}

void rope(float* x, int ld, int rows, int heads, int head_dim, int pos0, const float* inv_freq, cudaStream_t stream) {
  require(x && inv_freq && rows > 0 && heads > 0 && head_dim % 2 == 0 && pos0 >= 0, "rope: bad arguments");
  const std::size_t n = std::size_t(rows) * heads * (head_dim / 2);
  rope_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, ld, rows, heads, head_dim, pos0, inv_freq);
  launched();
}

void attend(const Attention& a, cudaStream_t stream) {
  require(a.q && a.keys && a.values && a.out, "attend: null pointer");
  require(a.rows > 0 && a.context > 0 && a.context <= k_max_context, "attend: context outside (0, k_max_context]");
  require(a.heads > 0 && a.kv_heads > 0 && a.heads % a.kv_heads == 0, "attend: heads must be a multiple of kv_heads");
  require(a.head_dim > 0 && a.head_dim <= k_max_head_dim, "attend: head_dim outside (0, 256]");
  require(!a.causal || a.pos0 + a.rows <= a.context, "attend: causal rows past the context");
  const std::size_t smem = std::size_t(a.context) * sizeof(float);
  static const bool large_smem = [] {
    return cudaFuncSetAttribute(attend_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                int(k_max_context * sizeof(float))) == cudaSuccess;
  }();
  require(large_smem || smem + 2048u <= 48u * 1024u, "attend: context needs > 48 KiB shared memory on this device");
  const dim3 grid(unsigned(a.rows), unsigned(a.heads));
  attend_kernel<<<grid, k_attn_threads, smem, stream>>>(a, float(1.0 / std::sqrt(double(a.head_dim))));
  launched();
}

void silu_mul(const float* gu, int rows, int cols, float* y, cudaStream_t stream) {
  require(gu && y && rows > 0 && cols > 0, "silu_mul: bad arguments");
  silu_mul_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(gu, rows, cols, y);
  launched();
}

void bias_act(float* y, const float* bias, int rows, int cols, bool gelu, cudaStream_t stream) {
  require(y && rows > 0 && cols > 0, "bias_act: bad arguments");
  bias_act_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(y, bias, rows, cols, gelu);
  launched();
}

void embed(const float* table, int table_rows, int cols, const std::int32_t* ids, int rows, bool accumulate,
           float* out, int* bad, cudaStream_t stream) {
  require(table && ids && out && table_rows > 0 && cols > 0 && rows > 0, "embed: bad arguments");
  embed_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(table, table_rows, cols, ids, rows,
                                                                               accumulate, out, bad);
  launched();
}

void ada_layer_norm(const AdaNorm& n, cudaStream_t stream) {
  require(n.x && n.w && n.b && n.y && n.rows > 0 && n.cols > 0, "ada_layer_norm: bad arguments");
  require(!n.scale_a == !n.shift_a && (!n.scale_a || (n.scale_b && n.shift_b)), "ada_layer_norm: partial modulation");
  ada_layer_norm_kernel<<<n.rows, k_threads, 0, stream>>>(n);
  launched();
}

void rope_pairs(float* x, int ld, int rows, int heads, int head_dim, int pos0, const float* freq, cudaStream_t stream) {
  require(x && freq && rows > 0 && heads > 0 && head_dim % 2 == 0 && pos0 >= 0, "rope_pairs: bad arguments");
  const std::size_t n = std::size_t(rows) * heads * (head_dim / 2);
  rope_pairs_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, ld, rows, heads, head_dim, pos0, freq);
  launched();
}

void add_positions(float* h, const float* x, const float* table, int rows, int period, int cols, cudaStream_t stream) {
  require(h && x && table && rows > 0 && period > 0 && cols > 0, "add_positions: bad arguments");
  add_positions_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(h, x, table, rows, period, cols);
  launched();
}

void bias_silu(float* y, const float* bias, int rows, int cols, float* silu_out, cudaStream_t stream) {
  require(y && bias && silu_out && rows > 0 && cols > 0, "bias_silu: bad arguments");
  bias_silu_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(y, bias, rows, cols, silu_out);
  launched();
}

void bias_gelu_tanh(float* y, const float* bias, int rows, int cols, cudaStream_t stream) {
  require(y && bias && rows > 0 && cols > 0, "bias_gelu_tanh: bad arguments");
  bias_gelu_tanh_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(y, bias, rows, cols);
  launched();
}

void gated_residual(float* h, const float* y, const float* bias, const float* gate_a, const float* gate_b, int rows,
                    int cols, cudaStream_t stream) {
  require(h && y && bias && gate_a && gate_b && rows > 0 && cols > 0, "gated_residual: bad arguments");
  gated_residual_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(h, y, bias, gate_a, gate_b,
                                                                                         rows, cols);
  launched();
}

void euler_cfg(float* x, const float* v, int ld, int frames, int channels, int batches, float guidance, float dt,
               cudaStream_t stream) {
  require(x && v && frames > 0 && channels > 0 && (batches == 1 || batches == 2), "euler_cfg: bad arguments");
  euler_cfg_kernel<<<blocks_for(std::size_t(frames) * channels), k_threads, 0, stream>>>(x, v, ld, frames, channels,
                                                                                          batches, guidance, dt);
  launched();
}

void incontext_mix(float* x, const float* noise, const float* target, int frames, int channels, float t_now,
                   float sigma_min, cudaStream_t stream) {
  require(x && noise && target && frames > 0 && channels > 0, "incontext_mix: bad arguments");
  incontext_mix_kernel<<<blocks_for(std::size_t(frames) * channels), k_threads, 0, stream>>>(
      x, noise, target, frames, channels, t_now, sigma_min);
  launched();
}

void gather_codes(const float* tables, int n_q, int table_rows, int dim, const std::int32_t* codes, int frames,
                  float* out, cudaStream_t stream) {
  require(tables && codes && out && n_q > 0 && table_rows > 0 && dim > 0 && frames > 0, "gather_codes: bad arguments");
  gather_codes_kernel<<<blocks_for(std::size_t(frames) * dim), k_threads, 0, stream>>>(tables, n_q, table_rows, dim,
                                                                                      codes, frames, out);
  launched();
}

}  // namespace h3::songgen::ops
