#include "models/qwen35/ops.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::qwen35::ops {

namespace {

constexpr int k_threads = 256;
constexpr int k_scan_warps = 4;
constexpr float k_softplus_threshold = 20.0f;

__device__ __forceinline__ float* row_at(const Rows& x, int r) {
  return x.base + std::size_t(r / x.groups) * x.ld + std::size_t(r % x.groups) * x.stride;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ float softplus(float x) { return x > k_softplus_threshold ? x : log1pf(expf(x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  return v;
}

// blockDim.x must be a multiple of 32 and at most 1024.
template <bool is_max>
__device__ float block_reduce(float v) {
  __shared__ float part[32];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  v = is_max ? warp_max(v) : warp_sum(v);
  __syncthreads();
  if (lane == 0) part[warp] = v;
  __syncthreads();
  if (warp == 0) {
    v = lane < warps ? part[lane] : (is_max ? -INFINITY : 0.0f);
    v = is_max ? warp_max(v) : warp_sum(v);
    if (lane == 0) part[0] = v;
  }
  __syncthreads();
  return part[0];
}

int row_threads(int cols) { return cols >= 1024 ? 256 : 128; }

unsigned blocks_for(std::size_t n) { return unsigned((n + k_threads - 1) / k_threads); }

void launched() { CUDA_CHECK(cudaGetLastError()); }

__global__ void rms_norm_kernel(Rows x, Rows y, const float* __restrict__ w, bool unit_offset, int cols, float eps) {
  const float* in = row_at(x, blockIdx.x);
  float* out = row_at(y, blockIdx.x);
  float sq = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) sq += in[i] * in[i];
  const float inv = 1.0f / sqrtf(block_reduce<false>(sq) / float(cols) + eps);
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    const float scale = unit_offset ? 1.0f + w[i] : w[i];
    out[i] = in[i] * inv * scale;
  }
}

__global__ void gated_norm_kernel(Rows core, Rows z, const float* __restrict__ w, int cols, float eps) {
  float* c = row_at(core, blockIdx.x);
  const float* gate = row_at(z, blockIdx.x);
  float sq = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) sq += c[i] * c[i];
  const float inv = 1.0f / sqrtf(block_reduce<false>(sq) / float(cols) + eps);
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    const float zi = gate[i];
    c[i] = (w[i] * (c[i] * inv)) * (zi * sigmoid(zi));
  }
}

__global__ void l2_norm_kernel(Rows x, int cols, float eps, float scale) {
  float* p = row_at(x, blockIdx.x);
  float sq = 0.0f;
  for (int i = threadIdx.x; i < cols; i += blockDim.x) sq += p[i] * p[i];
  const float inv = 1.0f / sqrtf(block_reduce<false>(sq) + eps);
  for (int i = threadIdx.x; i < cols; i += blockDim.x) p[i] = (p[i] * inv) * scale;
}

__global__ void conv_silu_kernel(const float* __restrict__ x, int ld_x, int rows, int channels,
                                 const float* __restrict__ w, int kernel, const float* __restrict__ history,
                                 bool reverse, float* __restrict__ y, int ld_y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * channels) return;
  const int t = int(idx / channels), c = int(idx % channels);
  const int tail = kernel - 1;
  float acc = 0.0f;
  for (int i = 0; i < kernel; ++i) {
    const int s = reverse ? t + tail - i : t - tail + i;
    float v = 0.0f;
    if (s >= 0 && s < rows) v = x[std::size_t(s) * ld_x + c];
    else if (s < 0 && history) v = history[std::size_t(c) * tail + tail + s];
    acc += w[std::size_t(c) * kernel + i] * v;
  }
  y[std::size_t(t) * ld_y + c] = acc * sigmoid(acc);
}

__global__ void conv_push_kernel(const float* __restrict__ x, int ld_x, int rows, int channels, int kernel,
                                 float* __restrict__ history) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const int tail = kernel - 1;
  float* h = history + std::size_t(c) * tail;
  for (int j = 0; j < tail; ++j) {
    const int s = rows - tail + j;
    h[j] = s >= 0 ? x[std::size_t(s) * ld_x + c] : h[j + rows];
  }
}

__global__ void gates_kernel(const float* __restrict__ proj, int ld, int col_a, int col_b, int rows, int heads,
                             const float* __restrict__ a_log, const float* __restrict__ dt_bias, float* __restrict__ g,
                             float* __restrict__ beta) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * heads) return;
  const int t = idx / heads, h = idx % heads;
  const float* row = proj + std::size_t(t) * ld;
  g[idx] = -expf(a_log[h]) * softplus(row[col_a + h] + dt_bias[h]);
  beta[idx] = sigmoid(row[col_b + h]);
}

template <int lanes_k>
struct Step {
  float k[lanes_k], q[lanes_k];
  float decay, beta, v;
};

template <int lanes_k>
__device__ __forceinline__ void load_step(const Scan& s, int t, int hv, int hk, int j, int lane, Step<lanes_k>& st) {
  const int key_width = s.k_heads * s.k_dim;
  const float* row = s.qkv + std::size_t(t) * s.ld;
#pragma unroll
  for (int r = 0; r < lanes_k; ++r) {
    st.q[r] = row[hk * s.k_dim + lane + 32 * r];
    st.k[r] = row[key_width + hk * s.k_dim + lane + 32 * r];
  }
  st.v = row[2 * key_width + hv * s.v_dim + j];
  st.decay = expf(s.g[std::size_t(t) * s.v_heads + hv]);
  st.beta = s.beta[std::size_t(t) * s.v_heads + hv];
}

// One warp owns value column j of head hv: lane holds S[lane + 32 r, j]; columns never interact.
template <int lanes_k>
__global__ void delta_scan_kernel(Scan s) {
  const int lane = threadIdx.x & 31;
  const int j = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int hv = blockIdx.y;
  if (j >= s.v_dim) return;
  const int hk = hv / (s.v_heads / s.k_heads);
  float* state = s.state ? s.state + std::size_t(hv) * s.k_dim * s.v_dim + j : nullptr;
  float st[lanes_k];
#pragma unroll
  for (int r = 0; r < lanes_k; ++r) st[r] = state ? state[std::size_t(lane + 32 * r) * s.v_dim] : 0.0f;

  const int out_ld = s.v_heads * s.v_dim;
  Step<lanes_k> cur{}, next{};
  if (s.rows > 0) load_step(s, s.reverse ? s.rows - 1 : 0, hv, hk, j, lane, cur);
  for (int step = 0; step < s.rows; ++step) {
    const int t = s.reverse ? s.rows - 1 - step : step;
    if (step + 1 < s.rows) load_step(s, s.reverse ? t - 1 : t + 1, hv, hk, j, lane, next);
    float mem = 0.0f;
#pragma unroll
    for (int r = 0; r < lanes_k; ++r) {
      st[r] *= cur.decay;
      mem += st[r] * cur.k[r];
    }
    const float delta = (cur.v - warp_sum(mem)) * cur.beta;
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < lanes_k; ++r) {
      st[r] += cur.k[r] * delta;
      o += st[r] * cur.q[r];
    }
    o = warp_sum(o);
    if (lane == 0) s.out[std::size_t(t) * out_ld + hv * s.v_dim + j] = o;
    cur = next;
  }
  if (state) {
#pragma unroll
    for (int r = 0; r < lanes_k; ++r) state[std::size_t(lane + 32 * r) * s.v_dim] = st[r];
  }
}

__global__ void rope_kernel(Rows x, int rows, int half, int pos0, const float* __restrict__ inv_freq) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * half) return;
  const int r = idx / half, i = idx % half;
  float* p = row_at(x, r);
  const float angle = float(pos0 + r / x.groups) * inv_freq[i];
  const float c = cosf(angle), sn = sinf(angle);
  const float x1 = p[i], x2 = p[i + half];
  p[i] = x1 * c - x2 * sn;
  p[i + half] = x2 * c + x1 * sn;
}

__global__ void softmax_kernel(float* s, int ld, int cols, bool causal, int pos0) {
  float* row = s + std::size_t(blockIdx.x) * ld;
  const int limit = causal ? min(cols, pos0 + int(blockIdx.x) + 1) : cols;
  float m = -INFINITY;
  for (int i = threadIdx.x; i < limit; i += blockDim.x) m = fmaxf(m, row[i]);
  m = block_reduce<true>(m);
  float sum = 0.0f;
  for (int i = threadIdx.x; i < limit; i += blockDim.x) {
    const float e = expf(row[i] - m);
    row[i] = e;
    sum += e;
  }
  const float inv = 1.0f / block_reduce<false>(sum);
  for (int i = threadIdx.x; i < cols; i += blockDim.x) row[i] = i < limit ? row[i] * inv : 0.0f;
}

__global__ void sigmoid_gate_kernel(float* y, int rows, int heads, int dim, const float* __restrict__ proj, int ld) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int width = heads * dim;
  if (idx >= std::size_t(rows) * width) return;
  const int t = int(idx / width), c = int(idx % width), h = c / dim, d = c % dim;
  y[idx] *= sigmoid(proj[std::size_t(t) * ld + std::size_t(h) * 2 * dim + dim + d]);
}

__global__ void silu_mul_kernel(const float* __restrict__ gu, int rows, int cols, float* __restrict__ y) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  const std::size_t t = idx / cols, i = idx % cols;
  const float g = gu[t * 2 * cols + i];
  y[idx] = (g * sigmoid(g)) * gu[t * 2 * cols + cols + i];
}

__global__ void scale_cols_kernel(float* y, int rows, int cols, const float* __restrict__ scale) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * cols) return;
  y[idx] *= scale[idx % cols];
}

__global__ void inject_kernel(const float* state, const float* __restrict__ decay,
                              const float* __restrict__ write, int cols, bool ortho, float eps, float* out) {
  const std::size_t base = std::size_t(blockIdx.x) * cols;
  float coefficient = 0.0f;
  if (ortho) {
    float dot = 0.0f, norm = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
      const float r = state[base + i] * decay[i], a = write[base + i];
      dot += r * a;
      norm += a * a;
    }
    dot = block_reduce<false>(dot);
    coefficient = dot / (block_reduce<false>(norm) + eps);
  }
  for (int i = threadIdx.x; i < cols; i += blockDim.x) {
    const float a = write[base + i];
    out[base + i] = (state[base + i] * decay[i] - coefficient * a) + a;
  }
}

__global__ void widen_kernel(const uint2* __restrict__ x, std::size_t quads, float4* __restrict__ y) {
  const std::size_t stride = std::size_t(gridDim.x) * blockDim.x;
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < quads; i += stride) {
    const uint2 v = x[i];
    y[i] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16),
                       __uint_as_float(v.y & 0xffff0000u));
  }
}

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("qwen35::ops: ") + what);
}

}  // namespace

void widen(const std::uint16_t* x, std::size_t n, float* y, cudaStream_t stream) {
  require(x && y && n % 4 == 0, "widen needs x, y and n a multiple of 4");
  require(reinterpret_cast<std::uintptr_t>(x) % 8 == 0 && reinterpret_cast<std::uintptr_t>(y) % 16 == 0,
          "widen needs 8-byte aligned x and 16-byte aligned y");
  if (n == 0) return;
  const std::size_t quads = n / 4;
  const unsigned blocks = unsigned(std::min<std::size_t>(blocks_for(quads), 4096));
  widen_kernel<<<blocks, k_threads, 0, stream>>>(reinterpret_cast<const uint2*>(x), quads, reinterpret_cast<float4*>(y));
  launched();
}

void rms_norm(Rows x, Rows y, const float* w, bool unit_offset, int rows, int cols, float eps, cudaStream_t stream) {
  require(x.base && y.base && w && cols > 0 && rows >= 0, "rms_norm needs x, y, w and cols > 0");
  if (rows == 0) return;
  rms_norm_kernel<<<rows, row_threads(cols), 0, stream>>>(x, y, w, unit_offset, cols, eps);
  launched();
}

void gated_norm(Rows core, Rows z, const float* w, int rows, int cols, float eps, cudaStream_t stream) {
  require(core.base && z.base && w && cols > 0 && rows >= 0, "gated_norm needs core, z, w and cols > 0");
  if (rows == 0) return;
  gated_norm_kernel<<<rows, row_threads(cols), 0, stream>>>(core, z, w, cols, eps);
  launched();
}

void l2_norm(Rows x, int rows, int cols, float eps, float scale, cudaStream_t stream) {
  require(x.base && cols > 0 && rows >= 0, "l2_norm needs x and cols > 0");
  if (rows == 0) return;
  l2_norm_kernel<<<rows, row_threads(cols), 0, stream>>>(x, cols, eps, scale);
  launched();
}

void conv_silu(const float* x, int ld_x, int rows, int channels, const float* w, int kernel, const float* history,
               bool reverse, float* y, int ld_y, cudaStream_t stream) {
  require(x && w && y && x != y && kernel >= 1 && channels > 0, "conv_silu needs distinct x, y, w and kernel >= 1");
  require(!(reverse && history), "conv_silu: a reverse scan takes no history");
  if (rows <= 0) return;
  conv_silu_kernel<<<blocks_for(std::size_t(rows) * channels), k_threads, 0, stream>>>(x, ld_x, rows, channels, w,
                                                                                      kernel, history, reverse, y, ld_y);
  launched();
}

void conv_push(const float* x, int ld_x, int rows, int channels, int kernel, float* history, cudaStream_t stream) {
  require(x && history && kernel >= 1 && channels > 0, "conv_push needs x, history and kernel >= 1");
  if (rows <= 0 || kernel == 1) return;
  conv_push_kernel<<<blocks_for(channels), k_threads, 0, stream>>>(x, ld_x, rows, channels, kernel, history);
  launched();
}

void gates(const float* proj, int ld, int col_a, int col_b, int rows, int heads, const float* a_log,
           const float* dt_bias, float* g, float* beta, cudaStream_t stream) {
  require(proj && a_log && dt_bias && g && beta && heads > 0, "gates needs proj, a_log, dt_bias, g, beta");
  if (rows <= 0) return;
  gates_kernel<<<blocks_for(std::size_t(rows) * heads), k_threads, 0, stream>>>(proj, ld, col_a, col_b, rows, heads,
                                                                               a_log, dt_bias, g, beta);
  launched();
}

void delta_scan(const Scan& s, cudaStream_t stream) {
  require(s.qkv && s.g && s.beta && s.out, "delta_scan needs qkv, g, beta, out");
  require(s.k_heads > 0 && s.v_heads % s.k_heads == 0, "delta_scan: v_heads must be a multiple of k_heads");
  require(s.v_dim > 0 && s.rows >= 0, "delta_scan: v_dim > 0");
  if (s.rows == 0 && !s.state) return;
  const dim3 grid((s.v_dim + k_scan_warps - 1) / k_scan_warps, s.v_heads);
  const int threads = 32 * k_scan_warps;
  switch (s.k_dim) {
    case 64: delta_scan_kernel<2><<<grid, threads, 0, stream>>>(s); break;
    case 128: delta_scan_kernel<4><<<grid, threads, 0, stream>>>(s); break;
    case 256: delta_scan_kernel<8><<<grid, threads, 0, stream>>>(s); break;
    default: throw std::invalid_argument("qwen35::ops: delta_scan supports k_dim 64, 128, 256");
  }
  launched();
}

void rope(Rows x, int rows, int rotary_dim, int pos0, const float* inv_freq, cudaStream_t stream) {
  require(x.base && inv_freq && rotary_dim > 0 && rotary_dim % 2 == 0, "rope needs x, inv_freq, even rotary_dim");
  if (rows <= 0) return;
  const int half = rotary_dim / 2;
  rope_kernel<<<blocks_for(std::size_t(rows) * half), k_threads, 0, stream>>>(x, rows, half, pos0, inv_freq);
  launched();
}

void softmax(float* s, int ld, int rows, int cols, bool causal, int pos0, cudaStream_t stream) {
  require(s && cols > 0 && ld >= cols, "softmax needs s and 0 < cols <= ld");
  if (rows <= 0) return;
  softmax_kernel<<<rows, row_threads(cols), 0, stream>>>(s, ld, cols, causal, pos0);
  launched();
}

void sigmoid_gate(float* y, int rows, int heads, int dim, const float* proj, int ld, cudaStream_t stream) {
  require(y && proj && heads > 0 && dim > 0, "sigmoid_gate needs y, proj, heads, dim");
  if (rows <= 0) return;
  sigmoid_gate_kernel<<<blocks_for(std::size_t(rows) * heads * dim), k_threads, 0, stream>>>(y, rows, heads, dim, proj,
                                                                                            ld);
  launched();
}

void silu_mul(const float* gu, int rows, int cols, float* y, cudaStream_t stream) {
  require(gu && y && gu != y && cols > 0, "silu_mul needs distinct gu, y and cols > 0");
  if (rows <= 0) return;
  silu_mul_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(gu, rows, cols, y);
  launched();
}

void scale_cols(float* y, int rows, int cols, const float* scale, cudaStream_t stream) {
  require(y && scale && cols > 0, "scale_cols needs y, scale and cols > 0");
  if (rows <= 0) return;
  scale_cols_kernel<<<blocks_for(std::size_t(rows) * cols), k_threads, 0, stream>>>(y, rows, cols, scale);
  launched();
}

void inject(const float* state, const float* decay, const float* write, int rows, int cols, bool ortho, float eps,
            float* out, cudaStream_t stream) {
  require(state && decay && write && out && cols > 0, "inject needs state, decay, write, out and cols > 0");
  if (rows <= 0) return;
  inject_kernel<<<rows, row_threads(cols), 0, stream>>>(state, decay, write, cols, ortho, eps, out);
  launched();
}

}  // namespace h3::qwen35::ops
