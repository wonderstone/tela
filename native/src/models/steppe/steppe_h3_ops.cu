#include "models/steppe/steppe_h3_ops.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace h3::steppe::ops {
namespace {

constexpr int k_block = 256;
constexpr int k_window = 8;

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

__device__ __forceinline__ float gelu_tanh_f(float x) {
  constexpr float k_sqrt_2_over_pi = 0.7978845608028654f;
  constexpr float k_coeff = 0.044715f;
  const float x3 = x * x * x;
  return 0.5f * x * (1.0f + tanhf(k_sqrt_2_over_pi * (x + k_coeff * x3)));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
  return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float (&smem)[32]) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  v = warp_reduce_sum(v);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  const int nwarps = (blockDim.x + 31) >> 5;
  float total = (lane < nwarps) ? smem[lane] : 0.0f;
  if (warp == 0) total = warp_reduce_sum(total);
  if (threadIdx.x == 0) smem[0] = total;
  __syncthreads();
  const float res = smem[0];
  __syncthreads();
  return res;
}

__global__ void replicate_pad_latent_kernel(const float* __restrict__ src, int c, int t, int h, int w, int h_pad,
                                            int w_pad, float* __restrict__ dst) {
  const std::size_t total = std::size_t(c) * t * h_pad * w_pad;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % w_pad);
  rem /= w_pad;
  const int y = int(rem % h_pad);
  rem /= h_pad;
  const int ti = int(rem % t);
  const int ci = int(rem / t);
  const int sy = (y < h) ? y : (h - 1);
  const int sx = (x < w) ? x : (w - 1);
  dst[idx] = src[((std::size_t(ci) * t + ti) * h + sy) * w + sx];
}

__global__ void crop_latent_kernel(const float* __restrict__ src, int c, int t, int h_pad, int w_pad, int h_out,
                                   int w_out, float* __restrict__ dst) {
  const std::size_t total = std::size_t(c) * t * h_out * w_out;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % w_out);
  rem /= w_out;
  const int y = int(rem % h_out);
  rem /= h_out;
  const int ti = int(rem % t);
  const int ci = int(rem / t);
  dst[idx] = src[((std::size_t(ci) * t + ti) * h_pad + y) * w_pad + x];
}

__global__ void align_source_kernel(const float* __restrict__ src, int c, int t_s, int h_s, int w_s, int t_t, int h_t,
                                    int w_t, const int* __restrict__ first, const int* __restrict__ second,
                                    const float* __restrict__ weight, bool spatial, float* __restrict__ dst) {
  const std::size_t total = std::size_t(c) * t_t * h_t * w_t;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  std::size_t rem = idx;
  const int x = int(rem % w_t);
  rem /= w_t;
  const int y = int(rem % h_t);
  rem /= h_t;
  const int ti = int(rem % t_t);
  const int ci = int(rem / t_t);

  const int t0 = (first != nullptr) ? first[ti] : ti;
  const int t1 = (second != nullptr) ? second[ti] : ti;
  const float wt = (weight != nullptr) ? weight[ti] : 0.0f;

  auto sample_spatial = [&](int t_idx) -> float {
    const std::size_t plane = (std::size_t(ci) * t_s + t_idx) * h_s;
    if (!spatial) return src[(plane + y) * w_s + x];
    // PyTorch F.interpolate(scale_factor=2, mode="bilinear", align_corners=False)
    float sy = 0.5f * float(y) - 0.25f;
    float sx = 0.5f * float(x) - 0.25f;
    if (sy < 0.0f) sy = 0.0f;
    if (sx < 0.0f) sx = 0.0f;
    if (sy > float(h_s - 1)) sy = float(h_s - 1);
    if (sx > float(w_s - 1)) sx = float(w_s - 1);
    const int y0 = int(floorf(sy));
    const int x0 = int(floorf(sx));
    const int y1 = (y0 + 1 < h_s) ? (y0 + 1) : y0;
    const int x1 = (x0 + 1 < w_s) ? (x0 + 1) : x0;
    const float fy = sy - float(y0);
    const float fx = sx - float(x0);
    const float v00 = src[(plane + y0) * w_s + x0];
    const float v01 = src[(plane + y0) * w_s + x1];
    const float v10 = src[(plane + y1) * w_s + x0];
    const float v11 = src[(plane + y1) * w_s + x1];
    const float v0 = v00 + fx * (v01 - v00);
    const float v1 = v10 + fx * (v11 - v10);
    return v0 + fy * (v1 - v0);
  };

  const float a = sample_spatial(t0);
  if (t0 == t1 || wt == 0.0f) {
    dst[idx] = a;
  } else {
    const float b = sample_spatial(t1);
    dst[idx] = a * (1.0f - wt) + b * wt;
  }
}

__global__ void pack_input_nhwc_kernel(const float* __restrict__ noisy, const float* __restrict__ aligned, int c, int t,
                                       int h, int w, __nv_bfloat16* __restrict__ dst) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t thw = std::size_t(t) * hw;
  const std::size_t total = thw * (2 * c);
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ch2 = int(idx % (2 * c));
  const std::size_t pos = idx / (2 * c);
  const int ti = int(pos / hw);
  const std::size_t pix = pos % hw;
  const int ch = ch2 < c ? ch2 : (ch2 - c);
  const float* src = (ch2 < c) ? noisy : aligned;
  dst[idx] = __float2bfloat16_rn(src[(std::size_t(ch) * t + ti) * hw + pix]);
}

__global__ void unpack_nhwc_to_f32_kernel(const __nv_bfloat16* __restrict__ src, int c, int t, int h, int w,
                                          float* __restrict__ dst) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t total = std::size_t(c) * t * hw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const std::size_t pix = idx % hw;
  const std::size_t rem = idx / hw;
  const int ti = int(rem % t);
  const int ch = int(rem / t);
  dst[idx] = __bfloat162float(src[(std::size_t(ti) * hw + pix) * c + ch]);
}

__global__ void planar_f32_to_nhwc_kernel(const float* __restrict__ src, int c, int t, int h, int w,
                                          __nv_bfloat16* __restrict__ dst) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t total = std::size_t(t) * hw * c;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx % c);
  const std::size_t pos = idx / c;
  const int ti = int(pos / hw);
  const std::size_t pix = pos % hw;
  dst[idx] = __float2bfloat16_rn(src[(std::size_t(ch) * t + ti) * hw + pix]);
}

__global__ void im2col_3x3_nhwc_kernel(const __nv_bfloat16* __restrict__ src, int n, int h, int w, int c,
                                       __nv_bfloat16* __restrict__ col) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t cols = std::size_t(c) * 9;
  const std::size_t total = std::size_t(n) * hw * cols;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int k = int(idx % cols);
  const std::size_t row = idx / cols;
  const int ci = k / 9;
  const int kk = k % 9;
  const int ky = kk / 3;
  const int kx = kk % 3;
  const int ni = int(row / hw);
  const int pix = int(row % hw);
  const int y = pix / w + ky - 1;
  const int x = pix % w + kx - 1;
  if (y < 0 || y >= h || x < 0 || x >= w) {
    col[idx] = __float2bfloat16_rn(0.0f);
  } else {
    col[idx] = src[((std::size_t(ni) * h + y) * w + x) * c + ci];
  }
}

__global__ void group_norm_silu_nhwc_kernel(const __nv_bfloat16* __restrict__ src, const __nv_bfloat16* __restrict__ w,
                                            const __nv_bfloat16* __restrict__ b, int n, int h, int w_sp, int c,
                                            int groups, float eps, __nv_bfloat16* __restrict__ dst) {
  const int ng = blockIdx.x;
  const int ni = ng / groups;
  const int g = ng % groups;
  if (ni >= n) return;
  const int cpg = c / groups;
  const int c0 = g * cpg;
  const std::size_t hw = std::size_t(h) * w_sp;
  const std::size_t group_elems = hw * cpg;
  const std::size_t frame_base = std::size_t(ni) * hw * c;

  __shared__ float smem[32];
  float local_sum = 0.0f;
  for (std::size_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
    const std::size_t pix = i / cpg;
    const int lc = int(i % cpg);
    local_sum += __bfloat162float(src[frame_base + pix * c + c0 + lc]);
  }
  const float mean = block_reduce_sum(local_sum, smem) / float(group_elems);

  float local_var = 0.0f;
  for (std::size_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
    const std::size_t pix = i / cpg;
    const int lc = int(i % cpg);
    const float d = __bfloat162float(src[frame_base + pix * c + c0 + lc]) - mean;
    local_var += d * d;
  }
  const float var = fmaxf(0.0f, block_reduce_sum(local_var, smem) / float(group_elems));
  const float rstd = rsqrtf(var + eps);

  for (std::size_t i = threadIdx.x; i < group_elems; i += blockDim.x) {
    const std::size_t pix = i / cpg;
    const int lc = int(i % cpg);
    const int ch = c0 + lc;
    const float x = __bfloat162float(src[frame_base + pix * c + ch]);
    const float y = (x - mean) * rstd * __bfloat162float(w[ch]) + __bfloat162float(b[ch]);
    dst[frame_base + pix * c + ch] = __float2bfloat16_rn(silu_f(y));
  }
}

__global__ void pixel_shuffle_2x_nhwc_kernel(const __nv_bfloat16* __restrict__ src, int n, int h, int w, int c,
                                             __nv_bfloat16* __restrict__ dst) {
  const int h2 = 2 * h;
  const int w2 = 2 * w;
  const std::size_t total = std::size_t(n) * h2 * w2 * c;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx % c);
  std::size_t rem = idx / c;
  const int ox = int(rem % w2);
  rem /= w2;
  const int oy = int(rem % h2);
  const int ni = int(rem / h2);
  const int iy = oy >> 1;
  const int ix = ox >> 1;
  const int dy = oy & 1;
  const int dx = ox & 1;
  const int in_ch = (ch * 2 + dy) * 2 + dx;
  dst[idx] = src[((std::size_t(ni) * h + iy) * w + ix) * (4 * c) + in_ch];
}

__global__ void source_interp_pair_kernel(const __nv_bfloat16* __restrict__ left,
                                          const __nv_bfloat16* __restrict__ right, float weight, std::size_t hw, int d,
                                          __nv_bfloat16* __restrict__ interp_out,
                                          __nv_bfloat16* __restrict__ pair_out) {
  const std::size_t total = hw * d;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx % d);
  const std::size_t pix = idx / d;
  const __nv_bfloat16 lv = left[idx];
  const __nv_bfloat16 rv = right[idx];
  const float lf = __bfloat162float(lv);
  const float rf = __bfloat162float(rv);
  interp_out[idx] = __float2bfloat16_rn(lf * (1.0f - weight) + rf * weight);
  pair_out[pix * (2 * d) + ch] = lv;
  pair_out[pix * (2 * d) + d + ch] = rv;
}

__global__ void silu_inplace_kernel(__nv_bfloat16* __restrict__ x, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  x[idx] = __float2bfloat16_rn(silu_f(__bfloat162float(x[idx])));
}

__global__ void conditioning_combine_rms_kernel(const __nv_bfloat16* __restrict__ sigma_emb,
                                                const __nv_bfloat16* __restrict__ hff_emb,
                                                const __nv_bfloat16* __restrict__ null_hff, bool hff_valid,
                                                const __nv_bfloat16* __restrict__ mode_emb,
                                                const __nv_bfloat16* __restrict__ guidance_emb, int dim,
                                                __nv_bfloat16* __restrict__ out) {
  __shared__ float smem[32];
  float ss = 0.0f;
  float local_vals[8];
  int k = 0;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    // Match PyTorch BF16 additions: sigma + hff + mode (+ guidance)
    const __nv_bfloat16 h = hff_valid ? hff_emb[d] : null_hff[d];
    float v = __bfloat162float(__float2bfloat16_rn(__bfloat162float(sigma_emb[d]) + __bfloat162float(h)));
    v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(mode_emb[d])));
    if (guidance_emb != nullptr) v = __bfloat162float(__float2bfloat16_rn(v + __bfloat162float(guidance_emb[d])));
    local_vals[k++] = v;
    ss += v * v;
  }
  const float mean_sq = block_reduce_sum(ss, smem) / float(dim);
  // torch.nn.functional.rms_norm with eps=None uses finfo(bf16).eps (2^-7 = 0.0078125)
  constexpr float k_bf16_eps = 0.0078125f;
  const float rstd = rsqrtf(mean_sq + k_bf16_eps);
  k = 0;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    out[d] = __float2bfloat16_rn(local_vals[k++] * rstd);
  }
}

__global__ void add_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ a,
                                const __nv_bfloat16* __restrict__ b, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = __float2bfloat16_rn(__bfloat162float(a[idx]) + __bfloat162float(b[idx]));
}

__global__ void add_inplace_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
                                        std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
}

__global__ void add_phase_embedding_kernel(__nv_bfloat16* __restrict__ tokens,
                                           const __nv_bfloat16* __restrict__ phase_table, int t, int hw, int dim) {
  const std::size_t total = std::size_t(t) * hw * dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = int(idx % dim);
  const int ti = int((idx / dim) / hw);
  const int phase = ti % 5;
  tokens[idx] = __float2bfloat16_rn(__bfloat162float(tokens[idx]) + __bfloat162float(phase_table[phase * dim + d]));
}

__global__ void layernorm_modulate_kernel(const __nv_bfloat16* __restrict__ tokens, int rows, int dim, float eps,
                                          const __nv_bfloat16* __restrict__ shift,
                                          const __nv_bfloat16* __restrict__ scale, __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16* row_in = tokens + std::size_t(row) * dim;
  __nv_bfloat16* row_out = out + std::size_t(row) * dim;

  __shared__ float smem[32];
  float vals[4];
  float sum = 0.0f;
  int k = 0;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float v = __bfloat162float(row_in[d]);
    vals[k++] = v;
    sum += v;
  }
  const float mean = block_reduce_sum(sum, smem) / float(dim);

  float var_sum = 0.0f;
  for (int i = 0; i < k; ++i) {
    const float diff = vals[i] - mean;
    var_sum += diff * diff;
  }
  const float rstd = rsqrtf(fmaxf(0.0f, block_reduce_sum(var_sum, smem) / float(dim)) + eps);

  int idx = 0;
  for (int d = threadIdx.x; d < dim; d += blockDim.x) {
    const float normed = (vals[idx++] - mean) * rstd;
    const float sc = 1.0f + __bfloat162float(scale[d]);
    const float sh = __bfloat162float(shift[d]);
    row_out[d] = __float2bfloat16_rn(fmaf(normed, sc, sh));
  }
}

__global__ void spatial_window_gather_mod_kernel(const __nv_bfloat16* __restrict__ tokens, int t0, int t_chunk, int h,
                                                 int w, int d, int roll_shift,
                                                 const __nv_bfloat16* __restrict__ shift,
                                                 const __nv_bfloat16* __restrict__ scale, float eps,
                                                 __nv_bfloat16* __restrict__ windows_out) {
  const int rows_w = h / k_window;
  const int cols_w = w / k_window;
  const int total_tokens = t_chunk * rows_w * cols_w * k_window * k_window;
  const int out_tok = blockIdx.x;
  if (out_tok >= total_tokens) return;

  int rem = out_tok;
  const int wx = rem % k_window;
  rem /= k_window;
  const int wy = rem % k_window;
  rem /= k_window;
  const int cw = rem % cols_w;
  rem /= cols_w;
  const int rw = rem % rows_w;
  const int dt = rem / rows_w;

  const int sy = (rw * k_window + wy + roll_shift) % h;
  const int sx = (cw * k_window + wx + roll_shift) % w;
  const std::size_t in_tok = (std::size_t(t0 + dt) * h + sy) * w + sx;
  const __nv_bfloat16* row_in = tokens + in_tok * d;
  __nv_bfloat16* row_out = windows_out + std::size_t(out_tok) * d;

  __shared__ float smem[32];
  float vals[4];
  float sum = 0.0f;
  int k = 0;
  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    const float v = __bfloat162float(row_in[c]);
    vals[k++] = v;
    sum += v;
  }
  const float mean = block_reduce_sum(sum, smem) / float(d);
  float var_sum = 0.0f;
  for (int i = 0; i < k; ++i) {
    const float diff = vals[i] - mean;
    var_sum += diff * diff;
  }
  const float rstd = rsqrtf(fmaxf(0.0f, block_reduce_sum(var_sum, smem) / float(d)) + eps);
  int idx = 0;
  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    const float normed = (vals[idx++] - mean) * rstd;
    row_out[c] = __float2bfloat16_rn(fmaf(normed, 1.0f + __bfloat162float(scale[c]), __bfloat162float(shift[c])));
  }
}

__global__ void spatial_window_scatter_gate_add_kernel(__nv_bfloat16* __restrict__ tokens,
                                                       const __nv_bfloat16* __restrict__ attended, int t0, int t_chunk,
                                                       int h, int w, int d, int roll_shift,
                                                       const __nv_bfloat16* __restrict__ gate) {
  const int rows_w = h / k_window;
  const int cols_w = w / k_window;
  const std::size_t total_elems = std::size_t(t_chunk) * rows_w * cols_w * k_window * k_window * d;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;

  const int c = int(idx % d);
  std::size_t rem = idx / d;
  const int wx = int(rem % k_window);
  rem /= k_window;
  const int wy = int(rem % k_window);
  rem /= k_window;
  const int cw = int(rem % cols_w);
  rem /= cols_w;
  const int rw = int(rem % rows_w);
  const int dt = int(rem / rows_w);

  const int sy = (rw * k_window + wy + roll_shift) % h;
  const int sx = (cw * k_window + wx + roll_shift) % w;
  const std::size_t dst_idx = ((std::size_t(t0 + dt) * h + sy) * w + sx) * d + c;
  const float cur = __bfloat162float(tokens[dst_idx]);
  const float g = __bfloat162float(gate[c]);
  const float a = __bfloat162float(attended[idx]);
  tokens[dst_idx] = __float2bfloat16_rn(fmaf(g, a, cur));
}

__global__ void spatiotemporal_window_gather_mod_kernel(const __nv_bfloat16* __restrict__ tokens, int t_total, int h,
                                                        int w, int d, int win_start, int win_count, int roll_shift,
                                                        const __nv_bfloat16* __restrict__ shift,
                                                        const __nv_bfloat16* __restrict__ scale, float eps,
                                                        __nv_bfloat16* __restrict__ windows_out) {
  const int cols_w = w / k_window;
  const int seq_len = t_total * k_window * k_window;
  const int total_tokens = win_count * seq_len;
  const int out_tok = blockIdx.x;
  if (out_tok >= total_tokens) return;

  const int win_local = out_tok / seq_len;
  const int win_idx = win_start + win_local;
  const int rw = win_idx / cols_w;
  const int cw = win_idx % cols_w;
  int rem = out_tok % seq_len;
  const int wx = rem % k_window;
  rem /= k_window;
  const int wy = rem % k_window;
  const int ti = rem / k_window;

  const int sy = (rw * k_window + wy + roll_shift) % h;
  const int sx = (cw * k_window + wx + roll_shift) % w;
  const std::size_t in_tok = (std::size_t(ti) * h + sy) * w + sx;
  const __nv_bfloat16* row_in = tokens + in_tok * d;
  __nv_bfloat16* row_out = windows_out + std::size_t(out_tok) * d;

  __shared__ float smem[32];
  float vals[4];
  float sum = 0.0f;
  int k = 0;
  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    const float v = __bfloat162float(row_in[c]);
    vals[k++] = v;
    sum += v;
  }
  const float mean = block_reduce_sum(sum, smem) / float(d);
  float var_sum = 0.0f;
  for (int i = 0; i < k; ++i) {
    const float diff = vals[i] - mean;
    var_sum += diff * diff;
  }
  const float rstd = rsqrtf(fmaxf(0.0f, block_reduce_sum(var_sum, smem) / float(d)) + eps);
  int idx = 0;
  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    const float normed = (vals[idx++] - mean) * rstd;
    row_out[c] = __float2bfloat16_rn(fmaf(normed, 1.0f + __bfloat162float(scale[c]), __bfloat162float(shift[c])));
  }
}

__global__ void spatiotemporal_window_scatter_gate_add_kernel(__nv_bfloat16* __restrict__ tokens,
                                                              const __nv_bfloat16* __restrict__ attended, int t_total,
                                                              int h, int w, int d, int win_start, int win_count,
                                                              int roll_shift, const __nv_bfloat16* __restrict__ gate) {
  const int cols_w = w / k_window;
  const int seq_len = t_total * k_window * k_window;
  const std::size_t total_elems = std::size_t(win_count) * seq_len * d;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_elems) return;

  const int c = int(idx % d);
  const std::size_t out_tok = idx / d;
  const int win_idx = win_start + int(out_tok / seq_len);
  const int rw = win_idx / cols_w;
  const int cw = win_idx % cols_w;
  int rem = int(out_tok % seq_len);
  const int wx = rem % k_window;
  rem /= k_window;
  const int wy = rem % k_window;
  const int ti = rem / k_window;

  const int sy = (rw * k_window + wy + roll_shift) % h;
  const int sx = (cw * k_window + wx + roll_shift) % w;
  const std::size_t dst_idx = ((std::size_t(ti) * h + sy) * w + sx) * d + c;
  const float cur = __bfloat162float(tokens[dst_idx]);
  const float g = __bfloat162float(gate[c]);
  const float a = __bfloat162float(attended[idx]);
  tokens[dst_idx] = __float2bfloat16_rn(fmaf(g, a, cur));
}

__global__ void qk_norm_interleaved_rope_d64_kernel(__nv_bfloat16* __restrict__ qkv, int rows, int seq_len, int heads,
                                                    const __nv_bfloat16* __restrict__ q_norm_w,
                                                    const __nv_bfloat16* __restrict__ k_norm_w,
                                                    const float* __restrict__ cos_tbl,
                                                    const float* __restrict__ sin_tbl, float eps) {
  // 1 warp per (row, head_slot), head_slot in [0, 2*heads). head_dim == 64 -> 2 elems per lane.
  const int row = blockIdx.x;
  const int slot = blockIdx.y;
  const int lane = threadIdx.x & 31;
  if (row >= rows || slot >= 2 * heads) return;
  const bool is_k = slot >= heads;
  const int h = is_k ? (slot - heads) : slot;
  const int stride = 3 * heads * 64;
  __nv_bfloat16* ptr = qkv + std::size_t(row) * stride + (is_k ? heads * 64 : 0) + h * 64;
  const __nv_bfloat16* nw = is_k ? k_norm_w : q_norm_w;

  const float x0 = __bfloat162float(ptr[2 * lane]);
  const float x1 = __bfloat162float(ptr[2 * lane + 1]);
  const float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
  const float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
  const float n0 = x0 * inv * __bfloat162float(nw[2 * lane]);
  const float n1 = x1 * inv * __bfloat162float(nw[2 * lane + 1]);

  const int pos = row % seq_len;
  const float c = cos_tbl[std::size_t(pos) * 32 + lane];
  const float s = sin_tbl[std::size_t(pos) * 32 + lane];
  ptr[2 * lane] = __float2bfloat16_rn(n0 * c - n1 * s);
  ptr[2 * lane + 1] = __float2bfloat16_rn(n1 * c + n0 * s);
}

__global__ void temporal_gated_conv_kernel(const __nv_bfloat16* __restrict__ proj,
                                           const __nv_bfloat16* __restrict__ weight, int t_total, int band_tokens,
                                           int d, __nv_bfloat16* __restrict__ out) {
  const std::size_t total = std::size_t(t_total) * band_tokens * d;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % d);
  const std::size_t tok = idx / d;
  const int tok_in_frame = int(tok % band_tokens);
  const int ti = int(tok / band_tokens);

  const std::size_t row_stride = std::size_t(2) * d;
  const std::size_t cur_base = (std::size_t(ti) * band_tokens + tok_in_frame) * row_stride;
  const float g = __bfloat162float(proj[cur_base + c]);
  const float v0 = __bfloat162float(proj[cur_base + d + c]);
  const float w0 = __bfloat162float(weight[c]);
  const float w1 = __bfloat162float(weight[d + c]);
  const float w2 = __bfloat162float(weight[2 * d + c]);

  float acc = v0 * w1;
  if (ti > 0) {
    const std::size_t prev_base = (std::size_t(ti - 1) * band_tokens + tok_in_frame) * row_stride;
    acc = fmaf(__bfloat162float(proj[prev_base + d + c]), w0, acc);
  }
  if (ti + 1 < t_total) {
    const std::size_t next_base = (std::size_t(ti + 1) * band_tokens + tok_in_frame) * row_stride;
    acc = fmaf(__bfloat162float(proj[next_base + d + c]), w2, acc);
  }
  out[idx] = __float2bfloat16_rn(acc * silu_f(g));
}

__global__ void gated_add_inplace_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
                                         const __nv_bfloat16* __restrict__ gate, std::size_t total, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % dim);
  dst[idx] = __float2bfloat16_rn(fmaf(__bfloat162float(gate[c]), __bfloat162float(src[idx]), __bfloat162float(dst[idx])));
}

__global__ void gather_pix_slice_mod_kernel(const __nv_bfloat16* __restrict__ tokens, int t_total, int hw, int p0,
                                            int p_chunk, int d, const __nv_bfloat16* __restrict__ shift,
                                            const __nv_bfloat16* __restrict__ scale, float eps,
                                            __nv_bfloat16* __restrict__ out) {
  const int out_tok = blockIdx.x;
  const int total_tok = t_total * p_chunk;
  if (out_tok >= total_tok) return;
  const int ti = out_tok / p_chunk;
  const int dp = out_tok % p_chunk;
  const __nv_bfloat16* row_in = tokens + (std::size_t(ti) * hw + p0 + dp) * d;
  __nv_bfloat16* row_out = out + std::size_t(out_tok) * d;

  __shared__ float smem[32];
  float vals[4];
  float sum = 0.0f;
  int k = 0;
  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    const float v = __bfloat162float(row_in[c]);
    vals[k++] = v;
    sum += v;
  }
  const float mean = block_reduce_sum(sum, smem) / float(d);
  float var_sum = 0.0f;
  for (int i = 0; i < k; ++i) {
    const float diff = vals[i] - mean;
    var_sum += diff * diff;
  }
  const float rstd = rsqrtf(fmaxf(0.0f, block_reduce_sum(var_sum, smem) / float(d)) + eps);
  int idx = 0;
  for (int c = threadIdx.x; c < d; c += blockDim.x) {
    const float normed = (vals[idx++] - mean) * rstd;
    row_out[c] = __float2bfloat16_rn(fmaf(normed, 1.0f + __bfloat162float(scale[c]), __bfloat162float(shift[c])));
  }
}

__global__ void scatter_pix_slice_gate_add_kernel(__nv_bfloat16* __restrict__ tokens,
                                                  const __nv_bfloat16* __restrict__ src, int t_total, int hw, int p0,
                                                  int p_chunk, int d, const __nv_bfloat16* __restrict__ gate) {
  const std::size_t total = std::size_t(t_total) * p_chunk * d;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = int(idx % d);
  const std::size_t out_tok = idx / d;
  const int ti = int(out_tok / p_chunk);
  const int dp = int(out_tok % p_chunk);
  const std::size_t dst_idx = (std::size_t(ti) * hw + p0 + dp) * d + c;
  tokens[dst_idx] =
      __float2bfloat16_rn(fmaf(__bfloat162float(gate[c]), __bfloat162float(src[idx]), __bfloat162float(tokens[dst_idx])));
}

__global__ void dwconv3x3_gelu_nhwc_kernel(const __nv_bfloat16* __restrict__ src,
                                           const __nv_bfloat16* __restrict__ weight,
                                           const __nv_bfloat16* __restrict__ bias, int n, int h, int w, int c,
                                           __nv_bfloat16* __restrict__ dst) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t total = std::size_t(n) * hw * c;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ch = int(idx % c);
  const std::size_t pos = idx / c;
  const int ni = int(pos / hw);
  const int pix = int(pos % hw);
  const int y = pix / w;
  const int x = pix % w;

  float acc = (bias != nullptr) ? __bfloat162float(bias[ch]) : 0.0f;
  const __nv_bfloat16* wk = weight + std::size_t(ch) * 9;
#pragma unroll
  for (int ky = 0; ky < 3; ++ky) {
    const int iy = y + ky - 1;
    if (iy < 0 || iy >= h) continue;
#pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
      const int ix = x + kx - 1;
      if (ix < 0 || ix >= w) continue;
      const float sv = __bfloat162float(src[((std::size_t(ni) * h + iy) * w + ix) * c + ch]);
      acc = fmaf(sv, __bfloat162float(wk[ky * 3 + kx]), acc);
    }
  }
  dst[idx] = __float2bfloat16_rn(gelu_tanh_f(acc));
}

__global__ void euler_step_f32_kernel(float* __restrict__ samples, const float* __restrict__ velocity, float dt,
                                      std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) samples[idx] = fmaf(dt, velocity[idx], samples[idx]);
}

__global__ void cfg_combine_f32_kernel(float* __restrict__ v_pos, const float* __restrict__ v_neg, float guidance,
                                       std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) {
    const float vn = v_neg[idx];
    v_pos[idx] = fmaf(guidance, v_pos[idx] - vn, vn);
  }
}

__global__ void from_residual_f32_kernel(const float* __restrict__ residual, const float* __restrict__ aligned,
                                         const float* __restrict__ mean_c, const float* __restrict__ std_c, int c,
                                         std::size_t spatial_thw, float* __restrict__ out) {
  const std::size_t total = std::size_t(c) * spatial_thw;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int ci = int(idx / spatial_thw);
  out[idx] = aligned[idx] + mean_c[ci] + std_c[ci] * residual[idx];
}

__global__ void add_bias_rows_bf16_kernel(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias,
                                          std::size_t total, int n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < total) y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(bias[idx % n]));
}

}  // namespace

void replicate_pad_latent_f32(const float* src, int c, int t, int h, int w, int h_pad, int w_pad, float* dst,
                              cudaStream_t stream) {
  const std::size_t n = std::size_t(c) * t * h_pad * w_pad;
  replicate_pad_latent_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(src, c, t, h, w, h_pad, w_pad, dst);
  CUDA_CHECK(cudaGetLastError());
}

void crop_latent_f32(const float* src, int c, int t, int h_pad, int w_pad, int h_out, int w_out, float* dst,
                     cudaStream_t stream) {
  const std::size_t n = std::size_t(c) * t * h_out * w_out;
  crop_latent_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(src, c, t, h_pad, w_pad, h_out, w_out, dst);
  CUDA_CHECK(cudaGetLastError());
}

void align_source_f32(const float* src, int c, int t_s, int h_s, int w_s, int t_t, int h_t, int w_t,
                      const int* dev_first, const int* dev_second, const float* dev_weight, bool spatial, float* dst,
                      cudaStream_t stream) {
  const std::size_t n = std::size_t(c) * t_t * h_t * w_t;
  align_source_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(src, c, t_s, h_s, w_s, t_t, h_t, w_t, dev_first,
                                                                      dev_second, dev_weight, spatial, dst);
  CUDA_CHECK(cudaGetLastError());
}

void pack_input_nhwc_bf16(const float* noisy_residual, const float* aligned_source, int c, int t, int h, int w,
                          __nv_bfloat16* dst_nhwc, cudaStream_t stream) {
  const std::size_t n = std::size_t(t) * h * w * (2 * c);
  pack_input_nhwc_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(noisy_residual, aligned_source, c, t, h, w,
                                                                         dst_nhwc);
  CUDA_CHECK(cudaGetLastError());
}

void unpack_nhwc_to_f32(const __nv_bfloat16* src_nhwc, int c, int t, int h, int w, float* dst_f32,
                        cudaStream_t stream) {
  const std::size_t n = std::size_t(c) * t * h * w;
  unpack_nhwc_to_f32_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(src_nhwc, c, t, h, w, dst_f32);
  CUDA_CHECK(cudaGetLastError());
}

void planar_f32_to_nhwc_bf16(const float* src_f32, int c, int t, int h, int w, __nv_bfloat16* dst_nhwc,
                             cudaStream_t stream) {
  const std::size_t n = std::size_t(t) * h * w * c;
  planar_f32_to_nhwc_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(src_f32, c, t, h, w, dst_nhwc);
  CUDA_CHECK(cudaGetLastError());
}

void im2col_3x3_nhwc_bf16(const __nv_bfloat16* src_nhwc, int n, int h, int w, int c, __nv_bfloat16* col_out,
                          cudaStream_t stream) {
  const std::size_t total = std::size_t(n) * h * w * c * 9;
  im2col_3x3_nhwc_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(src_nhwc, n, h, w, c, col_out);
  CUDA_CHECK(cudaGetLastError());
}

void group_norm_silu_nhwc_bf16(const __nv_bfloat16* src, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                               int n, int h, int w, int c, int groups, float eps, __nv_bfloat16* dst,
                               cudaStream_t stream) {
  group_norm_silu_nhwc_kernel<<<n * groups, k_block, 0, stream>>>(src, weight, bias, n, h, w, c, groups, eps, dst);
  CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle_2x_nhwc_bf16(const __nv_bfloat16* src, int n, int h, int w, int c, __nv_bfloat16* dst,
                                cudaStream_t stream) {
  const std::size_t total = std::size_t(n) * (2 * h) * (2 * w) * c;
  pixel_shuffle_2x_nhwc_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(src, n, h, w, c, dst);
  CUDA_CHECK(cudaGetLastError());
}

void source_interp_pair_nhwc_bf16(const __nv_bfloat16* encoded_frames, int h, int w, int d,
                                  int left_idx, int right_idx, float weight, __nv_bfloat16* interp_out,
                                  __nv_bfloat16* pair_out, cudaStream_t stream) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t frame_elems = hw * d;
  const __nv_bfloat16* l = encoded_frames + std::size_t(left_idx) * frame_elems;
  const __nv_bfloat16* r = encoded_frames + std::size_t(right_idx) * frame_elems;
  source_interp_pair_kernel<<<blocks_for(frame_elems, k_block), k_block, 0, stream>>>(l, r, weight, hw, d, interp_out,
                                                                                    pair_out);
  CUDA_CHECK(cudaGetLastError());
}

void silu_inplace_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  silu_inplace_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

void conditioning_combine_rms_bf16(const __nv_bfloat16* sigma_emb, const __nv_bfloat16* hff_emb,
                                 const __nv_bfloat16* null_hff, bool hff_valid, const __nv_bfloat16* mode_emb,
                                 const __nv_bfloat16* guidance_emb, int dim, __nv_bfloat16* out,
                                 cudaStream_t stream) {
  if (dim > 8 * k_block) throw std::invalid_argument("conditioning_combine_rms_bf16: dim exceeds 2048");
  conditioning_combine_rms_kernel<<<1, k_block, 0, stream>>>(sigma_emb, hff_emb, null_hff, hff_valid, mode_emb,
                                                             guidance_emb, dim, out);
  CUDA_CHECK(cudaGetLastError());
}

void add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t count,
              cudaStream_t stream) {
  add_bf16_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(dst, a, b, count);
  CUDA_CHECK(cudaGetLastError());
}

void add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream) {
  add_inplace_bf16_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(dst, src, count);
  CUDA_CHECK(cudaGetLastError());
}

void add_phase_embedding_bf16(__nv_bfloat16* tokens, const __nv_bfloat16* phase_table, int t, int hw, int dim,
                              cudaStream_t stream) {
  const std::size_t total = std::size_t(t) * hw * dim;
  add_phase_embedding_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(tokens, phase_table, t, hw, dim);
  CUDA_CHECK(cudaGetLastError());
}

void layernorm_modulate_bf16(const __nv_bfloat16* tokens, int rows, int dim, float eps, const __nv_bfloat16* shift,
                             const __nv_bfloat16* scale, __nv_bfloat16* out, cudaStream_t stream) {
  if (dim > 4 * k_block) throw std::invalid_argument("layernorm_modulate_bf16: dim exceeds 1024");
  if (rows <= 0) return;
  layernorm_modulate_kernel<<<rows, k_block, 0, stream>>>(tokens, rows, dim, eps, shift, scale, out);
  CUDA_CHECK(cudaGetLastError());
}

void spatial_window_gather_mod_bf16(const __nv_bfloat16* tokens, int t0, int t_chunk, int h, int w, int d,
                                    int roll_shift, const __nv_bfloat16* shift, const __nv_bfloat16* scale,
                                    float eps, __nv_bfloat16* windows_out, cudaStream_t stream) {
  if (d > 4 * k_block) throw std::invalid_argument("spatial_window_gather_mod_bf16: dim exceeds 1024");
  const int total_tokens = t_chunk * (h / k_window) * (w / k_window) * k_window * k_window;
  if (total_tokens <= 0) return;
  spatial_window_gather_mod_kernel<<<total_tokens, k_block, 0, stream>>>(tokens, t0, t_chunk, h, w, d, roll_shift,
                                                                         shift, scale, eps, windows_out);
  CUDA_CHECK(cudaGetLastError());
}

void spatial_window_scatter_gate_add_bf16(__nv_bfloat16* tokens, const __nv_bfloat16* attended, int t0, int t_chunk,
                                          int h, int w, int d, int roll_shift, const __nv_bfloat16* gate,
                                          cudaStream_t stream) {
  const std::size_t total = std::size_t(t_chunk) * (h / k_window) * (w / k_window) * k_window * k_window * d;
  if (total == 0) return;
  spatial_window_scatter_gate_add_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
      tokens, attended, t0, t_chunk, h, w, d, roll_shift, gate);
  CUDA_CHECK(cudaGetLastError());
}

void spatiotemporal_window_gather_mod_bf16(const __nv_bfloat16* tokens, int t_total, int h, int w, int d,
                                           int win_start, int win_count, int roll_shift,
                                           const __nv_bfloat16* shift, const __nv_bfloat16* scale, float eps,
                                           __nv_bfloat16* windows_out, cudaStream_t stream) {
  if (d > 4 * k_block) throw std::invalid_argument("spatiotemporal_window_gather_mod_bf16: dim exceeds 1024");
  const int total_tokens = win_count * t_total * k_window * k_window;
  if (total_tokens <= 0) return;
  spatiotemporal_window_gather_mod_kernel<<<total_tokens, k_block, 0, stream>>>(
      tokens, t_total, h, w, d, win_start, win_count, roll_shift, shift, scale, eps, windows_out);
  CUDA_CHECK(cudaGetLastError());
}

void spatiotemporal_window_scatter_gate_add_bf16(__nv_bfloat16* tokens, const __nv_bfloat16* attended, int t_total,
                                                 int h, int w, int d, int win_start, int win_count, int roll_shift,
                                                 const __nv_bfloat16* gate, cudaStream_t stream) {
  const std::size_t total = std::size_t(win_count) * t_total * k_window * k_window * d;
  if (total == 0) return;
  spatiotemporal_window_scatter_gate_add_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
      tokens, attended, t_total, h, w, d, win_start, win_count, roll_shift, gate);
  CUDA_CHECK(cudaGetLastError());
}

void qk_norm_interleaved_rope_bf16(__nv_bfloat16* qkv, int rows, int seq_len, int heads, int head_dim,
                                    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                    const float* cos_tbl, const float* sin_tbl, float eps, cudaStream_t stream) {
  if (head_dim != 64) throw std::invalid_argument("qk_norm_interleaved_rope_bf16: only head_dim=64 supported");
  if (rows <= 0) return;
  const dim3 grid(rows, 2 * heads);
  qk_norm_interleaved_rope_d64_kernel<<<grid, 32, 0, stream>>>(qkv, rows, seq_len, heads, q_norm_w, k_norm_w, cos_tbl,
                                                               sin_tbl, eps);
  CUDA_CHECK(cudaGetLastError());
}

void temporal_gated_conv_bf16(const __nv_bfloat16* proj, const __nv_bfloat16* weight, int t_total, int band_tokens,
                              int d, __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(t_total) * band_tokens * d;
  if (total == 0) return;
  temporal_gated_conv_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(proj, weight, t_total, band_tokens, d,
                                                                                 out);
  CUDA_CHECK(cudaGetLastError());
}

void gated_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, const __nv_bfloat16* gate,
                            std::size_t rows, int dim, cudaStream_t stream) {
  const std::size_t total = rows * dim;
  if (total == 0) return;
  gated_add_inplace_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(dst, src, gate, total, dim);
  CUDA_CHECK(cudaGetLastError());
}

void gather_pix_slice_mod_bf16(const __nv_bfloat16* tokens, int t_total, int hw, int p0, int p_chunk, int d,
                                const __nv_bfloat16* shift, const __nv_bfloat16* scale, float eps,
                                __nv_bfloat16* out, cudaStream_t stream) {
  if (d > 4 * k_block) throw std::invalid_argument("gather_pix_slice_mod_bf16: dim exceeds 1024");
  const int rows = t_total * p_chunk;
  if (rows <= 0) return;
  gather_pix_slice_mod_kernel<<<rows, k_block, 0, stream>>>(tokens, t_total, hw, p0, p_chunk, d, shift, scale, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

void scatter_pix_slice_gate_add_bf16(__nv_bfloat16* tokens, const __nv_bfloat16* src, int t_total, int hw, int p0,
                                     int p_chunk, int d, const __nv_bfloat16* gate, cudaStream_t stream) {
  const std::size_t total = std::size_t(t_total) * p_chunk * d;
  if (total == 0) return;
  scatter_pix_slice_gate_add_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(tokens, src, t_total, hw, p0,
                                                                                        p_chunk, d, gate);
  CUDA_CHECK(cudaGetLastError());
}

void dwconv3x3_gelu_nhwc_bf16(const __nv_bfloat16* src, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                              int n, int h, int w, int c, __nv_bfloat16* dst, cudaStream_t stream) {
  const std::size_t total = std::size_t(n) * h * w * c;
  if (total == 0) return;
  dwconv3x3_gelu_nhwc_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(src, weight, bias, n, h, w, c, dst);
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_f32(float* samples, const float* velocity, float dt, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  euler_step_f32_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(samples, velocity, dt, count);
  CUDA_CHECK(cudaGetLastError());
}

void cfg_combine_f32(float* v_pos_inout, const float* v_neg, float guidance, std::size_t count,
                     cudaStream_t stream) {
  if (count == 0) return;
  cfg_combine_f32_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(v_pos_inout, v_neg, guidance, count);
  CUDA_CHECK(cudaGetLastError());
}

void from_residual_f32(const float* residual, const float* aligned_source, const float* mean_c,
                       const float* std_c, int c, std::size_t spatial_t_hw, float* out, cudaStream_t stream) {
  const std::size_t total = std::size_t(c) * spatial_t_hw;
  if (total == 0) return;
  from_residual_f32_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(residual, aligned_source, mean_c, std_c,
                                                                               c, spatial_t_hw, out);
  CUDA_CHECK(cudaGetLastError());
}

void add_bias_rows_bf16(__nv_bfloat16* y, const __nv_bfloat16* bias, int m, int n, cudaStream_t stream) {
  const std::size_t total = std::size_t(m) * n;
  if (total == 0 || bias == nullptr) return;
  add_bias_rows_bf16_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(y, bias, total, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::steppe::ops
