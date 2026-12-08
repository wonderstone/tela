#include "models/ltx23/ltx23_ops.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace h3::ltx23::ops {
namespace {

constexpr int k_block = 256;
constexpr int k_attn_q_tile = 256;

__device__ __forceinline__ float fp16_bits_to_f32(std::uint16_t h) {
  __half hf;
  memcpy(&hf, &h, 2);
  return __half2float(hf);
}

__device__ __forceinline__ float f8_e4m3_bits_to_f32(std::uint8_t bits) {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x80u) << 24;
  const std::uint32_t exp = (bits >> 3) & 0x0Fu;
  const std::uint32_t mant = bits & 0x07u;
  std::uint32_t out_bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out_bits = sign;
    } else {
      std::uint32_t e = 121u;
      std::uint32_t m = mant;
      while ((m & 0x08u) == 0u) {
        m <<= 1;
        --e;
      }
      out_bits = sign | (e << 23) | ((m & 0x07u) << 20);
    }
  } else if (exp == 15u && mant == 7u) {
    out_bits = sign | 0x7FC00000u;
  } else {
    out_bits = sign | ((exp + 120u) << 23) | (mant << 20);
  }
  return __uint_as_float(out_bits);
}

__device__ __forceinline__ void k4_scale_min(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63u;
    m = q[j + 4] & 63u;
  } else {
    d = (q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

__global__ void dequant_f8_e4m3_kernel(const std::uint8_t* __restrict__ src, float scale,
                                       __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx < n) {
    dst[idx] = __float2bfloat16_rn(f8_e4m3_bits_to_f32(src[idx]) * scale);
  }
}

__global__ void dequant_q8_0_kernel(const std::uint8_t* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                    std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= n) return;
  const std::size_t b = idx >> 5;
  const int lane = static_cast<int>(idx & 31u);
  const std::uint8_t* blk = src + b * 34u;
  std::uint16_t d_bits = static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8);
  const float d = fp16_bits_to_f32(d_bits);
  const auto q = static_cast<std::int8_t>(blk[2 + lane]);
  dst[idx] = __float2bfloat16_rn(d * static_cast<float>(q));
}

__global__ void dequant_q4_k_kernel(const std::uint8_t* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                    std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= n) return;
  const std::size_t b = idx >> 8;
  const int in_blk = static_cast<int>(idx & 255u);
  const std::uint8_t* blk = src + b * 144u;
  const std::uint16_t d_bits = static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8);
  const std::uint16_t m_bits = static_cast<std::uint16_t>(blk[2]) | (static_cast<std::uint16_t>(blk[3]) << 8);
  const float d = fp16_bits_to_f32(d_bits);
  const float dm = fp16_bits_to_f32(m_bits);
  const int sub = in_blk >> 5;
  std::uint8_t sc = 0, mn = 0;
  k4_scale_min(sub, blk + 4, sc, mn);
  const int chunk64 = in_blk >> 6;
  const int in_chunk64 = in_blk & 63;
  const int l = in_chunk64 & 31;
  const std::uint8_t packed = blk[16 + chunk64 * 32 + l];
  const std::uint8_t qv = (in_chunk64 < 32) ? (packed & 0x0Fu) : (packed >> 4);
  dst[idx] = __float2bfloat16_rn(d * static_cast<float>(sc) * static_cast<float>(qv) - dm * static_cast<float>(mn));
}

__global__ void dequant_q5_k_kernel(const std::uint8_t* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                    std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= n) return;
  const std::size_t b = idx >> 8;
  const int in_blk = static_cast<int>(idx & 255u);
  const std::uint8_t* blk = src + b * 176u;
  const std::uint16_t d_bits = static_cast<std::uint16_t>(blk[0]) | (static_cast<std::uint16_t>(blk[1]) << 8);
  const std::uint16_t m_bits = static_cast<std::uint16_t>(blk[2]) | (static_cast<std::uint16_t>(blk[3]) << 8);
  const float d = fp16_bits_to_f32(d_bits);
  const float dm = fp16_bits_to_f32(m_bits);
  const int sub = in_blk >> 5;
  std::uint8_t sc = 0, mn = 0;
  k4_scale_min(sub, blk + 4, sc, mn);
  const int chunk64 = in_blk >> 6;
  const int in_chunk64 = in_blk & 63;
  const int l = in_chunk64 & 31;
  const std::uint8_t qh_byte = blk[16 + l];
  const std::uint8_t packed = blk[48 + chunk64 * 32 + l];
  const std::uint8_t lo = (in_chunk64 < 32) ? (packed & 0x0Fu) : (packed >> 4);
  const std::uint8_t hi = ((qh_byte >> sub) & 1u) << 4;
  dst[idx] =
      __float2bfloat16_rn(d * static_cast<float>(sc) * static_cast<float>(lo | hi) - dm * static_cast<float>(mn));
}

__global__ void dequant_q6_k_kernel(const std::uint8_t* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                    std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx >= n) return;
  const std::size_t b = idx >> 8;
  const int in_blk = static_cast<int>(idx & 255u);
  const std::uint8_t* blk = src + b * 210u;
  const std::uint16_t d_bits = static_cast<std::uint16_t>(blk[208]) | (static_cast<std::uint16_t>(blk[209]) << 8);
  const float d = fp16_bits_to_f32(d_bits);

  const int half = in_blk >> 7;
  const int rem = in_blk & 127;
  const int qquad = rem >> 5;  // 0, 1, 2, 3
  const int l = rem & 31;
  const int is = (l >> 4) + qquad * 2;
  const auto sc = static_cast<std::int8_t>(blk[192 + half * 8 + is]);
  const std::uint8_t* ql = blk + half * 64;
  const std::uint8_t* qh = blk + 128 + half * 32;
  const std::uint8_t ql_v = ql[l + (qquad & 1) * 32];
  const std::uint8_t low4 = (qquad < 2) ? (ql_v & 0x0Fu) : (ql_v >> 4);
  const std::uint8_t hi2 = (qh[l] >> (qquad * 2)) & 3u;
  const int q = static_cast<int>(low4 | (hi2 << 4)) - 32;
  dst[idx] = __float2bfloat16_rn(d * static_cast<float>(sc) * static_cast<float>(q));
}

__global__ void rms_norm_kernel(const __nv_bfloat16* __restrict__ x, int dim, float eps,
                                const __nv_bfloat16* __restrict__ w, bool add_one, __nv_bfloat16* __restrict__ out) {
  __shared__ float smem[k_block / 32];
  const int row = blockIdx.x;
  const __nv_bfloat16* src = x + std::size_t(row) * dim;
  __nv_bfloat16* dst = out + std::size_t(row) * dim;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += k_block) {
    const float v = __bfloat162float(src[i]);
    ss = fmaf(v, v, ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = (threadIdx.x < (k_block >> 5)) ? smem[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(s / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  for (int i = threadIdx.x; i < dim; i += k_block) {
    float v = __bfloat162float(src[i]) * inv;
    if (w != nullptr) {
      float scale = __bfloat162float(w[i]);
      if (add_one) scale += 1.0f;
      v *= scale;
    }
    dst[i] = __float2bfloat16_rn(v);
  }
}

__global__ void rms_adaln_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ shift,
                                 const __nv_bfloat16* __restrict__ scale, int dim, float eps, int mod_rows,
                                 int ppf, __nv_bfloat16* __restrict__ out) {
  __shared__ float smem[k_block / 32];
  const int row = blockIdx.x;
  const __nv_bfloat16* src = x + std::size_t(row) * dim;
  __nv_bfloat16* dst = out + std::size_t(row) * dim;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += k_block) {
    const float v = __bfloat162float(src[i]);
    ss = fmaf(v, v, ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
  __syncthreads();
  if (threadIdx.x < 32) {
    float s = (threadIdx.x < (k_block >> 5)) ? smem[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
    if (threadIdx.x == 0) smem[0] = rsqrtf(s / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  int mrow = 0;
  if (mod_rows > 1) {
    mrow = (ppf > 1) ? min(row / ppf, mod_rows - 1) : min(row, mod_rows - 1);
  }
  const std::size_t moff = std::size_t(mrow) * dim;
  for (int i = threadIdx.x; i < dim; i += k_block) {
    const float n = __bfloat162float(src[i]) * inv;
    const float sc = __bfloat162float(scale[moff + i]);
    const float sh = __bfloat162float(shift[moff + i]);
    dst[i] = __float2bfloat16_rn(n * (1.0f + sc) + sh);
  }
}

__global__ void apply_shift_scale_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ shift,
                                         const __nv_bfloat16* __restrict__ scale, int rows, int dim, int mod_rows,
                                         __nv_bfloat16* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * dim;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / dim);
  const int col = static_cast<int>(idx % dim);
  const int mrow = (mod_rows <= 1) ? 0 : min(row, mod_rows - 1);
  const std::size_t moff = std::size_t(mrow) * dim + col;
  const float v = __bfloat162float(x[idx]) * (1.0f + __bfloat162float(scale[moff])) + __bfloat162float(shift[moff]);
  out[idx] = __float2bfloat16_rn(v);
}

__global__ void residual_gate_add_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ gate, int rows, int dim, int mod_rows,
                                         int ppf) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(rows) * dim;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / dim);
  const int col = static_cast<int>(idx % dim);
  int mrow = 0;
  if (mod_rows > 1) {
    mrow = (ppf > 1) ? min(row / ppf, mod_rows - 1) : min(row, mod_rows - 1);
  }
  const float xv = __bfloat162float(x[idx]);
  const float yv = __bfloat162float(y[idx]);
  const float gv = __bfloat162float(gate[std::size_t(mrow) * dim + col]);
  x[idx] = __float2bfloat16_rn(xv + yv * gv);
}

__global__ void residual_add_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ d,
                                    std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < n) x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(d[i]));
}

__global__ void layer_norm_noaffine_kernel(const __nv_bfloat16* __restrict__ x, int dim, float eps,
                                           __nv_bfloat16* __restrict__ out) {
  __shared__ float s_sum[k_block / 32];
  __shared__ float s_sq[k_block / 32];
  const int row = blockIdx.x;
  const __nv_bfloat16* src = x + std::size_t(row) * dim;
  __nv_bfloat16* dst = out + std::size_t(row) * dim;

  float sum = 0.0f, sq = 0.0f;
  for (int i = threadIdx.x; i < dim; i += k_block) {
    const float v = __bfloat162float(src[i]);
    sum += v;
    sq = fmaf(v, v, sq);
  }
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    sq += __shfl_xor_sync(0xffffffffu, sq, off);
  }
  if ((threadIdx.x & 31) == 0) {
    s_sum[threadIdx.x >> 5] = sum;
    s_sq[threadIdx.x >> 5] = sq;
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    const int nwarps = k_block >> 5;
    float sv = (threadIdx.x < nwarps) ? s_sum[threadIdx.x] : 0.0f;
    float qv = (threadIdx.x < nwarps) ? s_sq[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) {
      sv += __shfl_xor_sync(0xffffffffu, sv, off);
      qv += __shfl_xor_sync(0xffffffffu, qv, off);
    }
    if (threadIdx.x == 0) {
      const float inv_n = 1.0f / static_cast<float>(dim);
      const float mean = sv * inv_n;
      const float var = fmaxf(qv * inv_n - mean * mean, 0.0f);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  for (int i = threadIdx.x; i < dim; i += k_block) {
    dst[i] = __float2bfloat16_rn((__bfloat162float(src[i]) - mean) * inv_std);
  }
}

__global__ void silu_kernel(__nv_bfloat16* x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < n) {
    const float v = __bfloat162float(x[i]);
    x[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
  }
}

__global__ void gelu_tanh_kernel(__nv_bfloat16* x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < n) {
    const float v = __bfloat162float(x[i]);
    constexpr float k_s2pi = 0.7978845608028654f;
    const float inner = k_s2pi * (v + 0.044715f * v * v * v);
    x[i] = __float2bfloat16_rn(0.5f * v * (1.0f + tanhf(inner)));
  }
}

__global__ void swiglu_mul_kernel(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* o, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < n) {
    const float gv = __bfloat162float(g[i]);
    const float uv = __bfloat162float(u[i]);
    o[i] = __float2bfloat16_rn((gv / (1.0f + expf(-gv))) * uv);
  }
}

__global__ void geglu_tanh_mul_kernel(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* o, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < n) {
    const float gv = __bfloat162float(g[i]);
    const float uv = __bfloat162float(u[i]);
    constexpr float k_s2pi = 0.7978845608028654f;
    const float gelu = 0.5f * gv * (1.0f + tanhf(k_s2pi * (gv + 0.044715f * gv * gv * gv)));
    o[i] = __float2bfloat16_rn(gelu * uv);
  }
}

__global__ void head_gates_kernel(__nv_bfloat16* out, const __nv_bfloat16* logits, int tokens, int heads, int hd) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(tokens) * heads * hd;
  if (idx >= total) return;
  const std::size_t th = idx / hd;
  const float g = 2.0f / (1.0f + expf(-__bfloat162float(logits[th])));
  out[idx] = __float2bfloat16_rn(__bfloat162float(out[idx]) * g);
}

__global__ void gather_adaln_kernel(const float* table, const __nv_bfloat16* ts, int ts_rows, int total_params,
                                    int p_begin, int p_count, int dim, __nv_bfloat16* out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(ts_rows) * p_count * dim;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % dim);
  const std::size_t rp = idx / dim;
  const int p = static_cast<int>(rp % p_count);
  const int r = static_cast<int>(rp / p_count);
  // Match ComfyUI scale_shift_table.to(bf16) + ts.to(bf16) addition precision.
  const float t_val = __bfloat162float(__float2bfloat16_rn(table[std::size_t(p_begin + p) * dim + c]));
  const int ts_param = (total_params == 1) ? 0 : (p_begin + p);
  const float s_val = __bfloat162float(ts[(std::size_t(r) * total_params + ts_param) * dim + c]);
  // Output layout: param-major [p_count, ts_rows, dim] for zero-copy per-param slice pointers!
  const std::size_t dst_idx = (std::size_t(p) * ts_rows + r) * dim + c;
  out[dst_idx] = __float2bfloat16_rn(t_val + s_val);
}

__global__ void apply_rope_kernel(__nv_bfloat16* x, const __nv_bfloat16* cos_t, const __nv_bfloat16* sin_t,
                                  int tokens, int heads, int hd, bool tbl_has_heads, bool split_mode) {
  const int half = hd / 2;
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(tokens) * heads * half;
  if (idx >= total) return;

  const int d = static_cast<int>(idx % half);
  const std::size_t th = idx / half;
  const int h = static_cast<int>(th % heads);
  const int t = static_cast<int>(th / heads);

  const std::size_t tbl_idx = tbl_has_heads ? ((std::size_t(t) * heads + h) * half + d) : (std::size_t(t) * half + d);
  const float c = __bfloat162float(cos_t[tbl_idx]);
  const float s = __bfloat162float(sin_t[tbl_idx]);

  const std::size_t base = (std::size_t(t) * heads + h) * hd;
  if (split_mode) {
    const float x0 = __bfloat162float(x[base + d]);
    const float x1 = __bfloat162float(x[base + half + d]);
    x[base + d] = __float2bfloat16_rn(x0 * c - x1 * s);
    x[base + half + d] = __float2bfloat16_rn(x0 * s + x1 * c);
  } else {
    const float x0 = __bfloat162float(x[base + 2 * d]);
    const float x1 = __bfloat162float(x[base + 2 * d + 1]);
    x[base + 2 * d] = __float2bfloat16_rn(x0 * c - x1 * s);
    x[base + 2 * d + 1] = __float2bfloat16_rn(x0 * s + x1 * c);
  }
}

__global__ void attn_mask_softmax_kernel(float* __restrict__ scores, __nv_bfloat16* __restrict__ probs_bf16,
                                         int q_heads, int q_start, int q_count, int kv_rows, bool causal,
                                         int sliding_window, const std::int32_t* key_mask, GuideAttnBias guide) {
  // 1 block handles one (head, q_rel) row of length kv_rows.
  __shared__ float s_max[k_block / 32];
  __shared__ float s_sum[k_block / 32];

  const int row_id = blockIdx.x;
  const int h = row_id / q_count;
  const int qr = row_id % q_count;
  const int q_idx = q_start + qr;
  float* row_scores = scores + (std::size_t(h) * q_count + qr) * kv_rows;
  __nv_bfloat16* row_probs = probs_bf16 + (std::size_t(h) * q_count + qr) * kv_rows;

  const bool q_is_tracked =
      (guide.log_weights != nullptr && q_idx >= guide.guide_start && q_idx < guide.guide_start + guide.tracked_count);
  const float q_guide_w = q_is_tracked ? guide.log_weights[q_idx - guide.guide_start] : 0.0f;

  float local_max = -1e30f;
  for (int k = threadIdx.x; k < kv_rows; k += k_block) {
    float val = row_scores[k];
    bool masked = false;
    if (causal && k > q_idx) masked = true;
    if (sliding_window > 0 && (q_idx - k) >= sliding_window) masked = true;
    if (key_mask != nullptr && key_mask[k] == 0) masked = true;
    if (masked) {
      val = -1e30f;
    } else if (guide.log_weights != nullptr) {
      if (q_idx < guide.guide_start && k >= guide.guide_start && k < guide.guide_start + guide.tracked_count) {
        val += guide.log_weights[k - guide.guide_start];
      } else if (q_is_tracked && k < guide.guide_start) {
        val += q_guide_w;
      }
    }
    row_scores[k] = val;
    local_max = fmaxf(local_max, val);
  }
  for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  if ((threadIdx.x & 31) == 0) s_max[threadIdx.x >> 5] = local_max;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (k_block >> 5)) ? s_max[threadIdx.x] : -1e30f;
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (threadIdx.x == 0) s_max[0] = v;
  }
  __syncthreads();
  const float rmax = s_max[0];

  float local_sum = 0.0f;
  for (int k = threadIdx.x; k < kv_rows; k += k_block) {
    const float v = row_scores[k];
    const float e = (v <= -1e29f) ? 0.0f : expf(v - rmax);
    row_scores[k] = e;
    local_sum += e;
  }
  for (int off = 16; off > 0; off >>= 1) local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off);
  if ((threadIdx.x & 31) == 0) s_sum[threadIdx.x >> 5] = local_sum;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = (threadIdx.x < (k_block >> 5)) ? s_sum[threadIdx.x] : 0.0f;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_sum[0] = (v > 0.0f) ? (1.0f / v) : 0.0f;
  }
  __syncthreads();
  const float inv_sum = s_sum[0];
  for (int k = threadIdx.x; k < kv_rows; k += k_block) {
    row_probs[k] = __float2bfloat16_rn(row_scores[k] * inv_sum);
  }
}

__global__ void transpose_thd_to_htd_kernel(const __nv_bfloat16* src, int rows, int heads, int hd, int row_begin,
                                            int row_count, __nv_bfloat16* dst) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(heads) * row_count * hd;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % hd);
  const std::size_t hr = idx / hd;
  const int r = static_cast<int>(hr % row_count);
  const int h = static_cast<int>(hr / row_count);
  dst[idx] = src[(std::size_t(row_begin + r) * heads + h) * hd + d];
}

__global__ void transpose_htd_to_thd_kernel(const __nv_bfloat16* src, int heads, int row_begin, int row_count,
                                            int hd, __nv_bfloat16* dst) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(row_count) * heads * hd;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % hd);
  const std::size_t rh = idx / hd;
  const int h = static_cast<int>(rh % heads);
  const int r = static_cast<int>(rh / heads);
  dst[(std::size_t(row_begin + r) * heads + h) * hd + d] = src[(std::size_t(h) * row_count + r) * hd + d];
}

__global__ void f32_to_bf16_kernel(const float* s, __nv_bfloat16* d, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < n) d[i] = __float2bfloat16_rn(s[i]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* s, float* d, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i < n) d[i] = __bfloat162float(s[i]);
}

__global__ void f32_bias_to_bf16_kernel(const float* __restrict__ src, const __nv_bfloat16* __restrict__ bias,
                                        __nv_bfloat16* __restrict__ dst, int rows, int cols) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t n = std::size_t(rows) * cols;
  if (i >= n) return;
  float v = src[i];
  if (bias != nullptr) v += __bfloat162float(bias[i % static_cast<std::size_t>(cols)]);
  dst[i] = __float2bfloat16_rn(v);
}

__global__ void euler_cfg_step_kernel(float* __restrict__ x, const float* __restrict__ x0_uncond,
                                      const float* __restrict__ x0_cond, float cfg_scale,
                                      const float* __restrict__ x0_stg, float stg_scale,
                                      const float* __restrict__ x0_mod, float mod_scale,
                                      float sigma, float dt, const float* __restrict__ mask, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (i >= n) return;
  const float xi = x[i];
  const float cond = x0_cond[i];
  float denoised = cond;
  if (x0_uncond != nullptr && cfg_scale != 1.0f) {
    const float unc = x0_uncond[i];
    denoised = unc + (cond - unc) * cfg_scale;
  }
  if (x0_stg != nullptr && stg_scale != 0.0f) {
    denoised += (cond - x0_stg[i]) * stg_scale;
  }
  if (x0_mod != nullptr && mod_scale != 1.0f) {
    denoised += (cond - x0_mod[i]) * (mod_scale - 1.0f);
  }
  const float m = (mask != nullptr) ? mask[i] : 1.0f;
  const float d = (xi - denoised) / sigma;
  // Masked tokens advance proportionally less; at m=0 denoised is unchanged (ComfyUI denoise_mask).
  x[i] = xi + d * dt * m;
}

__global__ void scale_inplace_bf16_kernel(__nv_bfloat16* __restrict__ x, float scale, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx < n) x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) * scale);
}

__global__ void fill_i32_kernel(std::int32_t* __restrict__ dst, std::int32_t value, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  if (idx < n) dst[idx] = value;
}

__global__ void sinusoidal_t_emb_batch_kernel(const float* __restrict__ ts, int count, int dim,
                                            __nv_bfloat16* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(count) * dim;
  if (idx >= total) return;
  const int row = static_cast<int>(idx / dim);
  const int col = static_cast<int>(idx % dim);
  const int half = dim >> 1;
  const int freq_idx = col % half;
  const double log10k = 9.21034037197618273607;  // ln(10000)
  const double ang = static_cast<double>(ts[row]) * exp(-log10k * static_cast<double>(freq_idx) / half);
  const float val = (col < half) ? static_cast<float>(cos(ang)) : static_cast<float>(sin(ang));
  out[idx] = __float2bfloat16_rn(val);
}

__global__ void pack_per_token_rms_kernel(const __nv_bfloat16* __restrict__ layers_ptd, int num_layers, int seq_len,
                                          int valid_len, int dim, float eps, float out_scale, bool dim_then_layer,
                                          __nv_bfloat16* __restrict__ out) {
  // 1 warp per (token, layer) pair.
  const int warp_id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  const int total_pairs = valid_len * num_layers;
  if (warp_id >= total_pairs) return;

  const int t = warp_id / num_layers;
  const int l = warp_id % num_layers;
  const int src_t = (seq_len - valid_len) + t;
  const __nv_bfloat16* src_row = layers_ptd + (std::size_t(l) * seq_len + src_t) * dim;

  float sq = 0.0f;
  for (int d = lane; d < dim; d += 32) {
    const float v = __bfloat162float(src_row[d]);
    sq += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
  const float factor = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / static_cast<float>(dim) + eps) * out_scale;

  __nv_bfloat16* dst_row = out + std::size_t(t) * num_layers * dim;
  for (int d = lane; d < dim; d += 32) {
    const float v = __bfloat162float(src_row[d]) * factor;
    const std::size_t col = dim_then_layer ? (std::size_t(d) * num_layers + l) : (std::size_t(l) * dim + d);
    dst_row[col] = __float2bfloat16_rn(v);
  }
}

__global__ void tile_registers_kernel(const __nv_bfloat16* __restrict__ valid_tokens, int valid_len,
                                      const __nv_bfloat16* __restrict__ registers, int num_registers, int padded_len,
                                      int dim, __nv_bfloat16* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_block + threadIdx.x;
  const std::size_t total = std::size_t(padded_len) * dim;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / dim);
  const int d = static_cast<int>(idx % dim);
  if (t < valid_len) {
    out[idx] = valid_tokens[idx];
  } else {
    const int reg_row = t % num_registers;
    out[idx] = registers[std::size_t(reg_row) * dim + d];
  }
}

double log_base(double x, double base) { return std::log(x) / std::log(base); }

}  // namespace

std::size_t LinearWeight::raw_bytes() const noexcept {
  const std::size_t n = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
  switch (format) {
    case WeightFormat::bf16: return n * 2u;
    case WeightFormat::f8_e4m3: return n;
    case WeightFormat::gguf_q8_0: return (n / 32u) * 34u;
    case WeightFormat::gguf_q4_k: return (n / 256u) * 144u;
    case WeightFormat::gguf_q5_k: return (n / 256u) * 176u;
    case WeightFormat::gguf_q6_k: return (n / 256u) * 210u;
    case WeightFormat::i8_convrot: return n;
  }
  return 0;
}

void dequantize_weight_to_bf16(const LinearWeight& w, __nv_bfloat16* out_bf16, cudaStream_t stream) {
  const std::size_t n = static_cast<std::size_t>(w.rows) * static_cast<std::size_t>(w.cols);
  if (n == 0) return;
  const auto* src = static_cast<const std::uint8_t*>(w.data);
  const unsigned blocks = blocks_for(n, k_block);
  switch (w.format) {
    case WeightFormat::bf16:
      CUDA_CHECK(cudaMemcpyAsync(out_bf16, w.data, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
      return;
    case WeightFormat::f8_e4m3:
      dequant_f8_e4m3_kernel<<<blocks, k_block, 0, stream>>>(src, w.weight_scale, out_bf16, n);
      CUDA_CHECK(cudaGetLastError());
      return;
    case WeightFormat::gguf_q8_0:
      dequant_q8_0_kernel<<<blocks, k_block, 0, stream>>>(src, out_bf16, n);
      CUDA_CHECK(cudaGetLastError());
      return;
    case WeightFormat::gguf_q4_k:
      dequant_q4_k_kernel<<<blocks, k_block, 0, stream>>>(src, out_bf16, n);
      CUDA_CHECK(cudaGetLastError());
      return;
    case WeightFormat::gguf_q5_k:
      dequant_q5_k_kernel<<<blocks, k_block, 0, stream>>>(src, out_bf16, n);
      CUDA_CHECK(cudaGetLastError());
      return;
    case WeightFormat::gguf_q6_k:
      dequant_q6_k_kernel<<<blocks, k_block, 0, stream>>>(src, out_bf16, n);
      CUDA_CHECK(cudaGetLastError());
      return;
    case WeightFormat::i8_convrot:
      linear::int8::dequantize_weight(w.i8_w, nullptr, stream);  // unused path
      throw std::invalid_argument("ltx23 ops: i8_convrot cannot dequantize directly to bf16 scratch");
  }
}

// Merge active LoRA deltas into pre-dequantized BF16 weights, using tiled FP32 accumulation when scratch fits.
static void merge_loras_to_bf16(int rows, int cols, __nv_bfloat16* w_bf16, std::span<const LoraDelta> loras,
                                int max_lora_rank, float* lora_f32_scratch, std::size_t lora_f32_elems,
                                void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  const std::size_t a_cap = std::size_t(cols) * max_lora_rank;
  const std::size_t row_stride = std::size_t(cols) + max_lora_rank;
  const std::size_t rem = (lora_f32_scratch != nullptr && lora_f32_elems > a_cap) ? (lora_f32_elems - a_cap) : 0u;
  const int tile_rows = static_cast<int>(std::min<std::size_t>(rows, rem / row_stride));
  if (tile_rows >= 1) {
    for (int r0 = 0; r0 < rows; r0 += tile_rows) {
      const int tr = std::min(tile_rows, rows - r0);
      const std::size_t tile_w_n = std::size_t(tr) * cols;
      float* d_wtile = lora_f32_scratch;
      float* d_btile = d_wtile + tile_w_n;
      float* d_a_f32 = d_btile + std::size_t(tr) * max_lora_rank;
      bf16_to_f32_kernel<<<blocks_for(tile_w_n, k_block), k_block, 0, stream>>>(
          w_bf16 + std::size_t(r0) * cols, d_wtile, tile_w_n);
      for (const LoraDelta& ld : loras) {
        if (ld.rank <= 0 || ld.scale == 0.0f) continue;
        const std::size_t b_tile_n = std::size_t(tr) * ld.rank;
        const std::size_t a_n = std::size_t(ld.rank) * cols;
        bf16_to_f32_kernel<<<blocks_for(b_tile_n, k_block), k_block, 0, stream>>>(
            ld.b + std::size_t(r0) * ld.rank, d_btile, b_tile_n);
        bf16_to_f32_kernel<<<blocks_for(a_n, k_block), k_block, 0, stream>>>(ld.a, d_a_f32, a_n);
        linear::dense_gemm(linear::DenseGemm{
            .w = d_a_f32,
            .x = d_btile,
            .y = d_wtile,
            .m = tr,
            .n = cols,
            .k = ld.rank,
            .ab_type = CUDA_R_32F,
            .cd_type = CUDA_R_32F,
            .compute = CUBLAS_COMPUTE_32F,
            .alpha = ld.scale,
            .beta = 1.0f,
            .workspace = blas_ws,
            .workspace_bytes = blas_ws_bytes,
            .trans_w = false,
            .trans_x = false,
        }, stream);
      }
      f32_to_bf16_kernel<<<blocks_for(tile_w_n, k_block), k_block, 0, stream>>>(
          d_wtile, w_bf16 + std::size_t(r0) * cols, tile_w_n);
    }
    CUDA_CHECK(cudaGetLastError());
    return;
  }
  for (const LoraDelta& ld : loras) {
    if (ld.rank <= 0 || ld.scale == 0.0f) continue;
    linear::dense_gemm(linear::DenseGemm{
        .w = ld.a,
        .x = ld.b,
        .y = w_bf16,
        .m = rows,
        .n = cols,
        .k = ld.rank,
        .ab_type = CUDA_R_16BF,
        .cd_type = CUDA_R_16BF,
        .compute = CUBLAS_COMPUTE_32F,
        .alpha = ld.scale,
        .beta = 1.0f,
        .workspace = blas_ws,
        .workspace_bytes = blas_ws_bytes,
        .trans_w = false,
        .trans_x = false,
    }, stream);
  }
}

void run_linear(const __nv_bfloat16* x_bf16, int m, const LinearWeight& w, __nv_bfloat16* y_bf16,
                __nv_bfloat16* w_scratch_bf16, std::span<const LoraDelta> loras, __nv_bfloat16* lora_scratch,
                void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream,
                float* f32_out_scratch, std::size_t f32_out_elems,
                float* lora_f32_scratch, std::size_t lora_f32_elems,
                void* act_i8_scratch, std::size_t act_i8_scratch_bytes) {
  if (m <= 0 || w.rows <= 0 || w.cols <= 0) return;

  bool has_active_lora = false;
  int max_lora_rank = 0;
  for (const LoraDelta& ld : loras) {
    if (ld.rank > 0 && ld.scale != 0.0f) {
      if (ld.rows != w.rows || ld.cols != w.cols) {
        throw std::runtime_error("ltx23 run_linear: LoRA delta shape mismatch");
      }
      has_active_lora = true;
      max_lora_rank = std::max(max_lora_rank, ld.rank);
    }
  }

  bool loras_merged = false;
  if (w.format == WeightFormat::i8_convrot) {
    const std::size_t need = linear::int8::coded_bytes(linear::Input::plain, m, w.cols);
    void* i8_buf = (act_i8_scratch != nullptr) ? act_i8_scratch : static_cast<void*>(w_scratch_bf16);
    if (i8_buf == nullptr || (act_i8_scratch != nullptr && need > act_i8_scratch_bytes)) {
      throw std::runtime_error("ltx23 run_linear: i8_convrot activation scratch insufficient (need " +
                               std::to_string(need) + ", avail " + std::to_string(act_i8_scratch_bytes) + ")");
    }
    const linear::Coded xc = linear::int8::quantize(linear::Input::plain, x_bf16, m, w.cols, i8_buf, stream);
    linear::int8::multiply(xc, w.i8_w, y_bf16, stream);
  } else {
    const __nv_bfloat16* w_bf16 = nullptr;
    if (has_active_lora && w_scratch_bf16 != nullptr) {
      if (w.format == WeightFormat::bf16) {
        CUDA_CHECK(cudaMemcpyAsync(w_scratch_bf16, w.data, std::size_t(w.rows) * w.cols * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      } else {
        dequantize_weight_to_bf16(w, w_scratch_bf16, stream);
      }
      merge_loras_to_bf16(w.rows, w.cols, w_scratch_bf16, loras, max_lora_rank, lora_f32_scratch,
                          lora_f32_elems, blas_ws, blas_ws_bytes, stream);
      w_bf16 = w_scratch_bf16;
      loras_merged = true;
    } else if (w.format == WeightFormat::bf16) {
      w_bf16 = static_cast<const __nv_bfloat16*>(w.data);
    } else {
      if (w_scratch_bf16 == nullptr) {
        throw std::invalid_argument("ltx23 run_linear: missing w_scratch_bf16 for quantized weight");
      }
      dequantize_weight_to_bf16(w, w_scratch_bf16, stream);
      w_bf16 = w_scratch_bf16;
    }

    if (f32_out_scratch != nullptr && std::size_t(m) * static_cast<std::size_t>(w.rows) <= f32_out_elems) {
      linear::dense_gemm(linear::DenseGemm{
          .w = w_bf16,
          .x = x_bf16,
          .y = f32_out_scratch,
          .bias = nullptr,
          .m = m,
          .n = w.rows,
          .k = w.cols,
          .ab_type = CUDA_R_16BF,
          .cd_type = CUDA_R_32F,
          .compute = CUBLAS_COMPUTE_32F,
          .workspace = blas_ws,
          .workspace_bytes = blas_ws_bytes,
          .trans_w = true,
          .trans_x = false,
      }, stream);
      const std::size_t out_n = std::size_t(m) * static_cast<std::size_t>(w.rows);
      f32_bias_to_bf16_kernel<<<blocks_for(out_n, k_block), k_block, 0, stream>>>(
          f32_out_scratch, w.bias, y_bf16, m, w.rows);
      CUDA_CHECK(cudaGetLastError());
    } else {
      linear::dense_gemm(linear::DenseGemm{
          .w = w_bf16,
          .x = x_bf16,
          .y = y_bf16,
          .bias = w.bias,
          .m = m,
          .n = w.rows,
          .k = w.cols,
          .ab_type = CUDA_R_16BF,
          .cd_type = CUDA_R_16BF,
          .compute = CUBLAS_COMPUTE_32F,
          .workspace = blas_ws,
          .workspace_bytes = blas_ws_bytes,
          .trans_w = true,
          .trans_x = false,
      }, stream);
    }
  }

  if (loras_merged) return;

  for (const LoraDelta& ld : loras) {
    if (ld.rank <= 0 || ld.scale == 0.0f) continue;
    if (ld.rows != w.rows || ld.cols != w.cols) {
      throw std::runtime_error("ltx23 run_linear: LoRA delta shape mismatch");
    }
    if (lora_scratch == nullptr) {
      throw std::invalid_argument("ltx23 run_linear: missing lora_scratch");
    }
    // tmp[m, rank] = x[m, cols] @ A[rank, cols]^T
    linear::dense_gemm(linear::DenseGemm{
        .w = ld.a,
        .x = x_bf16,
        .y = lora_scratch,
        .m = m,
        .n = ld.rank,
        .k = w.cols,
        .ab_type = CUDA_R_16BF,
        .cd_type = CUDA_R_16BF,
        .compute = CUBLAS_COMPUTE_32F,
        .workspace = blas_ws,
        .workspace_bytes = blas_ws_bytes,
        .trans_w = true,
        .trans_x = false,
    }, stream);
    // y[m, rows] += scale * (tmp[m, rank] @ B[rows, rank]^T)
    linear::dense_gemm(linear::DenseGemm{
        .w = ld.b,
        .x = lora_scratch,
        .y = y_bf16,
        .m = m,
        .n = w.rows,
        .k = ld.rank,
        .ab_type = CUDA_R_16BF,
        .cd_type = CUDA_R_16BF,
        .compute = CUBLAS_COMPUTE_32F,
        .alpha = ld.scale,
        .beta = 1.0f,
        .workspace = blas_ws,
        .workspace_bytes = blas_ws_bytes,
        .trans_w = true,
        .trans_x = false,
    }, stream);
  }
}

void rms_norm_bf16(const __nv_bfloat16* x, int rows, int dim, float eps, const __nv_bfloat16* weight,
                   bool add_one, __nv_bfloat16* out, cudaStream_t stream) {
  if (rows <= 0) return;
  rms_norm_kernel<<<static_cast<unsigned>(rows), k_block, 0, stream>>>(x, dim, eps, weight, add_one, out);
  CUDA_CHECK(cudaGetLastError());
}

void rms_adaln_bf16(const __nv_bfloat16* x, const __nv_bfloat16* shift, const __nv_bfloat16* scale, int rows, int dim,
                    float eps, int mod_rows, int patches_per_frame, __nv_bfloat16* out, cudaStream_t stream) {
  if (rows <= 0) return;
  rms_adaln_kernel<<<static_cast<unsigned>(rows), k_block, 0, stream>>>(
      x, shift, scale, dim, eps, mod_rows, patches_per_frame, out);
  CUDA_CHECK(cudaGetLastError());
}

void apply_shift_scale_bf16(const __nv_bfloat16* x, const __nv_bfloat16* shift, const __nv_bfloat16* scale, int rows,
                            int dim, int mod_rows, __nv_bfloat16* out, cudaStream_t stream) {
  const std::size_t n = std::size_t(rows) * dim;
  if (n == 0) return;
  apply_shift_scale_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(x, shift, scale, rows, dim, mod_rows, out);
  CUDA_CHECK(cudaGetLastError());
}

void residual_gate_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* gate, int rows, int dim,
                            int mod_rows, int patches_per_frame, cudaStream_t stream) {
  const std::size_t n = std::size_t(rows) * dim;
  if (n == 0) return;
  residual_gate_add_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(
      x, y, gate, rows, dim, mod_rows, patches_per_frame);
  CUDA_CHECK(cudaGetLastError());
}

void residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  residual_add_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(x, delta, count);
  CUDA_CHECK(cudaGetLastError());
}

void layer_norm_noaffine_bf16(const __nv_bfloat16* x, int rows, int dim, float eps, __nv_bfloat16* out,
                              cudaStream_t stream) {
  if (rows <= 0) return;
  layer_norm_noaffine_kernel<<<static_cast<unsigned>(rows), k_block, 0, stream>>>(x, dim, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

void silu_inplace_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  silu_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_inplace_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  gelu_tanh_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(x, count);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                     cudaStream_t stream) {
  if (count == 0) return;
  swiglu_mul_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(gate, up, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void geglu_tanh_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                         cudaStream_t stream) {
  if (count == 0) return;
  geglu_tanh_mul_kernel<<<blocks_for(count, k_block), k_block, 0, stream>>>(gate, up, out, count);
  CUDA_CHECK(cudaGetLastError());
}

void apply_head_gates_bf16(__nv_bfloat16* attn_out, const __nv_bfloat16* gate_logits, int tokens, int heads,
                           int head_dim, cudaStream_t stream) {
  const std::size_t n = std::size_t(tokens) * heads * head_dim;
  if (n == 0) return;
  head_gates_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(attn_out, gate_logits, tokens, heads, head_dim);
  CUDA_CHECK(cudaGetLastError());
}

void gather_adaln_params_bf16(const float* table_f32, int table_rows, const __nv_bfloat16* ts_bf16, int ts_rows,
                              int total_params, int param_begin, int param_count, int dim,
                              __nv_bfloat16* out_bf16, cudaStream_t stream) {
  (void)table_rows;
  const std::size_t n = std::size_t(ts_rows) * param_count * dim;
  if (n == 0) return;
  gather_adaln_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(
      table_f32, ts_bf16, ts_rows, total_params, param_begin, param_count, dim, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

RopeTables build_llama_rope_1d(int tokens, int head_dim, double theta, double scale) {
  RopeTables out;
  out.tokens = tokens;
  out.half_dim = head_dim / 2;
  out.cos_half.resize(std::size_t(tokens) * out.half_dim);
  out.sin_half.resize(std::size_t(tokens) * out.half_dim);

  std::vector<double> inv_freq(out.half_dim);
  for (int i = 0; i < out.half_dim; ++i) {
    inv_freq[i] = 1.0 / (std::pow(theta, (2.0 * i) / static_cast<double>(head_dim)) * scale);
  }
  for (int t = 0; t < tokens; ++t) {
    for (int i = 0; i < out.half_dim; ++i) {
      const double ang = static_cast<double>(t) * inv_freq[i];
      out.cos_half[std::size_t(t) * out.half_dim + i] = __float2bfloat16_rn(static_cast<float>(std::cos(ang)));
      out.sin_half[std::size_t(t) * out.half_dim + i] = __float2bfloat16_rn(static_cast<float>(std::sin(ang)));
    }
  }
  return out;
}

RopeTables build_ltx_rope(int n_dims, int tokens, const double* coords_start, const double* coords_end,
                          const double* max_pos, int inner_dim, double theta, bool split_mode,
                          bool exp2_spacing) {
  const int n_elem = 2 * n_dims;
  const int freq_len = inner_dim / n_elem;
  const int expected_half = inner_dim / 2;
  const int current_freqs = freq_len * n_dims;
  const int pad_size = expected_half - current_freqs;

  std::vector<double> indices(freq_len);
  constexpr double k_pi_half = 3.14159265358979323846 * 0.5;
  if (exp2_spacing) {
    for (int i = 0; i < freq_len; ++i) {
      indices[i] = (1.0 / std::pow(theta, static_cast<double>(i * n_elem) / inner_dim)) * k_pi_half;
    }
  } else {
    const double l0 = log_base(1.0, theta);
    const double l1 = log_base(theta, theta);
    for (int i = 0; i < freq_len; ++i) {
      const double u = (freq_len > 1) ? (l0 + (l1 - l0) * (static_cast<double>(i) / (freq_len - 1))) : l0;
      indices[i] = std::pow(theta, u) * k_pi_half;
    }
  }

  RopeTables out;
  out.tokens = tokens;
  out.half_dim = expected_half;
  out.cos_half.resize(std::size_t(tokens) * expected_half);
  out.sin_half.resize(std::size_t(tokens) * expected_half);

  const int front_pad = split_mode ? pad_size : (pad_size / 2);
  const __nv_bfloat16 one_bf = __float2bfloat16_rn(1.0f);
  const __nv_bfloat16 zero_bf = __float2bfloat16_rn(0.0f);

  for (int t = 0; t < tokens; ++t) {
    const std::size_t base = std::size_t(t) * expected_half;
    for (int p = 0; p < front_pad; ++p) {
      out.cos_half[base + p] = one_bf;
      out.sin_half[base + p] = zero_bf;
    }
    int col = front_pad;
    for (int f = 0; f < freq_len; ++f) {
      for (int d = 0; d < n_dims; ++d) {
        const double cs = coords_start[std::size_t(d) * tokens + t];
        const double pos = (coords_end != nullptr)
                               ? 0.5 * (cs + coords_end[std::size_t(d) * tokens + t])
                               : cs;
        const double frac = pos / max_pos[d];
        const double ang = indices[f] * (exp2_spacing ? frac : (2.0 * frac - 1.0));
        out.cos_half[base + col] = __float2bfloat16_rn(static_cast<float>(std::cos(ang)));
        out.sin_half[base + col] = __float2bfloat16_rn(static_cast<float>(std::sin(ang)));
        ++col;
      }
    }
    for (; col < expected_half; ++col) {
      out.cos_half[base + col] = one_bf;
      out.sin_half[base + col] = zero_bf;
    }
  }
  return out;
}

void apply_rope_bf16(__nv_bfloat16* x, const __nv_bfloat16* cos_tbl, const __nv_bfloat16* sin_tbl, int tokens,
                     int heads, int head_dim, bool tbl_has_heads, bool split_mode, cudaStream_t stream) {
  const std::size_t total = std::size_t(tokens) * heads * (head_dim / 2);
  if (total == 0) return;
  apply_rope_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(
      x, cos_tbl, sin_tbl, tokens, heads, head_dim, tbl_has_heads, split_mode);
  CUDA_CHECK(cudaGetLastError());
}

std::size_t attention_scratch_bytes(int q_rows, int kv_rows, int q_heads, int head_dim) {
  const int qt = std::min(std::max(q_rows, 1), k_attn_q_tile);
  const std::size_t k_bytes = std::size_t(q_heads) * kv_rows * head_dim * sizeof(__nv_bfloat16);
  const std::size_t v_bytes = k_bytes;
  const std::size_t q_tile_bytes = std::size_t(q_heads) * qt * head_dim * sizeof(__nv_bfloat16);
  const std::size_t o_tile_bytes = q_tile_bytes;
  const std::size_t scores_bytes = std::size_t(q_heads) * qt * kv_rows * sizeof(float);
  const std::size_t probs_bytes = std::size_t(q_heads) * qt * kv_rows * sizeof(__nv_bfloat16);
  return round_up(k_bytes + 256, std::size_t(256)) + round_up(v_bytes + 256, std::size_t(256)) +
         round_up(q_tile_bytes + 256, std::size_t(256)) + round_up(o_tile_bytes + 256, std::size_t(256)) +
         round_up(scores_bytes + 256, std::size_t(256)) + round_up(probs_bytes + 256, std::size_t(256));
}

void run_attention_bf16(const AttentionArgs& a, cudaStream_t stream) {
  if (a.q_rows <= 0 || a.kv_rows <= 0) return;
  if (a.q_heads % a.kv_heads != 0) throw std::invalid_argument("ltx23 attn: q_heads not divisible by kv_heads");
  auto is_aligned16 = [](const void* p) noexcept { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; };
  if (!a.causal && a.sliding_window <= 0 && a.key_mask == nullptr && a.guide.log_weights == nullptr &&
      (a.head_dim == 64 || a.head_dim == 72 || a.head_dim == 128) && (a.q_heads * a.head_dim) % 8 == 0 &&
      (a.kv_heads * a.head_dim) % 8 == 0 && is_aligned16(a.q) && is_aligned16(a.k) && is_aligned16(a.v) &&
      is_aligned16(a.out)) {
    flash::Args fa;
    fa.q = const_cast<__nv_bfloat16*>(a.q);
    fa.k = const_cast<__nv_bfloat16*>(a.k);
    fa.v = a.v;
    fa.row_stride = static_cast<long long>(a.q_heads) * a.head_dim;
    fa.head_stride = a.head_dim;
    fa.rows = a.q_rows;
    fa.q_heads = a.q_heads;
    fa.kv_heads = a.kv_heads;
    fa.head_dim = a.head_dim;
    fa.kv_rows = a.kv_rows;
    fa.kv_row_stride = static_cast<long long>(a.kv_heads) * a.head_dim;
    fa.kv_head_stride = a.head_dim;
    fa.norm = flash::Norm::none;
    fa.mask = flash::Mask::full;
    fa.out = a.out;
    flash::attend(fa, stream);
    return;
  }
  const std::size_t needed = attention_scratch_bytes(a.q_rows, a.kv_rows, a.q_heads, a.head_dim);
  if (a.scratch_bytes < needed) {
    throw std::invalid_argument("ltx23 attn: scratch_bytes too small");
  }

  auto* base = static_cast<std::byte*>(a.scratch);
  std::size_t off = 0;
  auto take = [&](std::size_t bytes) -> void* {
    void* p = base + off;
    off += round_up(bytes, std::size_t(256));
    return p;
  };
  const int qt = std::min(a.q_rows, k_attn_q_tile);
  auto* k_htd = static_cast<__nv_bfloat16*>(take(std::size_t(a.q_heads) * a.kv_rows * a.head_dim * 2));
  auto* v_htd = static_cast<__nv_bfloat16*>(take(std::size_t(a.q_heads) * a.kv_rows * a.head_dim * 2));
  auto* q_htd = static_cast<__nv_bfloat16*>(take(std::size_t(a.q_heads) * qt * a.head_dim * 2));
  auto* o_htd = static_cast<__nv_bfloat16*>(take(std::size_t(a.q_heads) * qt * a.head_dim * 2));
  auto* scores = static_cast<float*>(take(std::size_t(a.q_heads) * qt * a.kv_rows * sizeof(float)));
  auto* probs = static_cast<__nv_bfloat16*>(take(std::size_t(a.q_heads) * qt * a.kv_rows * 2));

  // Repack K/V [kv_rows, kv_heads, head_dim] -> [kv_heads, kv_rows, head_dim] (and replicate for GQA via head stride 0 or direct).
  const int gqa_group = a.q_heads / a.kv_heads;
  {
    const std::size_t tot_kv = std::size_t(a.kv_heads) * a.kv_rows * a.head_dim;
    transpose_thd_to_htd_kernel<<<blocks_for(tot_kv, k_block), k_block, 0, stream>>>(
        a.k, a.kv_rows, a.kv_heads, a.head_dim, 0, a.kv_rows, k_htd);
    transpose_thd_to_htd_kernel<<<blocks_for(tot_kv, k_block), k_block, 0, stream>>>(
        a.v, a.kv_rows, a.kv_heads, a.head_dim, 0, a.kv_rows, v_htd);
    CUDA_CHECK(cudaGetLastError());
  }

  const float scale = 1.0f / std::sqrt(static_cast<float>(a.head_dim));
  const std::size_t head_kv_elems = std::size_t(a.kv_rows) * a.head_dim;

  for (int q_begin = 0; q_begin < a.q_rows; q_begin += qt) {
    const int q_cnt = std::min(qt, a.q_rows - q_begin);
    const std::size_t tot_q = std::size_t(a.q_heads) * q_cnt * a.head_dim;
    transpose_thd_to_htd_kernel<<<blocks_for(tot_q, k_block), k_block, 0, stream>>>(
        a.q, a.q_rows, a.q_heads, a.head_dim, q_begin, q_cnt, q_htd);
    CUDA_CHECK(cudaGetLastError());

    const std::size_t head_q_elems = std::size_t(q_cnt) * a.head_dim;
    const std::size_t head_sc_elems = std::size_t(q_cnt) * a.kv_rows;
    for (int h = 0; h < a.q_heads; ++h) {
      const int kvh = h / gqa_group;
      // scores[h] [q_cnt, kv_rows] = scale * Q_h[q_cnt, D] @ K_kvh[kv_rows, D]^T
      linear::dense_gemm(linear::DenseGemm{
          .w = k_htd + std::size_t(kvh) * head_kv_elems,
          .x = q_htd + std::size_t(h) * head_q_elems,
          .y = scores + std::size_t(h) * head_sc_elems,
          .m = q_cnt,
          .n = a.kv_rows,
          .k = a.head_dim,
          .ab_type = CUDA_R_16BF,
          .cd_type = CUDA_R_32F,
          .compute = CUBLAS_COMPUTE_32F,
          .alpha = scale,
          .workspace = a.blas_ws,
          .workspace_bytes = a.blas_ws_bytes,
          .trans_w = true,
          .trans_x = false,
      }, stream);
    }

    attn_mask_softmax_kernel<<<static_cast<unsigned>(a.q_heads * q_cnt), k_block, 0, stream>>>(
        scores, probs, a.q_heads, q_begin, q_cnt, a.kv_rows, a.causal, a.sliding_window, a.key_mask, a.guide);
    CUDA_CHECK(cudaGetLastError());

    for (int h = 0; h < a.q_heads; ++h) {
      const int kvh = h / gqa_group;
      // o_h[q_cnt, D] = probs_h[q_cnt, kv_rows] @ V_kvh[kv_rows, D]
      linear::dense_gemm(linear::DenseGemm{
          .w = v_htd + std::size_t(kvh) * head_kv_elems,
          .x = probs + std::size_t(h) * head_sc_elems,
          .y = o_htd + std::size_t(h) * head_q_elems,
          .m = q_cnt,
          .n = a.head_dim,
          .k = a.kv_rows,
          .ab_type = CUDA_R_16BF,
          .cd_type = CUDA_R_16BF,
          .compute = CUBLAS_COMPUTE_32F,
          .workspace = a.blas_ws,
          .workspace_bytes = a.blas_ws_bytes,
          .trans_w = false,
          .trans_x = false,
      }, stream);
    }

    transpose_htd_to_thd_kernel<<<blocks_for(tot_q, k_block), k_block, 0, stream>>>(
        o_htd, a.q_heads, q_begin, q_cnt, a.head_dim, a.out);
    CUDA_CHECK(cudaGetLastError());
  }
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f32_to_bf16_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_to_f32_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void scale_inplace_bf16(__nv_bfloat16* x, float scale, std::size_t n, cudaStream_t stream) {
  if (n == 0 || scale == 1.0f) return;
  scale_inplace_bf16_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(x, scale, n);
  CUDA_CHECK(cudaGetLastError());
}

void fill_i32(std::int32_t* dst, std::int32_t value, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  fill_i32_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(dst, value, n);
  CUDA_CHECK(cudaGetLastError());
}

void sinusoidal_t_emb_batch_bf16(const float* timesteps_scaled, int count, int dim, __nv_bfloat16* out_bf16,
                                 cudaStream_t stream) {
  const std::size_t total = std::size_t(count) * dim;
  if (total == 0) return;
  sinusoidal_t_emb_batch_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(timesteps_scaled, count, dim,
                                                                                   out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void pack_per_token_rms_bf16(const __nv_bfloat16* layers_ptd, int num_layers, int seq_len, int valid_len, int dim,
                               float eps, float out_scale, bool dim_then_layer, __nv_bfloat16* out_bf16,
                               cudaStream_t stream) {
  const int total_pairs = valid_len * num_layers;
  if (total_pairs <= 0) return;
  const int blocks = (total_pairs + 7) / 8;
  pack_per_token_rms_kernel<<<blocks, k_block, 0, stream>>>(layers_ptd, num_layers, seq_len, valid_len, dim, eps,
                                                            out_scale, dim_then_layer, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void tile_registers_bf16(const __nv_bfloat16* valid_tokens, int valid_len, const __nv_bfloat16* registers,
                         int num_registers, int padded_len, int dim, __nv_bfloat16* out_bf16, cudaStream_t stream) {
  const std::size_t total = std::size_t(padded_len) * dim;
  if (total == 0) return;
  tile_registers_kernel<<<blocks_for(total, k_block), k_block, 0, stream>>>(valid_tokens, valid_len, registers,
                                                                           num_registers, padded_len, dim, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void sinusoidal_t_emb_f32(float t_scaled, int dim, __nv_bfloat16* dst_bf16, cudaStream_t stream) {
  const int half = dim / 2;
  std::vector<__nv_bfloat16> host(static_cast<std::size_t>(dim));
  const double log10k = std::log(10000.0);
  // ComfyUI Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0) -> [cos, sin]!
  for (int i = 0; i < half; ++i) {
    const double exponent = -log10k * static_cast<double>(i) / static_cast<double>(half);
    const double ang = static_cast<double>(t_scaled) * std::exp(exponent);
    host[static_cast<std::size_t>(i)] = __float2bfloat16_rn(static_cast<float>(std::cos(ang)));
    host[static_cast<std::size_t>(half + i)] = __float2bfloat16_rn(static_cast<float>(std::sin(ang)));
  }
  CUDA_CHECK(cudaMemcpyAsync(dst_bf16, host.data(), host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
}

void euler_cfg_step_f32(float* x, const float* x0_uncond, const float* x0_cond, float cfg_scale,
                        const float* x0_stg, float stg_scale, const float* x0_mod, float mod_scale,
                        float sigma, float sigma_next, const float* denoise_mask, std::size_t n,
                        cudaStream_t stream) {
  if (n == 0 || sigma <= 0.0f) return;
  const float dt = sigma_next - sigma;
  euler_cfg_step_kernel<<<blocks_for(n, k_block), k_block, 0, stream>>>(
      x, x0_uncond, x0_cond, cfg_scale, x0_stg, stg_scale, x0_mod, mod_scale, sigma, dt, denoise_mask, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::ltx23::ops
