#include "models/acestep/ops.h"

#include "core/check.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace h3::acestep::ops {
namespace {

inline int blocks_for(std::size_t n, int threads = 256) {
  return static_cast<int>((n + threads - 1) / threads);
}

constexpr int k_gemv_warps = 4;

template <bool OutF32>
__global__ void __launch_bounds__(k_gemv_warps * 32)
    bf16_gemv_kernel(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x,
                     const __nv_bfloat16* __restrict__ bias, const __nv_bfloat16* __restrict__ residual,
                     void* __restrict__ y_raw, int n, int k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * k_gemv_warps + warp;
  if (row >= n) return;

  const __nv_bfloat16* w_row = w + std::size_t(row) * k;
  float acc = 0.0f;
  const int vec_k = k >> 3;
  const auto* w4 = reinterpret_cast<const uint4*>(w_row);
  const auto* x4 = reinterpret_cast<const uint4*>(x);
  for (int i = lane; i < vec_k; i += 32) {
    const uint4 wu = w4[i];
    const uint4 xu = x4[i];
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf = __bfloat1622float2(wb[j]);
      const float2 xf = __bfloat1622float2(xb[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }
  for (int c = (vec_k << 3) + lane; c < k; c += 32) {
    acc = fmaf(__bfloat162float(w_row[c]), __bfloat162float(x[c]), acc);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);

  if (lane == 0) {
    if (bias) acc += __bfloat162float(bias[row]);
    if (residual) acc += __bfloat162float(residual[row]);
    if constexpr (OutF32) {
      static_cast<float*>(y_raw)[row] = acc;
    } else {
      static_cast<__nv_bfloat16*>(y_raw)[row] = __float2bfloat16_rn(acc);
    }
  }
}

__global__ void __launch_bounds__(k_gemv_warps * 32)
    bf16_gemv2_f32_kernel(const __nv_bfloat16* __restrict__ w, const __nv_bfloat16* __restrict__ x0,
                          const __nv_bfloat16* __restrict__ x1, float* __restrict__ y0,
                          float* __restrict__ y1, int n, int k) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * k_gemv_warps + warp;
  if (row >= n) return;

  const __nv_bfloat16* w_row = w + std::size_t(row) * k;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  const int vec_k = k >> 3;
  const auto* w4 = reinterpret_cast<const uint4*>(w_row);
  const auto* x4_0 = reinterpret_cast<const uint4*>(x0);
  const auto* x4_1 = reinterpret_cast<const uint4*>(x1);
  for (int i = lane; i < vec_k; i += 32) {
    const uint4 wu = w4[i];
    const uint4 u0 = x4_0[i];
    const uint4 u1 = x4_1[i];
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const auto* b0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
    const auto* b1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf = __bfloat1622float2(wb[j]);
      const float2 f0 = __bfloat1622float2(b0[j]);
      const float2 f1 = __bfloat1622float2(b1[j]);
      acc0 = fmaf(wf.x, f0.x, acc0);
      acc0 = fmaf(wf.y, f0.y, acc0);
      acc1 = fmaf(wf.x, f1.x, acc1);
      acc1 = fmaf(wf.y, f1.y, acc1);
    }
  }
  for (int c = (vec_k << 3) + lane; c < k; c += 32) {
    const float wv = __bfloat162float(w_row[c]);
    acc0 = fmaf(wv, __bfloat162float(x0[c]), acc0);
    acc1 = fmaf(wv, __bfloat162float(x1[c]), acc1);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, off);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, off);
  }
  if (lane == 0) {
    y0[row] = acc0;
    y1[row] = acc1;
  }
}

__global__ void __launch_bounds__(256)
    bf16_rms_norm_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ delta,
                         const __nv_bfloat16* __restrict__ weight, __nv_bfloat16* __restrict__ out,
                         int dim, float eps) {
  __shared__ float smem[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int vecs = dim >> 2;
  const std::size_t off = std::size_t(row) * dim;

  float ss = 0.0f;
  for (int i = tid; i < vecs; i += blockDim.x) {
    const uint2 xu = reinterpret_cast<const uint2*>(x + off)[i];
    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
    float2 f0 = __bfloat1622float2(xp[0]);
    float2 f1 = __bfloat1622float2(xp[1]);
    if (delta) {
      const uint2 du = reinterpret_cast<const uint2*>(delta + off)[i];
      const auto* dp = reinterpret_cast<const __nv_bfloat162*>(&du);
      const float2 d0 = __bfloat1622float2(dp[0]);
      const float2 d1 = __bfloat1622float2(dp[1]);
      f0.x += d0.x;
      f0.y += d0.y;
      f1.x += d1.x;
      f1.y += d1.y;
      uint2 sum_u;
      auto* sp = reinterpret_cast<__nv_bfloat162*>(&sum_u);
      sp[0] = __floats2bfloat162_rn(f0.x, f0.y);
      sp[1] = __floats2bfloat162_rn(f1.x, f1.y);
      reinterpret_cast<uint2*>(x + off)[i] = sum_u;
      f0 = __bfloat1622float2(sp[0]);
      f1 = __bfloat1622float2(sp[1]);
    }
    ss = fmaf(f0.x, f0.x, ss);
    ss = fmaf(f0.y, f0.y, ss);
    ss = fmaf(f1.x, f1.x, ss);
    ss = fmaf(f1.y, f1.y, ss);
  }
  for (int s = 16; s > 0; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
  if ((tid & 31) == 0) smem[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < (blockDim.x >> 5)) ? smem[tid] : 0.0f;
    for (int s = 16; s > 0; s >>= 1) v += __shfl_xor_sync(0xffffffffu, v, s);
    if (tid == 0) smem[0] = rsqrtf(v / float(dim) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  for (int i = tid; i < vecs; i += blockDim.x) {
    const uint2 xu = reinterpret_cast<const uint2*>(x + off)[i];
    const uint2 wu = reinterpret_cast<const uint2*>(weight)[i];
    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xu);
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wu);
    const float2 f0 = __bfloat1622float2(xp[0]);
    const float2 f1 = __bfloat1622float2(xp[1]);
    const float2 w0 = __bfloat1622float2(wp[0]);
    const float2 w1 = __bfloat1622float2(wp[1]);
    uint2 out_u;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
    op[0] = __floats2bfloat162_rn(__bfloat162float(__float2bfloat16_rn(f0.x * inv)) * w0.x,
                                  __bfloat162float(__float2bfloat16_rn(f0.y * inv)) * w0.y);
    op[1] = __floats2bfloat162_rn(__bfloat162float(__float2bfloat16_rn(f1.x * inv)) * w1.x,
                                  __bfloat162float(__float2bfloat16_rn(f1.y * inv)) * w1.y);
    reinterpret_cast<uint2*>(out + off)[i] = out_u;
  }
}

__global__ void bf16_add_inplace_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
                                        std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void bf16_swiglu_kernel(const __nv_bfloat16* __restrict__ gate_up, __nv_bfloat16* __restrict__ out,
                                   int rows, int inter_dim) {
  const std::size_t total = std::size_t(rows) * inter_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / inter_dim);
  const int c = static_cast<int>(idx % inter_dim);
  const std::size_t row_off = std::size_t(r) * (2 * inter_dim);
  const float g = __bfloat162float(gate_up[row_off + c]);
  const float u = __bfloat162float(gate_up[row_off + inter_dim + c]);
  const float sg = g / (1.0f + expf(-g));
  out[idx] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(sg)) * u);
}

__global__ void bf16_embed_lookup_kernel(const __nv_bfloat16* __restrict__ table, const std::int32_t* __restrict__ ids,
                                         int rows, int dim, __nv_bfloat16* __restrict__ out) {
  const std::size_t total = std::size_t(rows) * dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / dim);
  const int c = static_cast<int>(idx % dim);
  out[idx] = table[std::size_t(ids[r]) * dim + c];
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void build_rope_table_kernel(float2* __restrict__ out, int max_seq, int half_dim, double theta) {
  const int pos = blockIdx.x;
  const int j = threadIdx.x;
  if (pos >= max_seq || j >= half_dim) return;
  const double inv_freq = 1.0 / pow(theta, double(2 * j) / double(2 * half_dim));
  const float ang = static_cast<float>(double(pos) * inv_freq);
  out[std::size_t(pos) * half_dim + j] = make_float2(cosf(ang), sinf(ang));
}

template <int D>
__global__ void __launch_bounds__(256)
    qk_norm_rope_kv_write_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_norm_w,
                                 const __nv_bfloat16* __restrict__ k_norm_w, const float2* __restrict__ rope_table,
                                 int pos_offset, int rows, int q_heads, int kv_heads, float eps,
                                 __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_cache,
                                 __nv_bfloat16* __restrict__ v_cache, int max_seq) {
  static_assert(D == 128, "expected head_dim == 128");
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x;
  const int slot = blockIdx.y * 8 + warp;
  const int total_slots = q_heads + 2 * kv_heads;
  if (r >= rows || slot >= total_slots) return;

  const int qkv_stride = total_slots * D;
  const int pos = pos_offset + r;
  const __nv_bfloat16* src = qkv + std::size_t(r) * qkv_stride + std::size_t(slot) * D;

  if (slot >= q_heads + kv_heads) {
    const int vh = slot - (q_heads + kv_heads);
    __nv_bfloat16* dst = v_cache + (std::size_t(vh) * max_seq + pos) * D;
    reinterpret_cast<uint2*>(dst)[lane] = reinterpret_cast<const uint2*>(src)[lane];
    return;
  }

  const bool is_q = slot < q_heads;
  const int h = is_q ? slot : (slot - q_heads);
  const uint2 raw = reinterpret_cast<const uint2*>(src)[lane];
  const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(p2[0]);
  const float2 f1 = __bfloat1622float2(p2[1]);
  float ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss * (1.0f / float(D)) + eps);

  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
  const uint2 wraw = reinterpret_cast<const uint2*>(nw)[lane];
  const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
  const float2 wf0 = __bfloat1622float2(w2[0]);
  const float2 wf1 = __bfloat1622float2(w2[1]);

  __shared__ float fmem[8][D];
  fmem[warp][4 * lane + 0] = __bfloat162float(__float2bfloat16_rn(f0.x * inv)) * wf0.x;
  fmem[warp][4 * lane + 1] = __bfloat162float(__float2bfloat16_rn(f0.y * inv)) * wf0.y;
  fmem[warp][4 * lane + 2] = __bfloat162float(__float2bfloat16_rn(f1.x * inv)) * wf1.x;
  fmem[warp][4 * lane + 3] = __bfloat162float(__float2bfloat16_rn(f1.y * inv)) * wf1.y;
  __syncwarp();

  const int half_d = D / 2;
  const float2* row_rope = rope_table + std::size_t(pos) * half_d;
  __nv_bfloat16* dst = is_q ? (q_out + (std::size_t(r) * q_heads + h) * D)
                            : (k_cache + (std::size_t(h) * max_seq + pos) * D);
  for (int j = lane; j < half_d; j += 32) {
    const float2 cs = row_rope[j];
    const float x1 = fmem[warp][j];
    const float x2 = fmem[warp][j + half_d];
    dst[j] = __float2bfloat16_rn(x1 * cs.x - x2 * cs.y);
    dst[j + half_d] = __float2bfloat16_rn(x2 * cs.x + x1 * cs.y);
  }
}

template <int D, int G>
__global__ void __launch_bounds__(128)
    gqa_split_k_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
                       const __nv_bfloat16* __restrict__ v_cache, int pos,
                       int max_seq, int q_heads, float* __restrict__ partial_ml,
                       float* __restrict__ partial_o) {
  static_assert(D == 128 && (G == 2 || G == 4), "specialized for D=128 and G in {2, 4}");
  const int kh = blockIdx.x;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int kv_len = pos + 1;
  const int t0 = (kv_len * sp) / k_gqa_splits;
  const int t1 = (kv_len * (sp + 1)) / k_gqa_splits;

  const int base_qh = kh * G;
  const std::size_t ml_base = (std::size_t(sp) * q_heads + base_qh) * 2;
  const std::size_t o_base = (std::size_t(sp) * q_heads + base_qh) * D;

  if (t0 >= t1) {
    if (tid < G) {
      partial_ml[ml_base + tid * 2 + 0] = -1e30f;
      partial_ml[ml_base + tid * 2 + 1] = 0.0f;
    }
    for (int i = tid; i < G * D; i += 128) partial_o[o_base + i] = 0.0f;
    return;
  }

  const float scale = rsqrtf(float(D));
  float q_reg[G][4];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    const uint2 qr = reinterpret_cast<const uint2*>(q + std::size_t(base_qh + g) * D)[lane];
    const auto* q2 = reinterpret_cast<const __nv_bfloat162*>(&qr);
    const float2 f0 = __bfloat1622float2(q2[0]);
    const float2 f1 = __bfloat1622float2(q2[1]);
    q_reg[g][0] = f0.x * scale;
    q_reg[g][1] = f0.y * scale;
    q_reg[g][2] = f1.x * scale;
    q_reg[g][3] = f1.y * scale;
  }

  float m[G];
  float l[G];
  float o[G][4];
#pragma unroll
  for (int g = 0; g < G; ++g) {
    m[g] = -1e30f;
    l[g] = 0.0f;
    o[g][0] = o[g][1] = o[g][2] = o[g][3] = 0.0f;
  }

  const __nv_bfloat16* k_head = k_cache + std::size_t(kh) * max_seq * D;
  const __nv_bfloat16* v_head = v_cache + std::size_t(kh) * max_seq * D;

  for (int t = t0 + warp; t < t1; t += 4) {
    const uint2 kr = reinterpret_cast<const uint2*>(k_head + std::size_t(t) * D)[lane];
    const auto* k2 = reinterpret_cast<const __nv_bfloat162*>(&kr);
    const float2 kf0 = __bfloat1622float2(k2[0]);
    const float2 kf1 = __bfloat1622float2(k2[1]);

    const uint2 vr = reinterpret_cast<const uint2*>(v_head + std::size_t(t) * D)[lane];
    const auto* v2 = reinterpret_cast<const __nv_bfloat162*>(&vr);
    const float2 vf0 = __bfloat1622float2(v2[0]);
    const float2 vf1 = __bfloat1622float2(v2[1]);

#pragma unroll
    for (int g = 0; g < G; ++g) {
      float dot = q_reg[g][0] * kf0.x + q_reg[g][1] * kf0.y + q_reg[g][2] * kf1.x + q_reg[g][3] * kf1.y;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
      const float m_new = fmaxf(m[g], dot);
      const float alpha = expf(m[g] - m_new);
      const float p = expf(dot - m_new);
      l[g] = l[g] * alpha + p;
      m[g] = m_new;
      o[g][0] = o[g][0] * alpha + p * vf0.x;
      o[g][1] = o[g][1] * alpha + p * vf0.y;
      o[g][2] = o[g][2] * alpha + p * vf1.x;
      o[g][3] = o[g][3] * alpha + p * vf1.y;
    }
  }

  __shared__ float s_m[4][G];
  __shared__ float s_l[4][G];
  __shared__ float s_o[4][G][D];
  if (lane == 0) {
#pragma unroll
    for (int g = 0; g < G; ++g) {
      s_m[warp][g] = m[g];
      s_l[warp][g] = l[g];
    }
  }
#pragma unroll
  for (int g = 0; g < G; ++g) {
    s_o[warp][g][4 * lane + 0] = o[g][0];
    s_o[warp][g][4 * lane + 1] = o[g][1];
    s_o[warp][g][4 * lane + 2] = o[g][2];
    s_o[warp][g][4 * lane + 3] = o[g][3];
  }
  __syncthreads();

  if (warp < G) {
    const int g = warp;
    float m_tot = -1e30f;
    for (int w = 0; w < 4; ++w) m_tot = fmaxf(m_tot, s_m[w][g]);
    float l_tot = 0.0f;
    float w_scale[4];
    for (int w = 0; w < 4; ++w) {
      w_scale[w] = (s_l[w][g] > 0.0f) ? expf(s_m[w][g] - m_tot) : 0.0f;
      l_tot += s_l[w][g] * w_scale[w];
    }
    if (lane == 0) {
      partial_ml[(std::size_t(sp) * q_heads + base_qh + g) * 2 + 0] = m_tot;
      partial_ml[(std::size_t(sp) * q_heads + base_qh + g) * 2 + 1] = l_tot;
    }
    float* dst_o = partial_o + (std::size_t(sp) * q_heads + base_qh + g) * D;
    for (int d = lane; d < D; d += 32) {
      float acc = 0.0f;
      for (int w = 0; w < 4; ++w) acc += w_scale[w] * s_o[w][g][d];
      dst_o[d] = acc;
    }
  }
}

template <int D>
__global__ void __launch_bounds__(128)
    gqa_reduce_kernel(const float* __restrict__ partial_ml, const float* __restrict__ partial_o,
                      int q_heads, __nv_bfloat16* __restrict__ out) {
  const int qh = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float s_scale[k_gqa_splits];
  __shared__ float s_inv_l;

  if (tid == 0) {
    float m_tot = -1e30f;
    for (int sp = 0; sp < k_gqa_splits; ++sp) {
      const float m = partial_ml[(std::size_t(sp) * q_heads + qh) * 2 + 0];
      const float l = partial_ml[(std::size_t(sp) * q_heads + qh) * 2 + 1];
      if (l > 0.0f) m_tot = fmaxf(m_tot, m);
    }
    float l_tot = 0.0f;
    for (int sp = 0; sp < k_gqa_splits; ++sp) {
      const float m = partial_ml[(std::size_t(sp) * q_heads + qh) * 2 + 0];
      const float l = partial_ml[(std::size_t(sp) * q_heads + qh) * 2 + 1];
      const float w = (l > 0.0f) ? expf(m - m_tot) : 0.0f;
      s_scale[sp] = w;
      l_tot += l * w;
    }
    s_inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
  }
  __syncthreads();

  float acc = 0.0f;
  for (int sp = 0; sp < k_gqa_splits; ++sp) {
    acc += s_scale[sp] * partial_o[(std::size_t(sp) * q_heads + qh) * D + tid];
  }
  out[std::size_t(qh) * D + tid] = __float2bfloat16_rn(acc * s_inv_l);
}

__global__ void __launch_bounds__(256)
    bf16_add_bias_inplace_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias,
                                 std::size_t total, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % dim);
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[d]));
}

__global__ void __launch_bounds__(256)
    bf16_silu_inplace_kernel(__nv_bfloat16* __restrict__ x, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const float v = __bfloat162float(x[idx]);
  x[idx] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
}

__global__ void __launch_bounds__(128)
    dit_timestep_embed_kernel(float t_scalar, float scale, int batch, __nv_bfloat16* __restrict__ out,
                              int in_channels) {
  const int b = blockIdx.x;
  const int i = threadIdx.x;
  const int half = in_channels >> 1;
  if (b >= batch || i >= half) return;
  const float freq = expf(-9.210340371976184f * float(i) / float(half));
  const float arg = (t_scalar * scale) * freq;
  __nv_bfloat16* dst = out + std::size_t(b) * in_channels;
  dst[i] = __float2bfloat16_rn(cosf(arg));
  dst[i + half] = __float2bfloat16_rn(sinf(arg));
}

__global__ void __launch_bounds__(256)
    dit_scale_shift_table_add_kernel(const __nv_bfloat16* __restrict__ table,
                                     const __nv_bfloat16* __restrict__ mod,
                                     __nv_bfloat16* __restrict__ out,
                                     int batch, int chunks, int dim, int mod_stride_chunks) {
  // Output layout [chunks, batch, dim] so chunk k slice [batch, dim] is contiguous with stride dim.
  const std::size_t per_chunk = std::size_t(batch) * dim;
  const std::size_t total = std::size_t(chunks) * per_chunk;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int k = static_cast<int>(idx / per_chunk);
  const std::size_t rem = idx - std::size_t(k) * per_chunk;
  const int b = static_cast<int>(rem / dim);
  const int d = static_cast<int>(rem - std::size_t(b) * dim);
  const std::size_t t_off = std::size_t(k) * dim + d;
  const std::size_t m_off = mod_stride_chunks > 0
      ? (std::size_t(b) * mod_stride_chunks * dim + t_off)
      : (std::size_t(b) * dim + d);
  out[idx] = __float2bfloat16_rn(__bfloat162float(table[t_off]) + __bfloat162float(mod[m_off]));
}

__global__ void __launch_bounds__(256)
    dit_adaln_norm_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ norm_w,
                          const __nv_bfloat16* __restrict__ shift, const __nv_bfloat16* __restrict__ scale,
                          __nv_bfloat16* __restrict__ out, int rows, int dim, float eps,
                          int shift_stride, int scale_stride) {
  __shared__ float smem[8];
  const int global_row = blockIdx.x;
  const int b = global_row / rows;
  const int tid = threadIdx.x;
  const int vecs = dim >> 2;
  const std::size_t row_off = std::size_t(global_row) * dim;
  const auto* x4 = reinterpret_cast<const uint2*>(x + row_off);

  float ss = 0.0f;
  for (int i = tid; i < vecs; i += 256) {
    const uint2 u = x4[i];
    const auto* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 a = __bfloat1622float2(p[0]);
    const float2 c = __bfloat1622float2(p[1]);
    ss += a.x * a.x + a.y * a.y + c.x * c.x + c.y * c.y;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) smem[warp] = ss;
  __syncthreads();
  if (warp == 0) {
    float v = (lane < 8) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) smem[0] = rsqrtf(v / float(dim) + eps);
  }
  __syncthreads();
  const float inv = smem[0];

  const auto* nw4 = reinterpret_cast<const uint2*>(norm_w);
  const auto* sh4 = reinterpret_cast<const uint2*>(shift + std::size_t(b) * shift_stride);
  const auto* sc4 = reinterpret_cast<const uint2*>(scale + std::size_t(b) * scale_stride);
  auto* o4 = reinterpret_cast<uint2*>(out + row_off);

  for (int i = tid; i < vecs; i += 256) {
    const uint2 u = x4[i];
    const uint2 wn = nw4[i];
    const uint2 sh = sh4[i];
    const uint2 sc = sc4[i];
    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&u);
    const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wn);
    const auto* shp = reinterpret_cast<const __nv_bfloat162*>(&sh);
    const auto* scp = reinterpret_cast<const __nv_bfloat162*>(&sc);
    const float2 xf0 = __bfloat1622float2(xp[0]);
    const float2 xf1 = __bfloat1622float2(xp[1]);
    const float2 wf0 = __bfloat1622float2(wp[0]);
    const float2 wf1 = __bfloat1622float2(wp[1]);
    const float2 shf0 = __bfloat1622float2(shp[0]);
    const float2 shf1 = __bfloat1622float2(shp[1]);
    const float2 scf0 = __bfloat1622float2(scp[0]);
    const float2 scf1 = __bfloat1622float2(scp[1]);

    const float r0x = __bfloat162float(__float2bfloat16_rn(xf0.x * inv)) * wf0.x * (1.0f + scf0.x) + shf0.x;
    const float r0y = __bfloat162float(__float2bfloat16_rn(xf0.y * inv)) * wf0.y * (1.0f + scf0.y) + shf0.y;
    const float r1x = __bfloat162float(__float2bfloat16_rn(xf1.x * inv)) * wf1.x * (1.0f + scf1.x) + shf1.x;
    const float r1y = __bfloat162float(__float2bfloat16_rn(xf1.y * inv)) * wf1.y * (1.0f + scf1.y) + shf1.y;
    uint2 out_u;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
    op[0] = __floats2bfloat162_rn(r0x, r0y);
    op[1] = __floats2bfloat162_rn(r1x, r1y);
    o4[i] = out_u;
  }
}

__global__ void __launch_bounds__(256)
    dit_gated_res_add_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                             const __nv_bfloat16* __restrict__ gate, int batch, int rows, int dim) {
  const std::size_t total = std::size_t(batch) * rows * dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % dim);
  const int row = static_cast<int>(idx / dim);
  const int b = row / rows;
  const float g = gate ? __bfloat162float(gate[std::size_t(b) * dim + d]) : 1.0f;
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(y[idx]) * g);
}

__global__ void __launch_bounds__(256)
    dit_concat_pad_pack_kernel(const __nv_bfloat16* __restrict__ ctx128, const __nv_bfloat16* __restrict__ xt64,
                               __nv_bfloat16* __restrict__ packed_384, int batch, int T, int T_pad) {
  const int patches = T_pad >> 1;
  const std::size_t total = std::size_t(batch) * patches * 384;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int col = static_cast<int>(idx % 384);
  const std::size_t pr = idx / 384;
  const int b = static_cast<int>(pr / patches);
  const int p = static_cast<int>(pr - std::size_t(b) * patches);
  const int k = (col >= 192) ? 1 : 0;
  const int c = col - k * 192;
  const int t = p * 2 + k;
  if (t >= T) {
    packed_384[idx] = __float2bfloat16_rn(0.0f);
  } else if (c < 128) {
    packed_384[idx] = ctx128[(std::size_t(b) * T + t) * 128 + c];
  } else {
    packed_384[idx] = xt64[(std::size_t(b) * T + t) * 64 + (c - 128)];
  }
}

template <int D>
__global__ void __launch_bounds__(256)
    dit_qk_norm_rope_kernel(__nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ k,
                            const __nv_bfloat16* __restrict__ q_norm_w,
                            const __nv_bfloat16* __restrict__ k_norm_w,
                            const float2* __restrict__ rope_table,
                            int seq_len, int rows_total, int q_heads, int kv_heads, float eps, bool apply_rope) {
  static_assert(D == 128, "specialized for D=128");
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x;
  const int slot = blockIdx.y * 8 + warp;
  if (r >= rows_total || slot >= q_heads + kv_heads) return;

  const bool is_q = slot < q_heads;
  const int h = is_q ? slot : (slot - q_heads);
  __nv_bfloat16* ptr = is_q ? (q + (std::size_t(r) * q_heads + h) * D)
                            : (k + (std::size_t(r) * kv_heads + h) * D);
  if (!ptr) return;

  const uint2 raw = reinterpret_cast<const uint2*>(ptr)[lane];
  const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(p2[0]);
  const float2 f1 = __bfloat1622float2(p2[1]);
  float ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  const float inv = rsqrtf(ss * (1.0f / float(D)) + eps);

  const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
  const uint2 wraw = reinterpret_cast<const uint2*>(nw)[lane];
  const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
  const float2 wf0 = __bfloat1622float2(w2[0]);
  const float2 wf1 = __bfloat1622float2(w2[1]);

  if (!apply_rope || !rope_table) {
    uint2 out_u;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
    op[0] = __floats2bfloat162_rn(
        __bfloat162float(__float2bfloat16_rn(f0.x * inv)) * wf0.x,
        __bfloat162float(__float2bfloat16_rn(f0.y * inv)) * wf0.y);
    op[1] = __floats2bfloat162_rn(
        __bfloat162float(__float2bfloat16_rn(f1.x * inv)) * wf1.x,
        __bfloat162float(__float2bfloat16_rn(f1.y * inv)) * wf1.y);
    reinterpret_cast<uint2*>(ptr)[lane] = out_u;
    return;
  }

  __shared__ float fmem[8][D];
  fmem[warp][4 * lane + 0] = __bfloat162float(__float2bfloat16_rn(f0.x * inv)) * wf0.x;
  fmem[warp][4 * lane + 1] = __bfloat162float(__float2bfloat16_rn(f0.y * inv)) * wf0.y;
  fmem[warp][4 * lane + 2] = __bfloat162float(__float2bfloat16_rn(f1.x * inv)) * wf1.x;
  fmem[warp][4 * lane + 3] = __bfloat162float(__float2bfloat16_rn(f1.y * inv)) * wf1.y;
  __syncwarp();

  const int half_d = D / 2;
  const int pos = r % seq_len;
  const float2* row_rope = rope_table + std::size_t(pos) * half_d;
  for (int j = lane; j < half_d; j += 32) {
    const float2 cs = row_rope[j];
    const float x1 = fmem[warp][j];
    const float x2 = fmem[warp][j + half_d];
    ptr[j] = __float2bfloat16_rn(x1 * cs.x - x2 * cs.y);
    ptr[j + half_d] = __float2bfloat16_rn(x2 * cs.x + x1 * cs.y);
  }
}

template <int D>
__global__ void __launch_bounds__(256)
    bf16_sliding_window_attn_kernel(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
                                    int batch, int seq_len, int q_heads, int kv_heads, int window) {
  static_assert(D == 128, "specialized for D=128");
  constexpr int k_warps = 8;
  constexpr int k_tile = 32;
  __shared__ __align__(16) __nv_bfloat16 sk[k_tile][D + 8];
  __shared__ __align__(16) __nv_bfloat16 sv[k_tile][D + 8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int b = blockIdx.z;
  const int qh = blockIdx.y;
  const int kv_h = qh / (q_heads / kv_heads);
  const int block_q0 = int(blockIdx.x) * k_warps;
  const int q_pos = block_q0 + warp;
  if (b >= batch) return;

  float q_reg[4] = {0.f, 0.f, 0.f, 0.f};
  if (q_pos < seq_len) {
    const __nv_bfloat16* qp = q + ((std::size_t(b) * seq_len + q_pos) * q_heads + qh) * D;
    const uint2 raw = reinterpret_cast<const uint2*>(qp)[lane];
    const auto* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p2[0]);
    const float2 f1 = __bfloat1622float2(p2[1]);
    q_reg[0] = f0.x; q_reg[1] = f0.y; q_reg[2] = f1.x; q_reg[3] = f1.y;
  }

  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m = -1e30f;
  float l = 0.0f;
  const float scale = rsqrtf(float(D));

  int k_min = block_q0 - window;
  if (k_min < 0) k_min = 0;
  int k_max = block_q0 + k_warps - 1 + window;
  if (k_max >= seq_len) k_max = seq_len - 1;

  const __nv_bfloat16* k_base = k + std::size_t(b) * seq_len * kv_heads * D;
  const __nv_bfloat16* v_base = v + std::size_t(b) * seq_len * kv_heads * D;
  const int d_col = lane * 4;

  for (int kt = k_min; kt <= k_max; kt += k_tile) {
    const int tile_len = (kt + k_tile - 1 <= k_max) ? k_tile : (k_max - kt + 1);
    for (int st = 0; st < 2; ++st) {
      const int idx = tid + st * 256;
      const int r = idx >> 4;
      const int c8 = idx & 15;
      if (r < tile_len) {
        const std::size_t src_off = (std::size_t(kt + r) * kv_heads + kv_h) * D + c8 * 8;
        *reinterpret_cast<uint4*>(&sk[r][c8 * 8]) = *reinterpret_cast<const uint4*>(k_base + src_off);
        *reinterpret_cast<uint4*>(&sv[r][c8 * 8]) = *reinterpret_cast<const uint4*>(v_base + src_off);
      }
    }
    __syncthreads();

    if (q_pos < seq_len) {
      for (int kk = 0; kk < tile_len; ++kk) {
        const int k_pos = kt + kk;
        if (abs(k_pos - q_pos) > window) continue;
        const uint2 ku = *reinterpret_cast<const uint2*>(&sk[kk][d_col]);
        const auto* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
        const float2 kf0 = __bfloat1622float2(kp[0]);
        const float2 kf1 = __bfloat1622float2(kp[1]);
        float dot = q_reg[0] * kf0.x + q_reg[1] * kf0.y + q_reg[2] * kf1.x + q_reg[3] * kf1.y;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        const float score = dot * scale;
        const float m_new = fmaxf(m, score);
        const float alpha = expf(m - m_new);
        const float p = expf(score - m_new);
        l = l * alpha + p;
        m = m_new;

        const uint2 vu = *reinterpret_cast<const uint2*>(&sv[kk][d_col]);
        const auto* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
        const float2 vf0 = __bfloat1622float2(vp[0]);
        const float2 vf1 = __bfloat1622float2(vp[1]);
        o_acc[0] = o_acc[0] * alpha + p * vf0.x;
        o_acc[1] = o_acc[1] * alpha + p * vf0.y;
        o_acc[2] = o_acc[2] * alpha + p * vf1.x;
        o_acc[3] = o_acc[3] * alpha + p * vf1.y;
      }
    }
    __syncthreads();
  }

  if (q_pos < seq_len) {
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    __nv_bfloat16* op = out + ((std::size_t(b) * seq_len + q_pos) * q_heads + qh) * D;
    uint2 out_u;
    auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
    ob[0] = __floats2bfloat162_rn(o_acc[0] * inv_l, o_acc[1] * inv_l);
    ob[1] = __floats2bfloat162_rn(o_acc[2] * inv_l, o_acc[3] * inv_l);
    reinterpret_cast<uint2*>(op)[lane] = out_u;
  }
}

template <int D>
__global__ void bf16_batched_bidir_attn_kernel(const __nv_bfloat16* __restrict__ q,
                                                const __nv_bfloat16* __restrict__ k,
                                                const __nv_bfloat16* __restrict__ v,
                                                __nv_bfloat16* __restrict__ out,
                                                int seq_len, int q_heads, int kv_heads) {
  static_assert(D == 128, "specialized for D=128");
  __shared__ __align__(16) __nv_bfloat16 sk[16][D + 8];
  __shared__ __align__(16) __nv_bfloat16 sv[16][D + 8];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int b = blockIdx.x;
  const int qh = blockIdx.y;
  const int kv_h = qh / (q_heads / kv_heads);

  const int nthreads = seq_len * 32;
  const __nv_bfloat16* k_base = k + std::size_t(b) * seq_len * kv_heads * D;
  const __nv_bfloat16* v_base = v + std::size_t(b) * seq_len * kv_heads * D;
  for (int idx = tid; idx < seq_len * 16; idx += nthreads) {
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const std::size_t src_off = (std::size_t(r) * kv_heads + kv_h) * D + c8 * 8;
    *reinterpret_cast<uint4*>(&sk[r][c8 * 8]) = *reinterpret_cast<const uint4*>(k_base + src_off);
    *reinterpret_cast<uint4*>(&sv[r][c8 * 8]) = *reinterpret_cast<const uint4*>(v_base + src_off);
  }
  __syncthreads();

  if (warp >= seq_len) return;
  const __nv_bfloat16* qp = q + ((std::size_t(b) * seq_len + warp) * q_heads + qh) * D;
  const uint2 qraw = reinterpret_cast<const uint2*>(qp)[lane];
  const auto* q2 = reinterpret_cast<const __nv_bfloat162*>(&qraw);
  const float2 qf0 = __bfloat1622float2(q2[0]);
  const float2 qf1 = __bfloat1622float2(q2[1]);

  float o_acc[4] = {0.f, 0.f, 0.f, 0.f};
  float m = -1e30f;
  float l = 0.0f;
  const float scale = rsqrtf(float(D));
  const int d_col = lane * 4;

  for (int kk = 0; kk < seq_len; ++kk) {
    const uint2 ku = *reinterpret_cast<const uint2*>(&sk[kk][d_col]);
    const auto* kp = reinterpret_cast<const __nv_bfloat162*>(&ku);
    const float2 kf0 = __bfloat1622float2(kp[0]);
    const float2 kf1 = __bfloat1622float2(kp[1]);
    float dot = qf0.x * kf0.x + qf0.y * kf0.y + qf1.x * kf1.x + qf1.y * kf1.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
    const float score = dot * scale;
    const float m_new = fmaxf(m, score);
    const float alpha = expf(m - m_new);
    const float p = expf(score - m_new);
    l = l * alpha + p;
    m = m_new;

    const uint2 vu = *reinterpret_cast<const uint2*>(&sv[kk][d_col]);
    const auto* vp = reinterpret_cast<const __nv_bfloat162*>(&vu);
    const float2 vf0 = __bfloat1622float2(vp[0]);
    const float2 vf1 = __bfloat1622float2(vp[1]);
    o_acc[0] = o_acc[0] * alpha + p * vf0.x;
    o_acc[1] = o_acc[1] * alpha + p * vf0.y;
    o_acc[2] = o_acc[2] * alpha + p * vf1.x;
    o_acc[3] = o_acc[3] * alpha + p * vf1.y;
  }

  const float inv_l = 1.0f / l;
  __nv_bfloat16* op = out + ((std::size_t(b) * seq_len + warp) * q_heads + qh) * D;
  uint2 out_u;
  auto* ob = reinterpret_cast<__nv_bfloat162*>(&out_u);
  ob[0] = __floats2bfloat162_rn(o_acc[0] * inv_l, o_acc[1] * inv_l);
  ob[1] = __floats2bfloat162_rn(o_acc[2] * inv_l, o_acc[3] * inv_l);
  reinterpret_cast<uint2*>(op)[lane] = out_u;
}

__global__ void __launch_bounds__(256)
    dit_fsq_codes_to_scaled_kernel(const std::int32_t* __restrict__ codes,
                                   __nv_bfloat16* __restrict__ scaled_out, int n_codes) {
  const int t = int(blockIdx.x) * blockDim.x + threadIdx.x;
  if (t >= n_codes) return;
  constexpr int levels[6] = {8, 8, 8, 5, 5, 5};
  constexpr int basis[6] = {1, 8, 64, 512, 2560, 12800};
  constexpr float half[6] = {4.0f, 4.0f, 4.0f, 2.0f, 2.0f, 2.0f};
  int c = codes[t];
  if (c < 0) c = 0;
  if (c > 63999) c = 63999;
#pragma unroll
  for (int d = 0; d < 6; ++d) {
    const int l_idx = (c / basis[d]) % levels[d];
    scaled_out[std::size_t(t) * 6 + d] = __float2bfloat16_rn((float(l_idx) - half[d]) / half[d]);
  }
}

__global__ void __launch_bounds__(256)
    dit_repeat_add_special_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ special,
                                  __nv_bfloat16* __restrict__ out, int n_tokens, int pool_window, int dim) {
  const std::size_t total = std::size_t(n_tokens) * pool_window * dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % dim);
  const std::size_t row = idx / dim;
  const int t = static_cast<int>(row / pool_window);
  const int p = static_cast<int>(row - std::size_t(t) * pool_window);
  out[idx] = __float2bfloat16_rn(__bfloat162float(x[std::size_t(t) * dim + d]) +
                                 __bfloat162float(special[std::size_t(p) * dim + d]));
}

__global__ void __launch_bounds__(256)
    dit_prepend_special_kernel(const __nv_bfloat16* __restrict__ special, const __nv_bfloat16* __restrict__ x,
                               __nv_bfloat16* __restrict__ out, int batch, int rows, int dim) {
  const int out_rows = rows + 1;
  const std::size_t total = std::size_t(batch) * out_rows * dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = static_cast<int>(idx % dim);
  const std::size_t global_r = idx / dim;
  const int b = static_cast<int>(global_r / out_rows);
  const int r = static_cast<int>(global_r - std::size_t(b) * out_rows);
  if (r == 0) {
    out[idx] = special[d];
  } else {
    out[idx] = x[(std::size_t(b) * rows + (r - 1)) * dim + d];
  }
}

__global__ void __launch_bounds__(256)
    dit_concat_last_dim_64_kernel(const __nv_bfloat16* __restrict__ src64, const __nv_bfloat16* __restrict__ mask64,
                                  __nv_bfloat16* __restrict__ ctx128, int total_rows) {
  const std::size_t total = std::size_t(total_rows) * 128;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int c = static_cast<int>(idx & 127);
  const std::size_t r = idx >> 7;
  ctx128[idx] = (c < 64) ? src64[r * 64 + c] : mask64[r * 64 + (c - 64)];
}

__global__ void __launch_bounds__(256)
    dit_euler_step_kernel(float* __restrict__ xt, const __nv_bfloat16* __restrict__ vt, float dt, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  xt[idx] -= __bfloat162float(vt[idx]) * dt;
}

__global__ void __launch_bounds__(256)
    dit_apg_step_kernel(const __nv_bfloat16* __restrict__ pred_cond, const __nv_bfloat16* __restrict__ pred_uncond,
                        double guidance_scale, double eta, double norm_threshold, double momentum,
                        float* __restrict__ momentum_buf, __nv_bfloat16* __restrict__ out_vt, int T, int channels) {
  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  if (c >= channels) return;

  __shared__ double smem[8][3];
  double sum_d2 = 0.0;
  double sum_v1_2 = 0.0;
  double sum_dv1 = 0.0;

  for (int t = tid; t < T; t += 256) {
    const std::size_t off = std::size_t(t) * channels + c;
    const double cond = double(__bfloat162float(pred_cond[off]));
    const double uncond = double(__bfloat162float(pred_uncond[off]));
    double d = cond - uncond;
    if (momentum_buf) {
      d = d + momentum * double(momentum_buf[off]);
      momentum_buf[off] = float(d);
    }
    sum_d2 += d * d;
    sum_v1_2 += cond * cond;
    sum_dv1 += d * cond;
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum_d2 += __shfl_xor_sync(0xffffffffu, sum_d2, off);
    sum_v1_2 += __shfl_xor_sync(0xffffffffu, sum_v1_2, off);
    sum_dv1 += __shfl_xor_sync(0xffffffffu, sum_dv1, off);
  }
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (lane == 0) {
    smem[warp][0] = sum_d2;
    smem[warp][1] = sum_v1_2;
    smem[warp][2] = sum_dv1;
  }
  __syncthreads();

  if (warp == 0) {
    double a = (lane < 8) ? smem[lane][0] : 0.0;
    double b = (lane < 8) ? smem[lane][1] : 0.0;
    double g = (lane < 8) ? smem[lane][2] : 0.0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      a += __shfl_xor_sync(0xffffffffu, a, off);
      b += __shfl_xor_sync(0xffffffffu, b, off);
      g += __shfl_xor_sync(0xffffffffu, g, off);
    }
    if (lane == 0) {
      const double d_norm = sqrt(a);
      const double scale = (norm_threshold > 0.0 && d_norm > norm_threshold) ? (norm_threshold / d_norm) : 1.0;
      const double v1_norm = fmax(sqrt(b), 1e-12);
      const double proj_coeff = (scale * g) / (v1_norm * v1_norm);
      smem[0][0] = scale;
      smem[0][1] = proj_coeff;
    }
  }
  __syncthreads();

  const double scale = smem[0][0];
  const double proj_coeff = smem[0][1];
  const double g_minus_1 = guidance_scale - 1.0;

  for (int t = tid; t < T; t += 256) {
    const std::size_t off = std::size_t(t) * channels + c;
    const double cond = double(__bfloat162float(pred_cond[off]));
    const double d_raw = momentum_buf ? double(momentum_buf[off])
                                      : (cond - double(__bfloat162float(pred_uncond[off])));
    const double d_scaled = d_raw * scale;
    const double d_par = proj_coeff * cond;
    const double d_orth = d_scaled - d_par;
    const double guided = cond + g_minus_1 * (d_orth + eta * d_par);
    out_vt[off] = __float2bfloat16_rn(float(guided));
  }
}

__global__ void __launch_bounds__(256)
    dit_repaint_inject_kernel(float* __restrict__ xt, const __nv_bfloat16* __restrict__ clean_src,
                              const float* __restrict__ noise, const std::uint8_t* __restrict__ mask,
                              float t_next, int T, int dim) {
  const std::size_t total = std::size_t(T) * dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / dim);
  if (mask[t] == 0) {
    xt[idx] = t_next * noise[idx] + (1.0f - t_next) * __bfloat162float(clean_src[idx]);
  }
}

__global__ void __launch_bounds__(256)
    dit_repaint_blend_kernel(__nv_bfloat16* __restrict__ x_gen, const __nv_bfloat16* __restrict__ clean_src,
                             const float* __restrict__ soft_mask, int T, int dim) {
  const std::size_t total = std::size_t(T) * dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / dim);
  const float m = soft_mask[t];
  const float vg = __bfloat162float(x_gen[idx]);
  const float vs = __bfloat162float(clean_src[idx]);
  x_gen[idx] = __float2bfloat16_rn(m * vg + (1.0f - m) * vs);
}

__global__ void __launch_bounds__(256)
    dit_fsq_project_out_kernel(const std::int32_t* __restrict__ codes,
                               const __nv_bfloat16* __restrict__ proj_out_w,
                               const __nv_bfloat16* __restrict__ proj_out_b,
                               __nv_bfloat16* __restrict__ out, int n_codes, int dim) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  if (t >= n_codes) return;

  __shared__ float s_scaled[6];
  if (tid < 6) {
    constexpr int levels[6] = {8, 8, 8, 5, 5, 5};
    constexpr int basis[6] = {1, 8, 64, 512, 2560, 12800};
    constexpr float half[6] = {4.0f, 4.0f, 4.0f, 2.0f, 2.0f, 2.0f};
    int c = codes[t];
    if (c < 0) c = 0;
    if (c > 63999) c = 63999;
    const int l_idx = (c / basis[tid]) % levels[tid];
    s_scaled[tid] = (float(l_idx) - half[tid]) / half[tid];
  }
  __syncthreads();

  for (int k = tid; k < dim; k += 256) {
    const __nv_bfloat16* w = proj_out_w + std::size_t(k) * 6;
    float acc = proj_out_b ? __bfloat162float(proj_out_b[k]) : 0.0f;
#pragma unroll
    for (int d = 0; d < 6; ++d) acc = fmaf(__bfloat162float(w[d]), s_scaled[d], acc);
    out[std::size_t(t) * dim + k] = __float2bfloat16_rn(acc);
  }
}

__global__ void __launch_bounds__(192)
    dit_fsq_quantize_encode_kernel(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ proj_in_w,
                                   const __nv_bfloat16* __restrict__ proj_in_b,
                                   const __nv_bfloat16* __restrict__ proj_out_w,
                                   const __nv_bfloat16* __restrict__ proj_out_b,
                                   std::int32_t* __restrict__ out_codes,
                                   __nv_bfloat16* __restrict__ out_quantized,
                                   int n_tokens, int dim) {
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0..5
  const int lane = tid & 31;
  if (t >= n_tokens) return;

  __shared__ float s_scaled[6];
  __shared__ std::int32_t s_lvl[6];

  const __nv_bfloat16* x_row = x + std::size_t(t) * dim;
  const __nv_bfloat16* w_row = proj_in_w + std::size_t(warp) * dim;
  const int vec_k = dim >> 3;
  const auto* x4 = reinterpret_cast<const uint4*>(x_row);
  const auto* w4 = reinterpret_cast<const uint4*>(w_row);
  float acc = 0.0f;
  for (int i = lane; i < vec_k; i += 32) {
    const uint4 xu = x4[i];
    const uint4 wu = w4[i];
    const auto* xb = reinterpret_cast<const __nv_bfloat162*>(&xu);
    const auto* wb = reinterpret_cast<const __nv_bfloat162*>(&wu);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb[j]);
      const float2 wf = __bfloat1622float2(wb[j]);
      acc = fmaf(xf.x, wf.x, acc);
      acc = fmaf(xf.y, wf.y, acc);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);

  if (lane == 0) {
    if (proj_in_b) acc += __bfloat162float(proj_in_b[warp]);
    constexpr int levels[6] = {8, 8, 8, 5, 5, 5};
    const int lv = levels[warp];
    const float half_l = float(lv - 1) * 1.001f * 0.5f;
    const float offset = ((lv & 1) == 0) ? 0.5f : 0.0f;
    const float shift = atanhf(offset / half_l);
    const float bounded = tanhf(acc + shift) * half_l - offset;
    const float q = rintf(bounded);
    const int half_w = lv >> 1;
    s_scaled[warp] = q / float(half_w);
    int idx = int(rintf(q + float(half_w)));
    if (idx < 0) idx = 0;
    if (idx >= lv) idx = lv - 1;
    s_lvl[warp] = idx;
  }
  __syncthreads();

  if (out_codes && tid == 0) {
    constexpr int basis[6] = {1, 8, 64, 512, 2560, 12800};
    std::int32_t code = 0;
#pragma unroll
    for (int d = 0; d < 6; ++d) code += s_lvl[d] * basis[d];
    out_codes[t] = code;
  }

  if (out_quantized) {
    for (int k = tid; k < dim; k += 192) {
      const __nv_bfloat16* pw = proj_out_w + std::size_t(k) * 6;
      float o = proj_out_b ? __bfloat162float(proj_out_b[k]) : 0.0f;
#pragma unroll
      for (int d = 0; d < 6; ++d) o = fmaf(__bfloat162float(pw[d]), s_scaled[d], o);
      out_quantized[std::size_t(t) * dim + k] = __float2bfloat16_rn(o);
    }
  }
}

}  // namespace

void bf16_gemv(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias,
               const __nv_bfloat16* residual, __nv_bfloat16* y, int n, int k, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return;
  bf16_gemv_kernel<false><<<blocks_for(n, k_gemv_warps), k_gemv_warps * 32, 0, stream>>>(
      w, x, bias, residual, y, n, k);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_gemv_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias,
                   float* y, int n, int k, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return;
  bf16_gemv_kernel<true><<<blocks_for(n, k_gemv_warps), k_gemv_warps * 32, 0, stream>>>(
      w, x, bias, nullptr, y, n, k);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_gemv2_f32(const __nv_bfloat16* w, const __nv_bfloat16* x0, const __nv_bfloat16* x1,
                    float* y0, float* y1, int n, int k, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return;
  bf16_gemv2_f32_kernel<<<blocks_for(n, k_gemv_warps), k_gemv_warps * 32, 0, stream>>>(
      w, x0, x1, y0, y1, n, k);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                   int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  if (dim % 4 != 0) throw std::invalid_argument("bf16_rms_norm: dim must be multiple of 4");
  bf16_rms_norm_kernel<<<rows, 256, 0, stream>>>(const_cast<__nv_bfloat16*>(x), nullptr, weight, out, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_add_rms_norm(__nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* weight,
                       __nv_bfloat16* norm_out, int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  if (dim % 4 != 0) throw std::invalid_argument("bf16_add_rms_norm: dim must be multiple of 4");
  bf16_rms_norm_kernel<<<rows, 256, 0, stream>>>(x, delta, weight, norm_out, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_add_inplace_kernel<<<blocks_for(n), 256, 0, stream>>>(dst, src, n);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_swiglu(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int inter_dim, cudaStream_t stream) {
  if (rows <= 0 || inter_dim <= 0) return;
  const std::size_t total = std::size_t(rows) * inter_dim;
  bf16_swiglu_kernel<<<blocks_for(total), 256, 0, stream>>>(gate_up, out, rows, inter_dim);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_embed_lookup(const __nv_bfloat16* table, const std::int32_t* ids, int rows, int dim,
                       __nv_bfloat16* out, cudaStream_t stream) {
  if (rows <= 0) return;
  const std::size_t total = std::size_t(rows) * dim;
  bf16_embed_lookup_kernel<<<blocks_for(total), 256, 0, stream>>>(table, ids, rows, dim, out);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_to_f32_kernel<<<blocks_for(n), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f32_to_bf16_kernel<<<blocks_for(n), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_build_rope_table(float2* out_cos_sin, int max_seq, int half_dim, double theta, cudaStream_t stream) {
  if (max_seq <= 0 || half_dim <= 0) return;
  build_rope_table_kernel<<<max_seq, half_dim, 0, stream>>>(out_cos_sin, max_seq, half_dim, theta);
  CUDA_CHECK(cudaGetLastError());
}

void qk_norm_rope_kv_write(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                            const float2* rope_table, int pos_offset, int rows,
                            int q_heads, int kv_heads, int head_dim, float eps,
                            __nv_bfloat16* q_out, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                            int max_seq, cudaStream_t stream) {
  if (rows <= 0) return;
  if (head_dim != 128) throw std::invalid_argument("qk_norm_rope_kv_write: only head_dim=128 supported");
  const int total_slots = q_heads + 2 * kv_heads;
  const dim3 grid(rows, (total_slots + 7) / 8);
  qk_norm_rope_kv_write_kernel<128><<<grid, 256, 0, stream>>>(
      qkv, q_norm_w, k_norm_w, rope_table, pos_offset, rows, q_heads, kv_heads, eps,
      q_out, k_cache, v_cache, max_seq);
  CUDA_CHECK(cudaGetLastError());
}

void gqa_decode_attn(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                     int pos, int max_seq, int q_heads, int kv_heads, int head_dim,
                     float* partial_ml, float* partial_o, __nv_bfloat16* out, cudaStream_t stream) {
  if (head_dim != 128 || kv_heads <= 0) throw std::invalid_argument("gqa_decode_attn: unsupported shape");
  const int group = q_heads / kv_heads;
  const dim3 grid(kv_heads, k_gqa_splits);
  if (group == 2) {
    gqa_split_k_kernel<128, 2><<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, pos, max_seq, q_heads, partial_ml, partial_o);
  } else if (group == 4) {
    gqa_split_k_kernel<128, 4><<<grid, 128, 0, stream>>>(
        q, k_cache, v_cache, pos, max_seq, q_heads, partial_ml, partial_o);
  } else {
    throw std::invalid_argument("gqa_decode_attn: only GQA group 2 or 4 supported");
  }
  CUDA_CHECK(cudaGetLastError());
  gqa_reduce_kernel<128><<<q_heads, 128, 0, stream>>>(partial_ml, partial_o, q_heads, out);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_add_bias_inplace(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int dim, cudaStream_t stream) {
  if (rows <= 0 || dim <= 0 || !bias) return;
  const std::size_t total = std::size_t(rows) * dim;
  bf16_add_bias_inplace_kernel<<<blocks_for(total), 256, 0, stream>>>(x, bias, total, dim);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_silu_inplace(__nv_bfloat16* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_silu_inplace_kernel<<<blocks_for(n), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void dit_timestep_embed(float t_scalar, float scale, int batch, __nv_bfloat16* out_sinusoid, int in_channels,
                        cudaStream_t stream) {
  if (batch <= 0 || in_channels <= 0) return;
  dit_timestep_embed_kernel<<<batch, in_channels / 2, 0, stream>>>(t_scalar, scale, batch, out_sinusoid, in_channels);
  CUDA_CHECK(cudaGetLastError());
}

void dit_scale_shift_table_add(const __nv_bfloat16* table, const __nv_bfloat16* mod, __nv_bfloat16* out,
                               int batch, int chunks, int dim, int mod_stride_chunks, cudaStream_t stream) {
  const std::size_t total = std::size_t(batch) * chunks * dim;
  if (total == 0) return;
  dit_scale_shift_table_add_kernel<<<blocks_for(total), 256, 0, stream>>>(
      table, mod, out, batch, chunks, dim, mod_stride_chunks);
  CUDA_CHECK(cudaGetLastError());
}

void dit_adaln_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, const __nv_bfloat16* shift,
                    const __nv_bfloat16* scale, __nv_bfloat16* out, int batch, int rows, int dim, float eps,
                    cudaStream_t stream) {
  if (batch <= 0 || rows <= 0 || (dim & 3) != 0) throw std::invalid_argument("dit_adaln_norm: invalid shape");
  const int total_rows = batch * rows;
  dit_adaln_norm_kernel<<<total_rows, 256, 0, stream>>>(
      x, norm_w, shift, scale, out, rows, dim, eps, dim, dim);
  CUDA_CHECK(cudaGetLastError());
}

void dit_gated_res_add(__nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* gate,
                       int batch, int rows, int dim, cudaStream_t stream) {
  const std::size_t total = std::size_t(batch) * rows * dim;
  if (total == 0) return;
  dit_gated_res_add_kernel<<<blocks_for(total), 256, 0, stream>>>(x, y, gate, batch, rows, dim);
  CUDA_CHECK(cudaGetLastError());
}

void dit_concat_pad_pack(const __nv_bfloat16* ctx128, const __nv_bfloat16* xt64, __nv_bfloat16* packed_384,
                         int batch, int T, int T_pad, cudaStream_t stream) {
  if (batch <= 0 || T_pad <= 0 || (T_pad & 1) != 0) throw std::invalid_argument("dit_concat_pad_pack: invalid shape");
  const std::size_t total = std::size_t(batch) * (T_pad >> 1) * 384;
  dit_concat_pad_pack_kernel<<<blocks_for(total), 256, 0, stream>>>(ctx128, xt64, packed_384, batch, T, T_pad);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_qk_norm_rope(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* q_norm_w,
                       const __nv_bfloat16* k_norm_w, const float2* rope_table,
                       int seq_len, int batch, int q_heads, int kv_heads, int head_dim, float eps,
                       bool apply_rope, cudaStream_t stream) {
  if (seq_len <= 0 || batch <= 0) return;
  if (head_dim != 128) throw std::invalid_argument("bf16_qk_norm_rope: only head_dim=128 supported");
  const int rows_total = seq_len * batch;
  const int total_slots = (q ? q_heads : 0) + (k ? kv_heads : 0);
  if (total_slots <= 0) return;
  const dim3 grid(rows_total, (total_slots + 7) / 8);
  dit_qk_norm_rope_kernel<128><<<grid, 256, 0, stream>>>(
      q, k, q_norm_w, k_norm_w, rope_table, seq_len, rows_total,
      q ? q_heads : 0, k ? kv_heads : 0, eps, apply_rope);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_sliding_window_attn(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                              __nv_bfloat16* out, int batch, int seq_len, int q_heads, int kv_heads,
                              int head_dim, int window, cudaStream_t stream) {
  if (batch <= 0 || seq_len <= 0) return;
  if (head_dim != 128 || kv_heads <= 0 || (q_heads % kv_heads) != 0)
    throw std::invalid_argument("bf16_sliding_window_attn: unsupported shape");
  const dim3 grid((seq_len + 7) / 8, q_heads, batch);
  bf16_sliding_window_attn_kernel<128><<<grid, 256, 0, stream>>>(
      q, k, v, out, batch, seq_len, q_heads, kv_heads, window);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_batched_bidir_attn(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             __nv_bfloat16* out, int batch, int seq_len, int q_heads, int kv_heads,
                             int head_dim, cudaStream_t stream) {
  if (batch <= 0 || seq_len <= 0) return;
  if (head_dim != 128 || seq_len > 16 || kv_heads <= 0 || (q_heads % kv_heads) != 0)
    throw std::invalid_argument("bf16_batched_bidir_attn: unsupported shape");
  const dim3 grid(batch, q_heads);
  bf16_batched_bidir_attn_kernel<128><<<grid, seq_len * 32, 0, stream>>>(
      q, k, v, out, seq_len, q_heads, kv_heads);
  CUDA_CHECK(cudaGetLastError());
}

void dit_fsq_codes_to_scaled(const std::int32_t* codes, __nv_bfloat16* scaled_out, int n_codes, cudaStream_t stream) {
  if (n_codes <= 0) return;
  dit_fsq_codes_to_scaled_kernel<<<blocks_for(n_codes), 256, 0, stream>>>(codes, scaled_out, n_codes);
  CUDA_CHECK(cudaGetLastError());
}

void dit_repeat_add_special(const __nv_bfloat16* x, const __nv_bfloat16* special_tokens, __nv_bfloat16* out,
                            int n_tokens, int pool_window, int dim, cudaStream_t stream) {
  const std::size_t total = std::size_t(n_tokens) * pool_window * dim;
  if (total == 0) return;
  dit_repeat_add_special_kernel<<<blocks_for(total), 256, 0, stream>>>(x, special_tokens, out, n_tokens, pool_window, dim);
  CUDA_CHECK(cudaGetLastError());
}

void dit_prepend_special(const __nv_bfloat16* special_token, const __nv_bfloat16* x, __nv_bfloat16* out,
                         int batch, int rows, int dim, cudaStream_t stream) {
  const std::size_t total = std::size_t(batch) * (rows + 1) * dim;
  if (total == 0) return;
  dit_prepend_special_kernel<<<blocks_for(total), 256, 0, stream>>>(special_token, x, out, batch, rows, dim);
  CUDA_CHECK(cudaGetLastError());
}

void dit_concat_last_dim_64(const __nv_bfloat16* src64, const __nv_bfloat16* mask64, __nv_bfloat16* ctx128,
                            int batch, int rows, cudaStream_t stream) {
  const int total_rows = batch * rows;
  const std::size_t total = std::size_t(total_rows) * 128;
  if (total == 0) return;
  dit_concat_last_dim_64_kernel<<<blocks_for(total), 256, 0, stream>>>(src64, mask64, ctx128, total_rows);
  CUDA_CHECK(cudaGetLastError());
}

void dit_euler_step(float* xt, const __nv_bfloat16* vt, float dt, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  dit_euler_step_kernel<<<blocks_for(n), 256, 0, stream>>>(xt, vt, dt, n);
  CUDA_CHECK(cudaGetLastError());
}

void dit_apg_step(const __nv_bfloat16* pred_cond, const __nv_bfloat16* pred_uncond, float guidance_scale,
                  float eta, float norm_threshold, float momentum, float* momentum_buf, __nv_bfloat16* out_vt,
                  int T, int channels, cudaStream_t stream) {
  if (T <= 0 || channels <= 0) return;
  dit_apg_step_kernel<<<channels, 256, 0, stream>>>(
      pred_cond, pred_uncond, double(guidance_scale), double(eta), double(norm_threshold),
      double(momentum), momentum_buf, out_vt, T, channels);
  CUDA_CHECK(cudaGetLastError());
}

void dit_repaint_inject(float* xt, const __nv_bfloat16* clean_src, const float* noise,
                        const std::uint8_t* mask, float t_next, int T, int dim, cudaStream_t stream) {
  const std::size_t total = std::size_t(T) * dim;
  if (total == 0) return;
  dit_repaint_inject_kernel<<<blocks_for(total), 256, 0, stream>>>(xt, clean_src, noise, mask, t_next, T, dim);
  CUDA_CHECK(cudaGetLastError());
}

void dit_repaint_blend(__nv_bfloat16* x_gen, const __nv_bfloat16* clean_src, const float* soft_mask,
                       int T, int dim, cudaStream_t stream) {
  const std::size_t total = std::size_t(T) * dim;
  if (total == 0) return;
  dit_repaint_blend_kernel<<<blocks_for(total), 256, 0, stream>>>(x_gen, clean_src, soft_mask, T, dim);
  CUDA_CHECK(cudaGetLastError());
}

void dit_fsq_project_out(const std::int32_t* codes, const __nv_bfloat16* proj_out_w,
                         const __nv_bfloat16* proj_out_b, __nv_bfloat16* out, int n_codes, int dim,
                         cudaStream_t stream) {
  if (n_codes <= 0 || dim <= 0) return;
  dit_fsq_project_out_kernel<<<n_codes, 256, 0, stream>>>(codes, proj_out_w, proj_out_b, out, n_codes, dim);
  CUDA_CHECK(cudaGetLastError());
}

void dit_fsq_quantize_encode(const __nv_bfloat16* x, const __nv_bfloat16* proj_in_w,
                             const __nv_bfloat16* proj_in_b, const __nv_bfloat16* proj_out_w,
                             const __nv_bfloat16* proj_out_b, std::int32_t* out_codes,
                             __nv_bfloat16* out_quantized, int n_tokens, int dim, cudaStream_t stream) {
  if (n_tokens <= 0 || dim <= 0 || (dim & 7) != 0) throw std::invalid_argument("dit_fsq_quantize_encode: bad shape");
  dit_fsq_quantize_encode_kernel<<<n_tokens, 192, 0, stream>>>(
      x, proj_in_w, proj_in_b, proj_out_w, proj_out_b, out_codes, out_quantized, n_tokens, dim);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::acestep::ops
