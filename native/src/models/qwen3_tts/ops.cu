#include "models/qwen3_tts/ops.h"

#include "core/check.h"
#include "core/math.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace h3::qwen3_tts::ops {
namespace {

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
    // Cast normed activation to BF16 before weight scale to match Qwen3TTSRMSNorm.
    const float n0x = __bfloat162float(__float2bfloat16_rn(f0.x * inv));
    const float n0y = __bfloat162float(__float2bfloat16_rn(f0.y * inv));
    const float n1x = __bfloat162float(__float2bfloat16_rn(f1.x * inv));
    const float n1y = __bfloat162float(__float2bfloat16_rn(f1.y * inv));
    uint2 out_u;
    auto* op = reinterpret_cast<__nv_bfloat162*>(&out_u);
    op[0] = __floats2bfloat162_rn(n0x * w0.x, n0y * w0.y);
    op[1] = __floats2bfloat162_rn(n1x * w1.x, n1y * w1.y);
    reinterpret_cast<uint2*>(out + off)[i] = out_u;
  }
}

__global__ void bf16_add_inplace_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src,
                                        std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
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

__global__ void bf16_silu_inplace_kernel(__nv_bfloat16* __restrict__ x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = __bfloat162float(x[i]);
  x[i] = __float2bfloat16_rn(v / (1.0f + expf(-v)));
}

__global__ void build_rope_table_kernel(float2* __restrict__ out, int max_seq, int half_dim, float theta) {
  const int pos = blockIdx.x;
  const int j = threadIdx.x;
  if (pos >= max_seq || j >= half_dim) return;
  const float inv_freq = powf(theta, -float(2 * j) / float(2 * half_dim));
  const float ang = float(pos) * inv_freq;
  out[std::size_t(pos) * half_dim + j] = make_float2(cosf(ang), sinf(ang));
}

template <int D>
__global__ void __launch_bounds__(256)
    qk_norm_rope_kv_write_kernel(const __nv_bfloat16* __restrict__ qkv, const __nv_bfloat16* __restrict__ q_norm_w,
                                 const __nv_bfloat16* __restrict__ k_norm_w, const float2* __restrict__ rope_table,
                                 int pos_offset, const int* __restrict__ d_pos, int rows,
                                 int q_heads, int kv_heads, float eps,
                                 __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ k_cache,
                                 __nv_bfloat16* __restrict__ v_cache, int max_seq) {
  static_assert(D == 128, "expected head_dim == 128");
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x;
  const int slot = blockIdx.y * 8 + warp;
  const int total_slots = q_heads + 2 * kv_heads;
  if (r >= rows || slot >= total_slots) return;

  const int qkv_stride = (q_heads + 2 * kv_heads) * D;
  const int pos = (d_pos != nullptr && rows == 1) ? (*d_pos) : (pos_offset + r);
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
                       const __nv_bfloat16* __restrict__ v_cache, const int* __restrict__ d_pos,
                       int max_seq, int q_heads, int kv_heads, float* __restrict__ partial_ml,
                       float* __restrict__ partial_o) {
  static_assert(D == 128 && G == 2, "specialized for D=128, GQA group=2");
  const int kh = blockIdx.x;
  const int sp = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int kv_len = (*d_pos) + 1;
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

  float m[G] = {-1e30f, -1e30f};
  float l[G] = {0.0f, 0.0f};
  float o[G][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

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
  const int h = blockIdx.x;
  const int d = threadIdx.x;
  if (h >= q_heads || d >= D) return;

  float m_max = -1e30f;
  for (int sp = 0; sp < k_gqa_splits; ++sp) {
    const float m_s = partial_ml[(std::size_t(sp) * q_heads + h) * 2 + 0];
    const float l_s = partial_ml[(std::size_t(sp) * q_heads + h) * 2 + 1];
    if (l_s > 0.0f) m_max = fmaxf(m_max, m_s);
  }
  float l_tot = 0.0f;
  float acc = 0.0f;
  for (int sp = 0; sp < k_gqa_splits; ++sp) {
    const float m_s = partial_ml[(std::size_t(sp) * q_heads + h) * 2 + 0];
    const float l_s = partial_ml[(std::size_t(sp) * q_heads + h) * 2 + 1];
    if (l_s > 0.0f) {
      const float sc = expf(m_s - m_max);
      l_tot += l_s * sc;
      acc += sc * partial_o[(std::size_t(sp) * q_heads + h) * D + d];
    }
  }
  out[std::size_t(h) * D + d] = __float2bfloat16_rn((l_tot > 0.0f) ? (acc / l_tot) : 0.0f);
}

__device__ __forceinline__ float philox_uniform(std::uint64_t seed, std::uint64_t step) {
  std::uint64_t z = seed ^ (step * 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return float(z & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

// Single-CTA GPU sampler supporting greedy + top-k + top-p + temperature + rep_penalty + suppress_mask.
__global__ void __launch_bounds__(512)
    sample_token_f32_kernel(const float* __restrict__ logits, int vocab_size, int eos_id,
                            int suppress_begin, int suppress_end, int min_eos_step, float temperature,
                            int top_k, float top_p, float rep_penalty, const std::uint8_t* __restrict__ seen_mask,
                            std::uint64_t seed, const int* __restrict__ d_step, std::int32_t* __restrict__ out_token,
                            std::uint8_t* __restrict__ mut_seen_mask) {
  const int tid = threadIdx.x;
  const int step = d_step ? (*d_step) : 0;
  const bool allow_eos = (step >= min_eos_step);
  __shared__ float s_logits[4096];
  __shared__ int s_idx[64];
  __shared__ float s_val[64];
  __shared__ float s_max[16];
  __shared__ int s_argmax[16];

  for (int i = tid; i < vocab_size; i += blockDim.x) {
    float v = logits[i];
    if ((i >= suppress_begin && i < suppress_end && i != eos_id) || (!allow_eos && i == eos_id)) {
      v = -1e30f;
    } else if (seen_mask && seen_mask[i] && rep_penalty != 1.0f) {
      v = (v < 0.0f) ? (v * rep_penalty) : (v / rep_penalty);
    }
    s_logits[i] = v;
  }
  __syncthreads();

  if (temperature <= 0.0f || top_k == 1) {
    float local_max = -1e35f;
    int local_idx = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
      if (s_logits[i] > local_max) {
        local_max = s_logits[i];
        local_idx = i;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, local_max, off);
      const int oi = __shfl_xor_sync(0xffffffffu, local_idx, off);
      if (om > local_max || (om == local_max && oi < local_idx)) {
        local_max = om;
        local_idx = oi;
      }
    }
    if ((tid & 31) == 0) {
      s_max[tid >> 5] = local_max;
      s_argmax[tid >> 5] = local_idx;
    }
    __syncthreads();
    if (tid == 0) {
      float best = -1e35f;
      int best_i = 0;
      for (int w = 0; w < 16; ++w) {
        if (s_max[w] > best || (s_max[w] == best && s_argmax[w] < best_i)) {
          best = s_max[w];
          best_i = s_argmax[w];
        }
      }
      *out_token = best_i;
      if (mut_seen_mask) mut_seen_mask[best_i] = 1;
    }
    return;
  }

  // Iterative top-k selection in SMEM when top_k is small (default 50, capped at 64); fallback to full softmax if k<=0.
  const int k = (top_k > 0 && top_k <= 64) ? top_k : 64;
  for (int iter = 0; iter < k; ++iter) {
    float local_max = -1e35f;
    int local_idx = 0;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
      if (s_logits[i] > local_max) {
        local_max = s_logits[i];
        local_idx = i;
      }
    }
    for (int off = 16; off > 0; off >>= 1) {
      const float om = __shfl_xor_sync(0xffffffffu, local_max, off);
      const int oi = __shfl_xor_sync(0xffffffffu, local_idx, off);
      if (om > local_max || (om == local_max && oi < local_idx)) {
        local_max = om;
        local_idx = oi;
      }
    }
    if ((tid & 31) == 0) {
      s_max[tid >> 5] = local_max;
      s_argmax[tid >> 5] = local_idx;
    }
    __syncthreads();
    if (tid == 0) {
      float best = -1e35f;
      int best_i = 0;
      for (int w = 0; w < 16; ++w) {
        if (s_max[w] > best || (s_max[w] == best && s_argmax[w] < best_i)) {
          best = s_max[w];
          best_i = s_argmax[w];
        }
      }
      s_idx[iter] = best_i;
      s_val[iter] = best;
      s_logits[best_i] = -1e35f;
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float inv_t = 1.0f / temperature;
    const float m0 = s_val[0] * inv_t;
    float sum = 0.0f;
    float probs[64];
    for (int i = 0; i < k; ++i) {
      probs[i] = (s_val[i] > -1e25f) ? expf(s_val[i] * inv_t - m0) : 0.0f;
      sum += probs[i];
    }
    if (sum <= 0.0f) {
      const int chosen = s_idx[0];
      *out_token = chosen;
      if (mut_seen_mask) mut_seen_mask[chosen] = 1;
      return;
    }
    float cum = 0.0f;
    int keep = k;
    if (top_p < 1.0f && top_p > 0.0f) {
      for (int i = 0; i < k; ++i) {
        cum += probs[i] / sum;
        if (cum >= top_p) {
          keep = i + 1;
          break;
        }
      }
    }
    float sub_sum = 0.0f;
    for (int i = 0; i < keep; ++i) sub_sum += probs[i];
    const float target = philox_uniform(seed, static_cast<std::uint64_t>(step)) * sub_sum;
    float cdf = 0.0f;
    int chosen = s_idx[keep - 1];
    for (int i = 0; i < keep; ++i) {
      cdf += probs[i];
      if (cdf >= target) {
        chosen = s_idx[i];
        break;
      }
    }
    *out_token = chosen;
    if (mut_seen_mask) mut_seen_mask[chosen] = 1;
  }
}

__global__ void lookup_codec_and_sum_step_kernel(const __nv_bfloat16* __restrict__ talker_codec_emb,
                                                 const __nv_bfloat16* const* __restrict__ cp_codec_embs,
                                                 const std::int32_t* __restrict__ d_tokens,
                                                 int num_code_groups, int hidden_dim,
                                                 const __nv_bfloat16* __restrict__ trailing_hidden, int trailing_len,
                                                 const __nv_bfloat16* __restrict__ tts_pad, const int* __restrict__ d_step,
                                                 __nv_bfloat16* __restrict__ out_embed) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hidden_dim) return;

  const int c0 = d_tokens[0];
  float sum = __bfloat162float(talker_codec_emb[std::size_t(c0) * hidden_dim + c]);
  for (int g = 1; g < num_code_groups; ++g) {
    const int cg = d_tokens[g];
    sum += __bfloat162float(cp_codec_embs[g - 1][std::size_t(cg) * hidden_dim + c]);
  }
  const int step = *d_step;
  const __nv_bfloat16* trail = (step < trailing_len) ? (trailing_hidden + std::size_t(step) * hidden_dim) : tts_pad;
  sum += __bfloat162float(trail[c]);
  out_embed[c] = __float2bfloat16_rn(sum);
}

__global__ void copy_emb_row_kernel(const __nv_bfloat16* __restrict__ table, const std::int32_t* __restrict__ d_tok,
                                    int dim, __nv_bfloat16* __restrict__ out) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  out[c] = table[std::size_t(*d_tok) * dim + c];
}

__global__ void increment_i32_kernel(int* ptr, int delta) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *ptr += delta;
}

__global__ void copy_i32_kernel(const std::int32_t* __restrict__ src, std::int32_t* __restrict__ dst) {
  if (threadIdx.x == 0 && blockIdx.x == 0) *dst = *src;
}

__global__ void copy_token_to_history_kernel(const std::int32_t* __restrict__ src_tok,
                                             std::int32_t* __restrict__ dst_history,
                                             const int* __restrict__ d_step, int group_idx, int stride) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    dst_history[std::size_t(*d_step) * stride + group_idx] = *src_tok;
  }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __bfloat162float(src[i]);
}

// ---- Vocoder kernels ----

__global__ void vocoder_rvq_lookup_sum_kernel(const std::int32_t* __restrict__ codes_tg,
                                              const float* __restrict__ cb_first,
                                              const float* __restrict__ cb_rest,
                                              int frames, int num_groups, int cb_size, int cb_dim,
                                              float* __restrict__ out_first_ct, float* __restrict__ out_rest_ct) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(cb_dim) * frames;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / frames);
  const int t = static_cast<int>(idx % frames);

  const int c0 = codes_tg[std::size_t(t) * num_groups + 0];
  out_first_ct[idx] = cb_first[std::size_t(c0) * cb_dim + c];

  float sum = 0.0f;
  for (int g = 1; g < num_groups; ++g) {
    const int cg = codes_tg[std::size_t(t) * num_groups + g];
    sum += cb_rest[(std::size_t(g - 1) * cb_size + cg) * cb_dim + c];
  }
  out_rest_ct[idx] = sum;
}

__global__ void causal_im2col_f32_kernel(const float* __restrict__ x_ct, int in_c, int t_len,
                                         int t_start, int t_count, int kernel_size, int dilation,
                                         float* __restrict__ col_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(in_c) * kernel_size * t_count;
  if (idx >= total) return;
  const int t_rel = static_cast<int>(idx % t_count);
  const int ck = static_cast<int>(idx / t_count);
  const int c = ck / kernel_size;
  const int k = ck % kernel_size;
  const int left_pad = (kernel_size - 1) * dilation;
  const int src_t = (t_start + t_rel) + k * dilation - left_pad;
  col_out[idx] = (src_t >= 0 && src_t < t_len) ? x_ct[std::size_t(c) * t_len + src_t] : 0.0f;
}

__global__ void causal_dwconv1d_f32_kernel(const float* __restrict__ x_ct, const float* __restrict__ w_ck,
                                           const float* __restrict__ bias_c, int channels, int t_len,
                                           int kernel_size, float* __restrict__ out_ct) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  const int t = static_cast<int>(idx % t_len);
  const int left_pad = kernel_size - 1;
  const float* x_row = x_ct + std::size_t(c) * t_len;
  const float* w_row = w_ck + std::size_t(c) * kernel_size;
  float acc = bias_c ? bias_c[c] : 0.0f;
  for (int k = 0; k < kernel_size; ++k) {
    const int src_t = t + k - left_pad;
    if (src_t >= 0) acc = fmaf(x_row[src_t], w_row[k], acc);
  }
  out_ct[idx] = acc;
}

__global__ void transconv1d_overlap_add_f32_kernel(const float* __restrict__ col_ckt,
                                                   const float* __restrict__ bias_c, int out_c,
                                                   int kernel_size, int stride, int left_pad,
                                                   int t_in, int tin_lo, int tin_count,
                                                   int t_out_total, int t_out_start, int t_out_count,
                                                   float* __restrict__ out_ct) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(out_c) * t_out_count;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_out_count);
  const int t = t_out_start + static_cast<int>(idx % t_out_count);
  const int t_raw = t + left_pad;
  float acc = bias_c ? bias_c[c] : 0.0f;
  const int k0 = t_raw % stride;
  for (int k = k0; k < kernel_size; k += stride) {
    const int tin = (t_raw - k) / stride;
    if (tin >= 0 && tin < t_in) {
      acc += col_ckt[(std::size_t(c) * kernel_size + k) * tin_count + (tin - tin_lo)];
    }
  }
  out_ct[std::size_t(c) * t_out_total + t] = acc;
}

__global__ void add_bias_ct_f32_kernel(float* __restrict__ x_ct, const float* __restrict__ bias_c,
                                       int channels, int t_len) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  x_ct[idx] += bias_c[c];
}

__global__ void add_bias_tc_f32_kernel(float* __restrict__ x_tc, const float* __restrict__ bias_c,
                                       int rows, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * dim;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % dim);
  x_tc[idx] += bias_c[c];
}

__global__ void snake_beta_inplace_f32_kernel(float* __restrict__ x_ct, const float* __restrict__ exp_alpha,
                                              const float* __restrict__ inv_exp_beta, int channels, int t_len) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  const float x = x_ct[idx];
  const float s = sinf(x * exp_alpha[c]);
  x_ct[idx] = fmaf(s * s, inv_exp_beta[c], x);
}

__global__ void __launch_bounds__(256)
    convnext_layernorm_tc_f32_kernel(const float* __restrict__ x_ct, const float* __restrict__ gamma,
                                     const float* __restrict__ beta, int channels, int t_len, float eps,
                                     float* __restrict__ out_tc) {
  __shared__ float smem[16];
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  if (t >= t_len) return;

  float sum = 0.0f;
  float sum_sq = 0.0f;
  for (int c = tid; c < channels; c += blockDim.x) {
    const float v = x_ct[std::size_t(c) * t_len + t];
    sum += v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(0xffffffffu, sum, off);
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
  }
  if ((tid & 31) == 0) {
    smem[tid >> 5] = sum;
    smem[8 + (tid >> 5)] = sum_sq;
  }
  __syncthreads();
  if (tid < 32) {
    float s1 = (tid < 8) ? smem[tid] : 0.0f;
    float s2 = (tid < 8) ? smem[8 + tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      s1 += __shfl_xor_sync(0xffffffffu, s1, off);
      s2 += __shfl_xor_sync(0xffffffffu, s2, off);
    }
    if (tid == 0) {
      const float mean = s1 / float(channels);
      const float var = fmaxf(0.0f, s2 / float(channels) - mean * mean);
      smem[0] = mean;
      smem[1] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = smem[0];
  const float inv = smem[1];
  float* dst = out_tc + std::size_t(t) * channels;
  for (int c = tid; c < channels; c += blockDim.x) {
    const float v = x_ct[std::size_t(c) * t_len + t];
    dst[c] = (v - mean) * inv * gamma[c] + beta[c];
  }
}

__global__ void gelu_exact_inplace_f32_kernel(float* __restrict__ x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = x[i];
  x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

__global__ void convnext_scale_add_ct_f32_kernel(float* __restrict__ residual_ct, const float* __restrict__ x_tc,
                                                 const float* __restrict__ gamma, int channels, int t_len) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  const int t = static_cast<int>(idx % t_len);
  residual_ct[idx] += gamma[c] * x_tc[std::size_t(t) * channels + c];
}

__global__ void transpose_ct_to_tc_f32_kernel(const float* __restrict__ src_ct, float* __restrict__ dst_tc,
                                              int channels, int t_len) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  const int t = static_cast<int>(idx % t_len);
  dst_tc[std::size_t(t) * channels + c] = src_ct[idx];
}

__global__ void transpose_tc_to_ct_f32_kernel(const float* __restrict__ src_tc, float* __restrict__ dst_ct,
                                              int t_len, int channels) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int t = static_cast<int>(idx / channels);
  const int c = static_cast<int>(idx % channels);
  dst_ct[std::size_t(c) * t_len + t] = src_tc[idx];
}

__global__ void __launch_bounds__(256)
    f32_rms_norm_kernel(const float* __restrict__ x, const float* __restrict__ weight, float* __restrict__ out,
                        int dim, float eps) {
  __shared__ float smem[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* src = x + std::size_t(row) * dim;
  float* dst = out + std::size_t(row) * dim;
  float ss = 0.0f;
  for (int c = tid; c < dim; c += blockDim.x) {
    const float v = src[c];
    ss = fmaf(v, v, ss);
  }
  for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
  if ((tid & 31) == 0) smem[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? smem[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (tid == 0) smem[0] = rsqrtf(v / float(dim) + eps);
  }
  __syncthreads();
  const float inv = smem[0];
  for (int c = tid; c < dim; c += blockDim.x) {
    dst[c] = src[c] * inv * weight[c];
  }
}

__global__ void f32_swiglu_kernel(const float* __restrict__ gate_up, float* __restrict__ out, int rows, int inter_dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * inter_dim;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / inter_dim);
  const int c = static_cast<int>(idx % inter_dim);
  const std::size_t off = std::size_t(r) * (2 * inter_dim);
  const float g = gate_up[off + c];
  const float u = gate_up[off + inter_dim + c];
  out[idx] = (g / (1.0f + expf(-g))) * u;
}

__global__ void f32_layer_scale_add_kernel(float* __restrict__ residual, const float* __restrict__ x,
                                           const float* __restrict__ scale, int rows, int dim) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * dim;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % dim);
  residual[idx] += x[idx] * scale[c];
}

__global__ void f32_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] += src[i];
}

template <int D>
__global__ void __launch_bounds__(64)
    f32_sliding_window_rope_attn_kernel(const float* __restrict__ qkv, const float2* __restrict__ rope_table,
                                        int rows, int q_heads, int kv_heads, int window_size,
                                        float* __restrict__ out) {
  static_assert(D == 64, "expected pre_transformer head_dim == 64");
  const int r = blockIdx.x;
  const int h = blockIdx.y;
  const int d = threadIdx.x;
  if (r >= rows || h >= q_heads || d >= D) return;

  const int kv_h = h / (q_heads / kv_heads);
  const int qkv_stride = (q_heads + 2 * kv_heads) * D;
  const int half_d = D / 2;

  auto apply_rope = [&](const float* ptr, int pos) -> float {
    const float v = ptr[d];
    const int j = (d < half_d) ? d : (d - half_d);
    const float2 cs = rope_table[std::size_t(pos) * half_d + j];
    const float other = ptr[(d < half_d) ? (d + half_d) : (d - half_d)];
    return (d < half_d) ? (v * cs.x - other * cs.y) : (v * cs.x + other * cs.y);
  };

  const float scale = rsqrtf(float(D));
  const float q_val = apply_rope(qkv + std::size_t(r) * qkv_stride + h * D, r) * scale;

  const int k_start = (window_size > 0 && r - window_size + 1 > 0) ? (r - window_size + 1) : 0;
  float m = -1e30f;
  float l = 0.0f;
  float o_acc = 0.0f;

  __shared__ float s_reduce[2];
  for (int k_pos = k_start; k_pos <= r; ++k_pos) {
    const float* k_ptr = qkv + std::size_t(k_pos) * qkv_stride + (q_heads + kv_h) * D;
    const float k_val = apply_rope(k_ptr, k_pos);
    float prod = q_val * k_val;
    for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, off);
    if ((d & 31) == 0) s_reduce[d >> 5] = prod;
    __syncthreads();
    const float score = s_reduce[0] + s_reduce[1];
    const float m_new = fmaxf(m, score);
    const float alpha = expf(m - m_new);
    const float p = expf(score - m_new);
    const float v_val = qkv[std::size_t(k_pos) * qkv_stride + (q_heads + kv_heads + kv_h) * D + d];
    o_acc = o_acc * alpha + p * v_val;
    l = l * alpha + p;
    m = m_new;
    __syncthreads();
  }
  out[std::size_t(r) * (q_heads * D) + h * D + d] = (l > 0.0f) ? (o_acc / l) : 0.0f;
}

__global__ void clamp_f32_kernel(float* __restrict__ x, float lo, float hi, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = fminf(hi, fmaxf(lo, x[i]));
}

__global__ void conv1d_pad_im2col_f32_kernel(const float* __restrict__ x_ct, int in_c, int t_in,
                                             int t_out_start, int t_out_count,
                                             int kernel_size, int stride, int dilation, int left_pad,
                                             int mode, float* __restrict__ col_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(in_c) * kernel_size * t_out_count;
  if (idx >= total) return;
  const int to_rel = static_cast<int>(idx % t_out_count);
  const int ck = static_cast<int>(idx / t_out_count);
  const int c = ck / kernel_size;
  const int k = ck % kernel_size;
  const int to = t_out_start + to_rel;
  const int src_t = to * stride + k * dilation - left_pad;
  float v = 0.0f;
  const float* row = x_ct + std::size_t(c) * t_in;
  if (src_t >= 0 && src_t < t_in) {
    v = row[src_t];
  } else if (mode == 2 && t_in > 0) {
    const int cl = (src_t < 0) ? 0 : (t_in - 1);
    v = row[cl];
  } else if (mode == 1 && t_in > 0) {
    int s = src_t;
    if (t_in == 1) {
      s = 0;
    } else {
      while (s < 0 || s >= t_in) {
        if (s < 0) s = -s;
        if (s >= t_in) s = 2 * (t_in - 1) - s;
      }
    }
    v = row[s];
  }
  col_out[idx] = v;
}

__global__ void relu_inplace_f32_kernel(float* __restrict__ x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n && x[i] < 0.0f) x[i] = 0.0f;
}

__global__ void elu_inplace_f32_kernel(float* __restrict__ x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float v = x[i];
    if (v < 0.0f) x[i] = expm1f(v);
  }
}

__global__ void tanh_inplace_f32_kernel(float* __restrict__ x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tanhf(x[i]);
}

__global__ void __launch_bounds__(256)
    reduce_mean_ct_f32_kernel(const float* __restrict__ x_ct, int t_len, float* __restrict__ out_c) {
  __shared__ float smem[8];
  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = x_ct + std::size_t(c) * t_len;
  float s = 0.0f;
  for (int t = tid; t < t_len; t += blockDim.x) s += row[t];
  for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
  if ((tid & 31) == 0) smem[tid >> 5] = s;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? smem[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (tid == 0) out_c[c] = v / float(t_len);
  }
}

__global__ void sigmoid_scale_ct_f32_kernel(float* __restrict__ x_ct, const float* __restrict__ gate_c,
                                            int channels, int t_len) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  const float sig = 1.0f / (1.0f + expf(-gate_c[c]));
  x_ct[idx] *= sig;
}

__global__ void __launch_bounds__(256)
    asp_cat_stats_f32_kernel(const float* __restrict__ x_ct, int channels, int t_len, float* __restrict__ out_3ct) {
  __shared__ float smem[16];
  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  const float* src = x_ct + std::size_t(c) * t_len;

  float s1 = 0.0f;
  float s2 = 0.0f;
  for (int t = tid; t < t_len; t += blockDim.x) {
    const float v = src[t];
    s1 += v;
    s2 = fmaf(v, v, s2);
  }
  for (int off = 16; off > 0; off >>= 1) {
    s1 += __shfl_xor_sync(0xffffffffu, s1, off);
    s2 += __shfl_xor_sync(0xffffffffu, s2, off);
  }
  if ((tid & 31) == 0) {
    smem[tid >> 5] = s1;
    smem[8 + (tid >> 5)] = s2;
  }
  __syncthreads();
  if (tid < 32) {
    float a = (tid < 8) ? smem[tid] : 0.0f;
    float b = (tid < 8) ? smem[8 + tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      a += __shfl_xor_sync(0xffffffffu, a, off);
      b += __shfl_xor_sync(0xffffffffu, b, off);
    }
    if (tid == 0) {
      const float mean = a / float(t_len);
      const float var = fmaxf(b / float(t_len) - mean * mean, 1e-12f);
      smem[0] = mean;
      smem[1] = sqrtf(var);
    }
  }
  __syncthreads();

  const float mean = smem[0];
  const float sd = smem[1];
  float* d0 = out_3ct + std::size_t(c) * t_len;
  float* d1 = out_3ct + std::size_t(channels + c) * t_len;
  float* d2 = out_3ct + std::size_t(2 * channels + c) * t_len;
  for (int t = tid; t < t_len; t += blockDim.x) {
    d0[t] = src[t];
    d1[t] = mean;
    d2[t] = sd;
  }
}

__global__ void __launch_bounds__(256)
    asp_weighted_pool_f32_kernel(const float* __restrict__ att_ct, const float* __restrict__ x_ct,
                                 int channels, int t_len, float* __restrict__ out_2c) {
  __shared__ float smem[16];
  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  const float* a_row = att_ct + std::size_t(c) * t_len;
  const float* x_row = x_ct + std::size_t(c) * t_len;

  float local_max = -1e35f;
  for (int t = tid; t < t_len; t += blockDim.x) local_max = fmaxf(local_max, a_row[t]);
  for (int off = 16; off > 0; off >>= 1) local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off));
  if ((tid & 31) == 0) smem[tid >> 5] = local_max;
  __syncthreads();
  if (tid < 32) {
    float v = (tid < 8) ? smem[tid] : -1e35f;
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (tid == 0) smem[0] = v;
  }
  __syncthreads();
  const float m_val = smem[0];

  float w_sum = 0.0f;
  float wx_sum = 0.0f;
  float wx2_sum = 0.0f;
  for (int t = tid; t < t_len; t += blockDim.x) {
    const float w = expf(a_row[t] - m_val);
    const float xv = x_row[t];
    w_sum += w;
    wx_sum = fmaf(w, xv, wx_sum);
    wx2_sum = fmaf(w * xv, xv, wx2_sum);
  }
  for (int off = 16; off > 0; off >>= 1) {
    w_sum += __shfl_xor_sync(0xffffffffu, w_sum, off);
    wx_sum += __shfl_xor_sync(0xffffffffu, wx_sum, off);
    wx2_sum += __shfl_xor_sync(0xffffffffu, wx2_sum, off);
  }
  if ((tid & 31) == 0) {
    smem[tid >> 5] = w_sum;
    smem[8 + (tid >> 5)] = wx_sum;
  }
  __syncthreads();
  if (tid < 32) {
    float sw = (tid < 8) ? smem[tid] : 0.0f;
    float swx = (tid < 8) ? smem[8 + tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      sw += __shfl_xor_sync(0xffffffffu, sw, off);
      swx += __shfl_xor_sync(0xffffffffu, swx, off);
    }
    if (tid == 0) {
      smem[0] = sw;
      smem[1] = swx / fmaxf(sw, 1e-12f);
    }
  }
  __syncthreads();
  const float total_w = smem[0];
  const float mean = smem[1];

  float var_num = 0.0f;
  for (int t = tid; t < t_len; t += blockDim.x) {
    const float w = expf(a_row[t] - m_val) / total_w;
    const float d = x_row[t] - mean;
    var_num = fmaf(w, d * d, var_num);
  }
  for (int off = 16; off > 0; off >>= 1) var_num += __shfl_xor_sync(0xffffffffu, var_num, off);
  if ((tid & 31) == 0) smem[tid >> 5] = var_num;
  __syncthreads();
  if (tid < 32) {
    float sv = (tid < 8) ? smem[tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, off);
    if (tid == 0) {
      out_2c[c] = mean;
      out_2c[channels + c] = sqrtf(fmaxf(sv, 1e-12f));
    }
  }
}

__global__ void __launch_bounds__(256)
    f32_layer_norm_kernel(const float* __restrict__ x, const float* __restrict__ weight,
                          const float* __restrict__ bias, float* __restrict__ out, int dim, float eps) {
  __shared__ float smem[16];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const float* src = x + std::size_t(row) * dim;
  float* dst = out + std::size_t(row) * dim;
  float s1 = 0.0f;
  float s2 = 0.0f;
  for (int c = tid; c < dim; c += blockDim.x) {
    const float v = src[c];
    s1 += v;
    s2 = fmaf(v, v, s2);
  }
  for (int off = 16; off > 0; off >>= 1) {
    s1 += __shfl_xor_sync(0xffffffffu, s1, off);
    s2 += __shfl_xor_sync(0xffffffffu, s2, off);
  }
  if ((tid & 31) == 0) {
    smem[tid >> 5] = s1;
    smem[8 + (tid >> 5)] = s2;
  }
  __syncthreads();
  if (tid < 32) {
    float a = (tid < 8) ? smem[tid] : 0.0f;
    float b = (tid < 8) ? smem[8 + tid] : 0.0f;
    for (int off = 4; off > 0; off >>= 1) {
      a += __shfl_xor_sync(0xffffffffu, a, off);
      b += __shfl_xor_sync(0xffffffffu, b, off);
    }
    if (tid == 0) {
      const float mean = a / float(dim);
      const float var = fmaxf(0.0f, b / float(dim) - mean * mean);
      smem[0] = mean;
      smem[1] = rsqrtf(var + eps);
    }
  }
  __syncthreads();
  const float mean = smem[0];
  const float inv = smem[1];
  for (int c = tid; c < dim; c += blockDim.x) {
    const float b_val = bias ? bias[c] : 0.0f;
    dst[c] = (src[c] - mean) * inv * weight[c] + b_val;
  }
}

__global__ void __launch_bounds__(256)
    rvq_argmin_sub_f32_kernel(const float* __restrict__ neg2_dots_tk, const float* __restrict__ cb_norm2_k,
                              const float* __restrict__ cb_kc, float* __restrict__ resid_tc,
                              int cb_size, int dim, std::int32_t* __restrict__ out_codes_tg,
                              int num_groups, int group_idx) {
  __shared__ float s_min[8];
  __shared__ int s_idx[8];
  __shared__ int s_best;
  const int t = blockIdx.x;
  const int tid = threadIdx.x;
  const float* dots = neg2_dots_tk + std::size_t(t) * cb_size;

  float best_v = 1e38f;
  int best_i = 0;
  for (int k = tid; k < cb_size; k += blockDim.x) {
    const float d2 = cb_norm2_k[k] + dots[k];
    if (d2 < best_v) {
      best_v = d2;
      best_i = k;
    }
  }
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
    const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
    if (ov < best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if ((tid & 31) == 0) {
    s_min[tid >> 5] = best_v;
    s_idx[tid >> 5] = best_i;
  }
  __syncthreads();
  if (tid == 0) {
    float bv = 1e38f;
    int bi = 0;
    for (int w = 0; w < 8; ++w) {
      if (s_min[w] < bv || (s_min[w] == bv && s_idx[w] < bi)) {
        bv = s_min[w];
        bi = s_idx[w];
      }
    }
    s_best = bi;
    out_codes_tg[std::size_t(t) * num_groups + group_idx] = bi;
  }
  __syncthreads();
  const int code = s_best;
  const float* cb_vec = cb_kc + std::size_t(code) * dim;
  float* r_row = resid_tc + std::size_t(t) * dim;
  for (int d = tid; d < dim; d += blockDim.x) {
    r_row[d] -= cb_vec[d];
  }
}

__global__ void lookup_codec_rows_sum_kernel(const __nv_bfloat16* __restrict__ talker_codec_emb,
                                             const __nv_bfloat16* const* __restrict__ cp_codec_embs,
                                             const std::int32_t* __restrict__ d_codes_tg,
                                             int num_code_groups, int hidden_dim,
                                             __nv_bfloat16* __restrict__ out_embeds) {
  const int r = blockIdx.x;
  const int base = blockIdx.y * blockDim.x + threadIdx.x;
  if (base >= hidden_dim) return;
  const std::int32_t* row_codes = d_codes_tg + std::size_t(r) * num_code_groups;
  float sum = __bfloat162float(talker_codec_emb[std::size_t(row_codes[0]) * hidden_dim + base]);
  for (int g = 1; g < num_code_groups; ++g) {
    sum += __bfloat162float(cp_codec_embs[g - 1][std::size_t(row_codes[g]) * hidden_dim + base]);
  }
  out_embeds[std::size_t(r) * hidden_dim + base] = __float2bfloat16_rn(sum);
}

}  // namespace

void bf16_gemv(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias,
               const __nv_bfloat16* residual, __nv_bfloat16* y, int n, int k, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return;
  bf16_gemv_kernel<false><<<blocks_for(n, k_gemv_warps), k_gemv_warps * 32, 0, stream>>>(
      w, x, bias, residual, y, n, k);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_gemv_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias, float* y,
                   int n, int k, cudaStream_t stream) {
  if (n <= 0 || k <= 0) return;
  bf16_gemv_kernel<true><<<blocks_for(n, k_gemv_warps), k_gemv_warps * 32, 0, stream>>>(
      w, x, bias, nullptr, y, n, k);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                   int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  if (dim <= 0 || (dim % 4) != 0) throw std::invalid_argument("bf16_rms_norm: dim must be positive multiple of 4");
  bf16_rms_norm_kernel<<<rows, 256, 0, stream>>>(const_cast<__nv_bfloat16*>(x), nullptr, weight, out, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_add_rms_norm(__nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* weight,
                       __nv_bfloat16* norm_out, int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  if (dim <= 0 || (dim % 4) != 0) throw std::invalid_argument("bf16_add_rms_norm: dim must be positive multiple of 4");
  bf16_rms_norm_kernel<<<rows, 256, 0, stream>>>(x, delta, weight, norm_out, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_add_inplace_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(dst, src, n);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_swiglu(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int inter_dim, cudaStream_t stream) {
  if (rows <= 0 || inter_dim <= 0) return;
  const std::size_t n = std::size_t(rows) * inter_dim;
  bf16_swiglu_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(gate_up, out, rows, inter_dim);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_silu_inplace(__nv_bfloat16* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_silu_inplace_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_build_rope_table(float2* out_cos_sin, int max_seq, int half_dim, float theta, cudaStream_t stream) {
  if (max_seq <= 0 || half_dim <= 0) return;
  build_rope_table_kernel<<<max_seq, half_dim, 0, stream>>>(out_cos_sin, max_seq, half_dim, theta);
  CUDA_CHECK(cudaGetLastError());
}

void qk_norm_rope_kv_write(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                            const float2* rope_table, int pos_offset, const int* d_pos, int rows,
                            int q_heads, int kv_heads, int head_dim, float eps,
                            __nv_bfloat16* q_out, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                            int max_seq, cudaStream_t stream) {
  if (rows <= 0) return;
  if (head_dim != 128) throw std::invalid_argument("qk_norm_rope_kv_write: only head_dim=128 supported");
  const int total_slots = q_heads + 2 * kv_heads;
  dim3 grid(rows, blocks_for(total_slots, 8));
  qk_norm_rope_kv_write_kernel<128><<<grid, 256, 0, stream>>>(
      qkv, q_norm_w, k_norm_w, rope_table, pos_offset, d_pos, rows, q_heads, kv_heads, eps,
      q_out, k_cache, v_cache, max_seq);
  CUDA_CHECK(cudaGetLastError());
}

void gqa_decode_attn(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                     const int* d_pos, int max_seq, int q_heads, int kv_heads, int head_dim,
                     float* partial_ml, float* partial_o, __nv_bfloat16* out, cudaStream_t stream) {
  if (head_dim != 128 || kv_heads <= 0 || q_heads != 2 * kv_heads) {
    throw std::invalid_argument("gqa_decode_attn: expected head_dim=128 and q_heads == 2*kv_heads");
  }
  gqa_split_k_kernel<128, 2><<<dim3(kv_heads, k_gqa_splits), 128, 0, stream>>>(
      q, k_cache, v_cache, d_pos, max_seq, q_heads, kv_heads, partial_ml, partial_o);
  CUDA_CHECK(cudaGetLastError());
  gqa_reduce_kernel<128><<<q_heads, 128, 0, stream>>>(partial_ml, partial_o, q_heads, out);
  CUDA_CHECK(cudaGetLastError());
}

void sample_token_f32(const float* logits, int vocab_size, int eos_id, int suppress_begin, int suppress_end,
                      int min_eos_step, float temperature, int top_k, float top_p, float rep_penalty,
                      const std::uint8_t* seen_mask, std::uint64_t seed, const int* d_step,
                      std::int32_t* out_token, std::uint8_t* mut_seen_mask, cudaStream_t stream) {
  if (vocab_size <= 0 || vocab_size > 4096) {
    throw std::invalid_argument("sample_token_f32: vocab_size must be in 1..4096");
  }
  sample_token_f32_kernel<<<1, 512, 0, stream>>>(
      logits, vocab_size, eos_id, suppress_begin, suppress_end, min_eos_step, temperature, top_k, top_p,
      rep_penalty, seen_mask, seed, d_step, out_token, mut_seen_mask);
  CUDA_CHECK(cudaGetLastError());
}

void lookup_codec_and_sum_step(const __nv_bfloat16* talker_codec_emb, const __nv_bfloat16* const* cp_codec_embs,
                               const std::int32_t* d_tokens, int num_code_groups, int hidden_dim,
                               const __nv_bfloat16* trailing_hidden, int trailing_len, const __nv_bfloat16* tts_pad,
                               const int* d_step, __nv_bfloat16* out_embed, cudaStream_t stream) {
  lookup_codec_and_sum_step_kernel<<<blocks_for(hidden_dim, 256), 256, 0, stream>>>(
      talker_codec_emb, cp_codec_embs, d_tokens, num_code_groups, hidden_dim, trailing_hidden, trailing_len,
      tts_pad, d_step, out_embed);
  CUDA_CHECK(cudaGetLastError());
}

void cp_prepare_input(const __nv_bfloat16* codec_emb_table, const std::int32_t* d_tok,
                      const __nv_bfloat16* mtp_w, const __nv_bfloat16* mtp_b, bool has_mtp,
                      int talker_hidden, int cp_hidden, __nv_bfloat16* tmp_emb, __nv_bfloat16* out_cp_in,
                      cudaStream_t stream) {
  if (has_mtp) {
    copy_emb_row_kernel<<<blocks_for(talker_hidden, 256), 256, 0, stream>>>(
        codec_emb_table, d_tok, talker_hidden, tmp_emb);
    CUDA_CHECK(cudaGetLastError());
    bf16_gemv(mtp_w, tmp_emb, mtp_b, nullptr, out_cp_in, cp_hidden, talker_hidden, stream);
  } else {
    copy_emb_row_kernel<<<blocks_for(cp_hidden, 256), 256, 0, stream>>>(
        codec_emb_table, d_tok, cp_hidden, out_cp_in);
    CUDA_CHECK(cudaGetLastError());
  }
}

void increment_i32(int* ptr, int delta, cudaStream_t stream) {
  increment_i32_kernel<<<1, 1, 0, stream>>>(ptr, delta);
  CUDA_CHECK(cudaGetLastError());
}

void copy_i32(const std::int32_t* src, std::int32_t* dst, cudaStream_t stream) {
  copy_i32_kernel<<<1, 1, 0, stream>>>(src, dst);
  CUDA_CHECK(cudaGetLastError());
}

void copy_token_to_history(const std::int32_t* src_tok, std::int32_t* dst_history, const int* d_step,
                           int group_idx, int stride, cudaStream_t stream) {
  copy_token_to_history_kernel<<<1, 1, 0, stream>>>(src_tok, dst_history, d_step, group_idx, stride);
  CUDA_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f32_to_bf16_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  bf16_to_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void vocoder_rvq_lookup_sum(const std::int32_t* codes_tg, const float* cb_first, const float* cb_rest,
                            int frames, int num_groups, int cb_size, int cb_dim,
                            float* out_first_ct, float* out_rest_ct, cudaStream_t stream) {
  if (frames <= 0) return;
  const std::size_t total = std::size_t(cb_dim) * frames;
  vocoder_rvq_lookup_sum_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(
      codes_tg, cb_first, cb_rest, frames, num_groups, cb_size, cb_dim, out_first_ct, out_rest_ct);
  CUDA_CHECK(cudaGetLastError());
}

void causal_im2col_f32(const float* x_ct, int in_c, int t_len, int t_start, int t_count,
                       int kernel_size, int dilation, float* col_out, cudaStream_t stream) {
  if (t_count <= 0) return;
  const std::size_t total = std::size_t(in_c) * kernel_size * t_count;
  causal_im2col_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(
      x_ct, in_c, t_len, t_start, t_count, kernel_size, dilation, col_out);
  CUDA_CHECK(cudaGetLastError());
}

void causal_dwconv1d_f32(const float* x_ct, const float* w_ck, const float* bias_c,
                         int channels, int t_len, int kernel_size, float* out_ct, cudaStream_t stream) {
  if (t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  causal_dwconv1d_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(
      x_ct, w_ck, bias_c, channels, t_len, kernel_size, out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void transconv1d_overlap_add_f32(const float* col_ckt, const float* bias_c,
                                 int out_c, int kernel_size, int stride, int left_pad,
                                 int t_in, int tin_lo, int tin_count,
                                 int t_out_total, int t_out_start, int t_out_count,
                                 float* out_ct, cudaStream_t stream) {
  if (t_out_count <= 0) return;
  const std::size_t total = std::size_t(out_c) * t_out_count;
  transconv1d_overlap_add_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(
      col_ckt, bias_c, out_c, kernel_size, stride, left_pad, t_in, tin_lo, tin_count,
      t_out_total, t_out_start, t_out_count, out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void add_bias_ct_f32(float* x_ct, const float* bias_c, int channels, int t_len, cudaStream_t stream) {
  if (!bias_c || t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  add_bias_ct_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x_ct, bias_c, channels, t_len);
  CUDA_CHECK(cudaGetLastError());
}

void add_bias_tc_f32(float* x_tc, const float* bias_c, int rows, int dim, cudaStream_t stream) {
  if (!bias_c || rows <= 0) return;
  const std::size_t total = std::size_t(rows) * dim;
  add_bias_tc_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x_tc, bias_c, rows, dim);
  CUDA_CHECK(cudaGetLastError());
}

void snake_beta_inplace_f32(float* x_ct, const float* exp_alpha, const float* inv_exp_beta,
                            int channels, int t_len, cudaStream_t stream) {
  if (t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  snake_beta_inplace_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(
      x_ct, exp_alpha, inv_exp_beta, channels, t_len);
  CUDA_CHECK(cudaGetLastError());
}

void convnext_layernorm_tc_f32(const float* x_ct, const float* gamma, const float* beta,
                               int channels, int t_len, float eps, float* out_tc, cudaStream_t stream) {
  if (t_len <= 0) return;
  convnext_layernorm_tc_f32_kernel<<<t_len, 256, 0, stream>>>(x_ct, gamma, beta, channels, t_len, eps, out_tc);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_exact_inplace_f32(float* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  gelu_exact_inplace_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void convnext_scale_add_ct_f32(float* residual_ct, const float* x_tc, const float* gamma,
                               int channels, int t_len, cudaStream_t stream) {
  if (t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  convnext_scale_add_ct_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(
      residual_ct, x_tc, gamma, channels, t_len);
  CUDA_CHECK(cudaGetLastError());
}

void transpose_ct_to_tc_f32(const float* src_ct, float* dst_tc, int channels, int t_len, cudaStream_t stream) {
  if (t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  transpose_ct_to_tc_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(src_ct, dst_tc, channels, t_len);
  CUDA_CHECK(cudaGetLastError());
}

void transpose_tc_to_ct_f32(const float* src_tc, float* dst_ct, int t_len, int channels, cudaStream_t stream) {
  if (t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  transpose_tc_to_ct_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(src_tc, dst_ct, t_len, channels);
  CUDA_CHECK(cudaGetLastError());
}

void f32_rms_norm(const float* x, const float* weight, float* out, int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  f32_rms_norm_kernel<<<rows, 256, 0, stream>>>(x, weight, out, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void f32_swiglu(const float* gate_up, float* out, int rows, int inter_dim, cudaStream_t stream) {
  if (rows <= 0 || inter_dim <= 0) return;
  const std::size_t total = std::size_t(rows) * inter_dim;
  f32_swiglu_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(gate_up, out, rows, inter_dim);
  CUDA_CHECK(cudaGetLastError());
}

void f32_layer_scale_add(float* residual, const float* x, const float* scale, int rows, int dim, cudaStream_t stream) {
  if (rows <= 0) return;
  const std::size_t total = std::size_t(rows) * dim;
  f32_layer_scale_add_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(residual, x, scale, rows, dim);
  CUDA_CHECK(cudaGetLastError());
}

void f32_add_inplace(float* dst, const float* src, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f32_add_inplace_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(dst, src, n);
  CUDA_CHECK(cudaGetLastError());
}

void f32_sliding_window_rope_attn(const float* qkv, const float2* rope_table, const float* /*v_unused*/,
                                  int rows, int q_heads, int kv_heads, int head_dim, int window_size,
                                  float* out, cudaStream_t stream) {
  if (rows <= 0) return;
  if (head_dim != 64) throw std::invalid_argument("f32_sliding_window_rope_attn: only head_dim=64 supported");
  f32_sliding_window_rope_attn_kernel<64><<<dim3(rows, q_heads), 64, 0, stream>>>(
      qkv, rope_table, rows, q_heads, kv_heads, window_size, out);
  CUDA_CHECK(cudaGetLastError());
}

void clamp_f32(float* x, float lo, float hi, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  clamp_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, lo, hi, n);
  CUDA_CHECK(cudaGetLastError());
}

void conv1d_pad_im2col_f32(const float* x_ct, int in_c, int t_in, int t_out_start, int t_out_count,
                           int kernel_size, int stride, int dilation, int left_pad, ConvPadMode mode,
                           float* col_out, cudaStream_t stream) {
  if (t_out_count <= 0) return;
  const std::size_t total = std::size_t(in_c) * kernel_size * t_out_count;
  conv1d_pad_im2col_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(
      x_ct, in_c, t_in, t_out_start, t_out_count, kernel_size, stride, dilation, left_pad,
      static_cast<int>(mode), col_out);
  CUDA_CHECK(cudaGetLastError());
}

void relu_inplace_f32(float* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  relu_inplace_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void elu_inplace_f32(float* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  elu_inplace_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void tanh_inplace_f32(float* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  tanh_inplace_f32_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void reduce_mean_ct_f32(const float* x_ct, int channels, int t_len, float* out_c, cudaStream_t stream) {
  if (channels <= 0 || t_len <= 0) return;
  reduce_mean_ct_f32_kernel<<<channels, 256, 0, stream>>>(x_ct, t_len, out_c);
  CUDA_CHECK(cudaGetLastError());
}

void sigmoid_scale_ct_f32(float* x_ct, const float* gate_c, int channels, int t_len, cudaStream_t stream) {
  if (channels <= 0 || t_len <= 0) return;
  const std::size_t total = std::size_t(channels) * t_len;
  sigmoid_scale_ct_f32_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(x_ct, gate_c, channels, t_len);
  CUDA_CHECK(cudaGetLastError());
}

void asp_cat_stats_f32(const float* x_ct, int channels, int t_len, float* out_3ct, cudaStream_t stream) {
  if (channels <= 0 || t_len <= 0) return;
  asp_cat_stats_f32_kernel<<<channels, 256, 0, stream>>>(x_ct, channels, t_len, out_3ct);
  CUDA_CHECK(cudaGetLastError());
}

void asp_weighted_pool_f32(const float* att_ct, const float* x_ct, int channels, int t_len, float* out_2c,
                           cudaStream_t stream) {
  if (channels <= 0 || t_len <= 0) return;
  asp_weighted_pool_f32_kernel<<<channels, 256, 0, stream>>>(att_ct, x_ct, channels, t_len, out_2c);
  CUDA_CHECK(cudaGetLastError());
}

void f32_layer_norm(const float* x, const float* weight, const float* bias, float* out,
                    int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  f32_layer_norm_kernel<<<rows, 256, 0, stream>>>(x, weight, bias, out, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void rvq_argmin_sub_f32(const float* neg2_dots_tk, const float* cb_norm2_k, const float* cb_kc,
                        float* resid_tc, int frames, int cb_size, int dim,
                        std::int32_t* out_codes_tg, int num_groups, int group_idx, cudaStream_t stream) {
  if (frames <= 0) return;
  rvq_argmin_sub_f32_kernel<<<frames, 256, 0, stream>>>(
      neg2_dots_tk, cb_norm2_k, cb_kc, resid_tc, cb_size, dim, out_codes_tg, num_groups, group_idx);
  CUDA_CHECK(cudaGetLastError());
}

void lookup_codec_rows_sum(const __nv_bfloat16* talker_codec_emb, const __nv_bfloat16* const* cp_codec_embs,
                           const std::int32_t* d_codes_tg, int rows, int num_code_groups, int hidden_dim,
                           __nv_bfloat16* out_embeds, cudaStream_t stream) {
  if (rows <= 0) return;
  dim3 grid(rows, blocks_for(hidden_dim, 256));
  lookup_codec_rows_sum_kernel<<<grid, 256, 0, stream>>>(
      talker_codec_emb, cp_codec_embs, d_codes_tg, num_code_groups, hidden_dim, out_embeds);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::qwen3_tts::ops
