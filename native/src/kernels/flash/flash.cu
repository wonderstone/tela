#include "kernels/attn/common/ptx.cuh"
#include "kernels/flash/flash.h"

#include "core/check.h"
#include "core/math.h"

#include <atomic>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::flash {
namespace {

constexpr int k_tile = 64;
constexpr float log2_e = 1.4426950408889634f;

using namespace h3::attn::ptx;

// D=72 pads to 176 B/row (44 banks = 12 mod 32) for conflict-free 8-row smem strides; D=64/128 use swizzle_xor8 at 0 byte overhead.
template <int D>
constexpr int k_pad = (D == 72) ? 80 : D;

template <int D>
constexpr int k_row_bytes = (D == 72) ? 176 : (k_pad<D> * 2);

template <int D>
__device__ __forceinline__ uint32_t swizzle(int r, int c) {
  if constexpr (D == 72) {
    return uint32_t(r * k_row_bytes<D> + (c << 4));
  } else {
    return swizzle_xor8(r, c, k_row_bytes<D>);
  }
}

template <int D>
__device__ __forceinline__ void copy_head(__nv_bfloat16* dst, const __nv_bfloat16* src, int lane,
                                          __nv_bfloat16* dst2 = nullptr) {
  if constexpr (D == 64) {
    const __nv_bfloat162 v = reinterpret_cast<const __nv_bfloat162*>(src)[lane];
    reinterpret_cast<__nv_bfloat162*>(dst)[lane] = v;
    if (dst2 != nullptr) reinterpret_cast<__nv_bfloat162*>(dst2)[lane] = v;
  } else if constexpr (D == 128) {
    const uint2 v = reinterpret_cast<const uint2*>(src)[lane];
    reinterpret_cast<uint2*>(dst)[lane] = v;
    if (dst2 != nullptr) reinterpret_cast<uint2*>(dst2)[lane] = v;
  } else {
    if (lane < D / 8) {
      const uint4 v = reinterpret_cast<const uint4*>(src)[lane];
      reinterpret_cast<uint4*>(dst)[lane] = v;
      if (dst2 != nullptr) reinterpret_cast<uint4*>(dst2)[lane] = v;
    }
  }
}

template <int D>
__global__ void prepare_kernel(Args a) {
  constexpr int warps = 8;
  __shared__ __align__(16) __nv_bfloat16 bmem[warps][D];
  __shared__ float fmem[warps][D];

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x;
  const int slot = blockIdx.y * warps + warp;
  const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
  const int eff_kv_rows = (a.kv_rows > 0 && a.segments == nullptr && a.uniform_seg_len <= 0) ? a.kv_rows : a.rows;
  const long long kv_rstride = (a.kv_row_stride > 0) ? a.kv_row_stride : a.row_stride;
  const long long kv_hstride = (a.kv_head_stride > 0) ? a.kv_head_stride : a.head_stride;
  if (slot >= total_heads) return;

  const bool paired_qk = (a.q_heads == a.kv_heads && a.kv_out == nullptr && a.kv_rows == 0);
  bool is_q = false;
  int h = 0;
  if (paired_qk) {
    is_q = (slot & 1) == 0;
    h = slot >> 1;
  } else if (slot >= a.q_heads + a.kv_heads) {
    if (r >= eff_kv_rows) return;
    h = slot - a.q_heads - a.kv_heads;
    const __nv_bfloat16* src = a.v + std::size_t(r) * kv_rstride + std::size_t(h) * kv_hstride;
    __nv_bfloat16* dst = a.kv_out + (std::size_t(a.kv_heads + h) * eff_kv_rows + r) * D;
    copy_head<D>(dst, src, lane);
    return;
  } else {
    is_q = slot < a.q_heads;
    h = is_q ? slot : slot - a.q_heads;
  }

  if (is_q ? (r >= a.rows) : (r >= eff_kv_rows)) return;
  const bool has_rope = (a.rope != nullptr && a.rope_pairs > 0);
  if (is_q && a.norm == Norm::none && !has_rope) return;

  __nv_bfloat16* ptr = is_q ? (a.q + std::size_t(r) * a.row_stride + std::size_t(h) * a.head_stride)
                            : (a.k + std::size_t(r) * kv_rstride + std::size_t(h) * kv_hstride);
  __nv_bfloat16* kv_dst = (!is_q && a.kv_out != nullptr) ? (a.kv_out + (std::size_t(h) * eff_kv_rows + r) * D) : nullptr;

  if (!is_q && a.norm == Norm::none && !has_rope) {
    if (kv_dst != nullptr) copy_head<D>(kv_dst, ptr, lane);
    return;
  }

  float ss = 0.f;
  if constexpr (D == 64) {
    const __nv_bfloat162 v2 = reinterpret_cast<const __nv_bfloat162*>(ptr)[lane];
    const float2 fv = __bfloat1622float2(v2);
    ss = fv.x * fv.x + fv.y * fv.y;
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss * (1.f / 64.f) + a.eps);
    }
    float x0 = fv.x, x1 = fv.y;
    if (a.norm == Norm::rms) {
      x0 *= inv;
      x1 *= inv;
    } else if (a.norm == Norm::rms_weight) {
      const float2 wv = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(is_q ? a.q_norm : a.k_norm)[lane]);
      x0 = x0 * inv * wv.x;
      x1 = x1 * inv * wv.y;
    }
    fmem[warp][2 * lane] = x0;
    fmem[warp][2 * lane + 1] = x1;
  } else if constexpr (D == 128) {
    const uint2 raw = reinterpret_cast<const uint2*>(ptr)[lane];
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(v2[0]);
    const float2 f1 = __bfloat1622float2(v2[1]);
    ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss * (1.f / 128.f) + a.eps);
    }
    float x0 = f0.x, x1 = f0.y, x2 = f1.x, x3 = f1.y;
    if (a.norm == Norm::rms) {
      x0 *= inv;
      x1 *= inv;
      x2 *= inv;
      x3 *= inv;
    } else if (a.norm == Norm::rms_weight) {
      const uint2 wraw = reinterpret_cast<const uint2*>(is_q ? a.q_norm : a.k_norm)[lane];
      const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
      const float2 wf0 = __bfloat1622float2(w2[0]);
      const float2 wf1 = __bfloat1622float2(w2[1]);
      x0 = x0 * inv * wf0.x;
      x1 = x1 * inv * wf0.y;
      x2 = x2 * inv * wf1.x;
      x3 = x3 * inv * wf1.y;
    }
    fmem[warp][4 * lane] = x0;
    fmem[warp][4 * lane + 1] = x1;
    fmem[warp][4 * lane + 2] = x2;
    fmem[warp][4 * lane + 3] = x3;
  } else {
    if (lane < D / 8) reinterpret_cast<uint4*>(bmem[warp])[lane] = reinterpret_cast<const uint4*>(ptr)[lane];
    __syncwarp();
    float vals[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        const float x = __bfloat162float(bmem[warp][d]);
        vals[i] = x;
        ss += x * x;
      }
    }
    float inv = 1.f;
    if (a.norm != Norm::none) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
      inv = rsqrtf(ss / float(D) + a.eps);
    }
    const __nv_bfloat16* w = (a.norm == Norm::rms_weight) ? (is_q ? a.q_norm : a.k_norm) : nullptr;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int d = lane + i * 32;
      if (d < D) {
        float x = vals[i];
        if (a.norm == Norm::rms)
          x *= inv;
        else if (a.norm == Norm::rms_weight)
          x = x * inv * __bfloat162float(w[d]);
        fmem[warp][d] = x;
      }
    }
  }
  __syncwarp();

  if (has_rope) {
    const int p = a.rope_pairs;
    const float2* row_rope = a.rope + std::size_t(r) * p;
    for (int j = lane; j < p; j += 32) {
      const float2 cs = row_rope[j];
      const float x1 = fmem[warp][j];
      const float x2 = fmem[warp][j + p];
      bmem[warp][j] = __float2bfloat16_rn(x1 * cs.x - x2 * cs.y);
      bmem[warp][j + p] = __float2bfloat16_rn(x2 * cs.x + x1 * cs.y);
    }
    for (int d = 2 * p + lane; d < D; d += 32) bmem[warp][d] = __float2bfloat16_rn(fmem[warp][d]);
  } else {
    for (int d = lane; d < D; d += 32) bmem[warp][d] = __float2bfloat16_rn(fmem[warp][d]);
  }
  __syncwarp();

  copy_head<D>(ptr, bmem[warp], lane, kv_dst);
}

template <int D, int k_iters>
__device__ __forceinline__ void compute_qk(uint32_t k_smem, const uint32_t (&qa)[k_iters][4], int k_key_in_16,
                                           int k_chunk_half, float (&s)[8][4]) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.f;
#pragma unroll
  for (int kc = 0; kc < k_iters; ++kc) {
#pragma unroll
    for (int nt2 = 0; nt2 < 4; ++nt2) {
      uint32_t b[4];
      ldsm4(b, k_smem + swizzle<D>(nt2 * 16 + k_key_in_16, 2 * kc + k_chunk_half));
      mma_bf16(s[2 * nt2], qa[kc], b[0], b[1]);
      mma_bf16(s[2 * nt2 + 1], qa[kc], b[2], b[3]);
    }
  }
}

template <int o_ntiles>
__device__ __forceinline__ void online_softmax_pack(const float (&s)[8][4], float scale_log2, float (&m)[2], float (&l)[2],
                                                    float (&o)[o_ntiles][4], uint32_t (&pa)[4][4]) {
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    top[0] = fmaxf(top[0], fmaxf(s[nt][0], s[nt][1]));
    top[1] = fmaxf(top[1], fmaxf(s[nt][2], s[nt][3]));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2));
    top[r] *= scale_log2;
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const float alpha = up[r] ? ex2(m[r] - top[r]) : 1.f;
      m[r] = up[r] ? top[r] : m[r];
      l[r] *= alpha;
#pragma unroll
      for (int nt = 0; nt < o_ntiles; ++nt) {
        o[nt][2 * r] *= alpha;
        o[nt][2 * r + 1] *= alpha;
      }
    }
  }

  float p[8][4];
  float sum[2] = {0.f, 0.f};
  const float ref0 = -m[0], ref1 = -m[1];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    p[nt][0] = ex2(fmaf(s[nt][0], scale_log2, ref0));
    p[nt][1] = ex2(fmaf(s[nt][1], scale_log2, ref0));
    p[nt][2] = ex2(fmaf(s[nt][2], scale_log2, ref1));
    p[nt][3] = ex2(fmaf(s[nt][3], scale_log2, ref1));
    sum[0] += p[nt][0] + p[nt][1];
    sum[1] += p[nt][2] + p[nt][3];
  }
  l[0] += sum[0];
  l[1] += sum[1];

#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    pa[kk][0] = pack_bf16(p[2 * kk][0], p[2 * kk][1]);
    pa[kk][1] = pack_bf16(p[2 * kk][2], p[2 * kk][3]);
    pa[kk][2] = pack_bf16(p[2 * kk + 1][0], p[2 * kk + 1][1]);
    pa[kk][3] = pack_bf16(p[2 * kk + 1][2], p[2 * kk + 1][3]);
  }
}

template <int D, int k_iters, int o_ntiles>
__device__ __forceinline__ void accumulate_pv(uint32_t v_smem, const uint32_t (&pa)[4][4], int v_key_in_16,
                                              int v_chunk_half, float (&o)[o_ntiles][4]) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
    for (int dp = 0; dp < k_iters; ++dp) {
      uint32_t b[4];
      ldsm4_t(b, v_smem + swizzle<D>(16 * kk + v_key_in_16, 2 * dp + v_chunk_half));
      mma_bf16(o[2 * dp], pa[kk], b[0], b[1]);
      mma_bf16(o[2 * dp + 1], pa[kk], b[2], b[3]);
    }
  }
}

// SMEM rings: D=64 uses 3 full stages (48 KB), D=72 uses 2 (44 KB), D=128 uses 3 half-tile slots (48 KB, 4 warps x 2 CTAs/SM, 0 spills).
template <int D, int warps>
constexpr int kv_stages_for = (D == 64) ? 3 : (D == 72 ? 2 : 0);

template <int D, int warps>
constexpr int smem_bytes_for =
    (D == 128) ? (3 * k_tile * k_row_bytes<D>) : (kv_stages_for<D, warps> * 2 * k_tile * k_row_bytes<D>);

template <int D, int warps>
constexpr int min_ctas_for = (D == 128) ? (warps == 4 ? 2 : 1) : 2;

template <int D, int warps, bool is_causal, bool has_prefix = is_causal>
__global__ void __launch_bounds__(warps * 32, (min_ctas_for<D, warps>)) attend_kernel(Args a, int max_tiles) {
  constexpr int D_pad = k_pad<D>;
  constexpr int threads = warps * 32;
  constexpr int Br = warps * 16;
  constexpr int chunks = D_pad / 8;
  constexpr int valid_chunks = D / 8;
  constexpr int k_iters = D_pad / 16;
  constexpr int o_ntiles = D_pad / 8;
  constexpr int out_ntiles = D / 8;
  constexpr int half_bytes = k_tile * k_row_bytes<D>;
  constexpr int stages = kv_stages_for<D, warps>;
  const float scale_log2 = (1.f / sqrtf(float(D))) * log2_e;

  extern __shared__ __align__(128) unsigned char smem[];
  __shared__ int seg_info[4];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int t4 = lane & 3;
  const int h = blockIdx.y;
  const int kv_h = h / (a.q_heads / a.kv_heads);
  const int tile_idx = is_causal ? (max_tiles - 1 - int(blockIdx.x)) : int(blockIdx.x);

  int seg_begin = 0, seg_end = a.rows, q_local0 = tile_idx * Br;
  if (a.uniform_seg_len > 0 && a.segment_count > 0) {
    const int tiles_per_seg = (a.uniform_seg_len + Br - 1) / Br;
    const int s = tile_idx / tiles_per_seg;
    if (s >= a.segment_count) return;
    seg_begin = s * a.uniform_seg_len;
    seg_end = min(a.rows, seg_begin + a.uniform_seg_len);
    q_local0 = (tile_idx - s * tiles_per_seg) * Br;
    if (seg_begin >= seg_end || q_local0 >= seg_end - seg_begin) return;
  } else if (a.segments != nullptr && a.segment_count > 1) {
    if (tid == 0) {
      int acc = 0, sb = 0, se = 0, ql = -1;
      for (int s = 0; s < a.segment_count; ++s) {
        const int b = a.segments[s];
        const int e = a.segments[s + 1];
        const int nt = (e - b + Br - 1) / Br;
        if (tile_idx < acc + nt) {
          sb = b;
          se = e;
          ql = (tile_idx - acc) * Br;
          break;
        }
        acc += nt;
      }
      seg_info[0] = sb;
      seg_info[1] = se;
      seg_info[2] = ql;
    }
    __syncthreads();
    seg_begin = seg_info[0];
    seg_end = seg_info[1];
    q_local0 = seg_info[2];
    if (q_local0 < 0) return;
  } else {
    if (q_local0 >= seg_end) return;
  }

  const int seg_len = seg_end - seg_begin;
  const uint32_t base = to_smem(smem);

  const __nv_bfloat16* q_seg = a.q + std::size_t(seg_begin) * a.row_stride + std::size_t(h) * a.head_stride;
  {
    constexpr int q_chunks = Br * chunks;
#pragma unroll
    for (int idx = tid; idx < q_chunks; idx += threads) {
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const int ql = q_local0 + r;
      const bool valid = (ql < seg_len) && (c < valid_chunks);
      const __nv_bfloat16* src = valid ? (q_seg + std::size_t(ql) * a.row_stride + c * 8) : q_seg;
      cp_async16_z(base + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
    cp_commit();
    cp_wait<0>();
    __syncthreads();
  }

  uint32_t qa[k_iters][4];
  {
    const int row_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
    const int half = lane >> 4;
#pragma unroll
    for (int kc = 0; kc < k_iters; ++kc)
      ldsm4(qa[kc], base + swizzle<D>(warp * 16 + row_in_16, 2 * kc + half));
  }
  __syncthreads();

  const int kv_len = (a.kv_rows > 0 && a.segments == nullptr && a.uniform_seg_len <= 0) ? a.kv_rows : seg_len;
  const std::size_t kv_rstride = (a.kv_row_stride > 0) ? std::size_t(a.kv_row_stride) : std::size_t(a.row_stride);
  const std::size_t kv_hstride = (a.kv_head_stride > 0) ? std::size_t(a.kv_head_stride) : std::size_t(a.head_stride);

  const int prefix_rows = (has_prefix && a.prefix != nullptr && a.prefix_rows > 0) ? a.prefix_rows : 0;
  const int n_prefix_tiles = has_prefix ? ((prefix_rows + k_tile - 1) / k_tile) : 0;
  const int max_seg_k = is_causal ? min(kv_len, q_local0 + Br) : kv_len;
  const int n_seg_tiles = (max_seg_k + k_tile - 1) / k_tile;
  const int total_tiles = n_prefix_tiles + n_seg_tiles;

  const __nv_bfloat16* pk_base = (has_prefix && prefix_rows > 0) ? (a.prefix + std::size_t(kv_h) * prefix_rows * D) : a.k;
  const __nv_bfloat16* pv_base = (has_prefix && prefix_rows > 0) ? (a.prefix + std::size_t(a.kv_heads + kv_h) * prefix_rows * D) : a.v;
  const __nv_bfloat16* sk_base = a.k + std::size_t(a.kv_rows > 0 && a.segments == nullptr && a.uniform_seg_len <= 0 ? 0 : seg_begin) * kv_rstride + std::size_t(kv_h) * kv_hstride;
  const __nv_bfloat16* sv_base = a.v + std::size_t(a.kv_rows > 0 && a.segments == nullptr && a.uniform_seg_len <= 0 ? 0 : seg_begin) * kv_rstride + std::size_t(kv_h) * kv_hstride;

  constexpr int kv_chunks = k_tile * chunks;
  constexpr int kv_steps = (kv_chunks + threads - 1) / threads;

  auto issue_tile = [&](const __nv_bfloat16* src_base, int k0, int row_limit, std::size_t stride, uint32_t slot_base) {
    const bool full_rows = (k0 + k_tile <= row_limit);
    const __nv_bfloat16* tile_ptr = src_base + std::size_t(k0) * stride;
#pragma unroll
    for (int st = 0; st < kv_steps; ++st) {
      const int idx = tid + st * threads;
      if (kv_chunks % threads != 0 && idx >= kv_chunks) break;
      const int r = idx / chunks;
      const int c = idx - r * chunks;
      const bool valid = (full_rows || (k0 + r < row_limit)) && (c < valid_chunks);
      const __nv_bfloat16* src = valid ? (tile_ptr + std::size_t(r) * stride + c * 8) : src_base;
      cp_async16_z(slot_base + swizzle<D>(r, c), src, valid ? 16 : 0);
    }
  };

  auto issue_half = [&](int t, bool is_v, uint32_t slot_base) {
    if constexpr (has_prefix) {
      if (t < n_prefix_tiles) {
        issue_tile(is_v ? pv_base : pk_base, t * k_tile, prefix_rows, std::size_t(D), slot_base);
        return;
      }
    }
    const int j = has_prefix ? (t - n_prefix_tiles) : t;
    issue_tile(is_v ? sv_base : sk_base, j * k_tile, kv_len, kv_rstride, slot_base);
  };

  float o[o_ntiles][4];
#pragma unroll
  for (int nt = 0; nt < o_ntiles; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
  float m[2] = {-3e38f, -3e38f};
  float l[2] = {0.f, 0.f};

  const int q_row_0 = q_local0 + warp * 16 + gid;
  const int q_row_1 = q_row_0 + 8;
  const int k_key_in_16 = (lane >> 4) * 8 + (lane & 7);
  const int k_chunk_half = (lane >> 3) & 1;
  const int v_key_in_16 = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int v_chunk_half = lane >> 4;

  auto apply_mask = [&](int t, float (&s)[8][4]) {
    if constexpr (has_prefix) {
      if (t < n_prefix_tiles) {
        const int k0 = t * k_tile;
        if (k0 + k_tile > prefix_rows) {
#pragma unroll
          for (int nt = 0; nt < 8; ++nt) {
            const int c0 = k0 + nt * 8 + 2 * t4;
            if (c0 >= prefix_rows) s[nt][0] = s[nt][2] = -INFINITY;
            if (c0 + 1 >= prefix_rows) s[nt][1] = s[nt][3] = -INFINITY;
          }
        }
        return;
      }
    }
    const int k0 = (has_prefix ? (t - n_prefix_tiles) : t) * k_tile;
    if constexpr (is_causal) {
      if (k0 + k_tile - 1 > q_local0) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c0 = k0 + nt * 8 + 2 * t4;
          const int c1 = c0 + 1;
          if (c0 > q_row_0 || c0 >= kv_len) s[nt][0] = -INFINITY;
          if (c1 > q_row_0 || c1 >= kv_len) s[nt][1] = -INFINITY;
          if (c0 > q_row_1 || c0 >= kv_len) s[nt][2] = -INFINITY;
          if (c1 > q_row_1 || c1 >= kv_len) s[nt][3] = -INFINITY;
        }
      }
    } else {
      if (k0 + k_tile > kv_len) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int c0 = k0 + nt * 8 + 2 * t4;
          if (c0 >= kv_len) s[nt][0] = s[nt][2] = -INFINITY;
          if (c0 + 1 >= kv_len) s[nt][1] = s[nt][3] = -INFINITY;
        }
      }
    }
  };

  if constexpr (stages > 0) {

    constexpr int stage_bytes = 2 * half_bytes;
#pragma unroll
    for (int st = 0; st < stages - 1; ++st) {
      if (st < total_tiles) {
        const uint32_t sbase = base + uint32_t(st * stage_bytes);
        issue_half(st, false, sbase);
        issue_half(st, true, sbase + half_bytes);
      }
      cp_commit();
    }
    int slot = 0, next_slot = stages - 1;
    for (int t = 0; t < total_tiles; ++t) {
      cp_wait<stages - 2>();
      __syncthreads();
      if (t + stages - 1 < total_tiles) {
        const uint32_t nbase = base + uint32_t(next_slot * stage_bytes);
        issue_half(t + stages - 1, false, nbase);
        issue_half(t + stages - 1, true, nbase + half_bytes);
      }
      cp_commit();
      next_slot = (next_slot + 1 == stages) ? 0 : (next_slot + 1);

      const uint32_t cur = base + uint32_t(slot * stage_bytes);
      float s[8][4];
      compute_qk<D, k_iters>(cur, qa, k_key_in_16, k_chunk_half, s);
      apply_mask(t, s);
      uint32_t pa[4][4];
      online_softmax_pack<o_ntiles>(s, scale_log2, m, l, o, pa);
      accumulate_pv<D, k_iters, o_ntiles>(cur + half_bytes, pa, v_key_in_16, v_chunk_half, o);
      slot = (slot + 1 == stages) ? 0 : (slot + 1);
    }
    cp_wait<0>();
  } else {

    if (total_tiles > 0) issue_half(0, false, base);
    cp_commit();
    if (total_tiles > 0) issue_half(0, true, base + half_bytes);
    cp_commit();

    int sk = 0, sv = 1, sf = 2;
    for (int t = 0; t < total_tiles; ++t) {
      cp_wait<1>();
      __syncthreads();
      if (t + 1 < total_tiles) issue_half(t + 1, false, base + uint32_t(sf * half_bytes));
      cp_commit();

      float s[8][4];
      compute_qk<D, k_iters>(base + uint32_t(sk * half_bytes), qa, k_key_in_16, k_chunk_half, s);
      apply_mask(t, s);
      uint32_t pa[4][4];
      online_softmax_pack<o_ntiles>(s, scale_log2, m, l, o, pa);

      cp_wait<1>();
      __syncthreads();
      if (t + 1 < total_tiles) issue_half(t + 1, true, base + uint32_t(sk * half_bytes));
      cp_commit();

      accumulate_pv<D, k_iters, o_ntiles>(base + uint32_t(sv * half_bytes), pa, v_key_in_16, v_chunk_half, o);
      const int old_sk = sk, old_sv = sv, old_sf = sf;
      sk = old_sf;
      sv = old_sk;
      sf = old_sv;
    }
    cp_wait<0>();
  }

#pragma unroll
  for (int r = 0; r < 2; ++r) {
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 1);
    l[r] += __shfl_xor_sync(0xffffffffu, l[r], 2);
  }
#pragma unroll
  for (int rr = 0; rr < 2; ++rr) {
    const int ql = q_local0 + warp * 16 + gid + 8 * rr;
    if (ql >= seg_len) continue;
    const int qg = seg_begin + ql;
    const float inv = 1.f / l[rr];
    __nv_bfloat16* dst = a.out + std::size_t(qg) * (a.q_heads * D) + std::size_t(h) * D + 2 * t4;
#pragma unroll
    for (int nt = 0; nt < out_ntiles; ++nt) {
      *reinterpret_cast<__nv_bfloat162*>(dst + nt * 8) =
          __floats2bfloat162_rn(o[nt][2 * rr] * inv, o[nt][2 * rr + 1] * inv);
    }
  }
}

int smem_per_sm_for_current_device() {
  static std::atomic<int> cache[16]{};
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  if (dev >= 0 && dev < 16) {
    const int smem = cache[dev].load(std::memory_order_relaxed);
    if (smem > 0) return smem;
  }
  int smem = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  if (dev >= 0 && dev < 16) cache[dev].store(smem, std::memory_order_relaxed);
  return smem;
}

template <int D, int warps, bool is_causal, bool has_prefix = is_causal>
void launch_attend(const Args& a, cudaStream_t stream) {
  constexpr int bytes = smem_bytes_for<D, warps>;
  if constexpr (bytes >= 32 * 1024) configure_smem<attend_kernel<D, warps, is_causal, has_prefix>>(bytes);
  constexpr int Br = warps * 16;
  const int segs = (a.uniform_seg_len > 0 && a.segment_count > 0)
                       ? a.segment_count
                       : ((a.segments != nullptr && a.segment_count > 0) ? a.segment_count : 1);
  const int max_tiles = (a.uniform_seg_len > 0 && a.segment_count > 0)
                            ? (a.segment_count * ((a.uniform_seg_len + Br - 1) / Br))
                            : ((a.rows + segs * (Br - 1)) / Br);
  if (max_tiles <= 0) return;
  const dim3 grid(max_tiles, a.q_heads);
  attend_kernel<D, warps, is_causal, has_prefix><<<grid, warps * 32, bytes, stream>>>(a, max_tiles);
  CUDA_CHECK(cudaGetLastError());
}

template <int D>
void run_for_dim(const Args& a, cudaStream_t stream) {
  const bool need_prepare = (a.norm != Norm::none) || (a.rope != nullptr && a.rope_pairs > 0) || (a.kv_out != nullptr);
  if (need_prepare) {
    const int total_heads = a.q_heads + a.kv_heads + (a.kv_out != nullptr ? a.kv_heads : 0);
    const int eff_kv_rows = (a.kv_rows > 0 && a.segments == nullptr && a.uniform_seg_len <= 0) ? a.kv_rows : a.rows;
    const int max_rows = a.rows > eff_kv_rows ? a.rows : eff_kv_rows;
    const dim3 grid(max_rows, (total_heads + 7) / 8);
    prepare_kernel<D><<<grid, 256, 0, stream>>>(a);
    CUDA_CHECK(cudaGetLastError());
  }

  // D<=72 uses 8 warps (Br=128) when 2 CTAs fit in SMEM; D=128 uses 4 warps (Br=64) so 2 CTAs fit in 100 KB SMEM at 0 spills.
  if constexpr (D <= 72) {
    if (smem_per_sm_for_current_device() >= 2 * smem_bytes_for<D, 8> + 1024) {
      if (a.mask == Mask::causal) launch_attend<D, 8, true, true>(a, stream);
      else if (a.prefix != nullptr && a.prefix_rows > 0) launch_attend<D, 8, false, true>(a, stream);
      else launch_attend<D, 8, false, false>(a, stream);
      return;
    }
  }
  if (a.mask == Mask::causal) launch_attend<D, 4, true, true>(a, stream);
  else if (a.prefix != nullptr && a.prefix_rows > 0) launch_attend<D, 4, false, true>(a, stream);
  else launch_attend<D, 4, false, false>(a, stream);
}

}

void attend(const Args& args, cudaStream_t stream) {
  if (args.rows <= 0) return;
  if (args.q == nullptr || args.k == nullptr || args.v == nullptr || args.out == nullptr)
    throw std::invalid_argument("flash::attend: null q, k, v or out pointer");
  if (args.q_heads <= 0 || args.kv_heads <= 0 || args.q_heads % args.kv_heads != 0)
    throw std::invalid_argument("flash::attend: invalid q_heads/kv_heads (" + std::to_string(args.q_heads) + "/" +
                                std::to_string(args.kv_heads) + ")");
  if (args.rope != nullptr && (args.rope_pairs < 0 || 2 * args.rope_pairs > args.head_dim))
    throw std::invalid_argument("flash::attend: invalid rope_pairs " + std::to_string(args.rope_pairs));
  if (args.norm == Norm::rms_weight && (args.q_norm == nullptr || args.k_norm == nullptr))
    throw std::invalid_argument("flash::attend: Norm::rms_weight requires q_norm and k_norm");

  switch (args.head_dim) {
    case 64: return run_for_dim<64>(args, stream);
    case 72: return run_for_dim<72>(args, stream);
    case 128: return run_for_dim<128>(args, stream);
  }
  throw std::invalid_argument("flash::attend: unsupported head_dim " + std::to_string(args.head_dim));
}

}
