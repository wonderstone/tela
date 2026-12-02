#include "models/dit/dwd_head.h"
#include "models/dit/convrot.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <numbers>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::model {
namespace {

constexpr int k_dit_hidden = 5376, k_t_dim = 8;
constexpr int k_dim = 2048, k_heads = 32, k_head_dim = 64;
constexpr int k_qkv_dim = k_dim * 3;
constexpr int k_ff_dim = k_dim * 4;
constexpr int k_ff_w1 = k_ff_dim * 2;
constexpr int k_expand_dim = 4 * k_dim;
constexpr int k_patch = 16, k_patch_t = 4, k_first_t = 1;
constexpr int k_first_proj_dim = 3 * k_first_t * k_patch * k_patch;
constexpr int k_proj_dim = 3 * k_patch_t * k_patch * k_patch;
constexpr int k_reg_tokens = 4, k_global = k_reg_tokens + 1;
constexpr int k_block_t = 5, k_window = 16, k_time_shift = 2, k_ring = 2;
constexpr int k_rope_pairs = 24;
constexpr float k_rope_theta = 100.f, k_dit_norm_eps = 1e-5f, k_dec_eps = 1e-5f;

__device__ __constant__ float k_color_mean[3] = {-0.03f, -0.088f, -0.188f};
__device__ __constant__ float k_color_std[3] = {0.458f, 0.448f, 0.45f};

__device__ __forceinline__ float block_reduce_sum_8(float val, float* s_buf) {
  for (int off = 16; off > 0; off >>= 1) val += __shfl_xor_sync(0xffffffffu, val, off);
  if ((threadIdx.x & 31) == 0) s_buf[threadIdx.x >> 5] = val;
  __syncthreads();
  if (threadIdx.x < 32) {
    float v = threadIdx.x < (blockDim.x >> 5) ? s_buf[threadIdx.x] : 0.f;
    for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (threadIdx.x == 0) s_buf[0] = v;
  }
  __syncthreads();
  return s_buf[0];
}

__global__ void dwd_norm_out_params_kernel(const float* __restrict__ t_emb, const float* __restrict__ w,
                                           const float* __restrict__ b, float* __restrict__ out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= 2 * k_dit_hidden) return;
  double acc = double(b[col]);
  const float* w_row = w + std::size_t(col) * k_t_dim;
  for (int k = 0; k < k_t_dim; ++k) {
    const float tk = t_emb[k];
    acc = fma(double(tk / (1.f + expf(-tk))), double(w_row[k]), acc);
  }
  out[col] = __double2float_rn(acc);
}

__global__ void dwd_norm_out_apply_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ scale_shift,
                                          int rows, __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(row) * k_dit_hidden;
  __nv_bfloat16* yr = out + std::size_t(row) * k_dit_hidden;
  __shared__ float s_buf[8];

  float sum = 0.f;
  for (int c = threadIdx.x; c < k_dit_hidden; c += blockDim.x) sum += __bfloat162float(xr[c]);
  const float mean = block_reduce_sum_8(sum, s_buf) / float(k_dit_hidden);

  float var = 0.f;
  for (int c = threadIdx.x; c < k_dit_hidden; c += blockDim.x) {
    const float d = __bfloat162float(xr[c]) - mean;
    var += d * d;
  }
  const float inv_std = rsqrtf(block_reduce_sum_8(var, s_buf) / float(k_dit_hidden) + k_dit_norm_eps);

  const float *scale = scale_shift, *shift = scale_shift + k_dit_hidden;
  for (int c = threadIdx.x; c < k_dit_hidden; c += blockDim.x) {
    const float xn = (__bfloat162float(xr[c]) - mean) * inv_std;
    yr[c] = __float2bfloat16_rn(xn * (1.f + scale[c]) + shift[c]);
  }
}

__global__ void expand_permute_kernel(const __nv_bfloat16* __restrict__ src, int n_b, int ph, int pw,
                                      __nv_bfloat16* __restrict__ dst) {
  const int H = ph * 2, W = pw * 2;
  const std::size_t total = std::size_t(n_b) * H * W * k_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int d = int(idx % k_dim);
  std::size_t rem = idx / k_dim;
  const int x = int(rem % W);
  rem /= W;
  const int y = int(rem % H);
  const int t = int(rem / H);
  const std::size_t src_row = (std::size_t(t) * ph + (y >> 1)) * pw + (x >> 1);
  const int src_col = (((y & 1) * 2 + (x & 1)) * k_dim) + d;
  dst[idx] = src[src_row * k_expand_dim + src_col];
}

__global__ void rms_norm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ weight, int rows,
                                     __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(row) * k_dim;
  __nv_bfloat16* yr = out + std::size_t(row) * k_dim;
  __shared__ float s_buf[8];
  float sum = 0.f;
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x) {
    const float v = __bfloat162float(xr[c]);
    sum += v * v;
  }
  const float inv = rsqrtf(block_reduce_sum_8(sum, s_buf) / float(k_dim) + k_dec_eps);
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x)
    yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * weight[c]);
}

__global__ void add_scaled_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                       const float* __restrict__ scale, int rows) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * k_dim) return;
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + scale[idx % k_dim] * __bfloat162float(y[idx]));
}

__global__ void build_block_rope_kernel(int t0, int n_b, int H, int W, int shift_s, int shift_t,
                                        float2* __restrict__ rope) {
  const int tok_rows = n_b * H * W;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (tok_rows + k_global) * k_rope_pairs) return;
  const int row = idx / k_rope_pairs, pair = idx % k_rope_pairs;
  if (row >= tok_rows) { rope[idx] = make_float2(1.f, 0.f); return; }
  const int x = row % W, rem = row / W, y = rem % H, t = t0 + rem / H;
  const int axis = pair / 8, freq_i = pair % 8;
  float coord = 0.f;
  if (axis == 0) coord = (float((t + shift_t) % k_block_t) + 0.5f) / float(k_block_t) * 2.f - 1.f;
  else if (axis == 1) coord = (float((y + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  else coord = (float((x + shift_s) % k_window) + 0.5f) / float(k_window) * 2.f - 1.f;
  const float angle = 2.f * std::numbers::pi_v<float> * coord * powf(k_rope_theta, -float(freq_i) / 8.f);
  float s = 0.f, c = 1.f;
  sincosf(angle, &s, &c);
  rope[idx] = make_float2(c, s);
}

__global__ void split_rms_rope_qkv_kernel(const __nv_bfloat16* __restrict__ qkv, const float2* __restrict__ rope,
                                          int rows, __nv_bfloat16* __restrict__ q_dst, __nv_bfloat16* __restrict__ k_dst,
                                          __nv_bfloat16* __restrict__ v_dst) {
  const int rh = blockIdx.x;
  if (rh >= rows * k_heads) return;
  const int lane = threadIdx.x, row = rh / k_heads, head = rh % k_heads;
  const __nv_bfloat16* base = qkv + std::size_t(row) * k_qkv_dim + std::size_t(head) * (3 * k_head_dim);
  const std::size_t dst_off = std::size_t(rh) * k_head_dim;

  v_dst[dst_off + lane] = base[2 * k_head_dim + lane];
  v_dst[dst_off + lane + 32] = base[2 * k_head_dim + lane + 32];

  const float2* rp = rope + std::size_t(row) * k_rope_pairs;
  for (int which = 0; which < 2; ++which) {
    const __nv_bfloat16* src = base + which * k_head_dim;
    __nv_bfloat16* dst = (which == 0 ? q_dst : k_dst) + dst_off;
    float a = __bfloat162float(src[lane]), b = __bfloat162float(src[lane + 32]);
    float ss = a * a + b * b;
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    const float inv = rsqrtf(ss / float(k_head_dim) + k_dec_eps);

    __shared__ float s_val[64];
    s_val[lane] = a * inv;
    s_val[lane + 32] = b * inv;
    __syncwarp();
    float out_lo = s_val[lane], out_hi = s_val[lane + 32];
    if (lane < k_rope_pairs) {
      const float2 cs = rp[lane];
      out_lo = s_val[lane] * cs.x - s_val[lane + k_rope_pairs] * cs.y;
    } else if (lane < 2 * k_rope_pairs) {
      const int p = lane - k_rope_pairs;
      const float2 cs = rp[p];
      out_lo = s_val[p] * cs.y + s_val[p + k_rope_pairs] * cs.x;
    }
    if (lane + 32 < 2 * k_rope_pairs) {
      const int p = lane + 32 - k_rope_pairs;
      const float2 cs = rp[p];
      out_hi = s_val[p] * cs.y + s_val[p + k_rope_pairs] * cs.x;
    }
    dst[lane] = __float2bfloat16_rn(out_lo);
    dst[lane + 32] = __float2bfloat16_rn(out_hi);
    __syncwarp();
  }
}

struct WindowDesc {
  int q_off, q_len, k_off, k_len;
};

// Rectangular indexed FlashAttention-2 (head_dim=64, 4 warps/CTA, ~9 KB SMEM, 0 spills): handles both window and global-token queries.

__global__ void __launch_bounds__(128)
dwd_indexed_attn_kernel(const __nv_bfloat16* __restrict__ q_ring, const __nv_bfloat16* __restrict__ k_ring,
                        const __nv_bfloat16* __restrict__ v_ring, const int* __restrict__ q_idx,
                        const int* __restrict__ k_idx, const WindowDesc* __restrict__ descs,
                        const int* __restrict__ tile_win, const int* __restrict__ tile_q0, int total_tiles,
                        __nv_bfloat16* __restrict__ out_ring) {
  const int tile = blockIdx.x, head = blockIdx.y;
  if (tile >= total_tiles) return;

  const WindowDesc desc = descs[tile_win[tile]];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int q_local = tile_q0[tile] + warp;
  const bool valid_q = q_local < desc.q_len;

  __shared__ float s_q[4][k_head_dim], s_p[4][32];
  __shared__ __nv_bfloat16 s_k[32][k_head_dim], s_v[32][k_head_dim];

  const int q_slot = valid_q ? q_idx[desc.q_off + q_local] : 0;
  if (valid_q) {
    const __nv_bfloat16* qp = q_ring + (std::size_t(q_slot) * k_heads + head) * k_head_dim;
    s_q[warp][lane] = __bfloat162float(qp[lane]);
    s_q[warp][lane + 32] = __bfloat162float(qp[lane + 32]);
  }

  float m_i = -1e30f, l_i = 0.f, o0 = 0.f, o1 = 0.f;
  constexpr float scale = 0.125f;

  for (int k0 = 0; k0 < desc.k_len; k0 += 32) {
    const int k_rows = min(32, desc.k_len - k0);
    for (int r = warp; r < k_rows; r += 4) {
      const std::size_t off = (std::size_t(k_idx[desc.k_off + k0 + r]) * k_heads + head) * k_head_dim;
      s_k[r][lane] = k_ring[off + lane];
      s_k[r][lane + 32] = k_ring[off + lane + 32];
      s_v[r][lane] = v_ring[off + lane];
      s_v[r][lane + 32] = v_ring[off + lane + 32];
    }
    __syncthreads();

    if (valid_q) {
      float score = -1e30f;
      if (lane < k_rows) {
        float dot = 0.f;
        const float* qr = s_q[warp];
        const __nv_bfloat16* kr = s_k[lane];
#pragma unroll 8
        for (int d = 0; d < k_head_dim; ++d) dot = fmaf(qr[d], __bfloat162float(kr[d]), dot);
        score = dot * scale;
      }
      float m_tile = score;
      for (int off = 16; off > 0; off >>= 1) m_tile = fmaxf(m_tile, __shfl_xor_sync(0xffffffffu, m_tile, off));
      const float m_new = fmaxf(m_i, m_tile);
      const float alpha = expf(m_i - m_new);
      const float p = (lane < k_rows) ? expf(score - m_new) : 0.f;
      s_p[warp][lane] = p;
      float l_tile = p;
      for (int off = 16; off > 0; off >>= 1) l_tile += __shfl_xor_sync(0xffffffffu, l_tile, off);
      o0 *= alpha; o1 *= alpha;
      l_i = l_i * alpha + l_tile;
      m_i = m_new;
      __syncwarp();
      for (int j = 0; j < k_rows; ++j) {
        const float pj = s_p[warp][j];
        o0 = fmaf(pj, __bfloat162float(s_v[j][lane]), o0);
        o1 = fmaf(pj, __bfloat162float(s_v[j][lane + 32]), o1);
      }
    }
    __syncthreads();
  }

  if (valid_q) {
    const float inv_l = l_i > 0.f ? 1.f / l_i : 0.f;
    __nv_bfloat16* dst = out_ring + (std::size_t(q_slot) * k_heads + head) * k_head_dim;
    dst[lane] = __float2bfloat16_rn(o0 * inv_l);
    dst[lane + 32] = __float2bfloat16_rn(o1 * inv_l);
  }
}

__global__ void layer_norm_bf16_kernel(const __nv_bfloat16* __restrict__ x, const float* __restrict__ w,
                                       const float* __restrict__ b, int rows, __nv_bfloat16* __restrict__ out) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const __nv_bfloat16* xr = x + std::size_t(row) * k_dim;
  __nv_bfloat16* yr = out + std::size_t(row) * k_dim;
  __shared__ float s_buf[8];
  float sum = 0.f;
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x) sum += __bfloat162float(xr[c]);
  const float mean = block_reduce_sum_8(sum, s_buf) / float(k_dim);

  float var = 0.f;
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x) {
    const float d = __bfloat162float(xr[c]) - mean;
    var += d * d;
  }
  const float inv = rsqrtf(block_reduce_sum_8(var, s_buf) / float(k_dim) + k_dec_eps);
  for (int c = threadIdx.x; c < k_dim; c += blockDim.x)
    yr[c] = __float2bfloat16_rn((__bfloat162float(xr[c]) - mean) * inv * w[c] + b[c]);
}

__global__ void unpatchify_sol_rgb_kernel(const __nv_bfloat16* __restrict__ patches, int n_lat, int H, int W, int pt,
                                          std::uint8_t* __restrict__ rgb_out) {
  const int img_h = H * k_patch, img_w = W * k_patch;
  const std::size_t total = std::size_t(n_lat * pt) * img_h * img_w;
  const std::size_t pix = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (pix >= total) return;
  const int px = int(pix % img_w);
  std::size_t rem = pix / img_w;
  const int py = int(rem % img_h), pf = int(rem / img_h);
  const std::size_t row = (std::size_t(pf / pt) * H + (py / k_patch)) * W + (px / k_patch);
  const __nv_bfloat16* pr = patches + row * (3 * pt * k_patch * k_patch);
  std::uint8_t* out = rgb_out + pix * 3;
  for (int c = 0; c < 3; ++c) {
    const int col = (((c * pt + (pf % pt)) * k_patch + (py % k_patch)) * k_patch) + (px % k_patch);
    const float v = fminf(fmaxf(__bfloat162float(pr[col]) * k_color_std[c] + k_color_mean[c], -1.f), 1.f);
    out[c] = std::uint8_t(min(max(int(rintf((v * 0.5f + 0.5f) * 255.f)), 0), 255));
  }
}

struct ShiftSchedule {
  int shift_s = 0, shift_t = 0;
  struct BlockStep {
    std::vector<int> q_idx, k_idx, tile_win, tile_q0, blocks_done;
    std::vector<WindowDesc> descs;
  };
  std::vector<BlockStep> steps;
};

struct DwdGeometry {
  int T = 0, H = 0, W = 0, nb = 0, slot_rows = 0, total_rows = 0;
  std::vector<int> row_start;
  std::array<ShiftSchedule, 2> shifts;
};

std::vector<std::pair<int, int>> axis_spans(int n, int shift, int size) {
  std::vector<std::pair<int, int>> out;
  const int count = (n + shift + size - 1) / size;
  for (int i = 0; i < count; ++i) {
    const int lo = std::max(i * size - shift, 0), hi = std::min((i + 1) * size - shift, n);
    if (hi > lo) out.emplace_back(lo, hi);
  }
  return out;
}

DwdGeometry build_geometry(int T, int H, int W) {
  DwdGeometry g;
  g.T = T; g.H = H; g.W = W;
  const int HW = H * W;
  g.nb = (T + k_block_t - 1) / k_block_t;
  g.slot_rows = k_block_t * HW + k_global;
  g.row_start.resize(g.nb + 1);
  for (int b = 0; b <= g.nb; ++b) g.row_start[b] = std::min(b * k_block_t, T) * HW + b * k_global;
  g.total_rows = g.row_start[g.nb];

  auto slot_of = [&](int t, int y, int x) {
    const int b = t / k_block_t;
    return (b % k_ring) * g.slot_rows + (t - b * k_block_t) * HW + y * W + x;
  };
  auto gslot_of = [&](int b, int s) {
    return (b % k_ring) * g.slot_rows + (g.row_start[b + 1] - g.row_start[b] - k_global) + s;
  };

  constexpr std::array<std::pair<int, int>, 2> shift_cfg = {{{0, 0}, {k_window / 2, k_time_shift}}};
  for (int si = 0; si < 2; ++si) {
    ShiftSchedule& sched = g.shifts[si];
    sched.shift_s = shift_cfg[si].first;
    sched.shift_t = shift_cfg[si].second;
    sched.steps.resize(g.nb);
    std::vector<int> done_at(g.nb, 0);

    for (auto [t_lo, t_hi] : axis_spans(T, sched.shift_t, k_block_t)) {
      std::set<int> blk_set = {t_lo / k_block_t, (t_hi - 1) / k_block_t};
      std::vector<int> blks(blk_set.begin(), blk_set.end());
      const int trigger_b = blks.back();
      auto& step = sched.steps[trigger_b];

      std::vector<int> gk;
      gk.reserve(blks.size() * k_global);
      for (int b : blks)
        for (int s = 0; s < k_global; ++s) gk.push_back(gslot_of(b, s));

      for (auto [y_lo, y_hi] : axis_spans(H, sched.shift_s, k_window)) {
        for (auto [x_lo, x_hi] : axis_spans(W, sched.shift_s, k_window)) {
          const int q_off = int(step.q_idx.size()), k_off = int(step.k_idx.size());
          for (int t = t_lo; t < t_hi; ++t)
            for (int y = y_lo; y < y_hi; ++y)
              for (int x = x_lo; x < x_hi; ++x) {
                const int sl = slot_of(t, y, x);
                step.q_idx.push_back(sl);
                step.k_idx.push_back(sl);
              }
          const int q_len = int(step.q_idx.size()) - q_off;
          step.k_idx.insert(step.k_idx.end(), gk.begin(), gk.end());
          const int win_id = int(step.descs.size());
          step.descs.push_back({q_off, q_len, k_off, int(step.k_idx.size()) - k_off});
          for (int q0 = 0; q0 < q_len; q0 += 4) { step.tile_win.push_back(win_id); step.tile_q0.push_back(q0); }
        }
      }
      for (int b : blks) done_at[b] = std::max(done_at[b], trigger_b);
    }

    for (int b = 0; b < g.nb; ++b) {
      auto& step = sched.steps[b];
      const int len_b = g.row_start[b + 1] - g.row_start[b], s0 = (b % k_ring) * g.slot_rows;
      const int q_off = int(step.q_idx.size()), k_off = int(step.k_idx.size());
      for (int s = 0; s < k_global; ++s) step.q_idx.push_back(gslot_of(b, s));
      for (int r = 0; r < len_b; ++r) step.k_idx.push_back(s0 + r);
      const int win_id = int(step.descs.size());
      step.descs.push_back({q_off, k_global, k_off, len_b});
      for (int q0 = 0; q0 < k_global; q0 += 4) { step.tile_win.push_back(win_id); step.tile_q0.push_back(q0); }
      for (int c = 0; c < g.nb; ++c)
        if (done_at[c] == b) step.blocks_done.push_back(c);
    }
  }
  return g;
}

struct DwdScratch {
  __nv_bfloat16 *x, *normed_h, *q_ring, *key_ring, *v_ring, *out_ring, *x_norm, *proj_buf, *y_tmp;
  float* scale_shift;
  std::byte* coded;
  float2* rope;
  int *d_q_idx, *d_k_idx, *d_tile_win, *d_tile_q0;
  WindowDesc* d_descs;
  std::uint8_t* d_rgb;
};

DwdScratch carve_dwd_scratch(Bump& b, int total_rows, int rows, int max_block_rows, std::size_t proj_buf_elems,
                             std::size_t coded_max, std::size_t max_q_idx, std::size_t max_k_idx,
                             std::size_t max_descs, std::size_t max_tiles, std::size_t frame_bytes) {
  return {
      .x = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * k_dim, 256),
      .normed_h = b.alloc<__nv_bfloat16>(std::size_t(rows) * k_dit_hidden, 256),
      .q_ring = b.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256),
      .key_ring = b.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256),
      .v_ring = b.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256),
      .out_ring = b.alloc<__nv_bfloat16>(std::size_t(k_ring) * max_block_rows * k_dim, 256),
      .x_norm = b.alloc<__nv_bfloat16>(std::size_t(max_block_rows) * k_dim, 256),
      .proj_buf = b.alloc<__nv_bfloat16>(proj_buf_elems, 256),
      .y_tmp = b.alloc<__nv_bfloat16>(std::size_t(max_block_rows) * k_dim, 256),
      .scale_shift = b.alloc<float>(std::size_t(2) * k_dit_hidden, 256),
      .coded = b.alloc<std::byte>(coded_max, 256),
      .rope = b.alloc<float2>(std::size_t(max_block_rows) * k_rope_pairs, 256),
      .d_q_idx = b.alloc<int>(max_q_idx, 256),
      .d_k_idx = b.alloc<int>(max_k_idx, 256),
      .d_tile_win = b.alloc<int>(max_tiles, 256),
      .d_tile_q0 = b.alloc<int>(max_tiles, 256),
      .d_descs = b.alloc<WindowDesc>(max_descs, 256),
      .d_rgb = b.alloc<std::uint8_t>(std::size_t(k_first_t + (k_block_t - 1) * k_patch_t) * frame_bytes, 256),
  };
}

bool is_int8_linear(const Safetensors& st, const std::string& prefix) {
  if (!st.has(prefix + ".comfy_quant")) return false;
  if (st.at(prefix + ".weight").dtype != Dtype::i8) return false;
  const TensorView& cq = st.at(prefix + ".comfy_quant");
  if (!detail::is_convrot256(cq))
    throw std::runtime_error("dwd_head: " + prefix + ".comfy_quant is not ConvRot-256 int8_tensorwise");
  return true;
}

std::size_t measure_dwd_weights(const Safetensors& st, int num_layers) {
  auto measure_linear = [&](Bump& b, const std::string& prefix, int rows, int cols) {
    if (is_int8_linear(st, prefix)) {
      b.alloc<std::int8_t>(std::size_t(rows) * cols, 256);
      b.alloc<float>(rows, 256);
    } else {
      b.alloc<__nv_bfloat16>(std::size_t(rows) * cols, 256);
    }
    if (st.has(prefix + ".bias")) b.alloc<__nv_bfloat16>(rows, 256);
  };
  Bump m = Bump::measure();
  m.alloc<float>(std::size_t(2) * k_dit_hidden * k_t_dim, 256);
  m.alloc<float>(std::size_t(2) * k_dit_hidden, 256);
  m.alloc<__nv_bfloat16>(std::size_t(k_reg_tokens) * k_dim, 256);
  measure_linear(m, "dwd_pixel_refiner.feature_expand", k_expand_dim, k_dit_hidden);
  measure_linear(m, "dwd_pixel_refiner.first_frame_proj_out", k_first_proj_dim, k_dim);
  measure_linear(m, "dwd_pixel_refiner.proj_out", k_proj_dim, k_dim);
  m.alloc<float>(k_dim, 256);
  m.alloc<float>(k_dim, 256);
  for (int i = 0; i < num_layers; ++i) {
    const std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
    for (int k = 0; k < 4; ++k) m.alloc<float>(k_dim, 256);
    measure_linear(m, p + "attn.to_qkv", k_qkv_dim, k_dim);
    measure_linear(m, p + "attn.to_out", k_dim, k_dim);
    measure_linear(m, p + "ff.w1", k_ff_w1, k_dim);
    measure_linear(m, p + "ff.w2", k_dim, k_ff_dim);
  }
  return m.bytes();
}

void run_dwd_linear(linear::Format fmt, linear::Input in_kind, const __nv_bfloat16* in, int rows,
                    const linear::Weight& w, std::byte* coded, __nv_bfloat16* out, cudaStream_t stream) {
  const linear::Coded c = linear::quantize(fmt, linear::Path::base, in_kind, in, rows, w.cols, coded, stream);
  linear::multiply(fmt, linear::Path::base, c, w, out, stream);
}

DwdScratch alloc_dwd_scratch(const DwdGeometry& geo, int ph, int pw, Arena& scratch) {
  const int rows = geo.T * ph * pw, HW = geo.H * geo.W;
  const int max_block_rows = geo.slot_rows, max_block_rows_in = k_block_t * ph * pw;
  const std::size_t frame_bytes = std::size_t(geo.H * k_patch) * (geo.W * k_patch) * 3;
  std::size_t max_q_idx = 1, max_k_idx = 1, max_descs = 1, max_tiles = 1;
  for (int si = 0; si < 2; ++si) {
    for (const auto& step : geo.shifts[si].steps) {
      max_q_idx = std::max(max_q_idx, step.q_idx.size());
      max_k_idx = std::max(max_k_idx, step.k_idx.size());
      max_descs = std::max(max_descs, step.descs.size());
      max_tiles = std::max(max_tiles, step.tile_win.size());
    }
  }
  const std::size_t coded_max = std::max({
      linear::coded_bytes(linear::Format::bf16, linear::Input::plain, max_block_rows_in, k_dit_hidden),
      linear::coded_bytes(linear::Format::int8, linear::Input::plain, max_block_rows_in, k_dit_hidden),
      linear::coded_bytes(linear::Format::int8, linear::Input::plain, max_block_rows, k_dim),
      linear::coded_bytes(linear::Format::int8, linear::Input::swiglu, max_block_rows, k_ff_dim),
      linear::coded_bytes(linear::Format::bf16, linear::Input::swiglu, max_block_rows, k_ff_dim),
  });
  const std::size_t proj_buf_elems = std::max({
      std::size_t(max_block_rows_in) * k_expand_dim,
      std::size_t(max_block_rows) * k_qkv_dim,
      std::size_t(max_block_rows) * k_ff_w1,
      std::size_t(k_block_t * HW) * k_proj_dim,
  });
  Bump m = Bump::measure();
  carve_dwd_scratch(m, geo.total_rows, rows, max_block_rows, proj_buf_elems, coded_max,
                    max_q_idx, max_k_idx, max_descs, max_tiles, frame_bytes);
  if (scratch.capacity() < m.bytes()) scratch.resize(m.bytes());
  Bump a = Bump::over(scratch.at(0), scratch.capacity());
  return carve_dwd_scratch(a, geo.total_rows, rows, max_block_rows, proj_buf_elems, coded_max,
                           max_q_idx, max_k_idx, max_descs, max_tiles, frame_bytes);
}

}

struct SolH3DWDHead::Impl {
  struct BlockWeights {
    linear::Weight qkv, out, w1, w2;
    linear::Format qkv_fmt = linear::Format::bf16, out_fmt = linear::Format::bf16;
    linear::Format w1_fmt = linear::Format::bf16, w2_fmt = linear::Format::bf16;
    float *norm1 = nullptr, *norm2 = nullptr, *scale1 = nullptr, *scale2 = nullptr;
  };

  Arena weights_arena;
  float *dwd_norm_w = nullptr, *dwd_norm_b = nullptr;
  __nv_bfloat16* reg_tokens = nullptr;
  linear::Weight feature_expand, first_proj_out, proj_out;
  linear::Format feature_expand_fmt = linear::Format::bf16;
  linear::Format first_proj_out_fmt = linear::Format::bf16;
  linear::Format proj_out_fmt = linear::Format::bf16;
  float *norm_out_w = nullptr, *norm_out_b = nullptr;
  std::vector<BlockWeights> blocks;
  bool any_int8 = false;

  void upload_weights(const Safetensors& st, int num_layers, cudaStream_t stream) {
    Bump alloc = Bump::over(weights_arena.at(0), weights_arena.capacity());
    auto upload_vec = [&]<class T>(const std::string& key, std::size_t expected) -> T* {
      const std::vector<T> host = read_as<T>(st, key);
      if (host.size() != expected)
        throw std::runtime_error("dwd_head: " + key + " has " + std::to_string(host.size()) + " elements, expected " +
                                 std::to_string(expected));
      T* dev = alloc.alloc<T>(expected, 256);
      CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), expected * sizeof(T), cudaMemcpyHostToDevice, stream));
      return dev;
    };
    auto upload_f32 = [&](const std::string& key, std::size_t n) { return upload_vec.template operator()<float>(key, n); };
    auto upload_bf16 = [&](const std::string& key, std::size_t n) { return upload_vec.template operator()<__nv_bfloat16>(key, n); };
    auto upload_linear = [&](const std::string& prefix, int rows, int cols, linear::Format& fmt_out) -> linear::Weight {
      linear::Weight w{.rows = rows, .cols = cols};
      const std::size_t elems = std::size_t(rows) * cols;
      if (is_int8_linear(st, prefix)) {
        fmt_out = linear::Format::int8;
        any_int8 = true;
        const TensorView& wt = st.at(prefix + ".weight");
        if (wt.shape.size() != 2 || wt.shape[0] != rows || wt.shape[1] != cols || wt.bytes != elems)
          throw std::runtime_error("dwd_head: " + prefix + ".weight shape/byte mismatch for INT8 linear");
        const std::vector<float> sc = read_as<float>(st, prefix + ".weight_scale");
        if (sc.size() != std::size_t(rows))
          throw std::runtime_error("dwd_head: " + prefix + ".weight_scale has " + std::to_string(sc.size()) +
                                   " elements, expected " + std::to_string(rows));
        auto* codes = alloc.alloc<std::int8_t>(elems, 256);
        auto* scale = alloc.alloc<float>(rows, 256);
        CUDA_CHECK(cudaMemcpyAsync(codes, wt.data, elems, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(scale, sc.data(), std::size_t(rows) * sizeof(float), cudaMemcpyHostToDevice, stream));
        w.codes = codes;
        w.scale = scale;
      } else {
        fmt_out = linear::Format::bf16;
        const TensorView& wt = st.at(prefix + ".weight");
        if (wt.shape.size() != 2 || wt.shape[0] != rows || wt.shape[1] != cols)
          throw std::runtime_error("dwd_head: " + prefix + ".weight shape mismatch for BF16 linear");
        w.codes = upload_bf16(prefix + ".weight", elems);
      }
      if (st.has(prefix + ".bias")) w.bias = upload_bf16(prefix + ".bias", std::size_t(rows));
      return w;
    };

    dwd_norm_w = upload_f32("dwd_norm_out.linear.weight", std::size_t(2) * k_dit_hidden * k_t_dim);
    dwd_norm_b = upload_f32("dwd_norm_out.linear.bias", std::size_t(2) * k_dit_hidden);
    reg_tokens = upload_bf16("dwd_pixel_refiner.register_tokens", std::size_t(k_reg_tokens) * k_dim);
    feature_expand = upload_linear("dwd_pixel_refiner.feature_expand", k_expand_dim, k_dit_hidden, feature_expand_fmt);
    first_proj_out = upload_linear("dwd_pixel_refiner.first_frame_proj_out", k_first_proj_dim, k_dim, first_proj_out_fmt);
    proj_out = upload_linear("dwd_pixel_refiner.proj_out", k_proj_dim, k_dim, proj_out_fmt);
    norm_out_w = upload_f32("dwd_pixel_refiner.norm_out.weight", k_dim);
    norm_out_b = upload_f32("dwd_pixel_refiner.norm_out.bias", k_dim);

    for (int i = 0; i < num_layers; ++i) {
      const std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
      auto& blk = blocks[i];
      blk.norm1 = upload_f32(p + "norm1.weight", k_dim);
      blk.norm2 = upload_f32(p + "norm2.weight", k_dim);
      blk.scale1 = upload_f32(p + "scale1", k_dim);
      blk.scale2 = upload_f32(p + "scale2", k_dim);
      blk.qkv = upload_linear(p + "attn.to_qkv", k_qkv_dim, k_dim, blk.qkv_fmt);
      blk.out = upload_linear(p + "attn.to_out", k_dim, k_dim, blk.out_fmt);
      blk.w1 = upload_linear(p + "ff.w1", k_ff_w1, k_dim, blk.w1_fmt);
      blk.w2 = upload_linear(p + "ff.w2", k_dim, k_ff_dim, blk.w2_fmt);
    }
  }

  void run_expand(const DwdGeometry& geo, const DwdScratch& s, const __nv_bfloat16* video_h, const float* t_emb,
                  int ph, int pw, cudaStream_t stream) const {
    const int rows = geo.T * ph * pw;
    dwd_norm_out_params_kernel<<<blocks_for(2 * k_dit_hidden, 256), 256, 0, stream>>>(
        t_emb, dwd_norm_w, dwd_norm_b, s.scale_shift);
    CUDA_CHECK(cudaGetLastError());
    dwd_norm_out_apply_kernel<<<rows, 256, 0, stream>>>(video_h, s.scale_shift, rows, s.normed_h);
    CUDA_CHECK(cudaGetLastError());

    for (int b = 0; b < geo.nb; ++b) {
      const int t0 = b * k_block_t, n_b = std::min(k_block_t, geo.T - t0);
      const int r0 = geo.row_start[b], r1 = geo.row_start[b + 1];
      const __nv_bfloat16* src_b = s.normed_h + std::size_t(t0 * ph * pw) * k_dit_hidden;
      run_dwd_linear(feature_expand_fmt, linear::Input::plain, src_b, n_b * ph * pw, feature_expand, s.coded, s.proj_buf, stream);
      expand_permute_kernel<<<blocks_for(std::size_t(n_b) * geo.H * geo.W * k_dim, 256), 256, 0, stream>>>(
          s.proj_buf, n_b, ph, pw, s.x + std::size_t(r0) * k_dim);
      CUDA_CHECK(cudaGetLastError());
      __nv_bfloat16* g_dst = s.x + std::size_t(r1 - k_global) * k_dim;
      CUDA_CHECK(cudaMemcpyAsync(g_dst, reg_tokens, std::size_t(k_reg_tokens) * k_dim * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemsetAsync(g_dst + std::size_t(k_reg_tokens) * k_dim, 0,
                                 std::size_t(k_dim) * sizeof(__nv_bfloat16), stream));
    }
  }

  void run_blocks(const DwdGeometry& geo, const DwdScratch& s, cudaStream_t stream) const {
    const int HW = geo.H * geo.W;
    for (int li = 0; li < int(blocks.size()); ++li) {
      const auto& blk = blocks[li];
      const auto& sched = geo.shifts[li & 1];
      for (int b = 0; b < geo.nb; ++b) {
        const int r0 = geo.row_start[b], r1 = geo.row_start[b + 1];
        const int len_b = r1 - r0, n_b = (len_b - k_global) / HW, s0 = (b % k_ring) * geo.slot_rows;

        rms_norm_bf16_kernel<<<len_b, 256, 0, stream>>>(s.x + std::size_t(r0) * k_dim, blk.norm1, len_b, s.x_norm);
        CUDA_CHECK(cudaGetLastError());
        run_dwd_linear(blk.qkv_fmt, linear::Input::plain, s.x_norm, len_b, blk.qkv, s.coded, s.proj_buf, stream);

        build_block_rope_kernel<<<blocks_for(len_b * k_rope_pairs, 256), 256, 0, stream>>>(
            b * k_block_t, n_b, geo.H, geo.W, sched.shift_s, sched.shift_t, s.rope);
        CUDA_CHECK(cudaGetLastError());
        split_rms_rope_qkv_kernel<<<len_b * k_heads, 32, 0, stream>>>(
            s.proj_buf, s.rope, len_b, s.q_ring + std::size_t(s0) * k_dim,
            s.key_ring + std::size_t(s0) * k_dim, s.v_ring + std::size_t(s0) * k_dim);
        CUDA_CHECK(cudaGetLastError());

        const auto& step = sched.steps[b];
        if (!step.tile_win.empty()) {
          CUDA_CHECK(cudaMemcpyAsync(s.d_q_idx, step.q_idx.data(), step.q_idx.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(s.d_k_idx, step.k_idx.data(), step.k_idx.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(s.d_descs, step.descs.data(), step.descs.size() * sizeof(WindowDesc), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(s.d_tile_win, step.tile_win.data(), step.tile_win.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
          CUDA_CHECK(cudaMemcpyAsync(s.d_tile_q0, step.tile_q0.data(), step.tile_q0.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
          const int total_tiles = int(step.tile_win.size());
          dwd_indexed_attn_kernel<<<dim3(total_tiles, k_heads), 128, 0, stream>>>(
              s.q_ring, s.key_ring, s.v_ring, s.d_q_idx, s.d_k_idx, s.d_descs, s.d_tile_win, s.d_tile_q0, total_tiles, s.out_ring);
          CUDA_CHECK(cudaGetLastError());
        }

        for (int c_blk : step.blocks_done) {
          const int c0 = geo.row_start[c_blk], len_c = geo.row_start[c_blk + 1] - c0;
          const int cs = (c_blk % k_ring) * geo.slot_rows;
          __nv_bfloat16* xc = s.x + std::size_t(c0) * k_dim;
          run_dwd_linear(blk.out_fmt, linear::Input::plain, s.out_ring + std::size_t(cs) * k_dim, len_c, blk.out, s.coded, s.y_tmp, stream);
          add_scaled_bf16_kernel<<<blocks_for(std::size_t(len_c) * k_dim, 256), 256, 0, stream>>>(xc, s.y_tmp, blk.scale1, len_c);
          CUDA_CHECK(cudaGetLastError());
          rms_norm_bf16_kernel<<<len_c, 256, 0, stream>>>(xc, blk.norm2, len_c, s.x_norm);
          CUDA_CHECK(cudaGetLastError());
          run_dwd_linear(blk.w1_fmt, linear::Input::plain, s.x_norm, len_c, blk.w1, s.coded, s.proj_buf, stream);
          run_dwd_linear(blk.w2_fmt, linear::Input::swiglu, s.proj_buf, len_c, blk.w2, s.coded, s.y_tmp, stream);
          add_scaled_bf16_kernel<<<blocks_for(std::size_t(len_c) * k_dim, 256), 256, 0, stream>>>(xc, s.y_tmp, blk.scale2, len_c);
          CUDA_CHECK(cudaGetLastError());
        }
      }
    }
  }

  DwdOutput project_rgb(const DwdGeometry& geo, const DwdScratch& s, cudaStream_t stream) const {
    const int HW = geo.H * geo.W, out_h = geo.H * k_patch, out_w = geo.W * k_patch;
    const int total_frames = SolH3DWDHead::output_frames(geo.T);
    const std::size_t frame_bytes = std::size_t(out_h) * out_w * 3;
    DwdOutput out;
    out.frame_count = total_frames;
    out.width = out_w;
    out.height = out_h;
    out.frames.resize(std::size_t(total_frames) * frame_bytes);

    int f_cursor = 0;
    for (int b = 0; b < geo.nb; ++b) {
      const int r0 = geo.row_start[b], tok_rows = geo.row_start[b + 1] - r0 - k_global, n_b = tok_rows / HW;
      layer_norm_bf16_kernel<<<tok_rows, 256, 0, stream>>>(
          s.x + std::size_t(r0) * k_dim, norm_out_w, norm_out_b, tok_rows, s.x_norm);
      CUDA_CHECK(cudaGetLastError());

      run_dwd_linear(first_proj_out_fmt, linear::Input::plain, s.x_norm, HW, first_proj_out, s.coded, s.proj_buf, stream);
      unpatchify_sol_rgb_kernel<<<blocks_for(std::size_t(out_h) * out_w, 256), 256, 0, stream>>>(
          s.proj_buf, 1, geo.H, geo.W, k_first_t, s.d_rgb);
      CUDA_CHECK(cudaGetLastError());
      int block_frames = k_first_t;

      if (n_b > 1) {
        const int rem_f = (n_b - 1) * k_patch_t;
        run_dwd_linear(proj_out_fmt, linear::Input::plain, s.x_norm + std::size_t(HW) * k_dim, (n_b - 1) * HW,
                       proj_out, s.coded, s.proj_buf, stream);
        unpatchify_sol_rgb_kernel<<<blocks_for(std::size_t(rem_f) * out_h * out_w, 256), 256, 0, stream>>>(
            s.proj_buf, n_b - 1, geo.H, geo.W, k_patch_t, s.d_rgb + frame_bytes);
        CUDA_CHECK(cudaGetLastError());
        block_frames += rem_f;
      }
      CUDA_CHECK(cudaMemcpyAsync(out.frames.data() + std::size_t(f_cursor) * frame_bytes, s.d_rgb,
                                 std::size_t(block_frames) * frame_bytes, cudaMemcpyDeviceToHost, stream));
      f_cursor += block_frames;
    }
    gpu::sync_download(stream);
    return out;
  }
};

SolH3DWDHead::SolH3DWDHead(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
SolH3DWDHead::~SolH3DWDHead() = default;
int SolH3DWDHead::num_layers() const { return int(impl_->blocks.size()); }
bool SolH3DWDHead::is_int8() const { return impl_->any_int8; }

int SolH3DWDHead::output_frames(int video_t) {
  if (video_t <= 0) return 0;
  int frames = 0;
  for (int rem = video_t; rem > 0; rem -= k_block_t) {
    const int n = std::min(k_block_t, rem);
    frames += k_first_t + (n - 1) * k_patch_t;
  }
  return frames;
}

std::unique_ptr<SolH3DWDHead> SolH3DWDHead::open(const std::filesystem::path& path, cudaStream_t stream) {
  Safetensors st(path);
  if (!st.has("dwd_norm_out.linear.weight") || !st.has("dwd_pixel_refiner.register_tokens"))
    throw std::runtime_error("dwd_head: missing SolH3DWDHead tensors in " + path.string());

  int num_layers = 0;
  while (num_layers < 64 && st.has("dwd_pixel_refiner.blocks." + std::to_string(num_layers) + ".norm1.weight"))
    ++num_layers;
  if (num_layers == 0) throw std::runtime_error("dwd_head: no dwd_pixel_refiner.blocks.* found in " + path.string());

  auto impl = std::make_unique<Impl>();
  impl->blocks.resize(num_layers);
  impl->weights_arena.resize(measure_dwd_weights(st, num_layers));
  impl->upload_weights(st, num_layers, stream);
  gpu::sync_setup(stream);
  log("dwd_head", std::format("loaded SolH3DWDHead layers={} format={} weights_mib={:.1f}",
                              num_layers, impl->any_int8 ? "int8_convrot" : "bf16",
                              double(impl->weights_arena.capacity()) / (1024.0 * 1024.0)));
  return std::unique_ptr<SolH3DWDHead>(new SolH3DWDHead(std::move(impl)));
}

DwdOutput SolH3DWDHead::decode(const __nv_bfloat16* video_h, const float* t_emb, int video_t, int video_h_lat,
                               int video_w_lat, Arena& scratch, cudaStream_t stream) const {
  if (video_t <= 0 || video_h_lat <= 0 || video_w_lat <= 0 || (video_h_lat % 2) || (video_w_lat % 2))
    throw std::runtime_error("dwd_head: video latent dimensions must be positive with even H, W");
  const int ph = video_h_lat / 2, pw = video_w_lat / 2;
  const DwdGeometry geo = build_geometry(video_t, video_h_lat, video_w_lat);
  const DwdScratch s = alloc_dwd_scratch(geo, ph, pw, scratch);
  impl_->run_expand(geo, s, video_h, t_emb, ph, pw, stream);
  impl_->run_blocks(geo, s, stream);
  return impl_->project_rgb(geo, s, stream);
}

}
