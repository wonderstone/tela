#include "models/dit/dwd_head.h"
#include "models/dit/convrot.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/input.cuh"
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
#include <type_traits>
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
constexpr int k_linear_tile_rows = 1024;
constexpr std::size_t k_blas_workspace_bytes = std::size_t(4) << 20;

__device__ __constant__ float k_color_mean[3] = {-0.03f, -0.088f, -0.188f};
__device__ __constant__ float k_color_std[3] = {0.458f, 0.448f, 0.45f};

struct Parameter {
  const void* data = nullptr;
  bool is_fp16 = false;

  __device__ float at(int i) const {
    if (!data) return 0.f;
    return is_fp16 ? __half2float(static_cast<const __half*>(data)[i]) : static_cast<const float*>(data)[i];
  }
};

struct DwdLinear {
  linear::Weight weight;
  linear::Format format = linear::Format::bf16;
  Parameter bias;
  bool is_fp16 = false;

  bool needs_fp32_output() const { return is_fp16 || bias.is_fp16; }
};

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

__global__ void dwd_norm_out_params_kernel(const float* __restrict__ t_emb, Parameter w, Parameter b,
                                           float* __restrict__ out) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= 2 * k_dit_hidden) return;
  double acc = double(b.at(col));
  for (int k = 0; k < k_t_dim; ++k) {
    const float tk = t_emb[k];
    acc = fma(double(tk / (1.f + expf(-tk))), double(w.at(col * k_t_dim + k)), acc);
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

__global__ void rms_norm_bf16_kernel(const __nv_bfloat16* __restrict__ x, Parameter weight, int rows,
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
    yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * weight.at(c));
}

__global__ void add_scaled_bf16_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y,
                                       Parameter scale, int rows) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * k_dim) return;
  x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + scale.at(int(idx % k_dim)) * __bfloat162float(y[idx]));
}

__global__ void pack_fp16_kernel(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out,
                                 int rows, int cols, linear::Input input) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < std::size_t(rows) * cols)
    out[i] = __float2half_rn(linear::read_input(input, in, int(i / cols), int(i % cols), cols));
}

__global__ void round_projection_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                        int rows, int cols, Parameter bias) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < std::size_t(rows) * cols) out[i] = __float2bfloat16_rn(in[i] + bias.at(int(i % cols)));
}

__global__ void copy_tokens_kernel(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < k_reg_tokens * k_dim) out[i] = __float2bfloat16_rn(__half2float(in[i]));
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

__global__ void layer_norm_bf16_kernel(const __nv_bfloat16* __restrict__ x, Parameter w, Parameter b,
                                       int rows, __nv_bfloat16* __restrict__ out) {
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
    yr[c] = __float2bfloat16_rn((__bfloat162float(xr[c]) - mean) * inv * w.at(c) + b.at(c));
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
  float* proj_fp32;
  std::byte* blas_workspace;
  float2* rope;
  int *d_q_idx, *d_k_idx, *d_tile_win, *d_tile_q0;
  WindowDesc* d_descs;
  std::uint8_t* d_rgb;
};

DwdScratch carve_dwd_scratch(Bump& b, int total_rows, int rows, int max_block_rows, std::size_t proj_buf_elems,
                             std::size_t coded_max, std::size_t max_q_idx, std::size_t max_k_idx,
                             std::size_t max_descs, std::size_t max_tiles, std::size_t frame_bytes,
                             bool needs_fp32_output) {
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
      .proj_fp32 = needs_fp32_output ? b.alloc<float>(std::size_t(std::min(max_block_rows, k_linear_tile_rows)) * k_ff_w1) : nullptr,
      .blas_workspace = needs_fp32_output ? b.alloc<std::byte>(k_blas_workspace_bytes) : nullptr,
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

template <class T>
T* load_tensor(const Safetensors& st, const std::string& key, std::size_t count, Bump& alloc, cudaStream_t stream) {
  constexpr Dtype dst_type = [] {
    if constexpr (std::is_same_v<T, __half>) return Dtype::f16;
    if constexpr (std::is_same_v<T, __nv_bfloat16>) return Dtype::bf16;
    if constexpr (std::is_same_v<T, float>) return Dtype::f32;
    static_assert(std::is_same_v<T, __half> || std::is_same_v<T, __nv_bfloat16> ||
                  std::is_same_v<T, float> || std::is_same_v<T, std::int8_t>);
    return Dtype::i8;
  }();
  const TensorView& source = st.at(key);
  T* dst = alloc.alloc<T>(count);
  if (!dst) return nullptr;
  if (source.dtype == dst_type) {
    if (source.bytes != count * sizeof(T)) throw std::runtime_error("dwd_head: invalid size for " + key);
    CUDA_CHECK(cudaMemcpyAsync(dst, source.data, source.bytes, cudaMemcpyHostToDevice, stream));
  } else {
    std::vector<T> host(count);
    read_into(st, key, host.data(), count);
    CUDA_CHECK(cudaMemcpyAsync(dst, host.data(), count * sizeof(T), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);
  }
  return dst;
}

Parameter load_parameter(const Safetensors& st, const std::string& key, std::size_t count, Bump& alloc,
                         cudaStream_t stream) {
  if (st.at(key).dtype == Dtype::f16) return {load_tensor<__half>(st, key, count, alloc, stream), true};
  return {load_tensor<float>(st, key, count, alloc, stream), false};
}

DwdLinear load_linear(const Safetensors& st, const std::string& prefix, int rows, int cols, Bump& alloc,
                      cudaStream_t stream) {
  const std::string weight_key = prefix + ".weight", bias_key = prefix + ".bias";
  const TensorView& wt = st.at(weight_key);
  if (wt.shape.size() != 2 || wt.shape[0] != rows || wt.shape[1] != cols)
    throw std::runtime_error("dwd_head: " + weight_key + " shape mismatch");
  const std::size_t count = std::size_t(rows) * cols;
  DwdLinear result{.weight = {.rows = rows, .cols = cols}};
  if (is_int8_linear(st, prefix)) {
    result.format = linear::Format::int8;
    result.weight.codes = load_tensor<std::int8_t>(st, weight_key, count, alloc, stream);
    result.weight.scale = load_tensor<float>(st, prefix + ".weight_scale", rows, alloc, stream);
  } else if (wt.dtype == Dtype::f16) {
    result.is_fp16 = true;
    result.weight.codes = load_tensor<__half>(st, weight_key, count, alloc, stream);
  } else {
    result.weight.codes = load_tensor<__nv_bfloat16>(st, weight_key, count, alloc, stream);
  }
  if (st.has(bias_key)) {
    if (result.is_fp16 || (result.format == linear::Format::bf16 && st.at(bias_key).dtype == Dtype::f16))
      result.bias = load_parameter(st, bias_key, rows, alloc, stream);
    else
      result.weight.bias = load_tensor<__nv_bfloat16>(st, bias_key, rows, alloc, stream);
  }
  return result;
}

void run_dwd_linear(const DwdLinear& layer, linear::Input input, const __nv_bfloat16* in, int rows,
                    const DwdScratch& s, __nv_bfloat16* out, cudaStream_t stream) {
  const linear::Weight& w = layer.weight;
  if (!layer.needs_fp32_output()) {
    const auto c = linear::quantize(layer.format, linear::Path::base, input, in, rows, w.cols, s.coded, stream);
    linear::multiply(layer.format, linear::Path::base, c, w, out, stream);
    return;
  }
  const int input_stride = w.cols * (input == linear::Input::swiglu ? 2 : 1);
  for (int row = 0; row < rows; row += k_linear_tile_rows) {
    const int count = std::min(k_linear_tile_rows, rows - row);
    const auto* src = in + std::size_t(row) * input_stride;
    const void* codes;
    if (layer.is_fp16) {
      auto* fp16 = reinterpret_cast<__half*>(s.coded);
      pack_fp16_kernel<<<blocks_for(std::size_t(count) * w.cols, 256), 256, 0, stream>>>(src, fp16, count, w.cols, input);
      CUDA_CHECK(cudaGetLastError());
      codes = fp16;
    } else {
      codes = linear::bf16::quantize(input, src, count, w.cols, s.coded, stream).codes;
    }
    linear::dense_gemm({.w = w.codes, .x = codes, .y = s.proj_fp32, .m = count, .n = w.rows, .k = w.cols,
                        .ab_type = layer.is_fp16 ? CUDA_R_16F : CUDA_R_16BF, .cd_type = CUDA_R_32F,
                        .compute = CUBLAS_COMPUTE_32F, .min_align = 16,
                        .workspace = s.blas_workspace, .workspace_bytes = k_blas_workspace_bytes}, stream);
    round_projection_kernel<<<blocks_for(std::size_t(count) * w.rows, 256), 256, 0, stream>>>(
        s.proj_fp32, out + std::size_t(row) * w.rows, count, w.rows, layer.bias);
    CUDA_CHECK(cudaGetLastError());
  }
}

DwdScratch alloc_dwd_scratch(const DwdGeometry& geo, int ph, int pw, bool needs_fp32_output, Arena& scratch) {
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
      needs_fp32_output ? std::size_t(std::min(max_block_rows, k_linear_tile_rows)) * k_ff_dim * sizeof(__half) : 0,
  });
  const std::size_t proj_buf_elems = std::max({
      std::size_t(max_block_rows_in) * k_expand_dim,
      std::size_t(max_block_rows) * k_qkv_dim,
      std::size_t(max_block_rows) * k_ff_w1,
      std::size_t(k_block_t * HW) * k_proj_dim,
  });
  Bump m = Bump::measure();
  carve_dwd_scratch(m, geo.total_rows, rows, max_block_rows, proj_buf_elems, coded_max,
                    max_q_idx, max_k_idx, max_descs, max_tiles, frame_bytes, needs_fp32_output);
  if (scratch.capacity() < m.bytes()) scratch.resize(m.bytes());
  Bump a = Bump::over(scratch.at(0), scratch.capacity());
  return carve_dwd_scratch(a, geo.total_rows, rows, max_block_rows, proj_buf_elems, coded_max,
                           max_q_idx, max_k_idx, max_descs, max_tiles, frame_bytes, needs_fp32_output);
}

}

struct SolH3DWDHead::Impl {
  struct BlockWeights {
    DwdLinear qkv, out, w1, w2;
    Parameter norm1, norm2, scale1, scale2;
  };

  Arena weights_arena;
  Parameter dwd_norm_w, dwd_norm_b;
  const __nv_bfloat16* reg_tokens = nullptr;
  const __half* reg_tokens_fp16 = nullptr;
  DwdLinear feature_expand, first_proj_out, proj_out;
  Parameter norm_out_w, norm_out_b;
  std::vector<BlockWeights> blocks;
  bool any_int8 = false, any_fp16 = false, any_bf16 = false, needs_fp32_output = false;

  void load_weights(const Safetensors& st, Bump& alloc, cudaStream_t stream) {
    const auto parameter = [&](const std::string& key, std::size_t size) {
      return load_parameter(st, key, size, alloc, stream);
    };
    const auto matrix = [&](const std::string& key, int rows, int cols) {
      DwdLinear value = load_linear(st, key, rows, cols, alloc, stream);
      any_int8 |= value.format == linear::Format::int8;
      any_fp16 |= value.is_fp16;
      any_bf16 |= !value.is_fp16 && value.format == linear::Format::bf16;
      needs_fp32_output |= value.needs_fp32_output();
      return value;
    };
    dwd_norm_w = parameter("dwd_norm_out.linear.weight", std::size_t(2) * k_dit_hidden * k_t_dim);
    dwd_norm_b = parameter("dwd_norm_out.linear.bias", std::size_t(2) * k_dit_hidden);
    const std::string reg_key = "dwd_pixel_refiner.register_tokens";
    if (st.at(reg_key).dtype == Dtype::f16)
      reg_tokens_fp16 = load_tensor<__half>(st, reg_key, std::size_t(k_reg_tokens) * k_dim, alloc, stream);
    else
      reg_tokens = load_tensor<__nv_bfloat16>(st, reg_key, std::size_t(k_reg_tokens) * k_dim, alloc, stream);
    feature_expand = matrix("dwd_pixel_refiner.feature_expand", k_expand_dim, k_dit_hidden);
    first_proj_out = matrix("dwd_pixel_refiner.first_frame_proj_out", k_first_proj_dim, k_dim);
    proj_out = matrix("dwd_pixel_refiner.proj_out", k_proj_dim, k_dim);
    norm_out_w = parameter("dwd_pixel_refiner.norm_out.weight", k_dim);
    norm_out_b = parameter("dwd_pixel_refiner.norm_out.bias", k_dim);

    for (std::size_t i = 0; i < blocks.size(); ++i) {
      const std::string p = "dwd_pixel_refiner.blocks." + std::to_string(i) + ".";
      auto& blk = blocks[i];
      blk.norm1 = parameter(p + "norm1.weight", k_dim);
      blk.norm2 = parameter(p + "norm2.weight", k_dim);
      blk.scale1 = parameter(p + "scale1", k_dim);
      blk.scale2 = parameter(p + "scale2", k_dim);
      blk.qkv = matrix(p + "attn.to_qkv", k_qkv_dim, k_dim);
      blk.out = matrix(p + "attn.to_out", k_dim, k_dim);
      blk.w1 = matrix(p + "ff.w1", k_ff_w1, k_dim);
      blk.w2 = matrix(p + "ff.w2", k_dim, k_ff_dim);
    }
  }

  const char* format_name() const {
    if (any_fp16 && (any_int8 || any_bf16)) return "mixed_fp16";
    if (any_fp16) return "fp16";
    return any_int8 ? "int8_convrot" : "bf16";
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
      run_dwd_linear(feature_expand, linear::Input::plain, src_b, n_b * ph * pw, s, s.proj_buf, stream);
      expand_permute_kernel<<<blocks_for(std::size_t(n_b) * geo.H * geo.W * k_dim, 256), 256, 0, stream>>>(
          s.proj_buf, n_b, ph, pw, s.x + std::size_t(r0) * k_dim);
      CUDA_CHECK(cudaGetLastError());
      __nv_bfloat16* g_dst = s.x + std::size_t(r1 - k_global) * k_dim;
      if (reg_tokens_fp16) {
        copy_tokens_kernel<<<blocks_for(k_reg_tokens * k_dim, 256), 256, 0, stream>>>(reg_tokens_fp16, g_dst);
        CUDA_CHECK(cudaGetLastError());
      } else {
        CUDA_CHECK(cudaMemcpyAsync(g_dst, reg_tokens, std::size_t(k_reg_tokens) * k_dim * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      }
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
        run_dwd_linear(blk.qkv, linear::Input::plain, s.x_norm, len_b, s, s.proj_buf, stream);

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
          run_dwd_linear(blk.out, linear::Input::plain, s.out_ring + std::size_t(cs) * k_dim, len_c, s, s.y_tmp, stream);
          add_scaled_bf16_kernel<<<blocks_for(std::size_t(len_c) * k_dim, 256), 256, 0, stream>>>(xc, s.y_tmp, blk.scale1, len_c);
          CUDA_CHECK(cudaGetLastError());
          rms_norm_bf16_kernel<<<len_c, 256, 0, stream>>>(xc, blk.norm2, len_c, s.x_norm);
          CUDA_CHECK(cudaGetLastError());
          run_dwd_linear(blk.w1, linear::Input::plain, s.x_norm, len_c, s, s.proj_buf, stream);
          run_dwd_linear(blk.w2, linear::Input::swiglu, s.proj_buf, len_c, s, s.y_tmp, stream);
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

      run_dwd_linear(first_proj_out, linear::Input::plain, s.x_norm, HW, s, s.proj_buf, stream);
      unpatchify_sol_rgb_kernel<<<blocks_for(std::size_t(out_h) * out_w, 256), 256, 0, stream>>>(
          s.proj_buf, 1, geo.H, geo.W, k_first_t, s.d_rgb);
      CUDA_CHECK(cudaGetLastError());
      int block_frames = k_first_t;

      if (n_b > 1) {
        const int rem_f = (n_b - 1) * k_patch_t;
        run_dwd_linear(proj_out, linear::Input::plain, s.x_norm + std::size_t(HW) * k_dim, (n_b - 1) * HW,
                       s, s.proj_buf, stream);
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
  Bump measure = Bump::measure();
  impl->load_weights(st, measure, stream);
  impl->weights_arena.resize(measure.bytes());
  Bump weights = Bump::over(impl->weights_arena.at(0), impl->weights_arena.capacity());
  impl->load_weights(st, weights, stream);
  gpu::sync_setup(stream);
  log("dwd_head", std::format("loaded SolH3DWDHead layers={} format={} weights_mib={:.1f}",
                              num_layers, impl->format_name(),
                              double(impl->weights_arena.capacity()) / (1024.0 * 1024.0)));
  return std::unique_ptr<SolH3DWDHead>(new SolH3DWDHead(std::move(impl)));
}

DwdOutput SolH3DWDHead::decode(const __nv_bfloat16* video_h, const float* t_emb, int video_t, int video_h_lat,
                               int video_w_lat, Arena& scratch, cudaStream_t stream) const {
  if (video_t <= 0 || video_h_lat <= 0 || video_w_lat <= 0 || (video_h_lat % 2) || (video_w_lat % 2))
    throw std::runtime_error("dwd_head: video latent dimensions must be positive with even H, W");
  const int ph = video_h_lat / 2, pw = video_w_lat / 2;
  const DwdGeometry geo = build_geometry(video_t, video_h_lat, video_w_lat);
  const DwdScratch s = alloc_dwd_scratch(geo, ph, pw, impl_->needs_fp32_output, scratch);
  impl_->run_expand(geo, s, video_h, t_emb, ph, pw, stream);
  impl_->run_blocks(geo, s, stream);
  return impl_->project_rgb(geo, s, stream);
}

}
