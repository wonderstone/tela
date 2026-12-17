#include "models/qwen21/ops.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace h3::qwen21_dit::ops {
namespace {

constexpr int k_group = 256;
constexpr int k_warps = 8;
constexpr int k_half_warps = k_warps * 2;
constexpr int k_smem_stride = 16 * 17;  // zero bank-conflict 16x16 transpose
constexpr unsigned k_all_lanes = 0xffffffffu;

// Exact H_4^{\otimes 4} ConvRot-256 matching kernels/linear/int8.cu::rotate_group16.
__device__ __forceinline__ void rotate_group16(float (&v)[16], float* sm, int t, unsigned half_mask) {
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
#pragma unroll
  for (int d2 = 0; d2 < 4; ++d2) {
    const float a0 = v[d2], a1 = v[d2 + 4], a2 = v[d2 + 8], a3 = v[d2 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d2] = s - 2.f * a3;
    v[d2 + 4] = s - 2.f * a2;
    v[d2 + 8] = s - 2.f * a1;
    v[d2 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a2) + (a1 + a3);
    v[q] = s - 2.f * a3;
    v[q + 1] = s - 2.f * a2;
    v[q + 2] = s - 2.f * a1;
    v[q + 3] = s - 2.f * a0;
  }
#pragma unroll
  for (int r = 0; r < 16; ++r) sm[t * 17 + r] = v[r];
  __syncwarp(half_mask);
#pragma unroll
  for (int r = 0; r < 16; ++r) v[r] = sm[r * 17 + t];
  __syncwarp(half_mask);
#pragma unroll
  for (int d0 = 0; d0 < 4; ++d0) {
    const float a0 = v[d0], a1 = v[d0 + 4], a2 = v[d0 + 8], a3 = v[d0 + 12];
    const float s = (a0 + a1) + (a2 + a3);
    v[d0] = s - 2.f * a3;
    v[d0 + 4] = s - 2.f * a2;
    v[d0 + 8] = s - 2.f * a1;
    v[d0 + 12] = s - 2.f * a0;
  }
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float a0 = v[q], a1 = v[q + 1], a2 = v[q + 2], a3 = v[q + 3];
    const float s = (a0 + a1) + (a2 + a3);
    v[q] = (s - 2.f * a3) * 0.0625f;
    v[q + 1] = (s - 2.f * a2) * 0.0625f;
    v[q + 2] = (s - 2.f * a1) * 0.0625f;
    v[q + 3] = (s - 2.f * a0) * 0.0625f;
  }
}

__device__ __forceinline__ void load_bf16_16(const __nv_bfloat16* p, float (&v)[16]) {
  const uint4 a = reinterpret_cast<const uint4*>(p)[0];
  const uint4 b = reinterpret_cast<const uint4*>(p)[1];
  const auto* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
  const auto* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fa = __bfloat1622float2(pa[i]);
    const float2 fb = __bfloat1622float2(pb[i]);
    v[2 * i] = fa.x;
    v[2 * i + 1] = fa.y;
    v[8 + 2 * i] = fb.x;
    v[8 + 2 * i + 1] = fb.y;
  }
}

__global__ void __launch_bounds__(k_warps * 32)
layernorm_mod_h256_quantize_4096_kernel(const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ scale_mod,
                                        std::int8_t* __restrict__ codes,
                                        float* __restrict__ row_scale,
                                        __nv_bfloat16* __restrict__ norm_out,
                                        float eps) {
  constexpr int cols = 4096;
  __shared__ float warp_sum[k_warps];
  __shared__ float warp_sq[k_warps];
  __shared__ float warp_peak[k_warps];
  __shared__ float scratch[k_half_warps * k_smem_stride];

  const int row = blockIdx.x;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub = lane >> 4;
  const int t = lane & 15;
  const int hw = warp * 2 + sub;
  const unsigned half_mask = (sub == 0) ? 0x0000ffffu : 0xffff0000u;
  const int col0 = hw * k_group + 16 * t;

  float v[16];
  load_bf16_16(x + std::size_t(row) * cols + col0, v);

  float sum = 0.f;
  float sq = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    sum += v[j];
    sq += v[j] * v[j];
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(k_all_lanes, sum, off);
    sq += __shfl_xor_sync(k_all_lanes, sq, off);
  }
  if (lane == 0) {
    warp_sum[warp] = sum;
    warp_sq[warp] = sq;
  }
  __syncthreads();

  float tot_sum = 0.f, tot_sq = 0.f;
#pragma unroll
  for (int w = 0; w < k_warps; ++w) {
    tot_sum += warp_sum[w];
    tot_sq += warp_sq[w];
  }
  const float mean = tot_sum * (1.f / float(cols));
  const float var = fmaxf(tot_sq * (1.f / float(cols)) - mean * mean, 0.f);
  const float inv_std = rsqrtf(var + eps);

  float s[16];
  load_bf16_16(scale_mod + col0, s);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    v[j] = (v[j] - mean) * inv_std * (1.f + s[j]);
  }
  if (norm_out != nullptr) {
    uint4 a, b;
    auto* pa = reinterpret_cast<__nv_bfloat162*>(&a);
    auto* pb = reinterpret_cast<__nv_bfloat162*>(&b);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      pa[i] = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
      pb[i] = __floats2bfloat162_rn(v[8 + 2 * i], v[8 + 2 * i + 1]);
    }
    auto* dst = reinterpret_cast<uint4*>(norm_out + std::size_t(row) * cols + col0);
    dst[0] = a;
    dst[1] = b;
  }

  float* sm = scratch + hw * k_smem_stride;
  rotate_group16(v, sm, t, half_mask);

  float peak = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) peak = fmaxf(peak, fabsf(v[j]));
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) peak = fmaxf(peak, __shfl_xor_sync(k_all_lanes, peak, off));
  if (lane == 0) warp_peak[warp] = peak;
  __syncthreads();

  float max_peak = 0.f;
#pragma unroll
  for (int w = 0; w < k_warps; ++w) max_peak = fmaxf(max_peak, warp_peak[w]);
  const float top = fmaxf(max_peak, 1e-30f);
  const float inv = 127.f / top;
  if (threadIdx.x == 0) row_scale[row] = top / 127.f;

  alignas(16) std::int8_t out[16];
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    out[j] = static_cast<std::int8_t>(fminf(127.f, fmaxf(-127.f, rintf(v[j] * inv))));
  }
  *reinterpret_cast<uint4*>(codes + std::size_t(row) * cols + col0) = *reinterpret_cast<const uint4*>(out);
}

__global__ void layernorm_mod_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                          const __nv_bfloat16* __restrict__ scale_mod,
                                          __nv_bfloat16* __restrict__ out,
                                          int cols, float eps) {
  __shared__ float warp_sum[8];
  __shared__ float warp_sq[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const __nv_bfloat16* x_row = x + std::size_t(row) * cols;
  __nv_bfloat16* o_row = out + std::size_t(row) * cols;

  float sum = 0.f, sq = 0.f;
  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = __bfloat162float(x_row[c]);
    sum += v;
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor_sync(k_all_lanes, sum, off);
    sq += __shfl_xor_sync(k_all_lanes, sq, off);
  }
  if (lane == 0) {
    warp_sum[warp] = sum;
    warp_sq[warp] = sq;
  }
  __syncthreads();
  float tot_sum = 0.f, tot_sq = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    tot_sum += warp_sum[w];
    tot_sq += warp_sq[w];
  }
  const float mean = tot_sum / float(cols);
  const float var = fmaxf(tot_sq / float(cols) - mean * mean, 0.f);
  const float inv_std = rsqrtf(var + eps);

  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = __bfloat162float(x_row[c]);
    const float s = __bfloat162float(scale_mod[c]);
    o_row[c] = __float2bfloat16_rn((v - mean) * inv_std * (1.f + s));
  }
}

__global__ void zero_centered_rmsnorm_bf16_kernel(const __nv_bfloat16* __restrict__ x,
                                                  const __nv_bfloat16* __restrict__ w,
                                                  __nv_bfloat16* __restrict__ out,
                                                  int cols, float eps) {
  __shared__ float warp_sq[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const __nv_bfloat16* x_row = x + std::size_t(row) * cols;
  __nv_bfloat16* o_row = out + std::size_t(row) * cols;

  float sq = 0.f;
  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = __bfloat162float(x_row[c]);
    sq += v * v;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(k_all_lanes, sq, off);
  if (lane == 0) warp_sq[warp] = sq;
  __syncthreads();
  float tot_sq = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) tot_sq += warp_sq[w];
  const float inv = rsqrtf(tot_sq / float(cols) + eps);

  for (int c = tid; c < cols; c += blockDim.x) {
    const float v = __bfloat162float(x_row[c]);
    const float wf = __bfloat162float(w[c]) + 1.f;
    o_row[c] = __float2bfloat16_rn(v * inv * wf);
  }
}

__global__ void gelu_tanh_inplace_kernel(__nv_bfloat16* x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = __bfloat162float(x[i]);
  constexpr float k_sqrt_2_over_pi = 0.7978845608028654f;
  const float inner = k_sqrt_2_over_pi * (v + 0.044715f * v * v * v);
  x[i] = __float2bfloat16_rn(0.5f * v * (1.f + tanhf(inner)));
}

__global__ void silu_inplace_kernel(__nv_bfloat16* x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float v = __bfloat162float(x[i]);
  x[i] = __float2bfloat16_rn(v / (1.f + expf(-v)));
}

__global__ void tanh_inplace_kernel(__nv_bfloat16* x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  x[i] = __float2bfloat16_rn(tanhf(__bfloat162float(x[i])));
}

__global__ void swiglu_split_kernel(const __nv_bfloat16* __restrict__ in, __nv_bfloat16* __restrict__ out,
                                    int rows, int hidden) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * hidden;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / hidden);
  const int c = static_cast<int>(idx - std::size_t(r) * hidden);
  const std::size_t base = std::size_t(r) * (2 * hidden);
  const float g = __bfloat162float(in[base + c]);
  const float u = __bfloat162float(in[base + hidden + c]);
  out[idx] = __float2bfloat16_rn((g / (1.f + expf(-g))) * u);
}

__global__ void residual_gate_add_kernel(__nv_bfloat16* __restrict__ h, const __nv_bfloat16* __restrict__ y,
                                         const __nv_bfloat16* __restrict__ gate, int rows, int cols) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(rows) * cols;
  if (idx >= total) return;
  const int c = static_cast<int>(idx % cols);
  const float hv = __bfloat162float(h[idx]);
  const float yv = __bfloat162float(y[idx]);
  const float gv = __bfloat162float(gate[c]);
  h[idx] = __float2bfloat16_rn(hv + gv * yv);
}

// One warp per (row, head) for D=128. Processes Q, K, and optional planar kv_cache write.
__global__ void qk_rmsnorm_rope_cache_128_kernel(__nv_bfloat16* __restrict__ q,
                                                 __nv_bfloat16* __restrict__ k,
                                                 const __nv_bfloat16* __restrict__ v,
                                                 const __nv_bfloat16* __restrict__ norm_q,
                                                 const __nv_bfloat16* __restrict__ norm_k,
                                                 const float2* __restrict__ rope_cos_sin,
                                                 int rows, int heads, float eps,
                                                 __nv_bfloat16* __restrict__ kv_cache,
                                                 int cache_cap, int cache_row_offset) {
  constexpr int D = 128;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x;
  const int h = blockIdx.y * 8 + warp;
  if (r >= rows || h >= heads) return;

  const std::size_t offset = (std::size_t(r) * heads + h) * D;
  const float2* row_rope = rope_cos_sin + std::size_t(r) * 64;

  auto process_qk = [&](__nv_bfloat16* ptr, const __nv_bfloat16* nw, __nv_bfloat16* cache_dst) {
    const uint2 raw = reinterpret_cast<const uint2*>(ptr)[lane];
    const auto* v2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(v2[0]);
    const float2 f1 = __bfloat1622float2(v2[1]);
    float ss = f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(k_all_lanes, ss, off);
    const float inv = rsqrtf(ss * (1.f / 128.f) + eps);

    const uint2 wraw = reinterpret_cast<const uint2*>(nw)[lane];
    const auto* w2 = reinterpret_cast<const __nv_bfloat162*>(&wraw);
    const float2 wf0 = __bfloat1622float2(w2[0]);
    const float2 wf1 = __bfloat1622float2(w2[1]);

    // Adjacent pairs: (4*lane, 4*lane+1) = pair 2*lane; (4*lane+2, 4*lane+3) = pair 2*lane+1.
    const float x0 = f0.x * inv * wf0.x;
    const float x1 = f0.y * inv * wf0.y;
    const float x2 = f1.x * inv * wf1.x;
    const float x3 = f1.y * inv * wf1.y;

    const float2 cs0 = row_rope[2 * lane];
    const float2 cs1 = row_rope[2 * lane + 1];

    uint2 out_raw;
    auto* o2 = reinterpret_cast<__nv_bfloat162*>(&out_raw);
    o2[0] = __floats2bfloat162_rn(x0 * cs0.x - x1 * cs0.y, x0 * cs0.y + x1 * cs0.x);
    o2[1] = __floats2bfloat162_rn(x2 * cs1.x - x3 * cs1.y, x2 * cs1.y + x3 * cs1.x);
    reinterpret_cast<uint2*>(ptr)[lane] = out_raw;
    if (cache_dst != nullptr) reinterpret_cast<uint2*>(cache_dst)[lane] = out_raw;
  };

  __nv_bfloat16* k_cache_dst = nullptr;
  __nv_bfloat16* v_cache_dst = nullptr;
  if (kv_cache != nullptr) {
    const int cr = cache_row_offset + r;
    k_cache_dst = kv_cache + (std::size_t(h) * cache_cap + cr) * D;
    v_cache_dst = kv_cache + (std::size_t(heads + h) * cache_cap + cr) * D;
  }

  process_qk(q + offset, norm_q, nullptr);
  process_qk(k + offset, norm_k, k_cache_dst);
  if (v_cache_dst != nullptr) {
    reinterpret_cast<uint2*>(v_cache_dst)[lane] = reinterpret_cast<const uint2*>(v + offset)[lane];
  }
}

__global__ void nchw_to_nhwc_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                    int C, int HW) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(C) * HW;
  if (idx >= total) return;
  const int p = static_cast<int>(idx / C);
  const int c = static_cast<int>(idx - std::size_t(p) * C);
  dst[idx] = src[std::size_t(c) * HW + p];
}

__global__ void nhwc_to_nchw_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                    int C, int HW) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(C) * HW;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / HW);
  const int p = static_cast<int>(idx - std::size_t(c) * HW);
  dst[idx] = src[std::size_t(p) * C + c];
}

__global__ void euler_step_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ v,
                                  float dt, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + dt * __bfloat162float(v[i]));
}

__global__ void cfg_combine_kernel(const __nv_bfloat16* __restrict__ uncond,
                                   const __nv_bfloat16* cond,
                                   __nv_bfloat16* out,
                                   float cfg_scale, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float u = __bfloat162float(uncond[i]);
  const float c = __bfloat162float(cond[i]);
  out[i] = __float2bfloat16_rn(u + cfg_scale * (c - u));
}

__global__ void cap_inputs_kernel(CapBuffers b, cap::Step step, const float* __restrict__ eps) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= b.count) return;
  if (step.first) b.state[i] = step.initial(b.anchor[i], eps[i]);
  const float ref = step.reference(b.src[i], b.anchor[i], eps[i]);
  if (b.ref) b.ref[i] = __float2bfloat16_rn(ref);
  b.target[i] = __float2bfloat16_rn(step.target(b.state[i], ref, b.anchor[i]));
}

__global__ void cap_velocity_kernel(const __nv_bfloat16* __restrict__ cond,
                                    const __nv_bfloat16* __restrict__ uncond,
                                    float cfg, float* __restrict__ velocity, int count) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float u = cfg == 1.f ? 0.f : __bfloat162float(uncond[i]);
  velocity[i] = cap::guide(__bfloat162float(cond[i]), u, cfg);
}

__global__ void cap_update_kernel(CapBuffers b, cap::Step step, const float* __restrict__ eps) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= b.count) return;
  const int p = i % b.hw;
  b.state[i] = step.advance(b.state[i], b.src[i], eps[i], b.mask[p], b.lambda ? b.lambda[p] : 0.f,
                            b.v_src ? b.v_src[i] : 0.f, b.v_tar[i]);
}

__global__ void pack_kv_prefix_128_kernel(const __nv_bfloat16* __restrict__ k,
                                          const __nv_bfloat16* __restrict__ v,
                                          __nv_bfloat16* __restrict__ dst_planar,
                                          int prefix_rows, int heads) {
  constexpr int D = 128;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x;
  const int h = blockIdx.y * 8 + warp;
  if (r >= prefix_rows || h >= heads) return;
  const std::size_t src_off = (std::size_t(r) * heads + h) * D;
  const std::size_t k_dst = (std::size_t(h) * prefix_rows + r) * D;
  const std::size_t v_dst = (std::size_t(heads + h) * prefix_rows + r) * D;
  reinterpret_cast<uint2*>(dst_planar + k_dst)[lane] = reinterpret_cast<const uint2*>(k + src_off)[lane];
  reinterpret_cast<uint2*>(dst_planar + v_dst)[lane] = reinterpret_cast<const uint2*>(v + src_off)[lane];
}

}  // namespace

linear::Coded layernorm_mod_h256_quantize(const __nv_bfloat16* x, const __nv_bfloat16* scale,
                                          int rows, int cols, float eps, void* memory, cudaStream_t stream,
                                          __nv_bfloat16* norm_out) {
  if (cols != 4096) {
    throw std::invalid_argument("qwen21_dit layernorm_mod_h256_quantize: expected cols=4096, got " +
                                std::to_string(cols));
  }
  auto out = linear::int8::coded_at(memory, rows, cols);
  if (rows > 0) {
    layernorm_mod_h256_quantize_4096_kernel<<<rows, k_warps * 32, 0, stream>>>(
        x, scale, out.codes, out.scale, norm_out, eps);
    CUDA_CHECK(cudaGetLastError());
  }
  return out.view();
}

void layernorm_mod_bf16(const __nv_bfloat16* x, const __nv_bfloat16* scale, __nv_bfloat16* out,
                        int rows, int cols, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  layernorm_mod_bf16_kernel<<<rows, 256, 0, stream>>>(x, scale, out, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void zero_centered_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                                int rows, int cols, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  zero_centered_rmsnorm_bf16_kernel<<<rows, 256, 0, stream>>>(x, weight, out, cols, eps);
  CUDA_CHECK(cudaGetLastError());
}

void gelu_tanh_inplace_bf16(__nv_bfloat16* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  gelu_tanh_inplace_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void silu_inplace_bf16(__nv_bfloat16* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  silu_inplace_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void tanh_inplace_bf16(__nv_bfloat16* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  tanh_inplace_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

void swiglu_split_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int rows, int hidden, cudaStream_t stream) {
  const std::size_t total = std::size_t(rows) * hidden;
  if (total == 0) return;
  swiglu_split_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(in, out, rows, hidden);
  CUDA_CHECK(cudaGetLastError());
}

void residual_gate_add_bf16(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* gate,
                            int rows, int cols, cudaStream_t stream) {
  const std::size_t total = std::size_t(rows) * cols;
  if (total == 0) return;
  residual_gate_add_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(h, y, gate, rows, cols);
  CUDA_CHECK(cudaGetLastError());
}

void qk_rmsnorm_rope_cache_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* v,
                                const __nv_bfloat16* norm_q, const __nv_bfloat16* norm_k,
                                const float2* rope_cos_sin, int rows, int heads, float eps,
                                __nv_bfloat16* kv_cache, int cache_cap, int cache_row_offset,
                                cudaStream_t stream) {
  if (rows <= 0) return;
  const dim3 grid(rows, div_up(heads, 8));
  qk_rmsnorm_rope_cache_128_kernel<<<grid, 256, 0, stream>>>(
      q, k, v, norm_q, norm_k, rope_cos_sin, rows, heads, eps, kv_cache, cache_cap, cache_row_offset);
  CUDA_CHECK(cudaGetLastError());
}

void nchw_to_nhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int C, int HW, cudaStream_t stream) {
  const std::size_t total = std::size_t(C) * HW;
  if (total == 0) return;
  nchw_to_nhwc_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(src, dst, C, HW);
  CUDA_CHECK(cudaGetLastError());
}

void nhwc_to_nchw_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int C, int HW, cudaStream_t stream) {
  const std::size_t total = std::size_t(C) * HW;
  if (total == 0) return;
  nhwc_to_nchw_kernel<<<blocks_for(total, 256), 256, 0, stream>>>(src, dst, C, HW);
  CUDA_CHECK(cudaGetLastError());
}

void euler_step_bf16(__nv_bfloat16* x, const __nv_bfloat16* v, float dt, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  euler_step_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(x, v, dt, n);
  CUDA_CHECK(cudaGetLastError());
}

void cfg_combine_bf16(const __nv_bfloat16* uncond, const __nv_bfloat16* cond, __nv_bfloat16* out,
                      float cfg_scale, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  cfg_combine_kernel<<<blocks_for(n, 256), 256, 0, stream>>>(uncond, cond, out, cfg_scale, n);
  CUDA_CHECK(cudaGetLastError());
}

void cap_inputs(CapBuffers b, cap::Step step, const float* eps, cudaStream_t stream) {
  cap_inputs_kernel<<<blocks_for(b.count, 256), 256, 0, stream>>>(b, step, eps);
  CUDA_CHECK(cudaGetLastError());
}

void cap_velocity(const CapBuffers& b, float cfg, float* velocity, cudaStream_t stream) {
  if (cfg != 1.f && !b.uncond) throw std::invalid_argument("cap_ti2i: missing unconditional velocity");
  cap_velocity_kernel<<<blocks_for(b.count, 256), 256, 0, stream>>>(b.cond, b.uncond, cfg, velocity, b.count);
  CUDA_CHECK(cudaGetLastError());
}

void cap_update(CapBuffers b, cap::Step step, const float* eps, cudaStream_t stream) {
  cap_update_kernel<<<blocks_for(b.count, 256), 256, 0, stream>>>(b, step, eps);
  CUDA_CHECK(cudaGetLastError());
}

void pack_kv_prefix_bf16(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* dst_planar,
                         int prefix_rows, int heads, cudaStream_t stream) {
  if (prefix_rows <= 0) return;
  const dim3 grid(prefix_rows, div_up(heads, 8));
  pack_kv_prefix_128_kernel<<<grid, 256, 0, stream>>>(k, v, dst_planar, prefix_rows, heads);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::qwen21_dit::ops
