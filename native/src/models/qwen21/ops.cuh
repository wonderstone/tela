#pragma once

#include "kernels/linear/linear.h"
#include "models/qwen21/cap_step.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::qwen21_dit::ops {

// Fused LayerNorm(affine=False, eps) * (1 + scale) + ConvRot-256 (H_4^{\otimes 4}) + per-row INT8 quantize.
// Supports cols == 4096 (16 groups of 256). Output written into int8::CodedBuf layout at `memory`.
linear::Coded layernorm_mod_h256_quantize(const __nv_bfloat16* x, const __nv_bfloat16* scale,
                                          int rows, int cols, float eps, void* memory, cudaStream_t stream,
                                          __nv_bfloat16* norm_out = nullptr);

// Fused LayerNorm(affine=False, eps) * (1 + scale) -> BF16 (for turbo_bf16 and norm_out).
void layernorm_mod_bf16(const __nv_bfloat16* x, const __nv_bfloat16* scale, __nv_bfloat16* out,
                        int rows, int cols, float eps, cudaStream_t stream);

// Zero-centered RMSNorm: w_eff = fp32(w) + 1.0f, rms_norm(fp32(x)) * w_eff -> BF16.
void zero_centered_rmsnorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                                int rows, int cols, float eps, cudaStream_t stream);

void gelu_tanh_inplace_bf16(__nv_bfloat16* x, std::size_t n, cudaStream_t stream);
void silu_inplace_bf16(__nv_bfloat16* x, std::size_t n, cudaStream_t stream);
void tanh_inplace_bf16(__nv_bfloat16* x, std::size_t n, cudaStream_t stream);

// Split-half SwiGLU for BF16 gate_up output: in [rows, 2 * hidden] -> out [rows, hidden] = silu(in[:, :h]) * in[:, h:].
void swiglu_split_bf16(const __nv_bfloat16* in, __nv_bfloat16* out, int rows, int hidden, cudaStream_t stream);

// h[r, c] += gate[c] * y[r, c] in fp32 -> BF16.
void residual_gate_add_bf16(__nv_bfloat16* h, const __nv_bfloat16* y, const __nv_bfloat16* gate,
                            int rows, int cols, cudaStream_t stream);

// Fused per-head RMSNorm (head_dim=128) + adjacent-pair 3D RoPE on Q and K in-place,
// and optionally scatter rotated K and raw V into planar kv_cache [2, heads, cache_cap, 128] at [row_offset..row_offset+rows).
// rope_cos_sin: float2[rows * 64] where entry j holds (cos, sin) for pair (2j, 2j+1).
void qk_rmsnorm_rope_cache_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* v,
                                const __nv_bfloat16* norm_q, const __nv_bfloat16* norm_k,
                                const float2* rope_cos_sin, int rows, int heads, float eps,
                                __nv_bfloat16* kv_cache, int cache_cap, int cache_row_offset,
                                cudaStream_t stream);

// Latent layout conversions: [C, H, W] <-> [H*W, C] (C = 64).
void nchw_to_nhwc_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int C, int HW, cudaStream_t stream);
void nhwc_to_nchw_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, int C, int HW, cudaStream_t stream);

// Flow-matching Euler step: x[i] += dt * v[i] (both in fp32 -> bf16).
void euler_step_bf16(__nv_bfloat16* x, const __nv_bfloat16* v, float dt, std::size_t n, cudaStream_t stream);

// CFG combine: out[i] = uncond[i] + cfg * (cond[i] - uncond[i]).
void cfg_combine_bf16(const __nv_bfloat16* uncond, const __nv_bfloat16* cond, __nv_bfloat16* out,
                      float cfg_scale, std::size_t n, cudaStream_t stream);

struct CapBuffers {
  int hw, count;
  float *src, *anchor, *mask, *lambda, *state, *v_src, *v_tar;
  __nv_bfloat16 *ref, *target, *cond, *uncond;
};

void cap_inputs(CapBuffers b, cap::Step step, const float* eps, cudaStream_t stream);
void cap_velocity(const CapBuffers& b, float cfg, float* velocity, cudaStream_t stream);
void cap_update(CapBuffers b, cap::Step step, const float* eps, cudaStream_t stream);

// Pack first `prefix_rows` rows of K [total_rows, heads*128] and V [total_rows, heads*128]
// into planar [2, heads, prefix_rows, 128] for flash::attend prefix input.
void pack_kv_prefix_bf16(const __nv_bfloat16* k, const __nv_bfloat16* v, __nv_bfloat16* dst_planar,
                         int prefix_rows, int heads, cudaStream_t stream);

}  // namespace h3::qwen21_dit::ops
