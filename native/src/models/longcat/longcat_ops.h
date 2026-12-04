#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::longcat {

// Dequantize plain per-channel symmetric INT8 weight [rows, cols] with scale [rows] (or [rows, 1]) into FP32 [rows, cols].
void dequant_i8_per_channel_to_f32(const std::int8_t* w_i8, const float* w_scale, float* out_f32,
                                   int rows, int cols, cudaStream_t stream);

// Elementwise FP32 -> BF16 and BF16 -> FP32 conversions.
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);
void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);

// SiLU activation: dst[i] = src[i] / (1 + exp(-src[i])). Works in-place (dst == src).
void silu_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);
void silu_f32(const float* src, float* dst, std::size_t n, cudaStream_t stream);

// GELU(approximate="tanh") in BF16. Works in-place.
void gelu_tanh_bf16(const __nv_bfloat16* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);

// SwiGLU from separate gate & up buffers: out = silu(gate) * up.
void swiglu_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out,
                 std::size_t n, cudaStream_t stream);

// LayerNorm(eps=1e-6) in FP32 accum, optional affine weight/bias (pass nullptr for elementwise_affine=False).
void layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                    __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream);

// Per-frame AdaLN modulation:
// x: [T_lat * HW, dim], mod: [T_lat, mod_stride] where shift = mod[t, shift_off..], scale = mod[t, scale_off..]
// out[t*HW + s, d] = LN_affine_false(x[t*HW + s], eps)[d] * (1 + scale[t, d]) + shift[t, d]
// Note: mod is BF16 or FP32 (we store mod in FP32 for exact modulate_fp32 fidelity).
void adaln_mod_bf16(const __nv_bfloat16* x, const float* mod, int mod_stride, int shift_off, int scale_off,
                    __nv_bfloat16* out, int T_lat, int HW, int dim, float eps, cudaStream_t stream);

// Per-frame gated residual add:
// x[t*HW + s, d] += gate[t, gate_off + d] * y[t*HW + s, d]
void gated_residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const float* mod,
                             int mod_stride, int gate_off, int T_lat, int HW, int dim, cudaStream_t stream);

// Plain residual add: x[i] += y[i]
void residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, std::size_t n, cudaStream_t stream);

// Add bias [cols] to each row of [rows, cols] in-place.
void add_bias_bf16(__nv_bfloat16* y, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream);

// RMSNorm_FP32 per head [rows, heads, head_dim] with weight [head_dim], in-place on strided layout.
// row_stride = total BF16 elements per row (e.g. 3*4096 for QKV, or 4096 for Q, or 8192 for KV).
void rms_norm_heads_bf16(__nv_bfloat16* x, const __nv_bfloat16* weight, int rows, int heads, int head_dim,
                         long long row_stride, float eps, cudaStream_t stream);

// LongCat 3D interleaved axial RoPE (dim_t=44, dim_h=42, dim_w=42 for head_dim=128) in-place on Q and K.
// rope_cos_sin: [rows, head_dim/2] float2 where .x = cos, .y = sin for each adjacent pair (2i, 2i+1).
void apply_rope_3d_interleaved_bf16(__nv_bfloat16* q, __nv_bfloat16* k, const float2* rope_cos_sin,
                                    int rows, int heads, int head_dim, long long row_stride, cudaStream_t stream);

// Patchify [C=16, T, H, W] (FP32 or BF16) into [T * (H/2) * (W/2), 64] BF16 matching Conv3d(16, 4096, k=(1,2,2), s=(1,2,2))
// where inner 64 order is [c in 0..15, ph in 0..1, pw in 0..1].
void patchify_3d_f32_to_bf16(const float* latents_cthw, __nv_bfloat16* patches_n64,
                             int C, int T, int H, int W, cudaStream_t stream);

// Unpatchify [T * (H/2) * (W/2), 64] BF16 into [C=16, T, H, W] FP32
// matching LongCat: "B (N_t N_h N_w) (T_p H_p W_p C_out) -> B C_out (N_t T_p) (N_h H_p) (N_w W_p)"
// where inner 64 order is [ph in 0..1, pw in 0..1, c in 0..15].
void unpatchify_3d_bf16_to_f32(const __nv_bfloat16* patches_n64, float* out_cthw,
                               int C, int T, int H, int W, cudaStream_t stream);

// Slice audio embeddings [T_vid, 5, 5, 1280] BF16 into:
// - frame0_in: [1, 32000] BF16 (from frame 0: 5*5*1280)
// - vf_in:     [T_lat - 1, 51200] BF16 (for each latent frame i=0..T_lat-2, 4 video frames [1+4i..4+4i] -> 8 windows * 5 * 1280)
void slice_audio_windows_bf16(const __nv_bfloat16* audio_embs, __nv_bfloat16* frame0_in, __nv_bfloat16* vf_in,
                              int T_vid, int T_lat, cudaStream_t stream);

// FlowMatch Euler step on FP32 latents [C, T, H, W]:
// For t >= num_cond_latents: latents[c, t, h, w] += (sigma_next - sigma) * v_pred[c, t, h, w]
// Cond frames [0..num_cond_latents-1] are untouched!
void euler_step_latents_f32(float* latents, const float* v_pred, float dt,
                            int C, int T, int H, int W, int num_cond_latents, cudaStream_t stream);

// Zero out text embeddings where text_mask[i] == 0 (for text_tokens_zero_pad=true).
void zero_masked_rows_bf16(__nv_bfloat16* x, const std::int32_t* mask, int rows, int dim, cudaStream_t stream);

}  // namespace h3::longcat
