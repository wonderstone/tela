#pragma once

#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace h3::ltx23::ops {

enum class WeightFormat : std::uint8_t {
  bf16,
  f8_e4m3,
  gguf_q8_0,
  gguf_q4_k,
  gguf_q5_k,
  gguf_q6_k,
  i8_convrot,
};

struct LinearWeight {
  const void* data = nullptr;              // Device pointer in weight's native format
  const __nv_bfloat16* bias = nullptr;     // Optional device bias [rows]
  WeightFormat format = WeightFormat::bf16;
  float weight_scale = 1.0f;               // Used for f8_e4m3
  int rows = 0;
  int cols = 0;
  linear::Weight i8_w{};                   // Used when format == i8_convrot

  std::size_t raw_bytes() const noexcept;
};

struct LoraDelta {
  const __nv_bfloat16* a = nullptr;  // Device [rank, in_cols]
  const __nv_bfloat16* b = nullptr;  // Device [out_rows, rank]
  int rank = 0;
  int rows = 0;
  int cols = 0;
  float scale = 1.0f;  // strength * alpha / rank
};

// Dequantizes quantized weights directly into a reusable BF16 scratch buffer [rows, cols].
void dequantize_weight_to_bf16(const LinearWeight& w, __nv_bfloat16* out_bf16, cudaStream_t stream);

// Computes y[m, rows] = x[m, cols] @ W^T (+ bias) + sum_i scale_i * (x @ A_i^T @ B_i^T).
// `w_scratch_bf16` must hold >= rows * cols BF16 when w.format != bf16 && w.format != i8_convrot.
// `lora_scratch` must hold >= m * max_rank BF16 when loras is non-empty.
void run_linear(const __nv_bfloat16* x_bf16, int m, const LinearWeight& w, __nv_bfloat16* y_bf16,
                __nv_bfloat16* w_scratch_bf16, std::span<const LoraDelta> loras, __nv_bfloat16* lora_scratch,
                void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream,
                float* f32_out_scratch = nullptr, std::size_t f32_out_elems = 0,
                float* lora_f32_scratch = nullptr, std::size_t lora_f32_elems = 0,
                void* act_i8_scratch = nullptr, std::size_t act_i8_scratch_bytes = 0);

// RMSNorm variants over contiguous rows [rows, dim].
void rms_norm_bf16(const __nv_bfloat16* x, int rows, int dim, float eps, const __nv_bfloat16* weight,
                   bool add_one, __nv_bfloat16* out, cudaStream_t stream);

// Computes out = rms_norm(x) * (1 + scale) + shift. If single_mod_row, shift/scale have shape [1, dim].
void rms_adaln_bf16(const __nv_bfloat16* x, const __nv_bfloat16* shift, const __nv_bfloat16* scale, int rows, int dim,
                    float eps, int mod_rows, int patches_per_frame, __nv_bfloat16* out, cudaStream_t stream);

// Elementwise modulation without internal normalization: out = x * (1 + scale) + shift.
void apply_shift_scale_bf16(const __nv_bfloat16* x, const __nv_bfloat16* shift, const __nv_bfloat16* scale, int rows,
                            int dim, int mod_rows, __nv_bfloat16* out, cudaStream_t stream);

// Computes x += y * gate; supports gate shape [1, dim], [frames, dim], or [rows, dim].
void residual_gate_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* gate, int rows, int dim,
                            int mod_rows, int patches_per_frame, cudaStream_t stream);

void residual_add_bf16(__nv_bfloat16* x, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream);

// Weightless LayerNorm along last dim [rows, dim].
void layer_norm_noaffine_bf16(const __nv_bfloat16* x, int rows, int dim, float eps, __nv_bfloat16* out,
                              cudaStream_t stream);

void silu_inplace_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void gelu_tanh_inplace_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void swiglu_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                     cudaStream_t stream);
void geglu_tanh_mul_bf16(const __nv_bfloat16* gate, const __nv_bfloat16* up, __nv_bfloat16* out, std::size_t count,
                         cudaStream_t stream);

// Per-head sigmoid gate: out[t, h, d] *= 2.0f * sigmoid(gate_logits[t, h]).
void apply_head_gates_bf16(__nv_bfloat16* attn_out, const __nv_bfloat16* gate_logits, int tokens, int heads,
                           int head_dim, cudaStream_t stream);

// Extracts modulation chunk from AdaLN output table + embedded bias:
// mod[token, out_param, c] = table[param_begin + out_param, c] + ts[token, total_params, c]
void gather_adaln_params_bf16(const float* table_f32, int table_rows, const __nv_bfloat16* ts_bf16, int ts_rows,
                              int total_params, int param_begin, int param_count, int dim,
                              __nv_bfloat16* out_bf16, cudaStream_t stream);

// Double-precision frequency grids & split/interleaved RoPE builders (executed on CPU, uploaded to GPU).
struct RopeTables {
  std::vector<__nv_bfloat16> cos_half;  // [tokens, half_dim]
  std::vector<__nv_bfloat16> sin_half;  // [tokens, half_dim]
  int tokens = 0;
  int half_dim = 0;
};

// 1D RoPE for Gemma-3 (inv_freq = 1 / (scale * theta^(2i / head_dim))).
RopeTables build_llama_rope_1d(int tokens, int head_dim, double theta, double scale);

// LTX-2.3 DiT / Connector exact float64 positional RoPE with center coordinates and leading padding.
// coords_start/end: flattened [n_dims, tokens] in double. `theta` default 10000, `max_pos` length n_dims.
RopeTables build_ltx_rope(int n_dims, int tokens, const double* coords_start, const double* coords_end,
                          const double* max_pos, int inner_dim, double theta, bool split_mode,
                          bool exp2_spacing = false);

// Applies split-half RoPE: x [tokens, heads * head_dim], cos/sin [tokens, head_dim/2] OR [tokens, heads * head_dim/2].
void apply_rope_bf16(__nv_bfloat16* x, const __nv_bfloat16* cos_tbl, const __nv_bfloat16* sin_tbl, int tokens,
                     int heads, int head_dim, bool tbl_has_heads, bool split_mode, cudaStream_t stream);

struct GuideAttnBias {
  int guide_start = 0;
  int tracked_count = 0;
  const float* log_weights = nullptr;  // Device [tracked_count], negative/zero additive log(strength) bias
};

struct AttentionArgs {
  const __nv_bfloat16* q = nullptr;  // [q_rows, q_heads * head_dim]
  const __nv_bfloat16* k = nullptr;  // [kv_rows, kv_heads * head_dim]
  const __nv_bfloat16* v = nullptr;  // [kv_rows, kv_heads * head_dim]
  __nv_bfloat16* out = nullptr;      // [q_rows, q_heads * head_dim]
  int q_rows = 0;
  int kv_rows = 0;
  int q_heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  bool causal = false;
  int sliding_window = 0;                     // >0 masks k <= q - sliding_window
  const std::int32_t* key_mask = nullptr;     // Optional device [kv_rows] (0 -> -inf)
  GuideAttnBias guide{};                      // Optional symmetric guide strength attenuation bias
  void* scratch = nullptr;                    // Required workspace >= attention_scratch_bytes(...)
  std::size_t scratch_bytes = 0;
  void* blas_ws = nullptr;
  std::size_t blas_ws_bytes = 0;
};

std::size_t attention_scratch_bytes(int q_rows, int kv_rows, int q_heads, int head_dim);
void run_attention_bf16(const AttentionArgs& args, cudaStream_t stream);

// Utilities for FP32 <-> BF16 and Flow Matching Euler updates.
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);
void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);
void scale_inplace_bf16(__nv_bfloat16* x, float scale, std::size_t n, cudaStream_t stream);
void fill_i32(std::int32_t* dst, std::int32_t value, std::size_t n, cudaStream_t stream);
void sinusoidal_t_emb_f32(float t_scaled, int dim, __nv_bfloat16* dst_bf16, cudaStream_t stream);
void sinusoidal_t_emb_batch_bf16(const float* timesteps_scaled, int count, int dim, __nv_bfloat16* out_bf16,
                                 cudaStream_t stream);

// Packs stacked Gemma-3 layers [num_layers, seq_len, dim] by taking the rightmost `valid_len` tokens,
// applying per-(token, layer) RMSNorm, scaling by `out_scale`, and flattening into [valid_len, num_layers * dim].
void pack_per_token_rms_bf16(const __nv_bfloat16* layers_ptd, int num_layers, int seq_len, int valid_len, int dim,
                               float eps, float out_scale, bool dim_then_layer, __nv_bfloat16* out_bf16,
                               cudaStream_t stream);

// Writes `valid_tokens` [valid_len, dim] into [0..valid_len) and tiles `registers` [num_registers, dim]
// into [valid_len..padded_len) for Embeddings1DConnector.
void tile_registers_bf16(const __nv_bfloat16* valid_tokens, int valid_len, const __nv_bfloat16* registers,
                         int num_registers, int padded_len, int dim, __nv_bfloat16* out_bf16, cudaStream_t stream);

// Flow-matching denoised combine & Euler step on FP32 latents:
// pred_x0 = x - sigma * v; combines CFG/STG/Modality deltas; steps x += ((x - denoised) / sigma) * (sigma_next - sigma)
void euler_cfg_step_f32(float* x, const float* x0_uncond, const float* x0_cond, float cfg_scale,
                        const float* x0_stg, float stg_scale, const float* x0_mod, float mod_scale,
                        float sigma, float sigma_next, const float* denoise_mask, std::size_t n,
                        cudaStream_t stream);

}  // namespace h3::ltx23::ops
