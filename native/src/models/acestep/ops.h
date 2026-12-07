#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::acestep::ops {

inline constexpr int k_gqa_splits = 8;

void bf16_gemv(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias,
               const __nv_bfloat16* residual, __nv_bfloat16* y, int n, int k, cudaStream_t stream);

void bf16_gemv_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias,
                   float* y, int n, int k, cudaStream_t stream);

void bf16_gemv2_f32(const __nv_bfloat16* w, const __nv_bfloat16* x0, const __nv_bfloat16* x1,
                    float* y0, float* y1, int n, int k, cudaStream_t stream);

void bf16_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                   int rows, int dim, float eps, cudaStream_t stream);

void bf16_add_rms_norm(__nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* weight,
                       __nv_bfloat16* norm_out, int rows, int dim, float eps, cudaStream_t stream);

void bf16_add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t n, cudaStream_t stream);

void bf16_swiglu(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int inter_dim, cudaStream_t stream);

void bf16_embed_lookup(const __nv_bfloat16* table, const std::int32_t* ids, int rows, int dim,
                       __nv_bfloat16* out, cudaStream_t stream);

void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);

void bf16_build_rope_table(float2* out_cos_sin, int max_seq, int half_dim, double theta, cudaStream_t stream);

void qk_norm_rope_kv_write(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                            const float2* rope_table, int pos_offset, int rows,
                            int q_heads, int kv_heads, int head_dim, float eps,
                            __nv_bfloat16* q_out, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                            int max_seq, cudaStream_t stream);

void gqa_decode_attn(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                     int pos, int max_seq, int q_heads, int kv_heads, int head_dim,
                     float* partial_ml, float* partial_o, __nv_bfloat16* out, cudaStream_t stream);

// DiT & Condition Encoder kernels
void bf16_add_bias_inplace(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int dim, cudaStream_t stream);
void bf16_silu_inplace(__nv_bfloat16* x, std::size_t n, cudaStream_t stream);

void dit_timestep_embed(float t_scalar, float scale, int batch, __nv_bfloat16* out_sinusoid, int in_channels,
                        cudaStream_t stream);

void dit_scale_shift_table_add(const __nv_bfloat16* table, const __nv_bfloat16* mod, __nv_bfloat16* out,
                               int batch, int chunks, int dim, int mod_stride_chunks, cudaStream_t stream);

void dit_adaln_norm(const __nv_bfloat16* x, const __nv_bfloat16* norm_w, const __nv_bfloat16* shift,
                    const __nv_bfloat16* scale, __nv_bfloat16* out, int batch, int rows, int dim, float eps,
                    cudaStream_t stream);

void dit_gated_res_add(__nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* gate,
                       int batch, int rows, int dim, cudaStream_t stream);

void dit_concat_pad_pack(const __nv_bfloat16* ctx128, const __nv_bfloat16* xt64, __nv_bfloat16* packed_384,
                         int batch, int T, int T_pad, cudaStream_t stream);

void bf16_qk_norm_rope(__nv_bfloat16* q, __nv_bfloat16* k, const __nv_bfloat16* q_norm_w,
                       const __nv_bfloat16* k_norm_w, const float2* rope_table,
                       int seq_len, int batch, int q_heads, int kv_heads, int head_dim, float eps,
                       bool apply_rope, cudaStream_t stream);

void bf16_sliding_window_attn(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                              __nv_bfloat16* out, int batch, int seq_len, int q_heads, int kv_heads,
                              int head_dim, int window, cudaStream_t stream);

void bf16_batched_bidir_attn(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                             __nv_bfloat16* out, int batch, int seq_len, int q_heads, int kv_heads,
                             int head_dim, cudaStream_t stream);

void dit_fsq_codes_to_scaled(const std::int32_t* codes, __nv_bfloat16* scaled_out, int n_codes, cudaStream_t stream);

void dit_repeat_add_special(const __nv_bfloat16* x, const __nv_bfloat16* special_tokens, __nv_bfloat16* out,
                            int n_tokens, int pool_window, int dim, cudaStream_t stream);

void dit_prepend_special(const __nv_bfloat16* special_token, const __nv_bfloat16* x, __nv_bfloat16* out,
                         int batch, int rows, int dim, cudaStream_t stream);

void dit_concat_last_dim_64(const __nv_bfloat16* src64, const __nv_bfloat16* mask64, __nv_bfloat16* ctx128,
                            int batch, int rows, cudaStream_t stream);

void dit_euler_step(float* xt, const __nv_bfloat16* vt, float dt, std::size_t n, cudaStream_t stream);

void dit_apg_step(const __nv_bfloat16* pred_cond, const __nv_bfloat16* pred_uncond, float guidance_scale,
                  float eta, float norm_threshold, float momentum, float* momentum_buf, __nv_bfloat16* out_vt,
                  int T, int channels, cudaStream_t stream);

void dit_repaint_inject(float* xt, const __nv_bfloat16* clean_src, const float* noise,
                        const std::uint8_t* mask, float t_next, int T, int dim, cudaStream_t stream);

void dit_repaint_blend(__nv_bfloat16* x_gen, const __nv_bfloat16* clean_src, const float* soft_mask,
                       int T, int dim, cudaStream_t stream);

void dit_fsq_project_out(const std::int32_t* codes, const __nv_bfloat16* proj_out_w,
                         const __nv_bfloat16* proj_out_b, __nv_bfloat16* out, int n_codes, int dim,
                         cudaStream_t stream);

void dit_fsq_quantize_encode(const __nv_bfloat16* x, const __nv_bfloat16* proj_in_w,
                             const __nv_bfloat16* proj_in_b, const __nv_bfloat16* proj_out_w,
                             const __nv_bfloat16* proj_out_b, std::int32_t* out_codes,
                             __nv_bfloat16* out_quantized, int n_tokens, int dim, cudaStream_t stream);

}  // namespace h3::acestep::ops
