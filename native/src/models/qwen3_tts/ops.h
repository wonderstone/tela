#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::qwen3_tts::ops {

void bf16_gemv(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias,
               const __nv_bfloat16* residual, __nv_bfloat16* y, int n, int k, cudaStream_t stream);

void bf16_gemv_f32(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias, float* y,
                   int n, int k, cudaStream_t stream);

void bf16_rms_norm(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                   int rows, int dim, float eps, cudaStream_t stream);

void bf16_add_rms_norm(__nv_bfloat16* x, const __nv_bfloat16* delta, const __nv_bfloat16* weight,
                       __nv_bfloat16* norm_out, int rows, int dim, float eps, cudaStream_t stream);

void bf16_add_inplace(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t n, cudaStream_t stream);

void bf16_swiglu(const __nv_bfloat16* gate_up, __nv_bfloat16* out, int rows, int inter_dim, cudaStream_t stream);
void bf16_silu_inplace(__nv_bfloat16* x, std::size_t n, cudaStream_t stream);

void bf16_build_rope_table(float2* out_cos_sin, int max_seq, int half_dim, float theta, cudaStream_t stream);

void qk_norm_rope_kv_write(const __nv_bfloat16* qkv, const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                            const float2* rope_table, int pos_offset, const int* d_pos, int rows,
                            int q_heads, int kv_heads, int head_dim, float eps,
                            __nv_bfloat16* q_out, __nv_bfloat16* k_cache, __nv_bfloat16* v_cache,
                            int max_seq, cudaStream_t stream);

inline constexpr int k_gqa_splits = 8;

void gqa_decode_attn(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache,
                     const int* d_pos, int max_seq, int q_heads, int kv_heads, int head_dim,
                     float* partial_ml, float* partial_o, __nv_bfloat16* out, cudaStream_t stream);

void sample_token_f32(const float* logits, int vocab_size, int eos_id, int suppress_begin, int suppress_end,
                      int min_eos_step, float temperature, int top_k, float top_p, float rep_penalty,
                      const std::uint8_t* seen_mask, std::uint64_t seed, const int* d_step,
                      std::int32_t* out_token, std::uint8_t* mut_seen_mask, cudaStream_t stream);

void lookup_codec_and_sum_step(const __nv_bfloat16* talker_codec_emb, const __nv_bfloat16* const* cp_codec_embs,
                               const std::int32_t* d_tokens, int num_code_groups, int hidden_dim,
                               const __nv_bfloat16* trailing_hidden, int trailing_len, const __nv_bfloat16* tts_pad,
                               const int* d_step, __nv_bfloat16* out_embed, cudaStream_t stream);

void cp_prepare_input(const __nv_bfloat16* codec_emb_table, const std::int32_t* d_tok,
                      const __nv_bfloat16* mtp_w, const __nv_bfloat16* mtp_b, bool has_mtp,
                      int talker_hidden, int cp_hidden, __nv_bfloat16* tmp_emb, __nv_bfloat16* out_cp_in,
                      cudaStream_t stream);

void increment_i32(int* ptr, int delta, cudaStream_t stream);
void copy_i32(const std::int32_t* src, std::int32_t* dst, cudaStream_t stream);

void copy_token_to_history(const std::int32_t* src_tok, std::int32_t* dst_history, const int* d_step,
                           int group_idx, int stride, cudaStream_t stream);

// ---- Vocoder (SpeechTokenizerV2 Decoder, FP32) ----

void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);
void bf16_to_f32(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);

void vocoder_rvq_lookup_sum(const std::int32_t* codes_tg, const float* cb_first, const float* cb_rest,
                            int frames, int num_groups, int cb_size, int cb_dim,
                            float* out_first_ct, float* out_rest_ct, cudaStream_t stream);

void causal_im2col_f32(const float* x_ct, int in_c, int t_len, int t_start, int t_count,
                       int kernel_size, int dilation, float* col_out, cudaStream_t stream);

void causal_dwconv1d_f32(const float* x_ct, const float* w_ck, const float* bias_c,
                         int channels, int t_len, int kernel_size, float* out_ct, cudaStream_t stream);

void transconv1d_overlap_add_f32(const float* col_ckt, const float* bias_c,
                                 int out_c, int kernel_size, int stride, int left_pad,
                                 int t_in, int tin_lo, int tin_count,
                                 int t_out_total, int t_out_start, int t_out_count,
                                 float* out_ct, cudaStream_t stream);

void add_bias_ct_f32(float* x_ct, const float* bias_c, int channels, int t_len, cudaStream_t stream);
void add_bias_tc_f32(float* x_tc, const float* bias_c, int rows, int dim, cudaStream_t stream);

void snake_beta_inplace_f32(float* x_ct, const float* exp_alpha, const float* inv_exp_beta,
                            int channels, int t_len, cudaStream_t stream);

void convnext_layernorm_tc_f32(const float* x_ct, const float* gamma, const float* beta,
                               int channels, int t_len, float eps, float* out_tc, cudaStream_t stream);

void gelu_exact_inplace_f32(float* x, std::size_t n, cudaStream_t stream);

void convnext_scale_add_ct_f32(float* residual_ct, const float* x_tc, const float* gamma,
                               int channels, int t_len, cudaStream_t stream);

void transpose_ct_to_tc_f32(const float* src_ct, float* dst_tc, int channels, int t_len, cudaStream_t stream);
void transpose_tc_to_ct_f32(const float* src_tc, float* dst_ct, int t_len, int channels, cudaStream_t stream);

void f32_rms_norm(const float* x, const float* weight, float* out, int rows, int dim, float eps, cudaStream_t stream);

void f32_swiglu(const float* gate_up, float* out, int rows, int inter_dim, cudaStream_t stream);

void f32_layer_scale_add(float* residual, const float* x, const float* scale, int rows, int dim, cudaStream_t stream);

void f32_add_inplace(float* dst, const float* src, std::size_t n, cudaStream_t stream);

void f32_sliding_window_rope_attn(const float* qkv, const float2* rope_table, const float* v_unused,
                                  int rows, int q_heads, int kv_heads, int head_dim, int window_size,
                                  float* out, cudaStream_t stream);

void clamp_f32(float* x, float lo, float hi, std::size_t n, cudaStream_t stream);

// ---- VoiceClone Encoders (SpeakerEncoder & SpeechTokenizerEncoder, FP32) ----

enum class ConvPadMode : int { zero = 0, reflect = 1, replicate = 2 };

void conv1d_pad_im2col_f32(const float* x_ct, int in_c, int t_in, int t_out_start, int t_out_count,
                           int kernel_size, int stride, int dilation, int left_pad, ConvPadMode mode,
                           float* col_out, cudaStream_t stream);

void relu_inplace_f32(float* x, std::size_t n, cudaStream_t stream);
void elu_inplace_f32(float* x, std::size_t n, cudaStream_t stream);
void tanh_inplace_f32(float* x, std::size_t n, cudaStream_t stream);

void reduce_mean_ct_f32(const float* x_ct, int channels, int t_len, float* out_c, cudaStream_t stream);
void sigmoid_scale_ct_f32(float* x_ct, const float* gate_c, int channels, int t_len, cudaStream_t stream);

void asp_cat_stats_f32(const float* x_ct, int channels, int t_len, float* out_3ct, cudaStream_t stream);
void asp_weighted_pool_f32(const float* att_ct, const float* x_ct, int channels, int t_len, float* out_2c,
                           cudaStream_t stream);

void f32_layer_norm(const float* x, const float* weight, const float* bias, float* out,
                    int rows, int dim, float eps, cudaStream_t stream);

void rvq_argmin_sub_f32(const float* neg2_dots_tk, const float* cb_norm2_k, const float* cb_kc,
                        float* resid_tc, int frames, int cb_size, int dim,
                        std::int32_t* out_codes_tg, int num_groups, int group_idx, cudaStream_t stream);

void lookup_codec_rows_sum(const __nv_bfloat16* talker_codec_emb, const __nv_bfloat16* const* cp_codec_embs,
                           const std::int32_t* d_codes_tg, int rows, int num_code_groups, int hidden_dim,
                           __nv_bfloat16* out_embeds, cudaStream_t stream);

}  // namespace h3::qwen3_tts::ops
