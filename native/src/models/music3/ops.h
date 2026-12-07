#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::music3::ops {

void f16_to_bf16(const __half* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);
void f16_to_f32(const __half* src, float* dst, std::size_t n, cudaStream_t stream);

void ar_embed_frame_sum(const __nv_bfloat16* c0_table, int c0_offset, const __nv_bfloat16* extra_table,
                        int c0, const std::int32_t* extra_codes_7, int audio_vocab, float scale,
                        int hidden, __nv_bfloat16* out_bf16_b2, cudaStream_t stream);

void depth_add_pos(const __nv_bfloat16* pos_table, int seq_len, int batch, int hidden,
                   __nv_bfloat16* hidden_bf16, cudaStream_t stream);

void depth_causal_mha_d256(const __nv_bfloat16* qkv, int batch, int seq_len, int heads, int head_dim,
                           __nv_bfloat16* out, cudaStream_t stream);

// Condition encoder helpers: mixes [frames, 8, 4096] -> planar FP32 [4096, frames], then resamples Conv1d planar
// output [2048, frames] -> row-major BF16 [out_latents, 2048] (and optional [2*out_latents, 2048] cond/zeros pair).
void cond_mix_layers_planar_f32(const __nv_bfloat16* frame_hiddens_bf16, const float* d_layer_weights_8,
                                 float layer_scale, int frames, int num_layers, int hidden,
                                 float* out_planar_f32, cudaStream_t stream);

void cond_nearest_resample_to_row_bf16(const float* src_planar_f32, int channels, int in_len, int out_len,
                                       __nv_bfloat16* out_row_bf16, cudaStream_t stream);

// DiT helpers
void dit_build_rope_table_partial(float2* out_cos_sin, int seq_len, int batch, const float* d_inv_freq,
                                  int rot_pairs, cudaStream_t stream);

void dit_concat_latent_cond(const float* lat_ch_major, const __nv_bfloat16* cond_row_major,
                            int channels, int seq_len, int cond_dim, bool zero_cond,
                            __nv_bfloat16* out_row_major, cudaStream_t stream);

void dit_fourier_features(float t_scalar, const __nv_bfloat16* d_weight_half_by_1, int half_dim,
                          __nv_bfloat16* out_bf16, cudaStream_t stream);

void dit_silu_bias_inplace(__nv_bfloat16* x, const __nv_bfloat16* bias_opt, int rows, int dim,
                           bool apply_silu, cudaStream_t stream);

void dit_prepend_temb(const __nv_bfloat16* temb, const __nv_bfloat16* proj_in, int batch, int seq_len,
                      int hidden, __nv_bfloat16* out_seq_plus1, cudaStream_t stream);

void dit_strip_first_token(const __nv_bfloat16* hidden_seq_plus1, int batch, int seq_len, int hidden,
                           __nv_bfloat16* out_seq, cudaStream_t stream);

void dit_layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* gamma, const __nv_bfloat16* beta,
                        __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream);

void dit_glu_silu_second(const __nv_bfloat16* val_gate, __nv_bfloat16* out, int rows, int ffn_dim,
                         cudaStream_t stream);

void dit_add_residual_to_bf16(__nv_bfloat16* dst_row, const __nv_bfloat16* src_row, int rows, int dim,
                              cudaStream_t stream);

void dit_cfg_euler_step(float* lat_ch_major, const __nv_bfloat16* v_cond_row_major,
                        const __nv_bfloat16* v_uncond_row_major, float cfg_scale, float dt,
                        int channels, int seq_len, cudaStream_t stream);

void dit_blend_overlap_ch_major(float* lat_ch_major, const float* noise_prompt_ch_major,
                                const float* prev_lat_ch_major, float t_val,
                                int channels, int total_len, int overlap, cudaStream_t stream);

void dav_tanh_inplace_f32(float* x, std::size_t n, cudaStream_t stream);

}  // namespace h3::music3::ops
