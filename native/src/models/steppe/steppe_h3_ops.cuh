#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace h3::steppe::ops {

// Replicate-pads [24, T, H, W] -> [24, T, H_pad, W_pad] on bottom/right.
void replicate_pad_latent_f32(const float* src, int c, int t, int h, int w, int h_pad, int w_pad, float* dst,
                              cudaStream_t stream);

// Crops [24, T, H_pad, W_pad] -> [24, T, H_out, W_out].
void crop_latent_f32(const float* src, int c, int t, int h_pad, int w_pad, int h_out, int w_out, float* dst,
                     cudaStream_t stream);

// Aligns source latent [24, T_s, h_pad, w_pad] -> [24, T_t, H_pad, W_pad]:
// temporal linear interp (`first`, `second`, `weight` on device) + optional 2x bilinear (align_corners=False).
void align_source_f32(const float* src, int c, int t_s, int h_s, int w_s, int t_t, int h_t, int w_t,
                      const int* dev_first, const int* dev_second, const float* dev_weight, bool spatial,
                      float* dst, cudaStream_t stream);

// Packs [noisy_residual_f32, aligned_source_f32] ([24, T_t, H, W] each) -> NHWC BF16 [T_t, H, W, 48].
void pack_input_nhwc_bf16(const float* noisy_residual, const float* aligned_source, int c, int t, int h, int w,
                          __nv_bfloat16* dst_nhwc, cudaStream_t stream);

// Unpacks NHWC BF16 [T_t, H, W, C] -> NCHW FP32 [C, T_t, H, W].
void unpack_nhwc_to_f32(const __nv_bfloat16* src_nhwc, int c, int t, int h, int w, float* dst_f32,
                        cudaStream_t stream);

// Converts FP32 planar [C, T_s, h, w] -> NHWC BF16 [T_s, h, w, C].
void planar_f32_to_nhwc_bf16(const float* src_f32, int c, int t, int h, int w, __nv_bfloat16* dst_nhwc,
                             cudaStream_t stream);

// Im2col 3x3 padding=1 on NHWC BF16 [N, H, W, C] -> [N * H * W, C * 9] (layout matching PyTorch [out, in, 3, 3] weights).
void im2col_3x3_nhwc_bf16(const __nv_bfloat16* src_nhwc, int n, int h, int w, int c, __nv_bfloat16* col_out,
                          cudaStream_t stream);

// GroupNorm(groups=32, eps=1e-6) + SiLU on NHWC BF16 [N, H, W, C] with affine weight/bias [C].
void group_norm_silu_nhwc_bf16(const __nv_bfloat16* src, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                               int n, int h, int w, int c, int groups, float eps, __nv_bfloat16* dst,
                               cudaStream_t stream);

// PixelShuffle(2) on NHWC BF16 [N, h, w, 4 * C] -> [N, 2*h, 2*w, C].
void pixel_shuffle_2x_nhwc_bf16(const __nv_bfloat16* src, int n, int h, int w, int c, __nv_bfloat16* dst,
                                cudaStream_t stream);

// SourceEncoder temporal interpolation + concat([before, after]) prep for frame `t_idx` (or all frames).
void source_interp_pair_nhwc_bf16(const __nv_bfloat16* encoded_frames, int h, int w, int d,
                                  int left_idx, int right_idx, float weight, __nv_bfloat16* interp_out,
                                  __nv_bfloat16* pair_out, cudaStream_t stream);

// Conditioning helpers.
void silu_inplace_bf16(__nv_bfloat16* x, std::size_t count, cudaStream_t stream);
void conditioning_combine_rms_bf16(const __nv_bfloat16* sigma_emb, const __nv_bfloat16* hff_emb,
                                 const __nv_bfloat16* null_hff, bool hff_valid, const __nv_bfloat16* mode_emb,
                                 const __nv_bfloat16* guidance_emb, int dim, __nv_bfloat16* out,
                                 cudaStream_t stream);

// Broadcast modulation add: y = x + bias_or_vec (1D or residual).
void add_bf16(__nv_bfloat16* dst, const __nv_bfloat16* a, const __nv_bfloat16* b, std::size_t count,
              cudaStream_t stream);
void add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t count, cudaStream_t stream);

// Adds phase_embedding[t % 5] ([dim]) to tokens [T, H, W, dim] in-place.
void add_phase_embedding_bf16(__nv_bfloat16* tokens, const __nv_bfloat16* phase_table, int t, int hw, int dim,
                              cudaStream_t stream);

// Weightless LayerNorm(eps=1e-6) + adaLN modulation: out = norm(tokens) * (1 + scale) + shift.
// `shift` and `scale` are single vectors of length `dim` (broadcast across all rows).
void layernorm_modulate_bf16(const __nv_bfloat16* tokens, int rows, int dim, float eps, const __nv_bfloat16* shift,
                             const __nv_bfloat16* scale, __nv_bfloat16* out, cudaStream_t stream);

// Spatial 8x8 window gather with optional roll(-shift, -shift) + weightless LayerNorm(eps=1e-6) + adaLN modulate.
// Reads tokens [T, H, W, D] for frame range [t0, t0 + t_chunk) -> writes windows [t_chunk * (H/8) * (W/8) * 64, D].
void spatial_window_gather_mod_bf16(const __nv_bfloat16* tokens, int t0, int t_chunk, int h, int w, int d,
                                    int roll_shift, const __nv_bfloat16* shift, const __nv_bfloat16* scale,
                                    float eps, __nv_bfloat16* windows_out, cudaStream_t stream);

// Spatial 8x8 window scatter with gate + unroll(+shift, +shift) residual add into tokens [T, H, W, D].
void spatial_window_scatter_gate_add_bf16(__nv_bfloat16* tokens, const __nv_bfloat16* attended, int t0, int t_chunk,
                                          int h, int w, int d, int roll_shift, const __nv_bfloat16* gate,
                                          cudaStream_t stream);

// Spatiotemporal window gather over windows [win_start, win_end) across all T frames:
// output [win_count * T * 64, D] with roll(-shift, -shift) + LayerNorm + adaLN modulate.
void spatiotemporal_window_gather_mod_bf16(const __nv_bfloat16* tokens, int t_total, int h, int w, int d,
                                           int win_start, int win_count, int roll_shift,
                                           const __nv_bfloat16* shift, const __nv_bfloat16* scale, float eps,
                                           __nv_bfloat16* windows_out, cudaStream_t stream);

// Spatiotemporal window scatter with gate + unroll(+shift, +shift) residual add into tokens [T, H, W, D].
void spatiotemporal_window_scatter_gate_add_bf16(__nv_bfloat16* tokens, const __nv_bfloat16* attended, int t_total,
                                                 int h, int w, int d, int win_start, int win_count, int roll_shift,
                                                 const __nv_bfloat16* gate, cudaStream_t stream);

// In-place QK RMSNorm(eps=1e-6) + interleaved RoPE on packed QKV [rows, 3 * heads * head_dim].
// `cos_tbl`, `sin_tbl`: FP32 [seq_len, head_dim / 2]; row index `r % seq_len`.
void qk_norm_interleaved_rope_bf16(__nv_bfloat16* qkv, int rows, int seq_len, int heads, int head_dim,
                                    const __nv_bfloat16* q_norm_w, const __nv_bfloat16* k_norm_w,
                                    const float* cos_tbl, const float* sin_tbl, float eps, cudaStream_t stream);

// Temporal gated depthwise 1D conv (kernel=3, offsets -1,0,1) over a row band [T, band_rows, W, D]:
// `proj` is [T * band_rows * W, 2 * D] ([gate, value]), `weight` is [3, D] BF16, `out` is [T * band_rows * W, D].
void temporal_gated_conv_bf16(const __nv_bfloat16* proj, const __nv_bfloat16* weight, int t_total, int band_tokens,
                              int d, __nv_bfloat16* out, cudaStream_t stream);

// Residual gated add on contiguous slice: dst[i] += gate[i % dim] * src[i].
void gated_add_inplace_bf16(__nv_bfloat16* dst, const __nv_bfloat16* src, const __nv_bfloat16* gate,
                            std::size_t rows, int dim, cudaStream_t stream);

// Gather spatial slice [p0, p0 + p_chunk) across all T frames with LayerNorm + adaLN modulate.
void gather_pix_slice_mod_bf16(const __nv_bfloat16* tokens, int t_total, int hw, int p0, int p_chunk, int d,
                                const __nv_bfloat16* shift, const __nv_bfloat16* scale, float eps,
                                __nv_bfloat16* out, cudaStream_t stream);

// Scatter spatial slice [p0, p0 + p_chunk) across all T frames with gate residual add into tokens.
void scatter_pix_slice_gate_add_bf16(__nv_bfloat16* tokens, const __nv_bfloat16* src, int t_total, int hw, int p0,
                                     int p_chunk, int d, const __nv_bfloat16* gate, cudaStream_t stream);

// Depthwise 3x3 conv (padding=1, zero pad) + bias + tanh-GELU on NHWC BF16 [N, H, W, C].
// `weight` layout is PyTorch [C, 1, 3, 3] (9 BF16 values per channel), `bias` is [C].
void dwconv3x3_gelu_nhwc_bf16(const __nv_bfloat16* src, const __nv_bfloat16* weight, const __nv_bfloat16* bias,
                              int n, int h, int w, int c, __nv_bfloat16* dst, cudaStream_t stream);

// Euler step: samples[i] += dt * velocity[i]; optional CFG combine first: v = v_neg + cfg * (v_pos - v_neg).
void euler_step_f32(float* samples, const float* velocity, float dt, std::size_t count, cudaStream_t stream);
void cfg_combine_f32(float* v_pos_inout, const float* v_neg, float guidance, std::size_t count,
                     cudaStream_t stream);

// Reconstruct final latent: out[c, t, y, x] = aligned[c, t, y, x] + mean[c] + std[c] * residual[c, t, y, x].
void from_residual_f32(const float* residual, const float* aligned_source, const float* mean_c,
                       const float* std_c, int c, std::size_t spatial_t_hw, float* out, cudaStream_t stream);

// Standalone helper for adding bias [n] to BF16 [m, n] in-place when cublasLt fallback omits bias epilogue.
void add_bias_rows_bf16(__nv_bfloat16* y, const __nv_bfloat16* bias, int m, int n, cudaStream_t stream);

}  // namespace h3::steppe::ops
