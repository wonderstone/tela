#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::ltx23::conv {

enum class SpatialPadMode : std::uint8_t { zeros = 0, reflect = 1 };

struct Conv3dDesc {
  const float* weight = nullptr;  // [out_c, in_c, k_t, k_h, k_w]
  const float* bias = nullptr;    // Optional [out_c]
  int in_c = 0;
  int out_c = 0;
  int k_t = 3;
  int k_h = 3;
  int k_w = 3;
  int s_t = 1;
  int s_h = 1;
  int s_w = 1;
  bool causal_t = true;
  SpatialPadMode spatial_pad = SpatialPadMode::zeros;
  bool use_tf32 = false;
  bool temporal_replicate = false;
};

struct Conv2dDesc {
  const float* weight = nullptr;  // [out_c, in_c, k_h, k_w]
  const float* bias = nullptr;    // Optional [out_c]
  int in_c = 0;
  int out_c = 0;
  int k_h = 3;
  int k_w = 3;
  int s_h = 1;
  int s_w = 1;
  int pad_top = 0;
  int pad_bot = 0;
  int pad_left = 0;
  int pad_right = 0;
  bool use_tf32 = false;
  bool reflect_w = false;
};

// Computes output spatial-temporal dims for 3D convolution matching LTX-2.3 causal/non-causal rules.
void conv3d_out_dims(int t_in, int h_in, int w_in, const Conv3dDesc& d, int& t_out, int& h_out, int& w_out);

// Executes 3D convolution over [1, in_c, t_in, h_in, w_in] into [1, out_c, t_out, h_out, w_out].
// `prefix_t` optionally supplies causal context frames prepended along time before t=0 (replicate frame 0 if null).
void run_conv3d_f32(const float* x, int t_in, int h_in, int w_in, const Conv3dDesc& d, float* out, float* col_buf,
                    std::size_t col_cap_floats, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream,
                    const float* prefix_t = nullptr, int prefix_frames = 0);

// Executes 2D convolution over [n, in_c, h_in, w_in].
void run_conv2d_f32(const float* x, int n, int h_in, int w_in, const Conv2dDesc& d, float* out, float* col_buf,
                    std::size_t col_cap_floats, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream);

// PixelNorm: normalizes across `c` for tensor shaped [outer, c, inner].
void pixel_norm_f32(const float* x, int outer, int c, int inner, float eps, float* out, cudaStream_t stream);

// GroupNorm + optional SiLU across [n, c, spatial]. Supports affine weight/bias [c].
void group_norm_f32(const float* x, int n, int c, int spatial, int groups, float eps, const float* weight,
                    const float* bias, bool apply_silu, float* out, cudaStream_t stream);

void silu_f32(const float* x, float* out, std::size_t n, cudaStream_t stream);
void add_f32(const float* a, const float* b, float* out, std::size_t n, cudaStream_t stream);
void scale_bias_f32(float* x, int outer, int c, int inner, const float* scale, const float* bias,
                    cudaStream_t stream);

// Video patchify (4x4 spatial -> C * 16) and unpatchify (C * 16 -> C / 16 spatial x4).
void patchify_spatial_f32(const float* x_cthw, int c, int t, int h, int w, int patch, float* out_cthw,
                          cudaStream_t stream);
void unpatchify_spatial_f32(const float* x_cthw, int c_out, int t, int h_lat, int w_lat, int patch, float* out_cthw,
                            cudaStream_t stream);

// 3D SpaceToDepth / DepthToSpace with optional temporal frame-0 replication (downsample) or drop (upsample).
void space_to_depth_3d_f32(const float* x, int c, int t_in, int h_in, int w_in, int st, int sh, int sw,
                           bool causal_replicate_t0, float* out, cudaStream_t stream);
void depth_to_space_3d_f32(const float* x, int c_in, int t_in, int h_in, int w_in, int st, int sh, int sw,
                           bool drop_first_frame, float* out, cudaStream_t stream);

// Channel-group averaging / replication used in VAE encoder residual downsamples and upsampler residuals.
void grouped_channel_mean_add_f32(const float* s2d_x, int in_c_s2d, int out_c, std::size_t voxels,
                                  float* dst_accum, cudaStream_t stream);
void replicate_channel_residual_add_f32(const float* d2s_skip, int in_c, int out_c, std::size_t voxels,
                                        float* dst_accum, cudaStream_t stream);

// Nearest-neighbor 2D upsample (x2 on H, W) with optional causal slice h_out = 2*h - 1 (skip top row).
void upsample_nearest2d_f32(const float* x, int n, int c, int h_in, int w_in, int factor, bool drop_first_h,
                            float* out, cudaStream_t stream);

// Nearest-neighbor 3D trilinear/nearest spatial x2 upsample used in LatentUpsampler residual skip.
void upsample_nearest3d_f32(const float* x, int c, int t_in, int h_in, int w_in, int st, int sh, int sw,
                            bool drop_first_t, float* out, cudaStream_t stream);

// 2D PixelShuffle along (H, W) with upscale factor `r` ([n, c_out*r*r, h, w] -> [n, c_out, h*r, w*r]).
void pixel_shuffle_2d_f32(const float* x, int n, int c_out, int h_in, int w_in, int r, float* out,
                          cudaStream_t stream);

// Vocoder ops: SnakeBeta (alpha/beta in log space), Kaiser UpSample1d/DownSample1d (filter_len <= 12).
void snakebeta_exp_f32(float* x_ct, const float* alpha_log_c, const float* beta_log_c, int channels, int t_len,
                       cudaStream_t stream);
void activation_upsample1d_x2_f32(const float* x_ct, int channels, int t_in, const float* filter_12, float* out_ct,
                                  cudaStream_t stream);
void activation_downsample1d_x2_f32(const float* x_ct, int channels, int t_in, const float* lowpass_12,
                                    float* out_ct, cudaStream_t stream);
void leaky_relu_f32(float* x, float slope, std::size_t n, cudaStream_t stream);

// Prepends one replicate of temporal frame 0 ([c, t_in, h, w] -> [c, t_in + 1, h, w]).
void prepend_first_frame_3d_f32(const float* x, int c, int t_in, int h, int w, float* out, cudaStream_t stream);

enum class MelPadMode : std::uint8_t { causal_zero = 0, center_reflect = 1 };

// Compute log-mel spectrogram on device or host, supporting BWE STFT basis & AudioVAE encoder MelSpectrogram.
// `pcm_nct` has shape [n, 2, samples] (normalized [-1, 1]); outputs [n, 2, mel_bins, frames].
void compute_mel_spectrogram_f32(const float* pcm_nct, int n, int samples, int sample_rate, int n_fft, int hop,
                                 int mel_bins, float fmin, float fmax, MelPadMode pad_mode,
                                 const float* stft_forward_basis, const float* mel_basis, float* out_mel,
                                 float* scratch_f32, std::size_t scratch_floats, cudaStream_t stream);

// High-quality windowed sinc rational resamplers (Kaiser for general, Hann+replicate for VocoderWithBWE skip).
void kaiser_resample_1d_f32(const float* x_ct, int channels, int t_in, int src_rate, int dst_rate, float* out_ct,
                            int* t_out_ptr, cudaStream_t stream);
void hann_sinc_resample_1d_f32(const float* x_ct, int channels, int t_in, int src_rate, int dst_rate, float* out_ct,
                               int* t_out_ptr, cudaStream_t stream);

// Image / pixel format conversion between planar float RGB [-1, 1] [c, t, h, w] and packed u8 RGB [t, h, w, 3].
void cthw_f32_to_rgb24(const float* src_cthw, int t, int h, int w, std::uint8_t* dst_rgb24_gpu, cudaStream_t stream);
void rgb24_to_cthw_f32(const std::uint8_t* src_rgb24_gpu, int t, int h, int w, float* dst_cthw, cudaStream_t stream);

}  // namespace h3::ltx23::conv
