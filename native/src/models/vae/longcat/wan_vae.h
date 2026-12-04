#pragma once

#include "core/arena.h"
#include "core/heap.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace h3::longcat_vae {

inline constexpr float kLatentsMean[16] = {
    -0.7571f, -0.7089f, -0.9113f,  0.1075f, -0.1745f,  0.9653f, -0.1517f,  1.5508f,
     0.4134f, -0.0715f,  0.5517f, -0.3632f, -0.1922f, -0.9497f,  0.2503f, -0.2921f,
};
inline constexpr float kLatentsStd[16] = {
     2.8184f,  1.4541f,  2.3275f,  2.6558f,  1.2196f,  1.7708f,  2.6052f,  2.0743f,
     3.2687f,  2.1526f,  2.8652f,  1.5579f,  1.6382f,  1.1253f,  2.8251f,  1.9160f,
};

struct Conv3dW {
  __nv_bfloat16* weight = nullptr;  // [out_c, in_c, kt, kh, kw] BF16 for 71 TFLOPS Tensor Core GEMM
  float* bias = nullptr;            // [out_c] FP32
  int out_c = 0, in_c = 0, kt = 1, kh = 1, kw = 1;
};

struct Conv2dW {
  __nv_bfloat16* weight = nullptr;  // [out_c, in_c, kh, kw] BF16
  float* bias = nullptr;            // [out_c] FP32
  int out_c = 0, in_c = 0, kh = 1, kw = 1;
};

struct ResBlockW {
  float* norm1_gamma = nullptr;
  Conv3dW conv1;
  float* norm2_gamma = nullptr;
  Conv3dW conv2;
  Conv3dW shortcut;  // shortcut.weight == nullptr if identity
};

struct AttnBlockW {
  float* norm_gamma = nullptr;
  Conv2dW to_qkv;
  Conv2dW proj;
  int dim = 0;
};

struct ResampleW {
  // mode: 0 = none, 1 = upsample2d, 2 = upsample3d, 3 = downsample2d, 4 = downsample3d
  int mode = 0;
  Conv2dW resample;
  Conv3dW time_conv;
};

struct UpBlockW {
  ResBlockW resnets[3];
  ResampleW upsampler;  // mode == 0 on up_blocks.3
};

struct WanVAE {
  Heap weights_heap;
  void* blas_ws = nullptr;
  std::size_t blas_ws_bytes = 32 * 1024 * 1024;
  bool loaded = false;

  // Decoder weights
  Conv3dW post_quant_conv;
  Conv3dW dec_conv_in;
  ResBlockW dec_mid_res0;
  AttnBlockW dec_mid_attn;
  ResBlockW dec_mid_res1;
  UpBlockW dec_up[4];
  float* dec_norm_out_gamma = nullptr;
  Conv3dW dec_conv_out;

  // Encoder weights
  Conv3dW enc_conv_in;
  ResBlockW enc_down_res[8];  // down_blocks: 0,1, 3,4, 6,7, 9,10
  ResampleW enc_down_smp[3];  // down_blocks: 2 (ds2d), 5 (ds3d), 8 (ds3d)
  ResBlockW enc_mid_res0;
  AttnBlockW enc_mid_attn;
  ResBlockW enc_mid_res1;
  float* enc_norm_out_gamma = nullptr;
  Conv3dW enc_conv_out;
  Conv3dW quant_conv;

  void load(const std::filesystem::path& safetensors_path, cudaStream_t stream);
  void unload();

  // Encode RGB uint8 frames [T_vid, H, W, 3] (host) -> normalized latents [16, T_lat, H/8, W/8] FP32 (device).
  // Supports T_vid = 1 (single reference portrait for ai2v) or T_vid = 1 + 4k (e.g. 13 frames for avc).
  void encode_rgb_u8(const std::uint8_t* rgb_host, int T_vid, int H, int W, float* latents_dev, cudaStream_t stream);

  // Decode normalized latents [16, T_lat, H_lat, W_lat] FP32 (device) -> RGB uint8 [T_out, H_lat*8, W_lat*8, 3] (host).
  // If max_out_frames > 0, stops decoding once >= max_out_frames video frames are produced.
  std::vector<std::uint8_t> decode_to_rgb_u8(const float* latents_dev, int T_lat, int H_lat, int W_lat,
                                             cudaStream_t stream, int max_out_frames = 0);
};

// Low-level CUDA ops (implemented in wan_vae_ops.cu)
void wan_f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream);
void wan_rms_norm_silu_f32(const float* x, const float* gamma, float* out, int C, int T, int H, int W,
                           bool apply_silu, cudaStream_t stream);
void wan_im2col_3d_causal_bf16(const float* x, const float* cache, int cache_t, __nv_bfloat16* col,
                               int C, int T, int H, int W, int kt, int kh, int kw,
                               int pad_t_left, int pad_h, int pad_w, int stride_t,
                               int n_begin, int n_count, cudaStream_t stream);
void wan_im2col_2d_bf16(const float* x, __nv_bfloat16* col, int C, int T, int H, int W,
                        int kh, int kw, int pad_l, int pad_r, int pad_t, int pad_b, int stride,
                        int n_begin, int n_count, cudaStream_t stream);
void wan_add_bias_f32(float* y, const float* bias, int C, int N, cudaStream_t stream);
void wan_add_f32(float* a, const float* b, std::size_t n, cudaStream_t stream);
void wan_upsample_2d_nearest_f32(const float* x, float* out, int C, int T, int H, int W, cudaStream_t stream);
void wan_time_upsample_interleave_f32(const float* x_2c, float* out_c_2t, int C, int T, int H, int W, cudaStream_t stream);
void wan_normalize_latents_f32(float* z, int T, int H, int W, bool inverse, cudaStream_t stream);
void wan_rgb_u8_to_f32_cthw(const std::uint8_t* rgb_dev, float* cthw_dev, int T, int H, int W, cudaStream_t stream);
void wan_cthw_f32_to_rgb_u8(const float* cthw_dev, std::uint8_t* rgb_dev, int T, int H, int W, cudaStream_t stream);
void wan_softmax_rows_f32(float* x, int rows, int cols, cudaStream_t stream);

}  // namespace h3::longcat_vae
