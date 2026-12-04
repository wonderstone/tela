#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace h3::qwen21_vae::ops {

// Channel-wise RMS_norm: F.normalize(x, dim=C, eps=1e-12) * sqrt(C) * gamma, optionally followed by SiLU.
void rms_norm(const float* x, const __nv_bfloat16* gamma, int pixels, int channels, bool apply_silu,
              float* out, cudaStream_t stream);

// Convert FP32 -> BF16 (for 1x1 conv GEMM input).
void f32_to_bf16(const float* src, __nv_bfloat16* dst, std::size_t count, cudaStream_t stream);

// Add BF16 bias [C] to FP32 [rows, C] in-place.
void add_bias_bf16(float* y, const __nv_bfloat16* bias, int rows, int channels, cudaStream_t stream);

// Elementwise dst[i] += src[i].
void add_inplace(float* dst, const float* src, std::size_t count, cudaStream_t stream);

// Strip im2col for 3x3 Conv2d on NHWC FP32 -> BF16 [strip_h * w_out, 9 * c_in].
// If stride == 1: pad_top=1, pad_left=1 (standard same-padding).
// If stride == 2: pad_top=0, pad_left=0 (matches nn.ZeroPad2d((0, 1, 0, 1)) + stride=2).
void im2col_3x3_strip(const float* x, int h_in, int w_in, int c_in, int y_out_begin, int strip_h,
                      int w_out, int stride, __nv_bfloat16* col_out, cudaStream_t stream);

// 2x nearest-neighbor spatial upsampling on NHWC FP32: [h, w, c] -> [2*h, 2*w, c].
void upsample_nearest_2x(const float* x, float* out, int h, int w, int c, cudaStream_t stream);

// Exact Wan 2.2 AvgDown3D shortcut for single-frame T=1: adds into dst [h_in/factor_s, w_in/factor_s, c_out].
void avg_down_3d_t1_add(const float* x, float* dst, int h_in, int w_in, int c_in, int c_out,
                        int factor_t, int factor_s, cudaStream_t stream);

// Exact Wan 2.2 DupUp3D shortcut for single-frame T=1 (first_chunk=true): adds into dst [h_in*factor_s, w_in*factor_s, c_out].
void dup_up_3d_t1_add(const float* x, float* dst, int h_in, int w_in, int c_in, int c_out,
                      int factor_t, int factor_s, cudaStream_t stream);

// Split [N, 3*C] FP32 into contiguous Q, K, V [N, C] BF16 for single-head middle attention.
void split_qkv_to_bf16(const float* qkv, __nv_bfloat16* q, __nv_bfloat16* k, __nv_bfloat16* v,
                       int n, int c, cudaStream_t stream);

// Row-wise scaled softmax on [N, N] FP32 -> [N, N] BF16 attention weights.
void scale_softmax_to_bf16(const float* scores, __nv_bfloat16* probs, int n, float scale, cudaStream_t stream);

// Slice first half of channels: [N, 2*C] -> [N, C] (extracts mu from [mu, log_var]).
void slice_first_half_channels(const float* src, float* dst, int n, int out_c, cudaStream_t stream);

}
