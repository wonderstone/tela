#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::audio_codec::ops {

enum class PadMode : int {
  zero = 0,
  reflect = 1,
  replicate = 2,
};

struct Conv1dF32 {
  const float* weight = nullptr;  // [out_c, in_c * kernel_size] row-major
  const float* bias = nullptr;    // [out_c] or nullptr
  int in_c = 0;
  int out_c = 0;
  int kernel_size = 1;
  int stride = 1;
  int dilation = 1;
  int left_pad = 0;
  int right_pad = 0;
  PadMode pad_mode = PadMode::zero;
};

struct TransConv1dF32 {
  const float* weight = nullptr;  // PyTorch [in_c, out_c * kernel_size] row-major
  const float* bias = nullptr;    // [out_c] or nullptr
  int in_c = 0;
  int out_c = 0;
  int kernel_size = 1;
  int stride = 1;
  int left_pad = 0;
  int right_pad = 0;
  int out_pad = 0;
};

struct Snake1dF32 {
  const float* alpha = nullptr;     // [channels]
  const float* inv_beta = nullptr;  // [channels] = 1.0f / (effective_beta + 1e-9f)
  int channels = 0;
};

int conv1d_out_len(int t_in, const Conv1dF32& conv);
int transconv1d_out_len(int t_in, const TransConv1dF32& tc);

void conv1d_pad_im2col_f32(const float* x_ct, int in_c, int t_in, int t_out_start, int t_out_count,
                           int kernel_size, int stride, int dilation, int left_pad, PadMode mode,
                           float* col_out, cudaStream_t stream);

void transconv1d_overlap_add_f32(const float* col_ckt, const float* bias_c,
                                 int out_c, int kernel_size, int stride, int left_pad,
                                 int t_in, int tin_lo, int tin_count,
                                 int t_out_total, int t_out_start, int t_out_count,
                                 float* out_ct, cudaStream_t stream);

void add_bias_ct_f32(float* x_ct, const float* bias_c, int channels, int t_len, cudaStream_t stream);
void f32_add_inplace(float* dst, const float* src, std::size_t n, cudaStream_t stream);

void snake1d_inplace_f32(float* x_ct, const Snake1dF32& snake, int t_len, cudaStream_t stream);
void clamp_f32(float* x, float lo, float hi, std::size_t n, cudaStream_t stream);
void softplus_std_sample_f32(const float* mean_ct, const float* scale_ct, float* out_ct,
                             int channels, int t_len, float min_std, std::uint64_t seed,
                             cudaStream_t stream);

void run_conv1d(const float* x_ct, int t_in, const Conv1dF32& conv, float* out_ct,
                float* col_buf, std::size_t col_cap_floats, void* blas_ws, std::size_t blas_ws_bytes,
                bool use_tf32, cudaStream_t stream);

void run_transconv1d(const float* x_ct, int t_in, const TransConv1dF32& tc, float* out_ct,
                     float* col_buf, std::size_t col_cap_floats, void* blas_ws, std::size_t blas_ws_bytes,
                     bool use_tf32, cudaStream_t stream);

}  // namespace h3::audio_codec::ops
