#include "models/drama3/fish_dac.h"

#ifdef __CUDACC__

#include "core/check.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace h3::drama3::cuda {

namespace {

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("fish_dac::cuda: size overflow in ") + what);
  }
  return a * b;
}

unsigned int checked_blocks_for(std::size_t count, int threads = 256) {
  const std::size_t t = static_cast<std::size_t>(threads);
  const std::size_t blocks = (count / t) + ((count % t) != 0u ? 1u : 0u);
  if (blocks > 0x7FFFFFFFu) {
    throw std::overflow_error("fish_dac::cuda: gridDim.x exceeds CUDA launch limit");
  }
  return static_cast<unsigned int>(blocks);
}

__global__ void rvq_lookup_sum_f32_kernel(const std::int32_t* __restrict__ codes_qt,
                                          const float* const* __restrict__ embeddings,
                                          int num_codebooks, int codebook_size, int codebook_dim,
                                          int frames, float* __restrict__ out_ct) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(codebook_dim) * std::size_t(frames);
  if (idx >= total) return;

  const int d = static_cast<int>(idx / std::size_t(frames));
  const int t = static_cast<int>(idx % std::size_t(frames));

  float acc = 0.0f;
  for (int q = 0; q < num_codebooks; ++q) {
    const std::int32_t code = codes_qt[std::size_t(q) * std::size_t(frames) + t];
    if (code >= 0 && code < codebook_size) {
      const float* table = embeddings[q];
      acc += table[std::size_t(code) * std::size_t(codebook_dim) + d];
    }
  }
  out_ct[idx] = acc;
}

__global__ void snake1d_inplace_f32_kernel(float* __restrict__ x_ct, const float* __restrict__ alpha_c,
                                           int channels, int frames) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(channels) * std::size_t(frames);
  if (idx >= total) return;

  const int c = static_cast<int>(idx / std::size_t(frames));
  const float alpha = alpha_c[c];
  if (fabsf(alpha) < 1e-12f) return;
  const float x = x_ct[idx];
  const float s = sinf(alpha * x);
  x_ct[idx] = fmaf(s * s, 1.0f / alpha, x);
}

__global__ void conv1d_f32_kernel(const float* __restrict__ x_ct,
                                  const float* __restrict__ weight_oik,
                                  const float* __restrict__ bias_o,
                                  int in_channels, int out_channels, int in_frames, int out_frames,
                                  int kernel_size, int stride, int dilation, int left_pad,
                                  float* __restrict__ out_ct) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(out_channels) * std::size_t(out_frames);
  if (idx >= total) return;

  const int oc = static_cast<int>(idx / std::size_t(out_frames));
  const int to = static_cast<int>(idx % std::size_t(out_frames));
  const std::int64_t base_t = static_cast<std::int64_t>(to) * static_cast<std::int64_t>(stride) -
                              static_cast<std::int64_t>(left_pad);
  const float* w_oc = weight_oik + std::size_t(oc) * std::size_t(in_channels) * std::size_t(kernel_size);

  float acc = bias_o ? bias_o[oc] : 0.0f;
  for (int ic = 0; ic < in_channels; ++ic) {
    const float* x_row = x_ct + std::size_t(ic) * std::size_t(in_frames);
    const float* w_row = w_oc + std::size_t(ic) * std::size_t(kernel_size);
    for (int k = 0; k < kernel_size; ++k) {
      const std::int64_t ti =
          base_t + static_cast<std::int64_t>(k) * static_cast<std::int64_t>(dilation);
      if (ti >= 0 && ti < static_cast<std::int64_t>(in_frames)) {
        acc = fmaf(x_row[static_cast<std::size_t>(ti)], w_row[k], acc);
      }
    }
  }
  out_ct[idx] = acc;
}

__global__ void conv_transpose1d_f32_kernel(const float* __restrict__ x_ct,
                                            const float* __restrict__ weight_iok,
                                            const float* __restrict__ bias_o,
                                            int in_channels, int out_channels, int in_frames,
                                            int out_frames, int kernel_size, int stride, int left_pad,
                                            float* __restrict__ out_ct) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t(out_channels) * std::size_t(out_frames);
  if (idx >= total) return;

  const int oc = static_cast<int>(idx / std::size_t(out_frames));
  const int to = static_cast<int>(idx % std::size_t(out_frames));
  const std::int64_t t_raw = static_cast<std::int64_t>(to) + static_cast<std::int64_t>(left_pad);
  const std::int64_t stride64 = static_cast<std::int64_t>(stride);
  const std::int64_t k0 = (t_raw >= 0) ? (t_raw % stride64)
                                       : ((t_raw % stride64) + stride64) % stride64;
  const std::int64_t kernel64 = static_cast<std::int64_t>(kernel_size);

  float acc = bias_o ? bias_o[oc] : 0.0f;
  for (std::int64_t k = k0; k < kernel64; k += stride64) {
    const std::int64_t diff = t_raw - k;
    if (diff < 0) continue;
    const std::int64_t ti = diff / stride64;
    if (ti >= static_cast<std::int64_t>(in_frames)) continue;
    for (int ic = 0; ic < in_channels; ++ic) {
      const std::size_t w_idx =
          (std::size_t(ic) * std::size_t(out_channels) + std::size_t(oc)) * std::size_t(kernel_size) +
          std::size_t(k);
      acc = fmaf(x_ct[std::size_t(ic) * std::size_t(in_frames) + static_cast<std::size_t>(ti)],
                 weight_iok[w_idx], acc);
    }
  }
  out_ct[idx] = acc;
}

__global__ void add_residual_inplace_f32_kernel(float* __restrict__ dst,
                                                const float* __restrict__ src,
                                                std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) dst[idx] += src[idx];
}

__global__ void tanh_inplace_f32_kernel(float* __restrict__ x, std::size_t count) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) x[idx] = tanhf(x[idx]);
}

}  // namespace

void rvq_lookup_sum_f32(const std::int32_t* d_codes_qt, const float* const* d_embeddings,
                        int num_codebooks, int codebook_size, int codebook_dim, int frames,
                        float* d_out_ct, cudaStream_t stream) {
  if (!d_codes_qt || !d_embeddings || !d_out_ct) {
    throw std::invalid_argument("fish_dac::cuda: null pointer in rvq_lookup_sum_f32");
  }
  if (num_codebooks <= 0 || codebook_size <= 0 || codebook_dim <= 0 || frames <= 0) {
    throw std::invalid_argument("fish_dac::cuda: invalid dims in rvq_lookup_sum_f32");
  }
  const std::size_t total = checked_mul_size(static_cast<std::size_t>(codebook_dim),
                                             static_cast<std::size_t>(frames),
                                             "rvq_lookup_sum_f32 total");
  rvq_lookup_sum_f32_kernel<<<checked_blocks_for(total), 256, 0, stream>>>(
      d_codes_qt, d_embeddings, num_codebooks, codebook_size, codebook_dim, frames, d_out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void snake1d_inplace_f32(float* d_x_ct, const float* d_alpha_c, int channels, int frames,
                         cudaStream_t stream) {
  if (!d_x_ct || !d_alpha_c) {
    throw std::invalid_argument("fish_dac::cuda: null pointer in snake1d_inplace_f32");
  }
  if (channels <= 0 || frames <= 0) {
    throw std::invalid_argument("fish_dac::cuda: invalid dims in snake1d_inplace_f32");
  }
  const std::size_t total = checked_mul_size(static_cast<std::size_t>(channels),
                                             static_cast<std::size_t>(frames),
                                             "snake1d_inplace_f32 total");
  snake1d_inplace_f32_kernel<<<checked_blocks_for(total), 256, 0, stream>>>(d_x_ct, d_alpha_c, channels, frames);
  CUDA_CHECK(cudaGetLastError());
}

void conv1d_f32(const float* d_x_ct, const float* d_weight_oik, const float* d_bias_o,
                int in_channels, int out_channels, int in_frames, int kernel_size, int stride,
                int dilation, int left_pad, int right_pad, float* d_out_ct, cudaStream_t stream) {
  if (!d_x_ct || !d_weight_oik || !d_out_ct) {
    throw std::invalid_argument("fish_dac::cuda: null pointer in conv1d_f32");
  }
  if (in_channels <= 0 || out_channels <= 0 || in_frames <= 0 || kernel_size <= 0 || stride <= 0 ||
      dilation <= 0 || left_pad < 0 || right_pad < 0) {
    throw std::invalid_argument("fish_dac::cuda: invalid dims in conv1d_f32");
  }
  const std::int64_t padded = static_cast<std::int64_t>(in_frames) +
                              static_cast<std::int64_t>(left_pad) +
                              static_cast<std::int64_t>(right_pad);
  const std::int64_t eff_k = static_cast<std::int64_t>(dilation) *
                             static_cast<std::int64_t>(kernel_size - 1);
  const std::int64_t num = padded - eff_k - 1;
  if (num < 0) throw std::invalid_argument("fish_dac::cuda: empty output in conv1d_f32");
  const std::int64_t out_frames64 = num / static_cast<std::int64_t>(stride) + 1;
  if (out_frames64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("fish_dac::cuda: conv1d output frames overflow");
  }
  const int out_frames = static_cast<int>(out_frames64);
  const std::size_t total = checked_mul_size(static_cast<std::size_t>(out_channels),
                                             static_cast<std::size_t>(out_frames),
                                             "conv1d_f32 total");
  conv1d_f32_kernel<<<checked_blocks_for(total), 256, 0, stream>>>(
      d_x_ct, d_weight_oik, d_bias_o, in_channels, out_channels, in_frames, out_frames,
      kernel_size, stride, dilation, left_pad, d_out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void conv_transpose1d_f32(const float* d_x_ct, const float* d_weight_iok, const float* d_bias_o,
                          int in_channels, int out_channels, int in_frames, int kernel_size,
                          int stride, int left_pad, int right_pad, int out_pad,
                          float* d_out_ct, cudaStream_t stream) {
  if (!d_x_ct || !d_weight_iok || !d_out_ct) {
    throw std::invalid_argument("fish_dac::cuda: null pointer in conv_transpose1d_f32");
  }
  if (in_channels <= 0 || out_channels <= 0 || in_frames <= 0 || kernel_size <= 0 || stride <= 0 ||
      left_pad < 0 || right_pad < 0 || out_pad < 0) {
    throw std::invalid_argument("fish_dac::cuda: invalid dims in conv_transpose1d_f32");
  }
  const std::int64_t out_frames64 =
      static_cast<std::int64_t>(in_frames - 1) * static_cast<std::int64_t>(stride) -
      static_cast<std::int64_t>(left_pad) -
      static_cast<std::int64_t>(right_pad) +
      static_cast<std::int64_t>(kernel_size) +
      static_cast<std::int64_t>(out_pad);
  if (out_frames64 <= 0) {
    throw std::invalid_argument("fish_dac::cuda: empty output in conv_transpose1d_f32");
  }
  if (out_frames64 > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("fish_dac::cuda: conv_transpose1d output frames overflow");
  }
  const int out_frames = static_cast<int>(out_frames64);
  const std::size_t total = checked_mul_size(static_cast<std::size_t>(out_channels),
                                             static_cast<std::size_t>(out_frames),
                                             "conv_transpose1d_f32 total");
  conv_transpose1d_f32_kernel<<<checked_blocks_for(total), 256, 0, stream>>>(
      d_x_ct, d_weight_iok, d_bias_o, in_channels, out_channels, in_frames, out_frames,
      kernel_size, stride, left_pad, d_out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void add_residual_inplace_f32(float* d_dst, const float* d_src, std::size_t count,
                              cudaStream_t stream) {
  if (count == 0) return;
  if (!d_dst || !d_src) {
    throw std::invalid_argument("fish_dac::cuda: null pointer in add_residual_inplace_f32");
  }
  add_residual_inplace_f32_kernel<<<checked_blocks_for(count), 256, 0, stream>>>(d_dst, d_src, count);
  CUDA_CHECK(cudaGetLastError());
}

void tanh_inplace_f32(float* d_x, std::size_t count, cudaStream_t stream) {
  if (count == 0) return;
  if (!d_x) throw std::invalid_argument("fish_dac::cuda: null pointer in tanh_inplace_f32");
  tanh_inplace_f32_kernel<<<checked_blocks_for(count), 256, 0, stream>>>(d_x, count);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::drama3::cuda

#endif  // __CUDACC__
