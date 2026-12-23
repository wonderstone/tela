#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace h3::acemusic::ops {

constexpr int k_fft_size = 4096;
constexpr int k_fft_bins = k_fft_size / 2;
constexpr int k_head_kernel = 7;
constexpr int k_head_outputs = 2;

// Folded SnakeBeta: y = x + inverse_beta * sin(alpha * x)^2, one parameter pair per channel (1-D) or per bin (2-D).
struct Snake {
  const float* alpha = nullptr;
  const float* inverse_beta = nullptr;
  int size = 0;
};

// Transposed conv geometry over [C, rows, cols] (rows = time, cols = frequency bins).
struct Transposed {
  int out_channels = 0;
  int kernel_rows = 0, kernel_cols = 0;
  int stride_rows = 1, stride_cols = 1;
  int pad_rows = 0, pad_cols = 0;
};

void snake_channels(float* x, const Snake& snake, int channels, int cols, cudaStream_t stream);
void snake_bins(float* x, const Snake& snake, std::size_t rows, int bins, cudaStream_t stream);
void add_bias(float* y, const float* bias, int channels, std::size_t cols, cudaStream_t stream);

// z[c * bins + f, t] -> out[c, t, f].
void unfold_bins(const float* z, int channels, int bins, int frames, float* out, cudaStream_t stream);

// col[(ky * 3 + kx) * channels + c, p - p0] = x[c, row + ky - 1, col + kx - 1] (zero padded) for p in [p0, p0 + count).
void im2col3x3(const float* x, int channels, int rows, int cols, std::size_t p0, int count, float* col,
               cudaStream_t stream);

// y[c, r, f] = s[c, r / stride_rows, f / stride_cols] + bias_a[c] + bias_b[c] over y's [channels, rows, cols].
void spread(const float* s, const float* bias_a, const float* bias_b, int channels, int rows, int cols,
            int stride_rows, int stride_cols, float* y, cudaStream_t stream);

// y += the transposed conv contributions of input rows [in_row0, in_row0 + in_row_count), given
// col[(co * kr + ky) * kc + kx, (row - in_row0) * in_cols + f]; y is [out_channels, out_rows, out_cols].
void gather_transposed(const float* col, const Transposed& t, int in_row0, int in_row_count, int in_cols,
                       int out_rows, int out_cols, float* y, cudaStream_t stream);

// 7x7 zero-padded conv, channels -> 2, weight [2, 7, 7, channels].
void head(const float* x, const float* weight, const float* bias, int channels, int rows, int cols, float* y,
          cudaStream_t stream);

// spec[s][0 = re, 1 = im][frame][bin < 2048], Nyquist zero -> frames_out[s][frame][4096] = irfft(spec) * window.
void irfft_window(const float* spec, const float2* twiddle, const float* window, int streams, int frames,
                  float* frames_out, cudaStream_t stream);

// Centered overlap-add with squared-window normalization: out[j * streams + s] for j in [0, length).
void overlap_add(const float* frames, const float* window, int streams, int frame_count, int hop, int length,
                 float* out, cudaStream_t stream);

}  // namespace h3::acemusic::ops
