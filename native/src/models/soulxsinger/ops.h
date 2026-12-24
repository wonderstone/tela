#pragma once

#include <cuda_runtime.h>

#include <cstddef>

// FP32 kernels of the SoulX-Singer stages. Feature maps are [channels, height, width] row-major (batch one); for
// RMVPE height is time and width is the 128 mel bins.
namespace h3::soulxsinger::ops {

// frames[t, n] = pcm[reflect(t * hop + n - n_fft / 2)] (torch.stft center=True, pad_mode "reflect").
void frame_reflect(const float* pcm, int samples, int frames, int hop, int n_fft, float* out, cudaStream_t stream);

// mag[t, k] = sqrt(re^2 + im^2) with spec[t] = [re[0..bins), im[0..bins)].
void magnitude(const float* spec, int frames, int bins, float* mag, cudaStream_t stream);

// x = log(max(x, clamp)) over n floats.
void log_clamp(float* x, std::size_t n, float clamp, cudaStream_t stream);

// Rows [rows, rows_padded) of a [rows_padded, cols] matrix: zeros, or F.pad mode "reflect" along the row axis.
void pad_rows(float* x, int rows, int rows_padded, int cols, bool reflect, cudaStream_t stream);

// x[c, i] = x[c, i] * scale[c] + shift[c] over [channels, plane].
void affine(float* x, const float* scale, const float* shift, int channels, int plane, cudaStream_t stream);

// out[c, i] = relu(y[c, i] + bias[c]) + (residual ? residual[c, i] : 0); out may alias y or residual.
void bias_relu_add(const float* y, const float* bias, const float* residual, float* out, int channels, int plane,
                   cudaStream_t stream);

// y[c, i] += bias[c] over [channels, plane].
void add_bias_rows(float* y, const float* bias, int channels, int plane, cudaStream_t stream);

// 3x3, stride 1, zero padding 1 im2col of rows [row0, row0 + rows) of x [channels, height, width]:
// col[(c * 9 + ky * 3 + kx), (y - row0) * width + x] = x[c, y + ky - 1, x + kx - 1].
void im2col3(const float* x, int channels, int height, int width, int row0, int rows, float* col,
             cudaStream_t stream);

// ConvTranspose2d 3x3, stride 2, padding 1, output_padding 1 overlap-add of col [(c * 9 + ky * 3 + kx), in_h * in_w]
// into out [channels, 2 in_h, 2 in_w]: out[c, y, x] = sum col[c, ky, kx, (y + 1 - ky) / 2, (x + 1 - kx) / 2].
void col2im_up2(const float* col, int channels, int in_h, int in_w, float* out, cudaStream_t stream);

// AvgPool2d(2): out [channels, height / 2, width / 2].
void avg_pool2(const float* x, int channels, int height, int width, float* out, cudaStream_t stream);

// out[h, c, w] = x[c, h, w].
void swap_outer(const float* x, int channels, int height, int width, float* out, cudaStream_t stream);

// One direction of a single-layer GRU (PyTorch gate order r, z, n).
struct GruDirection {
  const float* gates = nullptr;  // x W_ih^T without bias, [steps, 3 hidden]
  const float* bih = nullptr;    // [3 hidden]
  const float* whh_t = nullptr;  // W_hh transposed, [hidden, 3 hidden]
  const float* bhh = nullptr;    // [3 hidden]
};

// Bidirectional recurrence from h = 0: out [steps, 2 hidden] = [forward, reverse]. hidden <= 256 so the 3 hidden gate
// rows of a direction fit one block.
void bigru(const GruDirection& fwd, const GruDirection& rev, int steps, int hidden, float* out, cudaStream_t stream);

// y[r, c] = sigmoid(y[r, c] + bias[c]).
void bias_sigmoid(float* y, const float* bias, int rows, int cols, cudaStream_t stream);

}  // namespace h3::soulxsinger::ops
