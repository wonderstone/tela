#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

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

// ---- time-major [rows, cols] stages of the SVC model (Whisper, flow DiT, Vocos) ----

enum class Act { none, silu, gelu };

// frames[t, n] = pcm[reflect(t * hop + n - left)]: torch.stft center=True has left = n_fft / 2, MelSpectrogram's
// manual reflect pad of (n_fft - hop) / 2 with center=False has left = (n_fft - hop) / 2.
void frame(const float* pcm, int samples, int frames, int hop, int n_fft, int left, float* out, cudaStream_t stream);

// out[t, k] = re^2 + im^2 + floor, square-rooted when root, with spec[t] = [re[0..bins), im[0..bins)].
void power(const float* spec, int frames, int bins, float floor, bool root, float* out, cudaStream_t stream);

// x = (log(max(x, clamp)) - mean) / div over n floats.
void log_norm(float* x, std::size_t n, float clamp, float mean, float div, cudaStream_t stream);

// x = log10(max(x, clamp)) over n floats.
void log10_clamp(float* x, std::size_t n, float clamp, cudaStream_t stream);

// out[0] = max(x[0..n)), one block.
void peak(const float* x, std::size_t n, float* out, cudaStream_t stream);

// x = (max(x, peak[0] - 8) + 4) / 4 (WhisperFeatureExtractor's dynamic range clamp and scale).
void whisper_scale(float* x, std::size_t n, const float* peak, cudaStream_t stream);

// y[r * ld + c] = act(y[r * ld + c] + bias[c]), bias may be null.
void bias_act(float* y, int ld, int rows, int cols, const float* bias, Act act, cudaStream_t stream);

// y += x over n floats.
void add(float* y, const float* x, std::size_t n, cudaStream_t stream);

// y[r, c] += gamma[c] * x[r, c] over contiguous [rows, cols].
void add_scaled(float* y, const float* x, const float* gamma, int rows, int cols, cudaStream_t stream);

// y = layer_norm(x) * w + b per row of [rows, cols]; in place when x == y.
void layer_norm(const float* x, float* y, const float* w, const float* b, int rows, int cols, float eps,
                cudaStream_t stream);

// col[t, c * kernel + j] = x[t * stride + j - pad, c], zero outside [0, len): Conv1d im2col of a time-major x.
void im2col1d(const float* x, int len, int channels, int kernel, int stride, int pad, int out_len, float* col,
              cudaStream_t stream);

// Depthwise Conv1d with zero padding (kernel - 1) / 2: y[t, c] = b[c] + sum_j w[c * kernel + j] x[t + j - pad, c].
void depthwise(const float* x, int len, int channels, const float* w, const float* b, int kernel, float* y,
               cudaStream_t stream);

// out = [sin(t * freqs[0..half)), cos(t * freqs[0..half))] (SinusoidalPosEmb).
void sinusoid(float t, const float* freqs, int half, float* out, cudaStream_t stream);

// ISTFTHead: x [frames, 2 bins] = [log magnitude | phase] -> spec [frames, 2 bins] = [re | im], magnitude
// min(exp(x), 100).
void polar(const float* x, int frames, int bins, float* spec, cudaStream_t stream);

// "same" ISTFT overlap-add of windowed frames [count, n_fft] at hop, trimmed by trim on both sides and divided by the
// squared-window envelope: out [count * hop].
void overlap_add(const float* frames, int count, int hop, int n_fft, int trim, const float* window_sq, float* out,
                 cudaStream_t stream);

// out[0] = mean, out[1] = unbiased std of x[0..n) (torch.std), one block.
void moments(const float* x, int n, float* out, cudaStream_t stream);

// u = c + scale * (c - u) over n floats.
void guide(const float* c, float* u, int n, float scale, cudaStream_t stream);

// Rescaled CFG Euler step: xt += h * (rescale * g * std_c[0] / std_g[0] + (1 - rescale) * g).
void cfg_step(float* xt, const float* g, int n, const float* std_c, const float* std_g, float rescale, float h,
              cudaStream_t stream);

// y += a * x over n floats.
void axpy(float* y, const float* x, std::size_t n, float a, cudaStream_t stream);

// y[r * cols + c] = bf16_rn(x[r * ldx + c]): the contiguous BF16 operand of a BF16-weight GEMM (y holds BF16 bits).
void narrow(const float* x, int ldx, int rows, int cols, std::uint16_t* y, cudaStream_t stream);

}  // namespace h3::soulxsinger::ops
