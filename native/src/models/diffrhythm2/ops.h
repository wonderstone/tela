#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::diffrhythm2::ops {

// ---- DiT ----

// out[r, :] = table[ids[r], :]; ids null reads row 0 (the CFG filler token) for every row.
void embed(const float* table, const std::int32_t* ids, int rows, int dim, float* out, cudaStream_t stream);

// y[r * ld + c] += bias[c].
void add_bias(float* y, int ld, int rows, int cols, const float* bias, cudaStream_t stream);

// y += x over n floats.
void add(float* y, const float* x, std::size_t n, cudaStream_t stream);

// y = x * sigmoid(x) over n floats (in place when x == y).
void silu(const float* x, float* y, int n, cudaStream_t stream);

// SinusPositionEmbedding(scale=1000): out = [sin(1000 t * freqs), cos(1000 t * freqs)], 2 * half floats.
void timestep(float t, const float* freqs, int half, float* out, cudaStream_t stream);

// InputEmbedding's first sum: out[r, c] = (x[r, c] + style[c]) + time[c].
void inputs(const float* x, const float* style, const float* time, int rows, int cols, float* out,
            cudaStream_t stream);

// AdaLayerNormZero_Final with one modulation row mod = [scale; shift]:
// out = layer_norm(x, no affine) * (1 + scale) + shift.
void modulate(const float* x, const float* mod, int rows, int cols, float eps, float* out, cudaStream_t stream);

// y = float(x) over n 16-bit weights: IEEE half when half, else BF16 (exact either way).
void widen(const std::uint16_t* x, std::size_t n, bool half, float* y, cudaStream_t stream);

// One Euler step on the CFG field: f = pred + (pred - null) * cfg (pred alone when null is null); x += dt * f.
void euler(float* x, const float* pred, const float* null, float cfg, float dt, int n, cudaStream_t stream);

// ---- BigVGAN ----

// col[(c * kernel + j) * count + i] = x[c, t0 + i + j * dilation - pad] (zero outside [0, frames)).
struct Taps {
  int channels = 0, frames = 0, kernel = 0, dilation = 1, pad = 0;
};
void im2col(const float* x, const Taps& taps, int t0, int count, float* col, cudaStream_t stream);

// ConvTranspose1d scatter from col[(co * kernel + j) * count + (ti - t0)] = sum_ci w[ci, co, j] x[ci, ti]:
// y[co, to] += col[(co * kernel + j), ti - t0] for to = ti * stride - pad + j, ti in [t0, t0 + count).
struct Transposed {
  int out_channels = 0, kernel = 0, stride = 1, pad = 0, in_frames = 0, out_frames = 0;
};
void gather(const float* col, const Transposed& t, int t0, int count, float* y, cudaStream_t stream);

// y[c, t] = bias[c] over [channels, frames]; bias null zeroes.
void fill_bias(float* y, const float* bias, int channels, int frames, cudaStream_t stream);

// Activation1d(SnakeBeta): 2x replicate-padded Kaiser-sinc upsample (UpSample1d), y + inv_beta * sin(alpha y)^2,
// then the 2x replicate-padded low-pass downsample (DownSample1d); filters are the 12-tap buffers.
struct Snake {
  const float* alpha = nullptr;     // exp(alpha) when snake_logscale
  const float* inv_beta = nullptr;  // 1 / (beta + 1e-9), beta = exp(beta) when snake_logscale
  const float* up = nullptr;
  const float* down = nullptr;
};
constexpr int k_filter_taps = 12;
void snake(const float* x, const Snake& s, int channels, int frames, float* y, cudaStream_t stream);

// x /= divisor over n floats.
void divide(float* x, float divisor, std::size_t n, cudaStream_t stream);

// x = tanh(x) or clamp(x, -1, 1).
void bound(float* x, int n, bool tanh_final, cudaStream_t stream);

}  // namespace h3::diffrhythm2::ops
