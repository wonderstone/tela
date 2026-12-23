#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace h3::acemusic::dit {

// y[r * ld + c] += bias[c] for r < rows, c < cols.
void add_bias(float* y, int ld, int rows, int cols, const float* bias, cudaStream_t stream);

// y += x over n floats.
void add(float* y, const float* x, std::size_t n, cudaStream_t stream);

// x = x * sigmoid(x) over n floats.
void silu(float* x, int n, cudaStream_t stream);

// out = [cos(t * freqs), sin(t * freqs)], 2 * half floats.
void timestep(float t, const float* freqs, int half, float* out, cudaStream_t stream);

// Audio rows' queries: head h of row a at base + a * ld + h * head_stride, width floats.
struct Query {
  const float* base = nullptr;
  int ld = 0;
  int head_stride = 0;
  int heads = 0;
  int width = 0;
};

// y[a, h * width + d] += gain * softmax_j(q[a, h] . key[j, h] / sqrt(width)) value[j, h, d]; key and value are
// [keys, heads * width].
void refine(const Query& q, int rows, const float* key, const float* value, int keys, float gain, float* y, int ld_y,
            cudaStream_t stream);

// Model input of a flow state: row r < locked blends (reference, noise), r < frames blends (x0, eps), else source;
// a blend is a * first + b * second with a = 1 - t and b = t rounded to FP32, each product rounded (no FMA).
struct Select {
  const float* x0 = nullptr;
  const float* eps = nullptr;
  const float* reference = nullptr;
  const float* noise = nullptr;
  const float* source = nullptr;
  int locked = 0, frames = 0, rows = 0, cols = 0;
};
void select(const Select& v, float a, float b, float* out, cudaStream_t stream);

// state = a * x0 + b * eps; x0_out = state - b * v; eps_out = state + a * v (in place allowed).
void advance(const float* x0, const float* eps, const float* v, float a, float b, std::size_t n, float* x0_out,
             float* eps_out, cudaStream_t stream);

// out = ((w0 * v0 + w1 * v1) + w2 * v2), terms past count dropped.
void combine(const float* v0, const float* v1, const float* v2, float w0, float w1, float w2, int count, std::size_t n,
             float* out, cudaStream_t stream);

}  // namespace h3::acemusic::dit
