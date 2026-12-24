#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::songgen::ops {

// Upper bound of keys one attention row reads (its scores live in dynamic shared memory).
constexpr int k_max_context = 12288;

// y = x * rsqrt(mean(x^2) + eps) * w (LlamaRMSNorm, FP32), in place when x == y.
void rms_norm(const float* x, const float* w, int rows, int cols, float eps, float* y, cudaStream_t stream);

// rotate_half RoPE over the full head_dim of `heads` heads per row: row r at position pos0 + r, head h at
// x + r * ld + h * head_dim; angle = float(pos) * inv_freq[i] in FP32 (Llama's cos/sin).
void rope(float* x, int ld, int rows, int heads, int head_dim, int pos0, const float* inv_freq, cudaStream_t stream);

struct Attention {
  const float* q = nullptr;  // [rows, ld_q], head h at h * head_dim
  int ld_q = 0;
  const float* keys = nullptr;    // [context, kv_heads * head_dim]
  const float* values = nullptr;  // [context, kv_heads * head_dim]
  const float* key_bias = nullptr;  // [context] additive (0 or -inf), nullptr = none
  int rows = 0, context = 0, heads = 0, kv_heads = 0, head_dim = 0;
  int pos0 = 0;  // position of row 0; causal rows see keys [0, pos0 + r]
  bool causal = true;
  float* out = nullptr;  // [rows, heads * head_dim]
};

// softmax(q k^T / sqrt(head_dim) + key_bias) v per (row, head), GQA heads share kv head h / (heads / kv_heads).
void attend(const Attention& a, cudaStream_t stream);

// y[r, i] = silu(gu[r, i]) * gu[r, cols + i].
void silu_mul(const float* gu, int rows, int cols, float* y, cudaStream_t stream);

// y[r, c] += bias[c], then y = gelu_erf(y) when gelu.
void bias_act(float* y, const float* bias, int rows, int cols, bool gelu, cudaStream_t stream);

// out[r, :] (+)= table[ids[r], :]; ids outside [0, table_rows) write zeros (and flag *bad when bad != nullptr).
void embed(const float* table, int table_rows, int cols, const std::int32_t* ids, int rows, bool accumulate,
           float* out, int* bad, cudaStream_t stream);

// out[r, c] = sum_q table_q[codes[q, r], c] for n_q codebooks of [rows_q, dim] (RVQ codebook gather).
void gather_codes(const float* tables, int n_q, int table_rows, int dim, const std::int32_t* codes, int frames,
                  float* out, cudaStream_t stream);

}  // namespace h3::songgen::ops
