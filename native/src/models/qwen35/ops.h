#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::qwen35::ops {

// y[i] = the FP32 value of BF16 bits x[i]; n a multiple of 4, x 8-byte and y 16-byte aligned.
void widen(const std::uint16_t* x, std::size_t n, float* y, cudaStream_t stream);

// Row r of a strided row set lives at base + (r / groups) * ld + (r % groups) * stride: per-head rows inside packed
// per-token projections (q heads interleaved with their gates, k heads, value heads).
struct Rows {
  float* base = nullptr;
  int groups = 1;
  int ld = 0;
  int stride = 0;
};

// y = x * rsqrt(mean(x^2) + eps) * (unit_offset ? 1 + w : w), in place when x and y alias.
void rms_norm(Rows x, Rows y, const float* w, bool unit_offset, int rows, int cols, float eps, cudaStream_t stream);

// core = w * rms_normalize(core) * silu(z), per value head (Qwen3_5RMSNormGated).
void gated_norm(Rows core, Rows z, const float* w, int rows, int cols, float eps, cudaStream_t stream);

// x = x * rsqrt(sum(x^2) + eps) * scale.
void l2_norm(Rows x, int rows, int cols, float eps, float scale, cudaStream_t stream);

// Depthwise causal conv over time + SiLU: y[t, c] = silu(sum_i w[c, i] * x[t - (K - 1) + i, c]); x at t < 0 reads
// history[c, K - 1 + t] when given, else 0. reverse scans from the last row (anti-causal, no history).
void conv_silu(const float* x, int ld_x, int rows, int channels, const float* w, int kernel, const float* history,
               bool reverse, float* y, int ld_y, cudaStream_t stream);

// history[c, j] <- the input at time rows - (K - 1) + j (oldest first), reaching into the old history when rows < K - 1.
void conv_push(const float* x, int ld_x, int rows, int channels, int kernel, float* history, cudaStream_t stream);

// g = -exp(a_log) * softplus(a + dt_bias), beta = sigmoid(b); a, b read at proj[t * ld + col_a / col_b + h].
void gates(const float* proj, int ld, int col_a, int col_b, int rows, int heads, const float* a_log,
           const float* dt_bias, float* g, float* beta, cudaStream_t stream);

struct Scan {
  const float* qkv = nullptr;  // [rows, ld]: q heads at 0, k heads at key_width, v heads at 2 * key_width
  int ld = 0;
  const float* g = nullptr;     // [rows, v_heads]
  const float* beta = nullptr;  // [rows, v_heads]
  int rows = 0, k_heads = 0, v_heads = 0, k_dim = 0, v_dim = 0;
  float* state = nullptr;  // [v_heads, k_dim, v_dim], read and written back when given, else starts at 0
  bool reverse = false;
  float* out = nullptr;  // [rows, v_heads * v_dim]
};

// Gated delta rule per value head: S = exp(g) S; S += k (beta (v - S^T k))^T; o = S^T q.
void delta_scan(const Scan& s, cudaStream_t stream);

// Rotate the first rotary_dim lanes of each row in halves (rotate_half), row r at position pos0 + r / x.groups.
void rope(Rows x, int rows, int rotary_dim, int pos0, const float* inv_freq, cudaStream_t stream);

// Row-wise softmax in place; causal masks column j > pos0 + r.
void softmax(float* s, int ld, int rows, int cols, bool causal, int pos0, cudaStream_t stream);

// y[t, h * dim + d] *= sigmoid(proj[t * ld + h * 2 * dim + dim + d]).
void sigmoid_gate(float* y, int rows, int heads, int dim, const float* proj, int ld, cudaStream_t stream);

// y[t, i] = silu(gu[t, i]) * gu[t, cols + i].
void silu_mul(const float* gu, int rows, int cols, float* y, cudaStream_t stream);

// y[t, c] *= scale[c].
void scale_cols(float* y, int rows, int cols, const float* scale, cudaStream_t stream);

// out = r + write with r = state * decay, minus r's component along write when ortho (eps in the denominator).
void inject(const float* state, const float* decay, const float* write, int rows, int cols, bool ortho, float eps,
            float* out, cudaStream_t stream);

}  // namespace h3::qwen35::ops
