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

// ---- Flow1dVAE estimator (GPT2 + adaLN-single, model_septoken.py) ----

// y = LayerNorm(x; w, b, eps) * (1 + (scale_a + scale_b)) + (shift_a + shift_b) per row (torch: two-pass mean / biased
// variance in FP32). The modulation vectors are [cols] (a = the block's scale_shift_table row, b = the timestep
// projection slice); null scale_a / shift_a skips the modulation.
struct AdaNorm {
  const float* x = nullptr;
  const float* w = nullptr;
  const float* b = nullptr;
  const float* scale_a = nullptr;
  const float* scale_b = nullptr;
  const float* shift_a = nullptr;
  const float* shift_b = nullptr;
  int rows = 0, cols = 0;
  float eps = 1e-5f;
  float* y = nullptr;
};
void ada_layer_norm(const AdaNorm& n, cudaStream_t stream);

// Interleaved (complex-pair) RoPE: pairs (2i, 2i+1) of each head rotate by float(pos0 + r) * freq[i], row r of
// x + r * ld, head h at h * head_dim (Flow1dVAE apply_rotary_emb / precompute_freqs_cis).
void rope_pairs(float* x, int ld, int rows, int heads, int head_dim, int pos0, const float* freq, cudaStream_t stream);

// h[r, c] = x[r, c] + table[r % period, c] (learned positions restarting every `period` rows).
void add_positions(float* h, const float* x, const float* table, int rows, int period, int cols, cudaStream_t stream);

// y[r, c] += bias[c], then silu_out[r, c] = silu(y[r, c]).
void bias_silu(float* y, const float* bias, int rows, int cols, float* silu_out, cudaStream_t stream);

// y[r, c] = gelu_tanh(y[r, c] + bias[c]) (HF gelu_new).
void bias_gelu_tanh(float* y, const float* bias, int rows, int cols, cudaStream_t stream);

// h[r, c] += (y[r, c] + bias[c]) * (gate_a[c] + gate_b[c])  (gated residual of an adaLN block).
void gated_residual(float* h, const float* y, const float* bias, const float* gate_a, const float* gate_b, int rows,
                    int cols, cudaStream_t stream);

// solve_euler's update x[t, c] += dt * v[t, c]: with batches == 2, v = vu + guidance * (vc - vu) from rows t (uncond)
// and frames + t (cond) of the velocity (stride ld); with batches == 1, v is row t.
void euler_cfg(float* x, const float* v, int ld, int frames, int channels, int batches, float guidance, float dt,
               cudaStream_t stream);

// x[t, c] = (1 - (1 - sigma_min) * t_now) * noise[t, c] + t_now * target[t, c] for t < frames (in-context frames).
void incontext_mix(float* x, const float* noise, const float* target, int frames, int channels, float t_now,
                   float sigma_min, cudaStream_t stream);

// ---- 16-bit weight storage (h3/songgen_storage.h) ----

// Rows a gemv16 call takes (a decode step is one row per CFG slot).
constexpr int k_gemv16_rows = 4;

// y = float(x) over n 16-bit weights: IEEE half when half, else BF16 (exact either way).
void widen(const std::uint16_t* x, std::size_t n, bool half, float* y, cudaStream_t stream);

// y[r, n] = beta * y[r, n] + sum_k x[r, k] * w[n, k] for 0 < rows <= k_gemv16_rows, w 16-bit [out, in] row-major
// (IEEE half when half, else BF16) read directly, FP32 accumulation. in even, w 4-byte and x 8-byte aligned, y not
// aliasing x; beta == 0 never reads y.
void gemv16(const std::uint16_t* w, bool half, const float* x, int rows, int out, int in, float* y, float beta,
            cudaStream_t stream);

// out[r, c] = sum_q table_q[codes[q, r], c] for n_q codebooks of [rows_q, dim] (RVQ codebook gather).
void gather_codes(const float* tables, int n_q, int table_rows, int dim, const std::int32_t* codes, int frames,
                  float* out, cudaStream_t stream);

}  // namespace h3::songgen::ops
