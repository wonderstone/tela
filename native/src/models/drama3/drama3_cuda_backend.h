#pragma once

#include "models/drama3/drama3_gguf_loader.h"
#include "models/drama3/gguf_q4km.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::drama3 {

struct Drama3BackendStats {
  std::string backend_name = "cpu";
  int threads_used = 1;
  std::size_t resident_vram_bytes = 0;
  std::size_t expert_cache_vram_bytes = 0;
  std::size_t scratch_vram_bytes = 0;
  std::size_t total_vram_bytes = 0;
  int expert_cache_capacity_slots = 0;
  int expert_cache_occupied_slots = 0;
  std::uint64_t expert_cache_lookups = 0;
  std::uint64_t expert_cache_hits = 0;
  std::uint64_t expert_cache_misses = 0;
  std::uint64_t expert_cache_evictions = 0;
  std::uint64_t expert_h2d_bytes = 0;

  double expert_cache_hit_rate() const noexcept {
    return expert_cache_lookups > 0
               ? static_cast<double>(expert_cache_hits) /
                     static_cast<double>(expert_cache_lookups)
               : 0.0;
  }

  double vram_used_mb() const noexcept {
    return static_cast<double>(total_vram_bytes) / (1024.0 * 1024.0);
  }
};

struct Drama3CudaConfig {
  // 0 = auto (up to 10 GiB within available VRAM after resident weights + headroom).
  std::size_t expert_cache_budget_bytes = 0;
  // Optional hard cap on LRU expert cache slot count (0 = derived from budget).
  int max_expert_slots_override = 0;
};

// Pure C++17 backend interface (zero CUDA headers) implemented by CPU and CUDA backends.
class Drama3Backend {
 public:
  virtual ~Drama3Backend() = default;

  virtual bool is_cuda() const noexcept = 0;
  virtual const char* name() const noexcept = 0;

  virtual void reset_stats() noexcept = 0;
  virtual Drama3BackendStats stats() const noexcept = 0;

  // Full 2D matrix-vector multiply: y[rows] = desc * x[cols].
  virtual void matvec_desc(const TensorDesc& desc, const float* x, float* y) = 0;

  // Row-range 2D matvec: y[num_rows] = desc[row_start .. row_start + num_rows) * x[cols].
  virtual void matvec_desc_row_range(const TensorDesc& desc, int row_start, int num_rows,
                                     const float* x, float* y) = 0;

  // 3D slice matvec: y[rows] = desc[slice_idx] * x[cols].
  virtual void matvec_slice_3d(const TensorDesc& desc, int slice_idx, const float* x,
                               float* y) = 0;

  // Top-K routed MoE experts forward for one layer:
  //   y_moe_acc = sum_{k=0..top_k-1} expert_weights[k] * down_k(silu(gate_k(x)) * up_k(x)).
  virtual void moe_experts_forward(int layer_idx, const int* expert_ids,
                                   const float* expert_weights, int top_k, const float* x_normed,
                                   float* y_moe_acc) = 0;

  // Shared expert SwiGLU FFN for one layer:
  //   y_sh_out = down_shexp(silu(gate_shexp(x)) * up_shexp(x)).
  virtual void shared_expert_swiglu_forward(int layer_idx, const float* x_normed,
                                            float* y_sh_out) = 0;

  // Causal 1D convolution with exact left-padding `(kernel_size - 1) * dilation` and right_pad = 0.
  // Supports groups == 1 (weight [out_channels, in_channels, kernel_size]) and depthwise
  // groups == in_channels == out_channels (weight [out_channels, kernel_size]).
  // x_ct is [in_channels, in_frames]; out_ct is [out_channels, (in_frames - 1) / stride + 1].
  // bias_o may be nullptr.
  virtual void causal_conv1d(const float* x_ct, int in_channels, int out_channels, int in_frames,
                             const float* weight, const float* bias_o, int kernel_size, int stride,
                             int dilation, int groups, float* out_ct) = 0;

  // Causal 1D transposed convolution with exact right-only crop `max(0, kernel_size - stride)`.
  // weight is [in_channels, out_channels, kernel_size]; x_ct is [in_channels, in_frames];
  // out_ct is [out_channels, (in_frames - 1) * stride - max(0, kernel_size - stride) + kernel_size].
  // bias_o may be nullptr.
  virtual void causal_conv_transpose1d(const float* x_ct, int in_channels, int out_channels,
                                       int in_frames, const float* weight, const float* bias_o,
                                       int kernel_size, int stride, float* out_ct) = 0;

  // In-place Snake / SnakeBeta activation on x_ct [channels, frames].
  // When beta_c == nullptr: x + sin^2(alpha * x) / alpha (no-op when |alpha| < 1e-12).
  // When beta_c != nullptr: Fish DAC log-parameterized SnakeBeta with
  //   a = exp(clamp(alpha, -10, 10)), inv_b = exp(-clamp(beta, -10, 10)),
  //   x + sin^2(a * x) * inv_b.
  virtual void snake_activation(float* x_ct, int channels, int frames, const float* alpha_c,
                                const float* beta_c) = 0;

  // End-to-end vocoder decode (Stage 3 ConvNeXt upsampler + Stage 4 Fish DAC decoder + tanh).
  // latents_ct is [wav_latent_dim, frames]; writes PCM samples to out_pcm.
  // On CUDA, runs entirely on GPU with resident vocoder weights and only 1 final D2H PCM copy.
  virtual void decode_vocoder_latents(const float* latents_ct, int frames,
                                      std::vector<float>& out_pcm) = 0;
};

inline int causal_conv1d_out_frames(int in_frames, int stride) noexcept {
  return (in_frames > 0 && stride > 0) ? ((in_frames - 1) / stride + 1) : 0;
}

inline int causal_conv_transpose1d_out_frames(int in_frames, int kernel_size, int stride) noexcept {
  if (in_frames <= 0 || kernel_size <= 0 || stride <= 0) return 0;
  const int right_pad = (kernel_size > stride) ? (kernel_size - stride) : 0;
  const std::int64_t out = static_cast<std::int64_t>(in_frames - 1) * static_cast<std::int64_t>(stride) -
                           static_cast<std::int64_t>(right_pad) +
                           static_cast<std::int64_t>(kernel_size);
  if (out <= 0 || out > static_cast<std::int64_t>(std::numeric_limits<int>::max())) return 0;
  return static_cast<int>(out);
}

#if defined(H3_HAS_CUDA) || defined(TELA_HAS_CUDA) || defined(__CUDACC__)

bool drama3_cuda_compiled() noexcept;
bool drama3_cuda_available() noexcept;

std::unique_ptr<Drama3Backend> create_drama3_cuda_backend(
    const Drama3MainSchema& main_schema, const Drama3MmprojSchema& mmproj_schema,
    const Drama3CudaConfig& cfg = {});

// Standalone host->GPU->host matvec helper for CUDA vs CPU parity verification tests.
void drama3_cuda_matvec_host_test(TensorType type, const std::byte* host_weights,
                                  std::size_t weight_bytes, const float* host_x, float* host_y,
                                  int rows, int cols);

#else

inline bool drama3_cuda_compiled() noexcept { return false; }
inline bool drama3_cuda_available() noexcept { return false; }

inline std::unique_ptr<Drama3Backend> create_drama3_cuda_backend(
    const Drama3MainSchema& /*main_schema*/, const Drama3MmprojSchema& /*mmproj_schema*/,
    const Drama3CudaConfig& /*cfg*/ = {}) {
  throw std::runtime_error(
      "drama3 cuda: CUDA backend was not compiled in this build (H3_HAS_CUDA not defined)");
}

inline void drama3_cuda_matvec_host_test(TensorType /*type*/, const std::byte* /*host_weights*/,
                                         std::size_t /*weight_bytes*/, const float* /*host_x*/,
                                         float* /*host_y*/, int /*rows*/, int /*cols*/) {
  throw std::runtime_error(
      "drama3 cuda: CUDA backend was not compiled in this build (H3_HAS_CUDA not defined)");
}

#endif

}  // namespace h3::drama3
