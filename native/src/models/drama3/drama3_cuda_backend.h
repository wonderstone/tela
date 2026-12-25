#pragma once

#include "models/drama3/drama3_gguf_loader.h"
#include "models/drama3/gguf_q4km.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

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
};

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
