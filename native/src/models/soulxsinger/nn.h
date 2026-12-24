#pragma once

#include "core/arena.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

// Host plumbing shared by the SVC modules (Whisper, flow DiT, Vocos, pipeline): F32 tensor checks, one-arena weight
// upload, row-major FP32 GEMMs (no TF32) and exact bidirectional attention.
namespace h3::soulxsinger::nn {

using Shape = std::vector<std::int64_t>;

[[noreturn]] void fail(const std::string& scope, const std::string& what);

// The F32 tensor `name` of exactly `shape`.
const TensorView& tensor(const Safetensors& sf, const std::string& scope, const std::string& name, const Shape& shape);

// <dir>/weights.safetensors and <dir>/config.json of a component directory (or a weights file next to its config).
struct Files {
  std::filesystem::path weights, config;
};
Files component(const std::filesystem::path& path, const std::string& scope);

// A GEMM weight on the device: FP32, or BF16 bits when bf16 (Gemm::linear then narrows x and runs on tensor cores).
struct Weight {
  const void* data = nullptr;
  bool bf16 = false;
};

// Device blocks filled from mapped F32 tensors or host vectors, all packed into one Arena with a trailing workspace.
// A Weight block may be stored as BF16: its F32 sources are rounded to nearest even on the host at upload.
class Staging {
 public:
  explicit Staging(std::string scope) : scope_(std::move(scope)) {}

  int block(std::size_t floats, const float** target);
  int block(std::size_t elems, Weight* target, bool bf16);
  void fill(int block, std::size_t offset, const TensorView& view);
  void fill(int block, std::size_t offset, std::vector<float> host);
  // One whole tensor as its own block.
  void whole(const TensorView& view, const float** target);
  void whole(const TensorView& view, Weight* target, bool bf16);

  void upload(Arena& params, std::size_t workspace_bytes, void** workspace, cudaStream_t stream);

 private:
  struct Block {
    std::size_t floats = 0;
    const float** target = nullptr;
    Weight* weight = nullptr;
    bool bf16 = false;
  };
  struct Piece {
    int block = 0;
    std::size_t offset = 0;
    const TensorView* view = nullptr;
    std::vector<float> host;
  };
  void check(int block, std::size_t offset, std::size_t floats) const;

  std::string scope_;
  std::vector<Block> blocks_;
  std::vector<Piece> pieces_;
};

struct Gemm {
  void* workspace = nullptr;
  std::size_t workspace_bytes = 0;
  cudaStream_t stream = nullptr;
  std::uint16_t* narrow = nullptr;  // BF16 copy of x for BF16 weights: at least m * k elements
  std::size_t narrow_elems = 0;

  // y[m, n] = alpha * x[m, k] . w[n, k]^T + beta * y (nn.Linear weight layout), row-major with leading dims in floats.
  void linear(const float* x, int ldx, const float* w, int ldw, int m, int n, int k, float* y, int ldy,
              float beta = 0.0f, float alpha = 1.0f) const;
  // The same with a Weight; a BF16 one narrows x into `narrow` and accumulates in FP32 (ldw in elements).
  void linear(const float* x, int ldx, const Weight& w, int ldw, int m, int n, int k, float* y, int ldy,
              float beta = 0.0f, float alpha = 1.0f) const;
  // y[m, n] = alpha * x[m, k] . w[k, n] + beta * y.
  void plain(const float* x, int ldx, const float* w, int ldw, int m, int n, int k, float* y, int ldy,
             float beta = 0.0f, float alpha = 1.0f) const;
};

constexpr std::size_t k_blas_bytes = 32ull << 20;

// Leading dimension of a [rows, rows] score matrix.
int score_ld(int rows);

// out[r, h * dim + d] = sum_j softmax_j(scale * q[r, h] . k[j, h]) v[j, h, d] with no mask; q, k, v rows at stride ld,
// head h at column h * dim. scores holds [rows, score_ld(rows)] floats.
void attention(const Gemm& g, const float* q, const float* k, const float* v, int ld, int rows, int heads, int dim,
               float scale, float* scores, float* out, int ld_out);

// Real DFT of a periodic-Hann-windowed frame as a [n_fft, 2 bins] GEMM operand: [n, k] = w[n] cos(2 pi n k / N),
// [n, bins + k] = -w[n] sin(2 pi n k / N).
std::vector<float> dft_basis(int n_fft);

}  // namespace h3::soulxsinger::nn
