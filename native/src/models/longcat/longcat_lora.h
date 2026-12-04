#pragma once

#include "core/arena.h"
#include "core/safetensors.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3::longcat {

struct BumpArena {
  Arena arena;
  std::size_t off = 0;
  void reserve(std::size_t n) {
    if (n > arena.capacity()) arena.resize(n);
  }
  void reset() { off = 0; }
  void release() {
    arena.release();
    off = 0;
  }
  std::size_t capacity() const { return arena.capacity(); }
  void* alloc(std::size_t bytes, std::size_t align = 256) {
    off = (off + align - 1) & ~(align - 1);
    if (off + bytes > arena.capacity()) {
      if (off > 0) {
        throw std::runtime_error("BumpArena overflow while allocations are live; reserve sufficient capacity first");
      }
      arena.resize(bytes);
    }
    void* p = arena.at(off);
    off += bytes;
    return p;
  }
};

struct LoRABranch {
  int in_features = 0;
  int out_features = 0;
  int rank = 0;        // per block rank (e.g. 128)
  int num_blocks = 1;  // 1 for standard, 2 for kv_linear, 3 for qkv
  float alpha_scale = 0.5f;
  // On GPU (BF16) when loaded for runtime; or read on-demand from host Safetensors for folding.
  // down: [num_blocks * rank, in_features] BF16
  // up[b]: [out_features / num_blocks, rank] BF16
  __nv_bfloat16* down = nullptr;
  std::vector<__nv_bfloat16*> up;
};

struct LoRAWeightSet {
  std::filesystem::path path;
  // Key format: "blocks.<idx>.<module>", e.g. "blocks.0.attn.qkv", "blocks.0.ffn.w1"
  std::unordered_map<std::string, LoRABranch> branches;
  std::unique_ptr<BumpArena> storage = std::make_unique<BumpArena>();

  bool empty() const { return branches.empty(); }
  const LoRABranch* find(std::string_view key) const {
    const auto it = branches.find(std::string(key));
    return it == branches.end() ? nullptr : &it->second;
  }
};

// Load LongCat LoRA safetensors (1.5 dmd_lora or 1.6 loraA/loraB) into GPU BF16 Arena.
// Handles both single lora_up and parallel lora_up.blocks.{0,1,2} (qkv / kv_linear).
LoRAWeightSet load_lora_bf16(const std::filesystem::path& path, cudaStream_t stream);

// Fold a single LoRA branch into a row-major FP32 weight matrix W [rows, cols] on GPU:
//   W[b*blk_out .. (b+1)*blk_out, :] += (alpha_scale * extra_scale) * U_b[blk_out, r] @ D_b[r, cols]
// scratch_f32 must hold at least max(blk_out*rank + rank*cols) floats.
void fold_lora_branch_into_f32(const LoRABranch& br, float* w_f32, int rows, int cols, float extra_scale,
                               float* scratch_f32, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream);

// Apply runtime BF16 LoRA branch onto output y [m, out_features] (beta=1.0 accumulate):
//   y[:, b*blk_out..] += (alpha_scale * extra_scale) * (x @ D_b^T) @ U_b^T
// scratch_bf16 must hold at least m * (num_blocks * rank) BF16 elements.
void apply_lora_branch_bf16(const LoRABranch& br, const __nv_bfloat16* x, __nv_bfloat16* y, int m,
                            float extra_scale, __nv_bfloat16* scratch_bf16, void* blas_ws,
                            std::size_t blas_ws_bytes, cudaStream_t stream);

}  // namespace h3::longcat
