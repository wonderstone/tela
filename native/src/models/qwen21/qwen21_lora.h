#pragma once

#include "core/arena.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace h3::qwen21_dit {

struct LoraSpec {
  std::filesystem::path path;
  float strength = 1.0f;
};

enum class LoraTarget : std::uint8_t {
  to_q = 0,
  to_k = 1,
  to_v = 2,
  to_out = 3,
  gate_up = 4,  // covers fused img_mlp.gate_up AND unfused img_mlp.gate_layer (off=0) + img_mlp.proj (off=12288)
  mlp_out = 5,
  count = 6,
};

struct LoraBranch {
  const __nv_bfloat16* a = nullptr;  // [rank, in_dim]
  const __nv_bfloat16* b = nullptr;  // [out_dim, rank]
  int rank = 0;
  int in_dim = 0;
  int out_dim = 0;
  int out_col_offset = 0;  // 0 for normal / gate_layer / fused gate_up; 12288 for unfused proj
  float scale = 1.0f;      // strength * (alpha / rank)
};

struct LoraLoadReport {
  int total_tensors = 0;
  int loaded_tensors = 0;
  int branch_count = 0;
  int max_rank = 0;
  std::vector<std::string> unmapped_keys;
};

// Pure-CPU key parser for unit tests and loader: returns true if recognized.
// block_idx = 0..31 for transformer blocks, -1 for non-block keys (currently txt_in.text_norm).
bool parse_lora_key(const std::string& raw_key, int& block_idx, LoraTarget& target,
                    int& out_col_offset, bool& is_a, bool& is_b, bool& is_alpha);

struct LoraStack {
  static constexpr int k_num_layers = 32;
  static constexpr int k_num_targets = static_cast<int>(LoraTarget::count);

  std::array<std::array<std::vector<LoraBranch>, k_num_targets>, k_num_layers> branches{};
  LoraLoadReport report{};
  Arena storage;
  Arena scratch;

  bool empty() const { return report.branch_count == 0; }
  bool has_block_qkv(int li) const;
  bool has_block_target(int li, LoraTarget t) const;
  bool has_any_gate_up() const;

  void clear();
  LoraLoadReport load(const std::vector<LoraSpec>& specs, cudaStream_t stream);

  // Accumulate all branches for (block li, target t) into y [rows, y_stride] (BF16).
  // x: [rows, in_dim] (BF16). Uses cuBLASLt BF16 GEMM with beta=1.0.
  void apply(int li, LoraTarget t, const __nv_bfloat16* x, __nv_bfloat16* y,
             int rows, int y_stride, cudaStream_t stream) const;
};

}  // namespace h3::qwen21_dit
