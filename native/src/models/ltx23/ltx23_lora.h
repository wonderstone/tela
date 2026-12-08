#pragma once

#include "core/arena.h"
#include "models/ltx23/ltx23_config.h"
#include "models/ltx23/ltx23_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3::ltx23 {

struct LoadedLoraTensor {
  std::string canonical_target;  // e.g. "transformer_blocks.0.attn1.to_q" or "patchify_proj"
  std::vector<__nv_bfloat16> a;  // [rank, in_cols]
  std::vector<__nv_bfloat16> b;  // [out_rows, rank]
  int rank = 0;
  int rows = 0;
  int cols = 0;
  float alpha = 0.0f;            // Resolved alpha (per-layer scalar or header default; scale = strength * alpha / rank)
};

// Host-side parsed LoRA stack supporting Diffusers (lora_A/lora_B), Kohya (lora_down/lora_up),
// LTX-2.3 dynamic-rank Distilled LoRAs (.alpha per layer), and IC-LoRAs (reference_downscale_factor).
class LoraHostStack {
 public:
  void load(std::span<const LoraSpec> specs, int num_dit_blocks = 48);
  void clear();

  bool empty() const noexcept { return entries_.empty(); }
  int reference_downscale_factor() const noexcept { return ref_downscale_factor_; }
  int matched_tensor_count() const noexcept { return static_cast<int>(entries_.size()); }
  std::size_t total_device_bytes() const noexcept { return total_bytes_; }
  int max_rank() const noexcept { return max_rank_; }
  struct Entry {
    LoadedLoraTensor tensor;
    float strength = 1.0f;
  };
  const std::vector<Entry>& entries() const noexcept { return entries_; }

 private:
  friend class LoraDeviceStack;
  std::vector<Entry> entries_;
  int ref_downscale_factor_ = 1;
  int max_rank_ = 0;
  std::size_t total_bytes_ = 0;
};

// Ephemeral or hot-swapped GPU upload of a LoraHostStack with O(1) per-layer lookup and zero DiT reload.
class LoraDeviceStack {
 public:
  void upload(const LoraHostStack& host, cudaStream_t stream);
  void clear();

  std::span<const ops::LoraDelta> deltas_for(const std::string& canonical_target) const noexcept;
  int max_rank() const noexcept { return max_rank_; }
  bool empty() const noexcept { return by_target_.empty(); }

 private:
  Arena arena_;
  std::unordered_map<std::string, std::vector<ops::LoraDelta>> by_target_;
  int max_rank_ = 0;
};

// Returns every canonical DiT linear target name for `num_blocks` layers (also used by Kohya underscore normalization).
const std::unordered_map<std::string, std::string>& dit_underscore_to_canonical_map(int num_blocks = 48);

}  // namespace h3::ltx23
