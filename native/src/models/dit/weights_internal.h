#pragma once

#include "core/math.h"
#include "models/dit/model.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace h3::model::detail {

inline constexpr std::string_view root = "model.diffusion_model.";

class PinnedUploader;

struct Load {
  const std::filesystem::path& path;
  const Safetensors& file;
  const lora::Stack& stack;
  Heap& heap;
  cudaStream_t stream;
  PinnedUploader* uploader = nullptr;
  std::string_view root = detail::root;
  const std::filesystem::path* overlay_path = nullptr;
  const Safetensors* overlay = nullptr;
  std::string_view overlay_root = "";
  mutable std::size_t overlay_hits = 0;
  float* values = nullptr;
  void* stage = nullptr;
  void* factors = nullptr;
  float* adaln_values = nullptr;
  void* adaln_factors = nullptr;
  const struct AdalnBasis* adaln_basis = nullptr;
  mutable bool warned_adaln_lora_skip = false;

  std::byte* block_stage = nullptr;
  std::size_t block_base_offset = 0;
  std::size_t block_stage_bytes = 0;

  void* alloc(std::size_t bytes, std::size_t align = 256) const {
    if (!block_stage) return heap.alloc(bytes, align);
    void* va = heap.alloc_unmapped(bytes, align);
    const std::size_t intra = std::uintptr_t(va) - (heap.base_address() + block_base_offset);
    if (intra + bytes > block_stage_bytes)
      throw std::runtime_error("model::load: unmapped block exceeds single-block staging buffer");
    return block_stage + intra;
  }
};

struct ResolvedTensor {
  const Safetensors* file = nullptr;
  const std::filesystem::path* path = nullptr;
  std::string name;
};

std::string_view detect_root(const Safetensors& file);
std::string_view detect_overlay_root(const Safetensors& file);
std::string strip_diffusion_prefix(std::string_view key);
ResolvedTensor resolve_tensor(const Load& l, std::string_view rel_name, bool count_hit = true);
bool has_tensor(const Load& l, std::string_view rel_name);

const TensorView& expect(const Safetensors& file, const std::filesystem::path& path, const std::string& name,
                         Dtype dtype, const std::vector<std::int64_t>& shape);
const TensorView& expect_float(const Safetensors& file, const std::filesystem::path& path, const std::string& name,
                               const std::vector<std::int64_t>& shape);
void upload(const Load& l, void* to, const void* from, std::size_t bytes);
void drain_uploader(const Load& l);

template <class T>
T* upload(const Load& l, const std::string& name, const std::vector<std::int64_t>& shape) {
  constexpr Dtype target_dtype = std::is_same_v<T, float> ? Dtype::f32 : Dtype::bf16;
  const ResolvedTensor res = resolve_tensor(l, name);
  const TensorView& view = expect_float(*res.file, *res.path, res.name, shape);
  std::size_t count = 1;
  for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
  const std::size_t bytes = count * sizeof(T);
  void* to = l.alloc(bytes);
  if (view.dtype == target_dtype) {
    upload(l, to, view.data, view.bytes);
  } else {
    std::vector<T> converted(count);
    read_into(*res.file, res.name, converted.data(), count);
    upload(l, to, converted.data(), bytes);
  }
  return static_cast<T*>(to);
}

int reserve_adaln_fold(Load& l, Arena& scratch);
const __nv_bfloat16* load_adaln(const Load& l, const lora::Linear& projection);
const float* upload_adaln_bias(const Load& l, const std::string& name, std::int64_t count);
linear::Weight wrap_weight(void* memory, linear::Format format, int rows, int cols);
linear::Format check_linear(const Load& l, const lora::Linear& linear);
void check_counts(const Load& l);
void load_folded_fp32(const Load& l, const lora::Linear& linear);
std::size_t block_header_bytes();
void load_block_header(const Load& l, int i, Block& block);
void finish_block(Model& model, Load& l, int i, std::byte* stage_buf);
int pick_resident_blocks(std::size_t effective_budget_bytes, std::size_t non_block_bytes,
                         const std::array<std::size_t, block_count>& aligned_block_bytes,
                         std::size_t max_block_raw, std::size_t scratch_full, std::size_t scratch_stream);

template <class LinearBytesFn, class OnPlanFn, class LoadLinearFn, class OnBlockFn>
int load_dit_blocks(Model& model, Load& l, Heap& scratch, std::size_t effective_budget_bytes, std::size_t scratch_full,
                    LinearBytesFn&& linear_bytes_fn, OnPlanFn&& on_plan_fn, LoadLinearFn&& load_linear_fn,
                    OnBlockFn&& on_block_fn) {
  Weights& w = model.weights;
  const std::size_t gran = model.heap.granularity();
  const std::size_t hdr_bytes = block_header_bytes();
  std::array<std::size_t, block_count> aligned_bytes{};
  std::size_t max_block_raw = 0, total_logical = w.non_block_bytes;
  for (int i = 0; i < block_count; ++i) {
    std::size_t raw = hdr_bytes;
    for (int j = 0; j < 4; ++j) raw = round_up(raw, std::size_t(256)) + linear_bytes_fn(i, j);
    max_block_raw = std::max(max_block_raw, raw);
    aligned_bytes[i] = round_up(raw, gran);
    total_logical += aligned_bytes[i];
  }
  const int resident = pick_resident_blocks(effective_budget_bytes, w.non_block_bytes, aligned_bytes, max_block_raw,
                                            scratch_full, scratch_full + round_up(max_block_raw, gran));
  on_plan_fn(resident);
  std::byte* stage_buf = nullptr;
  if (resident < block_count) {
    model.heap.reserve_host(total_logical);
    stage_buf = static_cast<std::byte*>(scratch.alloc(max_block_raw, 256));
  }
  for (int i = 0; i < block_count; ++i) {
    model.heap.align_granularity();
    w.block_offset[i] = model.heap.used();
    if (i >= resident) {
      l.block_stage = stage_buf;
      l.block_base_offset = w.block_offset[i];
      l.block_stage_bytes = max_block_raw;
    }
    Block& block = w.blocks[i];
    load_block_header(l, i, block);
    linear::Weight* slots[4] = {&block.qkv, &block.out, &block.fc1, &block.fc2};
    for (int j = 0; j < 4; ++j) *slots[j] = load_linear_fn(i, j, std::size_t(i) * 4 + j);
    finish_block(model, l, i, stage_buf);
    on_block_fn(i);
  }
  return resident;
}

int load_w4a4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                     bool self_contained, const W4A4LoadOptions& w4a4, const std::vector<lora::Linear>& linears,
                     std::size_t effective_budget_bytes, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                     std::size_t blk_factor_bytes, std::chrono::steady_clock::time_point t_load_start);

}
