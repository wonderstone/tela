#pragma once

#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/linear.h"
#include "models/text/config.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace h3::text_encoder {

inline constexpr int slots = 3;
inline constexpr int vision_pieces = 3;
inline constexpr int vision_pieces_w4 = 5;
inline constexpr int w4_group = 32;

enum class WeightPrecision : std::uint8_t { int8, int4 };

class Pageable {
 public:
  explicit Pageable(std::size_t bytes);
  ~Pageable();
  Pageable(const Pageable&) = delete;
  Pageable& operator=(const Pageable&) = delete;
  std::byte* data() const { return data_; }
  std::size_t size() const { return size_; }

 private:
  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
};

struct Host {
  std::unique_ptr<Pinned> region;
  std::unique_ptr<Pageable> pageable;
  Pieces pieces;
  WeightPrecision precision = WeightPrecision::int8;
  int vision_piece_count = vision_pieces;
  Config config = qwen3_vl_32b();

  bool is_pinned() const { return region != nullptr; }
  std::byte* data() const { return region ? region->data() : pageable ? pageable->data() : nullptr; }
  std::size_t size() const { return region ? region->size() : pageable ? pageable->size() : 0; }
};

struct Layer {
  linear::Weight qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct W4Linear {
  const std::uint8_t* codes = nullptr;
  const std::uint16_t* params = nullptr;
  float* scale = nullptr;
  int rows = 0, cols = 0;
};

struct LayerW4 {
  W4Linear qkv, o, gate_up, down;
  const __nv_bfloat16 *ln1 = nullptr, *ln2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct VisionBlock {
  linear::Weight qkv, proj, fc1, fc2;
  const __nv_bfloat16 *norm1_w = nullptr, *norm1_b = nullptr, *norm2_w = nullptr, *norm2_b = nullptr;
};
struct Merger {
  linear::Weight fc1, fc2;
  const __nv_bfloat16 *norm_w = nullptr, *norm_b = nullptr;
};
struct Vision {
  linear::Weight patch;
  const __nv_bfloat16* pos = nullptr;
  VisionBlock blocks[vision_blocks];
  Merger deepstack[3], merger;
};

Host load(const Safetensors& checkpoint);
Host load_w4(const Safetensors& checkpoint, const std::filesystem::path& checkpoint_path = {});
bool is_convrot256_descriptor(const TensorView& descriptor);

Layer layer_at(const std::byte* slot, const Config& cfg = qwen3_vl_32b());
LayerW4 layer_w4_at(const std::byte* slot, const Config& cfg = qwen3_vl_32b());
Vision vision_at(std::span<const std::byte* const> slot_ptrs, const Config& cfg = qwen3_vl_32b());
Vision vision_at(const std::byte* v0, const std::byte* v1, const std::byte* v2, const Config& cfg = qwen3_vl_32b());

}
