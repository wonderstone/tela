#pragma once

#include "core/os.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3::gguf {

// Subset of GGML tensor types needed for Qwen-Image-2.1 and general GGUF checkpoints.
enum class TensorType : std::uint32_t {
  f32 = 0,
  f16 = 1,
  q8_0 = 8,
  q4_k = 12,
  q5_k = 13,
  q6_k = 14,
  bf16 = 30,
};

struct TensorInfo {
  std::string name;
  std::vector<std::int64_t> ggml_dims;  // inner-first [ne0, ne1, ...] as stored in GGUF
  std::vector<std::int64_t> shape;      // row-major outer-first [..., ne1, ne0] matching Safetensors
  std::uint32_t raw_type = 0;
  std::uint64_t offset = 0;             // byte offset from tensor data start
  std::size_t bytes = 0;                // byte size of encoded tensor data
  const std::byte* data = nullptr;      // pointer into mapped GGUF file

  std::uint64_t numel() const;
};

struct MetadataValue {
  std::uint32_t type = 0;
  std::string str_val;
  std::int64_t i64_val = 0;
  std::uint64_t u64_val = 0;
  double f64_val = 0.0;
  bool bool_val = false;
};

enum class QwenImageArch : std::uint8_t {
  unknown = 0,
  qwen_image_1x = 1,
  qwen_image_2_1 = 2,
};

std::string_view tensor_type_name(std::uint32_t raw_type);
std::size_t block_size_for_type(std::uint32_t raw_type);
std::size_t type_size_for_type(std::uint32_t raw_type);
std::size_t tensor_nbytes(std::uint32_t raw_type, const std::vector<std::int64_t>& ggml_dims);

// Dequantize a contiguous tensor (or row slice) to FP32. Supports F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K.
void dequantize_to_f32(std::uint32_t raw_type, const std::byte* src, std::size_t numel, float* dst);

class GgufFile {
 public:
  explicit GgufFile(const std::filesystem::path& path);

  std::uint32_t version() const { return version_; }
  std::uint64_t alignment() const { return alignment_; }
  std::size_t data_offset() const { return data_offset_; }
  std::size_t file_size() const { return file_.size(); }

  bool has_metadata(std::string_view key) const;
  std::optional<std::string> metadata_string(std::string_view key) const;
  std::optional<std::uint64_t> metadata_u64(std::string_view key) const;
  std::optional<std::int64_t> metadata_i64(std::string_view key) const;
  std::optional<double> metadata_f64(std::string_view key) const;

  const std::vector<TensorInfo>& tensors() const { return tensors_; }
  bool has_tensor(std::string_view name) const;
  const TensorInfo& tensor(std::string_view name) const;

  std::vector<float> read_f32(std::string_view name) const;

 private:
  os::MappedFile file_;
  std::uint32_t version_ = 0;
  std::uint64_t alignment_ = 32;
  std::size_t data_offset_ = 0;
  std::unordered_map<std::string, MetadataValue> metadata_;
  std::vector<TensorInfo> tensors_;
  std::unordered_map<std::string, std::size_t> tensor_index_;
};

QwenImageArch detect_qwen_image_arch(const GgufFile& file);
void require_qwen_image_2_1(const GgufFile& file);

struct UnpackCacheResult {
  std::filesystem::path cache_path;
  bool cache_hit = false;
  std::size_t tensor_count = 0;
  std::size_t convrot_int8_tensors = 0;
  std::size_t bf16_tensors = 0;
  std::size_t total_bytes = 0;
};

// Unpack a GGUF checkpoint into a standard ConvRot-256 INT8 + BF16 safetensors disk cache.
// 2D quantized weights (Q8_0/Q4_K/Q6_K) with cols % 256 == 0 are dequantized, rotated by H256,
// and quantized per-row to I8 + F32 weight_scale + comfy_quant descriptor; all other tensors are stored as BF16.
UnpackCacheResult unpack_to_convrot_safetensors(const std::filesystem::path& gguf_path,
                                                const std::filesystem::path& cache_path,
                                                bool require_qwen21 = true);

}
