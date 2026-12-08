#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3 {

enum class Dtype : std::uint8_t { f32, f16, bf16, i8, u8, i32, i64, f64, f8_e4m3 };
const char* dtype_name(Dtype dtype);
float f8_e4m3_to_f32(std::uint8_t bits) noexcept;

struct TensorView {
  Dtype dtype;
  std::vector<std::int64_t> shape;
  const std::byte* data = nullptr;
  std::size_t bytes = 0;
};

class Safetensors {
 public:
  explicit Safetensors(const std::filesystem::path& file);
  ~Safetensors();
  Safetensors(const Safetensors&) = delete;
  Safetensors& operator=(const Safetensors&) = delete;
  Safetensors(Safetensors&& other) noexcept;

  bool has(std::string_view name) const;
  const TensorView& at(std::string_view name) const;
  const std::vector<std::string>& names() const { return names_; }
  const std::unordered_map<std::string, std::string>& metadata() const { return metadata_; }
  void advise_dontneed(const std::byte* data = nullptr, std::size_t bytes = 0) const noexcept;

 private:
  std::filesystem::path file_;
  void* map_ = nullptr;
  std::size_t map_bytes_ = 0;
  std::vector<std::string> names_;
  std::unordered_map<std::string, TensorView> tensors_;
  std::unordered_map<std::string, std::string> metadata_;
};

void read_into(const Safetensors& file, std::string_view name, float* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count);
void read_into(const Safetensors& file, std::string_view name, std::int8_t* dst, std::size_t count);

template <class T>
std::vector<T> read_as(const Safetensors& file, std::string_view name) {
  const TensorView& v = file.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
  std::vector<T> out(count);
  read_into(file, name, out.data(), count);
  return out;
}

void write_safetensors(const std::filesystem::path& file, std::span<const std::pair<std::string, TensorView>> tensors);

class ShardedSafetensors {
 public:
  explicit ShardedSafetensors(const std::filesystem::path& path);
  ~ShardedSafetensors() = default;
  ShardedSafetensors(const ShardedSafetensors&) = delete;
  ShardedSafetensors& operator=(const ShardedSafetensors&) = delete;
  ShardedSafetensors(ShardedSafetensors&&) noexcept = default;

  bool has(std::string_view name) const;
  const TensorView& at(std::string_view name) const;
  const std::vector<std::string>& names() const { return names_; }
  void advise_dontneed() const noexcept;

 private:
  std::filesystem::path root_;
  std::vector<Safetensors> shards_;
  std::vector<std::string> names_;
  std::unordered_map<std::string, std::size_t> shard_of_;
};

void read_into(const ShardedSafetensors& file, std::string_view name, float* dst, std::size_t count);
void read_into(const ShardedSafetensors& file, std::string_view name, __half* dst, std::size_t count);
void read_into(const ShardedSafetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count);
void read_into(const ShardedSafetensors& file, std::string_view name, std::int8_t* dst, std::size_t count);

template <class T>
std::vector<T> read_as(const ShardedSafetensors& file, std::string_view name) {
  const TensorView& v = file.at(name);
  std::size_t count = 1;
  for (std::int64_t d : v.shape) count *= static_cast<std::size_t>(d);
  std::vector<T> out(count);
  read_into(file, name, out.data(), count);
  return out;
}

}
