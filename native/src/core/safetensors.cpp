#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include "core/os.h"

#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>

namespace h3 {
namespace {

struct DtypeInfo {
  Dtype dtype;
  const char* name;
  std::size_t size;
};
constexpr std::array<DtypeInfo, 9> kDtypes{{{Dtype::f32, "F32", 4}, {Dtype::f16, "F16", 2}, {Dtype::bf16, "BF16", 2},
                                            {Dtype::i8, "I8", 1},   {Dtype::u8, "U8", 1},   {Dtype::i32, "I32", 4},
                                            {Dtype::i64, "I64", 8}, {Dtype::f64, "F64", 8}, {Dtype::f8_e4m3, "F8_E4M3", 1}}};

const DtypeInfo& info(Dtype dtype) {
  return *std::find_if(kDtypes.begin(), kDtypes.end(), [&](const DtypeInfo& d) { return d.dtype == dtype; });
}

[[noreturn]] void fail(const std::filesystem::path& file, const std::string& what) {
  throw std::runtime_error(file.string() + ": " + what);
}

bool byte_size_checked(const std::vector<std::int64_t>& shape, std::size_t elem_bytes, std::size_t& out) {
  std::size_t bytes = elem_bytes;
  for (std::int64_t dim : shape) {
    if (dim < 0) return false;
    const auto u = static_cast<std::size_t>(dim);
    if (u != 0 && bytes > std::size_t(-1) / u) return false;
    bytes *= u;
  }
  out = bytes;
  return true;
}

}

Safetensors::Safetensors(const std::filesystem::path& file) : file_(file) {
  auto mapped = std::make_unique<os::MappedFile>(file);
  if (mapped->size() < 8) fail(file, "not a safetensors file (shorter than the 8-byte header length)");
  map_bytes_ = mapped->size();
  const std::byte* bytes = mapped->data();
    std::uint64_t header_bytes;
    std::memcpy(&header_bytes, bytes, 8);
    if (header_bytes > map_bytes_ - 8) fail(file, "header length " + std::to_string(header_bytes) + " runs past the file");
    const std::byte* data = bytes + 8 + header_bytes;
    const std::size_t data_bytes = map_bytes_ - 8 - header_bytes;

    const auto header = nlohmann::ordered_json::parse(reinterpret_cast<const char*>(bytes + 8),
                                                      reinterpret_cast<const char*>(data), nullptr, false);
    if (!header.is_object()) fail(file, "malformed header");
    for (const auto& [name, entry] : header.items()) {
      if (name == "__metadata__") {
        if (entry.is_object()) {
          for (const auto& [k, v] : entry.items()) {
            if (v.is_string()) metadata_.emplace(k, v.get<std::string>());
            else if (v.is_number() || v.is_boolean()) metadata_.emplace(k, v.dump());
          }
        }
        continue;
      }
      const std::string who = "tensor " + name + ": ";
      if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") || !entry.contains("data_offsets") ||
          !entry["dtype"].is_string() || !entry["shape"].is_array() || !entry["data_offsets"].is_array() ||
          entry["data_offsets"].size() != 2)
        fail(file, who + "malformed entry");

      const std::string dtype_name = entry["dtype"];
      const auto found = std::find_if(kDtypes.begin(), kDtypes.end(), [&](const DtypeInfo& d) { return dtype_name == d.name; });
      if (found == kDtypes.end()) fail(file, who + "unsupported dtype " + dtype_name);

      TensorView view{.dtype = found->dtype};
      for (const auto& dim : entry["shape"]) {
        if (!dim.is_number_unsigned()) fail(file, who + "malformed shape");
        view.shape.push_back(dim.get<std::int64_t>());
      }
      const auto& offsets = entry["data_offsets"];
      if (!offsets[0].is_number_unsigned() || !offsets[1].is_number_unsigned()) fail(file, who + "malformed data_offsets");
      const std::size_t begin = offsets[0], end = offsets[1];
      if (begin > end || end > data_bytes) fail(file, who + "data_offsets run past the file");
      view.bytes = end - begin;
      std::size_t expected_bytes = 0;
      if (!byte_size_checked(view.shape, found->size, expected_bytes) || view.bytes != expected_bytes)
        fail(file, who + "data_offsets disagree with shape and dtype");
      view.data = data + begin;

      names_.push_back(name);
      tensors_.emplace(name, std::move(view));
    }

  map_ = mapped.release();
}

Safetensors::~Safetensors() {
  delete static_cast<os::MappedFile*>(map_);
}

const char* dtype_name(Dtype dtype) { return info(dtype).name; }

float f8_e4m3_to_f32(std::uint8_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x80u) << 24;
  const std::uint32_t exp = (bits >> 3) & 0x0Fu;
  const std::uint32_t mant = bits & 0x07u;
  std::uint32_t out_bits = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      out_bits = sign;
    } else {
      // Subnormal FP8 E4M3FN: (-1)^s * mant * 2^-9
      std::uint32_t e = 127u - 6u - 3u;
      std::uint32_t m = mant;
      while ((m & 0x08u) == 0u) {
        m <<= 1;
        --e;
      }
      out_bits = sign | (e << 23) | ((m & 0x07u) << 20);
    }
  } else if (exp == 15u && mant == 7u) {
    out_bits = sign | 0x7FC00000u;
  } else {
    out_bits = sign | ((exp + 120u) << 23) | (mant << 20);
  }
  float f = 0.f;
  std::memcpy(&f, &out_bits, sizeof(f));
  return f;
}

Safetensors::Safetensors(Safetensors&& other) noexcept
    : file_(std::move(other.file_)), map_(other.map_), map_bytes_(other.map_bytes_), names_(std::move(other.names_)),
      tensors_(std::move(other.tensors_)), metadata_(std::move(other.metadata_)) {
  other.map_ = nullptr;
  other.map_bytes_ = 0;
}

bool Safetensors::has(std::string_view name) const {
  return tensors_.find(std::string(name)) != tensors_.end();
}

const TensorView& Safetensors::at(std::string_view name) const {
  const auto found = tensors_.find(std::string(name));
  if (found == tensors_.end()) fail(file_, "no tensor " + std::string(name));
  return found->second;
}

void Safetensors::advise_dontneed(const std::byte* data, std::size_t bytes) const noexcept {
  const auto* mapped = static_cast<const os::MappedFile*>(map_);
  if (!mapped || mapped->empty()) return;
  if (!data) { mapped->advise_dontneed(); return; }
  const std::byte* base = mapped->data();
  if (data < base || data >= base + mapped->size()) return;
  mapped->advise_dontneed(static_cast<std::size_t>(data - base), bytes);
}

void write_safetensors(const std::filesystem::path& file, std::span<const std::pair<std::string, TensorView>> tensors) {

  std::vector<const std::pair<std::string, TensorView>*> order;
  for (const auto& tensor : tensors) order.push_back(&tensor);
  std::stable_sort(order.begin(), order.end(),
                   [](auto* a, auto* b) { return info(a->second.dtype).size > info(b->second.dtype).size; });

  nlohmann::ordered_json header = nlohmann::ordered_json::object();
  std::size_t offset = 0;
  for (const auto* tensor : order) {
    const auto& [name, view] = *tensor;
    std::size_t expected_bytes = 0;
    if (!byte_size_checked(view.shape, info(view.dtype).size, expected_bytes) || view.bytes != expected_bytes)
      fail(file, "tensor " + name + ": bytes disagree with shape and dtype");
    header[name] = {{"dtype", info(view.dtype).name}, {"shape", view.shape}, {"data_offsets", {offset, offset + view.bytes}}};
    offset += view.bytes;
  }
  std::string text = header.dump();
  text.resize((text.size() + 7) / 8 * 8, ' ');

  std::ofstream out(file, std::ios::binary | std::ios::trunc);
  const std::uint64_t header_bytes = text.size();
  out.write(reinterpret_cast<const char*>(&header_bytes), 8);
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  for (const auto* tensor : order) out.write(reinterpret_cast<const char*>(tensor->second.data), static_cast<std::streamsize>(tensor->second.bytes));
  out.close();
  if (!out) fail(file, "cannot write");
}

namespace {

const TensorView& require_elems(const Safetensors& file, std::string_view name, std::size_t count, std::size_t elem_bytes) {
  const TensorView& v = file.at(name);
  if (v.bytes != count * elem_bytes)
    throw std::runtime_error(std::string(name) + ": got " + std::to_string(v.bytes) + " bytes, expected " +
                             std::to_string(count * elem_bytes));
  return v;
}

}

void read_into(const Safetensors& file, std::string_view name, float* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype == Dtype::f32) {
    require_elems(file, name, count, 4);
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f16) {
    require_elems(file, name, count, 2);
    const auto* src = reinterpret_cast<const __half*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __half2float(src[i]);
  } else if (v.dtype == Dtype::bf16) {
    require_elems(file, name, count, 2);
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __bfloat162float(src[i]);
  } else if (v.dtype == Dtype::f8_e4m3) {
    require_elems(file, name, count, 1);
    const auto* src = reinterpret_cast<const std::uint8_t*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = f8_e4m3_to_f32(src[i]);
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for float read");
  }
}

void read_into(const Safetensors& file, std::string_view name, __half* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype == Dtype::f16) {
    require_elems(file, name, count, 2);
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f32) {
    require_elems(file, name, count, 4);
    const auto* src = reinterpret_cast<const float*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2half_rn(src[i]);
  } else if (v.dtype == Dtype::bf16) {
    require_elems(file, name, count, 2);
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2half_rn(__bfloat162float(src[i]));
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for fp16 read");
  }
}

void read_into(const Safetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype == Dtype::bf16) {
    require_elems(file, name, count, 2);
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f32) {
    require_elems(file, name, count, 4);
    const auto* src = reinterpret_cast<const float*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2bfloat16_rn(src[i]);
  } else if (v.dtype == Dtype::f16) {
    require_elems(file, name, count, 2);
    const auto* src = reinterpret_cast<const __half*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
  } else if (v.dtype == Dtype::f8_e4m3) {
    require_elems(file, name, count, 1);
    const auto* src = reinterpret_cast<const std::uint8_t*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2bfloat16_rn(f8_e4m3_to_f32(src[i]));
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for bf16 read");
  }
}

void read_into(const Safetensors& file, std::string_view name, std::int8_t* dst, std::size_t count) {
  const TensorView& v = file.at(name);
  if (v.dtype != Dtype::i8) throw std::runtime_error(std::string(name) + ": expected I8 tensor");
  require_elems(file, name, count, 1);
  std::memcpy(dst, v.data, v.bytes);
}

namespace {

void read_view_into(const TensorView& v, std::string_view name, float* dst, std::size_t count) {
  if (v.dtype == Dtype::f32) {
    if (v.bytes != count * 4) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f16) {
    if (v.bytes != count * 2) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    const auto* src = reinterpret_cast<const __half*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __half2float(src[i]);
  } else if (v.dtype == Dtype::bf16) {
    if (v.bytes != count * 2) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __bfloat162float(src[i]);
  } else if (v.dtype == Dtype::f8_e4m3) {
    if (v.bytes != count) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    const auto* src = reinterpret_cast<const std::uint8_t*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = f8_e4m3_to_f32(src[i]);
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for float read");
  }
}

void read_view_into(const TensorView& v, std::string_view name, __half* dst, std::size_t count) {
  if (v.dtype == Dtype::f16) {
    if (v.bytes != count * 2) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f32) {
    if (v.bytes != count * 4) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    const auto* src = reinterpret_cast<const float*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2half_rn(src[i]);
  } else if (v.dtype == Dtype::bf16) {
    if (v.bytes != count * 2) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    const auto* src = reinterpret_cast<const __nv_bfloat16*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2half_rn(__bfloat162float(src[i]));
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for fp16 read");
  }
}

void read_view_into(const TensorView& v, std::string_view name, __nv_bfloat16* dst, std::size_t count) {
  if (v.dtype == Dtype::bf16) {
    if (v.bytes != count * 2) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    std::memcpy(dst, v.data, v.bytes);
  } else if (v.dtype == Dtype::f32) {
    if (v.bytes != count * 4) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    const auto* src = reinterpret_cast<const float*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2bfloat16_rn(src[i]);
  } else if (v.dtype == Dtype::f16) {
    if (v.bytes != count * 2) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    const auto* src = reinterpret_cast<const __half*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
  } else if (v.dtype == Dtype::f8_e4m3) {
    if (v.bytes != count) throw std::runtime_error(std::string(name) + ": byte count mismatch");
    const auto* src = reinterpret_cast<const std::uint8_t*>(v.data);
    for (std::size_t i = 0; i < count; ++i) dst[i] = __float2bfloat16_rn(f8_e4m3_to_f32(src[i]));
  } else {
    throw std::runtime_error(std::string(name) + ": unsupported dtype for bf16 read");
  }
}

void read_view_into(const TensorView& v, std::string_view name, std::int8_t* dst, std::size_t count) {
  if (v.dtype != Dtype::i8) throw std::runtime_error(std::string(name) + ": expected I8 tensor");
  if (v.bytes != count) throw std::runtime_error(std::string(name) + ": byte count mismatch");
  std::memcpy(dst, v.data, v.bytes);
}

}

ShardedSafetensors::ShardedSafetensors(const std::filesystem::path& path) : root_(path) {
  namespace fs = std::filesystem;
  std::vector<fs::path> shard_files;
  if (fs::is_regular_file(path) && path.extension() == ".safetensors") {
    shard_files.push_back(path);
  } else {
    fs::path index_file;
    fs::path dir = fs::is_directory(path) ? path : path.parent_path();
    if (fs::is_regular_file(path) && path.extension() == ".json") {
      index_file = path;
    } else if (fs::is_directory(path)) {
      for (const auto& entry : fs::directory_iterator(path)) {
        if (!entry.is_regular_file()) continue;
        const std::string fn = entry.path().filename().string();
        if (fn.ends_with(".safetensors.index.json")) {
          index_file = entry.path();
          break;
        }
      }
    }
    if (!index_file.empty()) {
      std::ifstream in(index_file);
      if (!in) fail(index_file, "cannot open safetensors index");
      const auto j = nlohmann::json::parse(in, nullptr, false);
      if (!j.is_object() || !j.contains("weight_map") || !j["weight_map"].is_object())
        fail(index_file, "malformed safetensors index (missing weight_map)");
      std::unordered_map<std::string, std::size_t> seen;
      for (const auto& [k, v] : j["weight_map"].items()) {
        if (!v.is_string()) fail(index_file, "non-string shard filename in weight_map");
        const std::string rel = v.get<std::string>();
        if (seen.find(rel) == seen.end()) {
          seen.emplace(rel, shard_files.size());
          shard_files.push_back(dir / rel);
        }
      }
      std::sort(shard_files.begin(), shard_files.end());
    } else if (fs::is_directory(path)) {
      for (const auto& entry : fs::directory_iterator(path)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors")
          shard_files.push_back(entry.path());
      }
      std::sort(shard_files.begin(), shard_files.end());
    }
  }
  if (shard_files.empty()) fail(path, "no safetensors shards found");

  shards_.reserve(shard_files.size());
  for (std::size_t si = 0; si < shard_files.size(); ++si) {
    shards_.emplace_back(shard_files[si]);
    for (const std::string& name : shards_.back().names()) {
      if (shard_of_.find(name) == shard_of_.end()) {
        shard_of_.emplace(name, si);
        names_.push_back(name);
      }
    }
  }
}

bool ShardedSafetensors::has(std::string_view name) const {
  return shard_of_.find(std::string(name)) != shard_of_.end();
}

const TensorView& ShardedSafetensors::at(std::string_view name) const {
  const auto it = shard_of_.find(std::string(name));
  if (it == shard_of_.end()) fail(root_, "no tensor " + std::string(name));
  return shards_[it->second].at(name);
}

void ShardedSafetensors::advise_dontneed() const noexcept {
  for (const auto& s : shards_) s.advise_dontneed();
}

void read_into(const ShardedSafetensors& file, std::string_view name, float* dst, std::size_t count) {
  read_view_into(file.at(name), name, dst, count);
}
void read_into(const ShardedSafetensors& file, std::string_view name, __half* dst, std::size_t count) {
  read_view_into(file.at(name), name, dst, count);
}
void read_into(const ShardedSafetensors& file, std::string_view name, __nv_bfloat16* dst, std::size_t count) {
  read_view_into(file.at(name), name, dst, count);
}
void read_into(const ShardedSafetensors& file, std::string_view name, std::int8_t* dst, std::size_t count) {
  read_view_into(file.at(name), name, dst, count);
}

}

