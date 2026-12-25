#include "models/drama3/gguf_q4km.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace h3::drama3 {

namespace {

std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b, const char* context) {
  if (a != 0 && b > (std::numeric_limits<std::uint64_t>::max() / a)) {
    throw std::runtime_error(std::string("drama3 gguf: integer overflow in ") + context);
  }
  return a * b;
}

std::size_t checked_align_up(std::size_t offset, std::uint64_t align) {
  if (align == 0 || (align & (align - 1u)) != 0u) {
    throw std::runtime_error("drama3 gguf: alignment must be a non-zero power of two");
  }
  if (align > std::uint64_t(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("drama3 gguf: alignment exceeds size_t");
  }
  const std::size_t a = static_cast<std::size_t>(align);
  const std::size_t rem = offset % a;
  if (rem == 0) return offset;
  const std::size_t pad = a - rem;
  if (offset > std::numeric_limits<std::size_t>::max() - pad) {
    throw std::runtime_error("drama3 gguf: alignment overflow");
  }
  return offset + pad;
}

class BinaryReader {
 public:
  BinaryReader(const std::byte* data, std::size_t size_bytes) : data_(data), size_(size_bytes) {}

  std::size_t pos() const noexcept { return pos_; }
  std::size_t remaining() const noexcept { return size_ - pos_; }

  template <class T>
  T read() {
    if (remaining() < sizeof(T)) {
      throw std::runtime_error("drama3 gguf: unexpected end of file");
    }
    T val{};
    std::memcpy(&val, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return val;
  }

  std::string read_string() {
    const std::uint64_t len = read<std::uint64_t>();
    if (len > k_gguf_max_string_bytes || len > remaining()) {
      throw std::runtime_error("drama3 gguf: invalid string length");
    }
    std::string out(reinterpret_cast<const char*>(data_ + pos_), static_cast<std::size_t>(len));
    pos_ += static_cast<std::size_t>(len);
    return out;
  }

  MetadataType read_metadata_type() {
    const std::uint32_t raw = read<std::uint32_t>();
    if (raw > static_cast<std::uint32_t>(MetadataType::float64)) {
      throw std::runtime_error("drama3 gguf: unknown metadata value type " + std::to_string(raw));
    }
    return static_cast<MetadataType>(raw);
  }

  void skip_value(MetadataType vtype, int depth) {
    if (depth > k_gguf_max_array_depth) {
      throw std::runtime_error("drama3 gguf: metadata array nesting exceeds limit");
    }
    switch (vtype) {
      case MetadataType::uint8:
      case MetadataType::int8:
        (void)read<std::uint8_t>();
        return;
      case MetadataType::boolean: {
        const std::uint8_t b = read<std::uint8_t>();
        if (b > 1u) throw std::runtime_error("drama3 gguf: invalid boolean metadata byte");
        return;
      }
      case MetadataType::uint16:
      case MetadataType::int16:
        (void)read<std::uint16_t>();
        return;
      case MetadataType::uint32:
      case MetadataType::int32:
      case MetadataType::float32:
        (void)read<std::uint32_t>();
        return;
      case MetadataType::uint64:
      case MetadataType::int64:
      case MetadataType::float64:
        (void)read<std::uint64_t>();
        return;
      case MetadataType::string:
        (void)read_string();
        return;
      case MetadataType::array: {
        const MetadataType elem_type = read_metadata_type();
        const std::uint64_t count = read<std::uint64_t>();
        if (count > remaining()) {
          throw std::runtime_error("drama3 gguf: metadata array count exceeds remaining bytes");
        }
        for (std::uint64_t i = 0; i < count; ++i) {
          skip_value(elem_type, depth + 1);
        }
        return;
      }
    }
    throw std::runtime_error("drama3 gguf: unknown metadata value type");
  }

  MetadataValue read_value(MetadataType vtype) {
    MetadataValue mv;
    mv.type = vtype;
    switch (vtype) {
      case MetadataType::uint8:
        mv.u64_val = read<std::uint8_t>();
        mv.i64_val = static_cast<std::int64_t>(mv.u64_val);
        return mv;
      case MetadataType::int8:
        mv.i64_val = read<std::int8_t>();
        return mv;
      case MetadataType::uint16:
        mv.u64_val = read<std::uint16_t>();
        mv.i64_val = static_cast<std::int64_t>(mv.u64_val);
        return mv;
      case MetadataType::int16:
        mv.i64_val = read<std::int16_t>();
        return mv;
      case MetadataType::uint32:
        mv.u64_val = read<std::uint32_t>();
        mv.i64_val = static_cast<std::int64_t>(mv.u64_val);
        return mv;
      case MetadataType::int32:
        mv.i64_val = read<std::int32_t>();
        return mv;
      case MetadataType::uint64:
        mv.u64_val = read<std::uint64_t>();
        return mv;
      case MetadataType::int64:
        mv.i64_val = read<std::int64_t>();
        return mv;
      case MetadataType::float32:
        mv.f64_val = static_cast<double>(read<float>());
        return mv;
      case MetadataType::float64:
        mv.f64_val = read<double>();
        return mv;
      case MetadataType::boolean: {
        const std::uint8_t b = read<std::uint8_t>();
        if (b > 1u) throw std::runtime_error("drama3 gguf: invalid boolean metadata byte");
        mv.bool_val = (b != 0u);
        return mv;
      }
      case MetadataType::string:
        mv.str_val = read_string();
        return mv;
      case MetadataType::array: {
        const MetadataType elem_type = read_metadata_type();
        const std::uint64_t count = read<std::uint64_t>();
        if (count > remaining()) {
          throw std::runtime_error("drama3 gguf: metadata array count exceeds remaining bytes");
        }
        mv.array_elem_type = elem_type;
        mv.array_count = count;
        mv.array_data_offset_bytes = pos();
        for (std::uint64_t i = 0; i < count; ++i) {
          skip_value(elem_type, 1);
        }
        return mv;
      }
    }
    throw std::runtime_error("drama3 gguf: unknown metadata value type");
  }

 private:
  const std::byte* data_;
  std::size_t size_;
  std::size_t pos_ = 0;
};

void dequant_q5_k_block_fp32(const BlockQ5K& block, float* dst) noexcept {
  const float d = fp16_to_fp32(block.d);
  const float dmin = fp16_to_fp32(block.dmin);
  const std::uint8_t* q = block.qs;
  int is = 0;
  std::uint8_t u1 = 1u;
  std::uint8_t u2 = 2u;

  for (int j = 0; j < k_qk_k; j += 64) {
    std::uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
    unpack_scale_min_k4(is + 0, block.scales, sc1, m1);
    unpack_scale_min_k4(is + 1, block.scales, sc2, m2);
    const float d1 = d * static_cast<float>(sc1);
    const float dm1 = dmin * static_cast<float>(m1);
    const float d2 = d * static_cast<float>(sc2);
    const float dm2 = dmin * static_cast<float>(m2);

    for (int l = 0; l < 32; ++l) {
      const std::uint8_t ql = static_cast<std::uint8_t>((q[l] & 0x0Fu) | ((block.qh[l] & u1) ? 16u : 0u));
      dst[j + l] = d1 * static_cast<float>(ql) - dm1;
    }
    for (int l = 0; l < 32; ++l) {
      const std::uint8_t qh_hi = static_cast<std::uint8_t>((q[l] >> 4) | ((block.qh[l] & u2) ? 16u : 0u));
      dst[j + 32 + l] = d2 * static_cast<float>(qh_hi) - dm2;
    }
    q += 32;
    is += 2;
    u1 = static_cast<std::uint8_t>(u1 << 2);
    u2 = static_cast<std::uint8_t>(u2 << 2);
  }
}

}  // namespace

MappedFileView::MappedFileView(const std::filesystem::path& path) {
#ifdef _WIN32
  HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
  if (file == INVALID_HANDLE_VALUE) {
    throw std::runtime_error("drama3 gguf: cannot open '" + path.string() + "'");
  }
  LARGE_INTEGER sz{};
  if (!GetFileSizeEx(file, &sz) || sz.QuadPart < 0) {
    CloseHandle(file);
    throw std::runtime_error("drama3 gguf: cannot stat '" + path.string() + "'");
  }
  size_bytes_ = static_cast<std::size_t>(sz.QuadPart);
  if (size_bytes_ == 0) {
    CloseHandle(file);
    return;
  }
  HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!map) {
    CloseHandle(file);
    throw std::runtime_error("drama3 gguf: CreateFileMappingW failed for '" + path.string() + "'");
  }
  void* view = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
  if (!view) {
    CloseHandle(map);
    CloseHandle(file);
    throw std::runtime_error("drama3 gguf: MapViewOfFile failed for '" + path.string() + "'");
  }
  data_ = static_cast<const std::byte*>(view);
  file_handle_ = file;
  map_handle_ = map;
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) {
    throw std::runtime_error("drama3 gguf: cannot open '" + path.string() + "': " + std::strerror(errno));
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int err = errno;
    ::close(fd);
    throw std::runtime_error("drama3 gguf: cannot stat '" + path.string() + "': " + std::strerror(err));
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error("drama3 gguf: '" + path.string() + "' is not a regular file");
  }
  if (st.st_size < 0) {
    ::close(fd);
    throw std::runtime_error("drama3 gguf: negative file size for '" + path.string() + "'");
  }
  size_bytes_ = static_cast<std::size_t>(st.st_size);
  if (size_bytes_ == 0) {
    ::close(fd);
    return;
  }
  void* view = ::mmap(nullptr, size_bytes_, PROT_READ, MAP_PRIVATE, fd, 0);
  const int err = errno;
  ::close(fd);
  if (view == MAP_FAILED) {
    size_bytes_ = 0;
    throw std::runtime_error("drama3 gguf: mmap failed for '" + path.string() + "': " + std::strerror(err));
  }
  data_ = static_cast<const std::byte*>(view);
#endif
}

MappedFileView::~MappedFileView() noexcept { close(); }

MappedFileView::MappedFileView(MappedFileView&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_bytes_(std::exchange(other.size_bytes_, 0))
#ifdef _WIN32
      ,
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr))
#endif
{
}

MappedFileView& MappedFileView::operator=(MappedFileView&& other) noexcept {
  if (this == &other) return *this;
  close();
  data_ = std::exchange(other.data_, nullptr);
  size_bytes_ = std::exchange(other.size_bytes_, 0);
#ifdef _WIN32
  file_handle_ = std::exchange(other.file_handle_, nullptr);
  map_handle_ = std::exchange(other.map_handle_, nullptr);
#endif
  return *this;
}

void MappedFileView::close() noexcept {
#ifdef _WIN32
  if (data_) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#else
  if (data_) {
    ::munmap(const_cast<std::byte*>(data_), size_bytes_);
    data_ = nullptr;
  }
#endif
  size_bytes_ = 0;
}

bool is_supported_tensor_type(std::uint32_t raw_type) noexcept {
  switch (raw_type) {
    case static_cast<std::uint32_t>(TensorType::f32):
    case static_cast<std::uint32_t>(TensorType::f16):
    case static_cast<std::uint32_t>(TensorType::bf16):
    case static_cast<std::uint32_t>(TensorType::q8_0):
    case static_cast<std::uint32_t>(TensorType::q4_k):
    case static_cast<std::uint32_t>(TensorType::q5_k):
    case static_cast<std::uint32_t>(TensorType::q6_k):
      return true;
    default:
      return false;
  }
}

std::string_view tensor_type_name(TensorType type) noexcept {
  switch (type) {
    case TensorType::f32: return "F32";
    case TensorType::f16: return "F16";
    case TensorType::bf16: return "BF16";
    case TensorType::q8_0: return "Q8_0";
    case TensorType::q4_k: return "Q4_K";
    case TensorType::q5_k: return "Q5_K";
    case TensorType::q6_k: return "Q6_K";
  }
  return "UNKNOWN";
}

std::size_t block_elems(TensorType type) {
  switch (type) {
    case TensorType::f32:
    case TensorType::f16:
    case TensorType::bf16: return 1;
    case TensorType::q8_0: return k_qk8_0;
    case TensorType::q4_k:
    case TensorType::q5_k:
    case TensorType::q6_k: return k_qk_k;
  }
  throw std::runtime_error("drama3 gguf: unsupported tensor type");
}

std::size_t block_bytes(TensorType type) {
  switch (type) {
    case TensorType::f32: return 4;
    case TensorType::f16:
    case TensorType::bf16: return 2;
    case TensorType::q8_0: return sizeof(BlockQ8_0);
    case TensorType::q4_k: return sizeof(BlockQ4K);
    case TensorType::q5_k: return sizeof(BlockQ5K);
    case TensorType::q6_k: return sizeof(BlockQ6K);
  }
  throw std::runtime_error("drama3 gguf: unsupported tensor type");
}

std::size_t compute_tensor_bytes(TensorType type, const std::vector<std::int64_t>& ggml_dims) {
  if (ggml_dims.empty()) {
    throw std::runtime_error("drama3 gguf: tensor has zero rank");
  }
  for (std::int64_t d : ggml_dims) {
    if (d <= 0) {
      throw std::runtime_error("drama3 gguf: non-positive tensor dimension");
    }
  }
  const std::uint64_t ne0 = static_cast<std::uint64_t>(ggml_dims[0]);
  const std::size_t blck = block_elems(type);
  const std::size_t bbytes = block_bytes(type);
  if (ne0 % blck != 0u) {
    throw std::runtime_error("drama3 gguf: inner dimension " + std::to_string(ne0) +
                             " is not divisible by block size " + std::to_string(blck));
  }
  std::uint64_t outer_rows = 1u;
  for (std::size_t i = 1; i < ggml_dims.size(); ++i) {
    outer_rows = checked_mul_u64(outer_rows, static_cast<std::uint64_t>(ggml_dims[i]), "tensor outer rows");
  }
  const std::uint64_t row_bytes = checked_mul_u64(ne0 / blck, static_cast<std::uint64_t>(bbytes), "tensor row bytes");
  const std::uint64_t total_bytes = checked_mul_u64(row_bytes, outer_rows, "tensor byte size");
  if (total_bytes > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("drama3 gguf: tensor byte size exceeds size_t");
  }
  return static_cast<std::size_t>(total_bytes);
}

std::uint64_t TensorDesc::numel() const {
  if (ggml_dims.empty()) return 0;
  std::uint64_t n = 1u;
  for (std::int64_t d : ggml_dims) {
    if (d <= 0) throw std::runtime_error("drama3 gguf: non-positive tensor dimension");
    n = checked_mul_u64(n, static_cast<std::uint64_t>(d), "tensor numel");
  }
  return n;
}

float fp16_to_fp32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1Fu;
  const std::uint32_t mant = bits & 0x03FFu;
  std::uint32_t f32_bits = 0;

  if (exp == 0u) {
    if (mant == 0u) {
      f32_bits = sign;
    } else {
      const float val = std::ldexp(static_cast<float>(mant), -24);
      return sign ? -val : val;
    }
  } else if (exp == 31u) {
    f32_bits = sign | 0x7F800000u | (mant << 13);
  } else {
    f32_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

std::uint16_t fp32_to_fp16(float value) noexcept {
  std::uint32_t x = 0;
  std::memcpy(&x, &value, sizeof(x));
  const std::uint16_t sign = static_cast<std::uint16_t>((x >> 16) & 0x8000u);
  const std::uint32_t abs_x = x & 0x7FFFFFFFu;

  if (abs_x >= 0x7F800000u) {
    if (abs_x > 0x7F800000u) {
      const std::uint16_t nan_payload = static_cast<std::uint16_t>((abs_x >> 13) & 0x03FFu);
      return static_cast<std::uint16_t>(sign | 0x7E00u | (nan_payload ? nan_payload : 1u));
    }
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }

  const int exp = static_cast<int>((abs_x >> 23) & 0xFFu) - 127 + 15;
  const std::uint32_t mant = abs_x & 0x007FFFFFu;

  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7C00u);
  }
  if (exp <= 0) {
    if (exp < -10) return sign;
    const std::uint32_t sig = mant | 0x00800000u;
    const int shift = 14 - exp;
    const std::uint32_t half_lsb = (sig >> shift) & 1u;
    const std::uint32_t round_bit = std::uint32_t(1u) << (shift - 1);
    const std::uint32_t rounded = sig + (round_bit - 1u) + half_lsb;
    return static_cast<std::uint16_t>(sign | (rounded >> shift));
  }

  const std::uint32_t lsb = (mant >> 13) & 1u;
  const std::uint32_t rounded = (static_cast<std::uint32_t>(exp) << 23) + mant + 0x00000FFFu + lsb;
  return static_cast<std::uint16_t>(sign | (rounded >> 13));
}

float bf16_to_fp32(std::uint16_t bits) noexcept {
  const std::uint32_t f32_bits = static_cast<std::uint32_t>(bits) << 16;
  float out = 0.0f;
  std::memcpy(&out, &f32_bits, sizeof(out));
  return out;
}

std::uint16_t fp32_to_bf16(float value) noexcept {
  std::uint32_t x = 0;
  std::memcpy(&x, &value, sizeof(x));
  if ((x & 0x7FFFFFFFu) > 0x7F800000u) {
    return static_cast<std::uint16_t>((x >> 16) | 0x0040u);
  }
  const std::uint32_t rounding_bias = 0x00007FFFu + ((x >> 16) & 1u);
  return static_cast<std::uint16_t>((x + rounding_bias) >> 16);
}

void dequant_q8_0_block_fp32(const BlockQ8_0& block, float* dst) noexcept {
  const float d = fp16_to_fp32(block.d);
  for (int i = 0; i < k_qk8_0; ++i) {
    dst[i] = d * static_cast<float>(block.qs[i]);
  }
}

void dequant_q8_0_block_fp16(const BlockQ8_0& block, std::uint16_t* dst) noexcept {
  const float d = fp16_to_fp32(block.d);
  for (int i = 0; i < k_qk8_0; ++i) {
    dst[i] = fp32_to_fp16(d * static_cast<float>(block.qs[i]));
  }
}

void dequant_q8_0_to_fp32(const BlockQ8_0* blocks, std::size_t num_blocks, float* dst) {
  if (num_blocks == 0) return;
  if (!blocks || !dst) throw std::invalid_argument("drama3 gguf: null pointer in dequant_q8_0_to_fp32");
  for (std::size_t b = 0; b < num_blocks; ++b) {
    dequant_q8_0_block_fp32(blocks[b], dst + b * k_qk8_0);
  }
}

void dequant_q8_0_to_fp16(const BlockQ8_0* blocks, std::size_t num_blocks, std::uint16_t* dst) {
  if (num_blocks == 0) return;
  if (!blocks || !dst) throw std::invalid_argument("drama3 gguf: null pointer in dequant_q8_0_to_fp16");
  for (std::size_t b = 0; b < num_blocks; ++b) {
    dequant_q8_0_block_fp16(blocks[b], dst + b * k_qk8_0);
  }
}

void unpack_scale_min_k4(int sub_block, const std::uint8_t scales[k_q4_k_scales_bytes],
                         std::uint8_t& out_scale, std::uint8_t& out_min) noexcept {
  if (sub_block < 4) {
    out_scale = static_cast<std::uint8_t>(scales[sub_block] & 63u);
    out_min = static_cast<std::uint8_t>(scales[sub_block + 4] & 63u);
  } else {
    out_scale = static_cast<std::uint8_t>((scales[sub_block + 4] & 0x0Fu) | ((scales[sub_block - 4] >> 6) << 4));
    out_min = static_cast<std::uint8_t>((scales[sub_block + 4] >> 4) | ((scales[sub_block] >> 6) << 4));
  }
}

void pack_scales_mins_k4(const std::uint8_t scales[8], const std::uint8_t mins[8],
                         std::uint8_t out_packed[k_q4_k_scales_bytes]) noexcept {
  for (int j = 0; j < 4; ++j) {
    const std::uint8_t sc_lo = static_cast<std::uint8_t>(scales[j] & 0x3Fu);
    const std::uint8_t sc_hi = static_cast<std::uint8_t>((scales[j + 4] >> 4) & 0x03u);
    out_packed[j] = static_cast<std::uint8_t>(sc_lo | (sc_hi << 6));

    const std::uint8_t m_lo = static_cast<std::uint8_t>(mins[j] & 0x3Fu);
    const std::uint8_t m_hi = static_cast<std::uint8_t>((mins[j + 4] >> 4) & 0x03u);
    out_packed[j + 4] = static_cast<std::uint8_t>(m_lo | (m_hi << 6));

    out_packed[j + 8] = static_cast<std::uint8_t>((scales[j + 4] & 0x0Fu) | ((mins[j + 4] & 0x0Fu) << 4));
  }
}

void dequant_q4_k_block_fp32(const BlockQ4K& block, float* dst) noexcept {
  const float d = fp16_to_fp32(block.d);
  const float dmin = fp16_to_fp32(block.dmin);
  const std::uint8_t* q = block.qs;
  int is = 0;

  for (int j = 0; j < k_qk_k; j += 64) {
    std::uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
    unpack_scale_min_k4(is + 0, block.scales, sc1, m1);
    unpack_scale_min_k4(is + 1, block.scales, sc2, m2);
    const float d1 = d * static_cast<float>(sc1);
    const float dm1 = dmin * static_cast<float>(m1);
    const float d2 = d * static_cast<float>(sc2);
    const float dm2 = dmin * static_cast<float>(m2);

    for (int l = 0; l < 32; ++l) {
      dst[j + l] = d1 * static_cast<float>(q[l] & 0x0Fu) - dm1;
    }
    for (int l = 0; l < 32; ++l) {
      dst[j + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - dm2;
    }
    q += 32;
    is += 2;
  }
}

void dequant_q4_k_block_fp16(const BlockQ4K& block, std::uint16_t* dst) noexcept {
  float tmp[k_qk_k];
  dequant_q4_k_block_fp32(block, tmp);
  for (int i = 0; i < k_qk_k; ++i) {
    dst[i] = fp32_to_fp16(tmp[i]);
  }
}

void dequant_q4_k_to_fp32(const BlockQ4K* blocks, std::size_t num_blocks, float* dst) {
  if (num_blocks == 0) return;
  if (!blocks || !dst) throw std::invalid_argument("drama3 gguf: null pointer in dequant_q4_k_to_fp32");
  for (std::size_t b = 0; b < num_blocks; ++b) {
    dequant_q4_k_block_fp32(blocks[b], dst + b * k_qk_k);
  }
}

void dequant_q4_k_to_fp16(const BlockQ4K* blocks, std::size_t num_blocks, std::uint16_t* dst) {
  if (num_blocks == 0) return;
  if (!blocks || !dst) throw std::invalid_argument("drama3 gguf: null pointer in dequant_q4_k_to_fp16");
  for (std::size_t b = 0; b < num_blocks; ++b) {
    dequant_q4_k_block_fp16(blocks[b], dst + b * k_qk_k);
  }
}

void dequant_q6_k_block_fp32(const BlockQ6K& block, float* dst) noexcept {
  const float d = fp16_to_fp32(block.d);
  const std::uint8_t* ql = block.ql;
  const std::uint8_t* qh = block.qh;
  const std::int8_t* sc = block.scales;
  float* y = dst;

  for (int n = 0; n < k_qk_k; n += 128) {
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      y[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
      y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
      y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
      y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
    }
    y += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

void dequant_q6_k_block_fp16(const BlockQ6K& block, std::uint16_t* dst) noexcept {
  float tmp[k_qk_k];
  dequant_q6_k_block_fp32(block, tmp);
  for (int i = 0; i < k_qk_k; ++i) {
    dst[i] = fp32_to_fp16(tmp[i]);
  }
}

void dequant_q6_k_to_fp32(const BlockQ6K* blocks, std::size_t num_blocks, float* dst) {
  if (num_blocks == 0) return;
  if (!blocks || !dst) throw std::invalid_argument("drama3 gguf: null pointer in dequant_q6_k_to_fp32");
  for (std::size_t b = 0; b < num_blocks; ++b) {
    dequant_q6_k_block_fp32(blocks[b], dst + b * k_qk_k);
  }
}

void dequant_q6_k_to_fp16(const BlockQ6K* blocks, std::size_t num_blocks, std::uint16_t* dst) {
  if (num_blocks == 0) return;
  if (!blocks || !dst) throw std::invalid_argument("drama3 gguf: null pointer in dequant_q6_k_to_fp16");
  for (std::size_t b = 0; b < num_blocks; ++b) {
    dequant_q6_k_block_fp16(blocks[b], dst + b * k_qk_k);
  }
}

void dequant_to_fp32(TensorType type, const std::byte* src, std::size_t numel, float* dst) {
  if (numel == 0) return;
  if (!src || !dst) throw std::invalid_argument("drama3 gguf: null pointer in dequant_to_fp32");

  switch (type) {
    case TensorType::f32:
      std::memcpy(dst, src, numel * sizeof(float));
      return;
    case TensorType::f16: {
      for (std::size_t i = 0; i < numel; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, src + i * 2u, 2u);
        dst[i] = fp16_to_fp32(bits);
      }
      return;
    }
    case TensorType::bf16: {
      for (std::size_t i = 0; i < numel; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, src + i * 2u, 2u);
        dst[i] = bf16_to_fp32(bits);
      }
      return;
    }
    case TensorType::q8_0: {
      if (numel % k_qk8_0 != 0u) throw std::invalid_argument("drama3 gguf: Q8_0 numel must be multiple of 32");
      const std::size_t nb = numel / k_qk8_0;
      for (std::size_t b = 0; b < nb; ++b) {
        BlockQ8_0 blk{};
        std::memcpy(&blk, src + b * sizeof(BlockQ8_0), sizeof(BlockQ8_0));
        dequant_q8_0_block_fp32(blk, dst + b * k_qk8_0);
      }
      return;
    }
    case TensorType::q4_k: {
      if (numel % k_qk_k != 0u) throw std::invalid_argument("drama3 gguf: Q4_K numel must be multiple of 256");
      const std::size_t nb = numel / k_qk_k;
      for (std::size_t b = 0; b < nb; ++b) {
        BlockQ4K blk{};
        std::memcpy(&blk, src + b * sizeof(BlockQ4K), sizeof(BlockQ4K));
        dequant_q4_k_block_fp32(blk, dst + b * k_qk_k);
      }
      return;
    }
    case TensorType::q5_k: {
      if (numel % k_qk_k != 0u) throw std::invalid_argument("drama3 gguf: Q5_K numel must be multiple of 256");
      const std::size_t nb = numel / k_qk_k;
      for (std::size_t b = 0; b < nb; ++b) {
        BlockQ5K blk{};
        std::memcpy(&blk, src + b * sizeof(BlockQ5K), sizeof(BlockQ5K));
        dequant_q5_k_block_fp32(blk, dst + b * k_qk_k);
      }
      return;
    }
    case TensorType::q6_k: {
      if (numel % k_qk_k != 0u) throw std::invalid_argument("drama3 gguf: Q6_K numel must be multiple of 256");
      const std::size_t nb = numel / k_qk_k;
      for (std::size_t b = 0; b < nb; ++b) {
        BlockQ6K blk{};
        std::memcpy(&blk, src + b * sizeof(BlockQ6K), sizeof(BlockQ6K));
        dequant_q6_k_block_fp32(blk, dst + b * k_qk_k);
      }
      return;
    }
  }
  throw std::runtime_error("drama3 gguf: unsupported tensor type in dequant_to_fp32");
}

void dequant_to_fp16(TensorType type, const std::byte* src, std::size_t numel, std::uint16_t* dst) {
  if (numel == 0) return;
  if (!src || !dst) throw std::invalid_argument("drama3 gguf: null pointer in dequant_to_fp16");

  if (type == TensorType::f16) {
    std::memcpy(dst, src, numel * sizeof(std::uint16_t));
    return;
  }
  if (type == TensorType::q4_k) {
    if (numel % k_qk_k != 0u) throw std::invalid_argument("drama3 gguf: Q4_K numel must be multiple of 256");
    const std::size_t nb = numel / k_qk_k;
    for (std::size_t b = 0; b < nb; ++b) {
      BlockQ4K blk{};
      std::memcpy(&blk, src + b * sizeof(BlockQ4K), sizeof(BlockQ4K));
      dequant_q4_k_block_fp16(blk, dst + b * k_qk_k);
    }
    return;
  }
  if (type == TensorType::q6_k) {
    if (numel % k_qk_k != 0u) throw std::invalid_argument("drama3 gguf: Q6_K numel must be multiple of 256");
    const std::size_t nb = numel / k_qk_k;
    for (std::size_t b = 0; b < nb; ++b) {
      BlockQ6K blk{};
      std::memcpy(&blk, src + b * sizeof(BlockQ6K), sizeof(BlockQ6K));
      dequant_q6_k_block_fp16(blk, dst + b * k_qk_k);
    }
    return;
  }

  std::vector<float> tmp(numel);
  dequant_to_fp32(type, src, numel, tmp.data());
  for (std::size_t i = 0; i < numel; ++i) {
    dst[i] = fp32_to_fp16(tmp[i]);
  }
}

void matvec_q8_0_fp32(const BlockQ8_0* weights, const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    throw std::invalid_argument("drama3 gguf: matvec_q8_0_fp32 requires positive rows and cols");
  }
  if (cols % k_qk8_0 != 0) {
    throw std::invalid_argument("drama3 gguf: matvec_q8_0_fp32 requires cols divisible by 32");
  }
  if (!weights || !x || !y) {
    throw std::invalid_argument("drama3 gguf: null pointer in matvec_q8_0_fp32");
  }

  const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_qk8_0);
  for (int r = 0; r < rows; ++r) {
    const BlockQ8_0* row_blocks = weights + static_cast<std::size_t>(r) * blocks_per_row;
    float acc = 0.0f;
    for (std::size_t b = 0; b < blocks_per_row; ++b) {
      BlockQ8_0 blk{};
      std::memcpy(&blk, row_blocks + b, sizeof(BlockQ8_0));
      const float d = fp16_to_fp32(blk.d);
      const float* xb = x + b * k_qk8_0;
      float block_dot = 0.0f;
      for (int i = 0; i < k_qk8_0; ++i) {
        block_dot += static_cast<float>(blk.qs[i]) * xb[i];
      }
      acc += d * block_dot;
    }
    y[r] = acc;
  }
}

void matvec_q4_k_fp32(const BlockQ4K* weights, const float* x, float* y, int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    throw std::invalid_argument("drama3 gguf: matvec_q4_k_fp32 requires positive rows and cols");
  }
  if (cols % k_qk_k != 0) {
    throw std::invalid_argument("drama3 gguf: matvec_q4_k_fp32 requires cols divisible by 256");
  }
  if (!weights || !x || !y) {
    throw std::invalid_argument("drama3 gguf: null pointer in matvec_q4_k_fp32");
  }

  const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_qk_k);
  float w_block[k_qk_k];
  for (int r = 0; r < rows; ++r) {
    const BlockQ4K* row_blocks = weights + static_cast<std::size_t>(r) * blocks_per_row;
    float acc = 0.0f;
    for (std::size_t b = 0; b < blocks_per_row; ++b) {
      BlockQ4K blk{};
      std::memcpy(&blk, row_blocks + b, sizeof(BlockQ4K));
      dequant_q4_k_block_fp32(blk, w_block);
      const float* xb = x + b * k_qk_k;
      for (int i = 0; i < k_qk_k; ++i) {
        acc += w_block[i] * xb[i];
      }
    }
    y[r] = acc;
  }
}

void matvec_tensor_fp32(TensorType type, const std::byte* weights, const float* x, float* y,
                        int rows, int cols) {
  if (rows <= 0 || cols <= 0) {
    throw std::invalid_argument("drama3 gguf: matvec_tensor_fp32 requires positive rows and cols");
  }
  if (!weights || !x || !y) {
    throw std::invalid_argument("drama3 gguf: null pointer in matvec_tensor_fp32");
  }

  switch (type) {
    case TensorType::f32: {
      for (int r = 0; r < rows; ++r) {
        const std::byte* row = weights + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) * sizeof(float);
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) {
          float w = 0.0f;
          std::memcpy(&w, row + static_cast<std::size_t>(c) * sizeof(float), sizeof(float));
          acc += w * x[c];
        }
        y[r] = acc;
      }
      return;
    }
    case TensorType::f16: {
      for (int r = 0; r < rows; ++r) {
        const std::byte* row = weights + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) * 2u;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) {
          std::uint16_t bits = 0;
          std::memcpy(&bits, row + static_cast<std::size_t>(c) * 2u, 2u);
          acc += fp16_to_fp32(bits) * x[c];
        }
        y[r] = acc;
      }
      return;
    }
    case TensorType::bf16: {
      for (int r = 0; r < rows; ++r) {
        const std::byte* row = weights + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) * 2u;
        float acc = 0.0f;
        for (int c = 0; c < cols; ++c) {
          std::uint16_t bits = 0;
          std::memcpy(&bits, row + static_cast<std::size_t>(c) * 2u, 2u);
          acc += bf16_to_fp32(bits) * x[c];
        }
        y[r] = acc;
      }
      return;
    }
    case TensorType::q8_0: {
      matvec_q8_0_fp32(reinterpret_cast<const BlockQ8_0*>(weights), x, y, rows, cols);
      return;
    }
    case TensorType::q4_k: {
      matvec_q4_k_fp32(reinterpret_cast<const BlockQ4K*>(weights), x, y, rows, cols);
      return;
    }
    case TensorType::q5_k: {
      if (cols % k_qk_k != 0) {
        throw std::invalid_argument("drama3 gguf: matvec_tensor_fp32 Q5_K requires cols divisible by 256");
      }
      const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_qk_k);
      float w_block[k_qk_k];
      for (int r = 0; r < rows; ++r) {
        const std::byte* row = weights + static_cast<std::size_t>(r) * blocks_per_row * sizeof(BlockQ5K);
        float acc = 0.0f;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
          BlockQ5K blk{};
          std::memcpy(&blk, row + b * sizeof(BlockQ5K), sizeof(BlockQ5K));
          dequant_q5_k_block_fp32(blk, w_block);
          const float* xb = x + b * k_qk_k;
          for (int i = 0; i < k_qk_k; ++i) acc += w_block[i] * xb[i];
        }
        y[r] = acc;
      }
      return;
    }
    case TensorType::q6_k: {
      if (cols % k_qk_k != 0) {
        throw std::invalid_argument("drama3 gguf: matvec_tensor_fp32 Q6_K requires cols divisible by 256");
      }
      const std::size_t blocks_per_row = static_cast<std::size_t>(cols / k_qk_k);
      float w_block[k_qk_k];
      for (int r = 0; r < rows; ++r) {
        const std::byte* row = weights + static_cast<std::size_t>(r) * blocks_per_row * sizeof(BlockQ6K);
        float acc = 0.0f;
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
          BlockQ6K blk{};
          std::memcpy(&blk, row + b * sizeof(BlockQ6K), sizeof(BlockQ6K));
          dequant_q6_k_block_fp32(blk, w_block);
          const float* xb = x + b * k_qk_k;
          for (int i = 0; i < k_qk_k; ++i) acc += w_block[i] * xb[i];
        }
        y[r] = acc;
      }
      return;
    }
  }
  throw std::runtime_error("drama3 gguf: unsupported tensor type in matvec_tensor_fp32");
}

int Drama3ThreadPool::resolve_thread_count(int requested) {
  if (requested < 0) {
    throw std::invalid_argument("drama3: threads must be >= 0");
  }
  if (requested == 0) {
    const unsigned int hw = std::thread::hardware_concurrency();
    const unsigned int clamped = std::clamp<unsigned int>(hw > 0u ? hw : 1u, 1u, 64u);
    return static_cast<int>(clamped);
  }
  return std::min(requested, 64);
}

Drama3ThreadPool::Drama3ThreadPool(int num_threads)
    : num_threads_(resolve_thread_count(num_threads)) {
  if (num_threads_ <= 1) return;
  workers_.reserve(static_cast<std::size_t>(num_threads_ - 1));
  try {
    for (int i = 1; i < num_threads_; ++i) {
      workers_.emplace_back(&Drama3ThreadPool::worker_loop, this, i);
    }
  } catch (...) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_work_.notify_all();
    for (auto& w : workers_) {
      if (w.joinable()) w.join();
    }
    workers_.clear();
    throw;
  }
}

Drama3ThreadPool::~Drama3ThreadPool() noexcept {
  if (workers_.empty()) return;
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_work_.notify_all();
  for (auto& w : workers_) {
    if (w.joinable()) w.join();
  }
}

void Drama3ThreadPool::worker_loop(int worker_idx) {
  std::uint64_t seen_gen = 0;
  for (;;) {
    int rows = 0;
    int chunks = 0;
    const void* ctx = nullptr;
    void (*fn)(const void*, int, int) = nullptr;
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_work_.wait(lk, [&] { return stop_ || generation_ != seen_gen; });
      if (stop_) return;
      seen_gen = generation_;
      rows = total_rows_;
      chunks = total_chunks_;
      ctx = task_ctx_;
      fn = task_fn_;
    }

    if (worker_idx < chunks) {
      const int base = rows / chunks;
      const int rem = rows % chunks;
      const int r0 = worker_idx * base + std::min(worker_idx, rem);
      const int r1 = r0 + base + (worker_idx < rem ? 1 : 0);
      try {
        fn(ctx, r0, r1);
      } catch (...) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!first_error_) first_error_ = std::current_exception();
      }
      bool all_done = false;
      {
        std::lock_guard<std::mutex> lk(mu_);
        --remaining_;
        all_done = (remaining_ == 0);
      }
      if (all_done) {
        cv_done_.notify_one();
      }
    }
  }
}

void Drama3ThreadPool::parallel_for_rows(int rows, const void* ctx,
                                         void (*fn)(const void*, int, int)) {
  if (rows <= 0) return;
  if (!fn) throw std::invalid_argument("drama3: null callback in parallel_for_rows");
  if (num_threads_ <= 1 || rows < 256) {
    fn(ctx, 0, rows);
    return;
  }

  std::lock_guard<std::mutex> dispatch_lock(dispatch_mu_);
  const int chunks = std::min(num_threads_, rows);
  {
    std::lock_guard<std::mutex> lk(mu_);
    total_rows_ = rows;
    total_chunks_ = chunks;
    task_ctx_ = ctx;
    task_fn_ = fn;
    first_error_ = nullptr;
    remaining_ = chunks - 1;
    ++generation_;
  }
  cv_work_.notify_all();

  std::exception_ptr local_err;
  const int base = rows / chunks;
  const int rem = rows % chunks;
  const int r1 = base + (0 < rem ? 1 : 0);
  try {
    fn(ctx, 0, r1);
  } catch (...) {
    local_err = std::current_exception();
  }

  std::exception_ptr worker_err;
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&] { return remaining_ == 0; });
    worker_err = first_error_;
    first_error_ = nullptr;
  }
  if (local_err) std::rethrow_exception(local_err);
  if (worker_err) std::rethrow_exception(worker_err);
}

void matvec_tensor_fp32_mt(TensorType type, const std::byte* weights, const float* x, float* y,
                           int rows, int cols, Drama3ThreadPool* pool) {
  if (rows <= 0 || cols <= 0) {
    throw std::invalid_argument("drama3 gguf: matvec_tensor_fp32_mt requires positive rows and cols");
  }
  if (!weights || !x || !y) {
    throw std::invalid_argument("drama3 gguf: null pointer in matvec_tensor_fp32_mt");
  }
  if (!pool || pool->num_threads() <= 1 || rows < 256) {
    matvec_tensor_fp32(type, weights, x, y, rows, cols);
    return;
  }

  const std::size_t row_bytes = compute_tensor_bytes(type, {cols});
  struct MatvecTask {
    TensorType type;
    const std::byte* weights;
    const float* x;
    float* y;
    int cols;
    std::size_t row_bytes;
  } task{type, weights, x, y, cols, row_bytes};

  pool->parallel_for_rows(rows, &task, [](const void* raw_ctx, int r0, int r1) {
    const auto* t = static_cast<const MatvecTask*>(raw_ctx);
    const int count = r1 - r0;
    if (count <= 0) return;
    matvec_tensor_fp32(t->type, t->weights + static_cast<std::size_t>(r0) * t->row_bytes, t->x,
                       t->y + r0, count, t->cols);
  });
}

void matvec_tensor_fp32_mt(TensorType type, const std::byte* weights, const float* x, float* y,
                           int rows, int cols, int threads) {
  const int resolved = Drama3ThreadPool::resolve_thread_count(threads);
  if (resolved <= 1 || rows < 256) {
    matvec_tensor_fp32(type, weights, x, y, rows, cols);
    return;
  }
  Drama3ThreadPool pool(resolved);
  matvec_tensor_fp32_mt(type, weights, x, y, rows, cols, &pool);
}

Drama3WeightStore::Drama3WeightStore(const std::filesystem::path& path) : mapped_file_(path) {
  buffer_data_ = mapped_file_.data();
  buffer_size_bytes_ = mapped_file_.size_bytes();
  parse_gguf_v3(buffer_data_, buffer_size_bytes_);
}

Drama3WeightStore Drama3WeightStore::open(const std::filesystem::path& path) {
  return Drama3WeightStore(path);
}

Drama3WeightStore Drama3WeightStore::from_buffer(std::vector<std::byte> owned_bytes) {
  Drama3WeightStore store;
  store.owned_buffer_ = std::move(owned_bytes);
  store.buffer_data_ = store.owned_buffer_.data();
  store.buffer_size_bytes_ = store.owned_buffer_.size();
  store.parse_gguf_v3(store.buffer_data_, store.buffer_size_bytes_);
  return store;
}

Drama3WeightStore Drama3WeightStore::from_view(const std::byte* data, std::size_t size_bytes) {
  Drama3WeightStore store;
  store.buffer_data_ = data;
  store.buffer_size_bytes_ = size_bytes;
  store.parse_gguf_v3(store.buffer_data_, store.buffer_size_bytes_);
  return store;
}

void Drama3WeightStore::parse_gguf_v3(const std::byte* data, std::size_t size_bytes) {
  if (!data || size_bytes < 24u) {
    throw std::runtime_error("drama3 gguf: truncated file (smaller than 24-byte GGUF header)");
  }

  BinaryReader r(data, size_bytes);
  const std::uint32_t magic = r.read<std::uint32_t>();
  if (magic != k_gguf_magic) {
    throw std::runtime_error("drama3 gguf: invalid magic (expected 'GGUF')");
  }

  version_ = r.read<std::uint32_t>();
  if (version_ != k_gguf_version_v3) {
    throw std::runtime_error("drama3 gguf: unsupported version " + std::to_string(version_) + " (expected v3)");
  }

  const std::uint64_t tensor_count = r.read<std::uint64_t>();
  const std::uint64_t kv_count = r.read<std::uint64_t>();
  if (tensor_count > k_gguf_max_tensor_count || kv_count > k_gguf_max_kv_count) {
    throw std::runtime_error("drama3 gguf: implausible tensor or metadata count");
  }
  // Every KV entry takes at least 12 bytes (u64 key_len + u32 type); every tensor takes at least 24 bytes.
  const std::uint64_t min_kv_bytes = checked_mul_u64(kv_count, 12u, "kv minimum bytes");
  const std::uint64_t min_tensor_bytes = checked_mul_u64(tensor_count, 24u, "tensor minimum bytes");
  if (min_kv_bytes > r.remaining() || min_tensor_bytes > r.remaining() - min_kv_bytes) {
    throw std::runtime_error("drama3 gguf: header counts exceed remaining file size");
  }

  metadata_.reserve(static_cast<std::size_t>(kv_count));
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    std::string key = r.read_string();
    if (key.empty()) {
      throw std::runtime_error("drama3 gguf: empty metadata key");
    }
    const MetadataType vtype = r.read_metadata_type();
    MetadataValue val = r.read_value(vtype);
    const auto inserted = metadata_.emplace(std::move(key), std::move(val));
    if (!inserted.second) {
      throw std::runtime_error("drama3 gguf: duplicate metadata key '" + inserted.first->first + "'");
    }
  }

  alignment_bytes_ = k_gguf_default_alignment_bytes;
  if (const auto align_opt = metadata_u64("general.alignment")) {
    const std::uint64_t a = *align_opt;
    if (a == 0u || (a & (a - 1u)) != 0u || a > k_gguf_max_alignment_bytes) {
      throw std::runtime_error("drama3 gguf: invalid general.alignment " + std::to_string(a));
    }
    alignment_bytes_ = a;
  } else if (has_metadata("general.alignment")) {
    throw std::runtime_error("drama3 gguf: general.alignment metadata is not an unsigned integer");
  }

  tensors_.reserve(static_cast<std::size_t>(tensor_count));
  tensor_index_.reserve(static_cast<std::size_t>(tensor_count));
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    TensorDesc desc;
    desc.name = r.read_string();
    if (desc.name.empty()) {
      throw std::runtime_error("drama3 gguf: empty tensor name");
    }

    const std::uint32_t n_dims = r.read<std::uint32_t>();
    if (n_dims == 0u || n_dims > k_gguf_max_dims) {
      throw std::runtime_error("drama3 gguf: invalid tensor rank " + std::to_string(n_dims) + " for '" + desc.name +
                               "'");
    }

    desc.ggml_dims.resize(n_dims);
    for (std::uint32_t d = 0; d < n_dims; ++d) {
      const std::uint64_t dim = r.read<std::uint64_t>();
      if (dim == 0u || dim > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        throw std::runtime_error("drama3 gguf: invalid dimension for '" + desc.name + "'");
      }
      desc.ggml_dims[d] = static_cast<std::int64_t>(dim);
    }
    desc.shape.assign(desc.ggml_dims.rbegin(), desc.ggml_dims.rend());

    const std::uint32_t raw_type = r.read<std::uint32_t>();
    if (!is_supported_tensor_type(raw_type)) {
      throw std::runtime_error("drama3 gguf: unsupported tensor type " + std::to_string(raw_type) + " for '" +
                               desc.name + "'");
    }
    desc.type = static_cast<TensorType>(raw_type);
    desc.offset_bytes = r.read<std::uint64_t>();
    if (desc.offset_bytes % alignment_bytes_ != 0u) {
      throw std::runtime_error("drama3 gguf: tensor '" + desc.name + "' offset " +
                               std::to_string(desc.offset_bytes) + " is not aligned to " +
                               std::to_string(alignment_bytes_));
    }

    const std::size_t idx = tensors_.size();
    const auto inserted = tensor_index_.emplace(desc.name, idx);
    if (!inserted.second) {
      throw std::runtime_error("drama3 gguf: duplicate tensor name '" + desc.name + "'");
    }
    tensors_.push_back(std::move(desc));
  }

  data_offset_bytes_ = checked_align_up(r.pos(), alignment_bytes_);
  if (data_offset_bytes_ > size_bytes) {
    throw std::runtime_error("drama3 gguf: aligned header exceeds file size");
  }

  const std::size_t payload_bytes = size_bytes - data_offset_bytes_;
  for (TensorDesc& desc : tensors_) {
    (void)desc.numel();
    desc.size_bytes = compute_tensor_bytes(desc.type, desc.ggml_dims);
    if (desc.offset_bytes > payload_bytes || desc.size_bytes > payload_bytes - static_cast<std::size_t>(desc.offset_bytes)) {
      throw std::runtime_error("drama3 gguf: tensor '" + desc.name + "' exceeds file bounds");
    }
    desc.data = data + data_offset_bytes_ + static_cast<std::size_t>(desc.offset_bytes);
  }
}

const MetadataValue* Drama3WeightStore::find_metadata(std::string_view key) const {
  const auto it = metadata_.find(std::string(key));
  return it == metadata_.end() ? nullptr : &it->second;
}

bool Drama3WeightStore::has_metadata(std::string_view key) const {
  return find_metadata(key) != nullptr;
}

std::optional<std::string> Drama3WeightStore::metadata_string(std::string_view key) const {
  const MetadataValue* mv = find_metadata(key);
  if (!mv || mv->type != MetadataType::string) return std::nullopt;
  return mv->str_val;
}

std::optional<std::uint64_t> Drama3WeightStore::metadata_u64(std::string_view key) const {
  const MetadataValue* mv = find_metadata(key);
  if (!mv) return std::nullopt;
  switch (mv->type) {
    case MetadataType::uint8:
    case MetadataType::uint16:
    case MetadataType::uint32:
    case MetadataType::uint64:
      return mv->u64_val;
    case MetadataType::int8:
    case MetadataType::int16:
    case MetadataType::int32:
    case MetadataType::int64:
      return mv->i64_val >= 0 ? std::optional<std::uint64_t>(static_cast<std::uint64_t>(mv->i64_val)) : std::nullopt;
    default:
      return std::nullopt;
  }
}

std::optional<std::int64_t> Drama3WeightStore::metadata_i64(std::string_view key) const {
  const MetadataValue* mv = find_metadata(key);
  if (!mv) return std::nullopt;
  switch (mv->type) {
    case MetadataType::int8:
    case MetadataType::int16:
    case MetadataType::int32:
    case MetadataType::int64:
    case MetadataType::uint8:
    case MetadataType::uint16:
    case MetadataType::uint32:
      return mv->i64_val;
    case MetadataType::uint64:
      if (mv->u64_val <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) {
        return static_cast<std::int64_t>(mv->u64_val);
      }
      return std::nullopt;
    default:
      return std::nullopt;
  }
}

std::optional<double> Drama3WeightStore::metadata_f64(std::string_view key) const {
  const MetadataValue* mv = find_metadata(key);
  if (!mv || (mv->type != MetadataType::float32 && mv->type != MetadataType::float64)) return std::nullopt;
  return mv->f64_val;
}

std::optional<bool> Drama3WeightStore::metadata_bool(std::string_view key) const {
  const MetadataValue* mv = find_metadata(key);
  if (!mv || mv->type != MetadataType::boolean) return std::nullopt;
  return mv->bool_val;
}

std::optional<std::vector<std::string>> Drama3WeightStore::metadata_string_array(
    std::string_view key) const {
  const MetadataValue* mv = find_metadata(key);
  if (!mv || mv->type != MetadataType::array || mv->array_elem_type != MetadataType::string) {
    return std::nullopt;
  }
  if (!buffer_data_ || mv->array_data_offset_bytes > buffer_size_bytes_) {
    throw std::runtime_error("drama3 gguf: string array offset out of buffer bounds");
  }
  BinaryReader r(buffer_data_ + mv->array_data_offset_bytes,
                 buffer_size_bytes_ - mv->array_data_offset_bytes);
  std::vector<std::string> out;
  out.reserve(static_cast<std::size_t>(mv->array_count));
  for (std::uint64_t i = 0; i < mv->array_count; ++i) {
    out.push_back(r.read_string());
  }
  return out;
}

const TensorDesc* Drama3WeightStore::find_tensor(std::string_view name) const noexcept {
  const auto it = tensor_index_.find(std::string(name));
  return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

const TensorDesc& Drama3WeightStore::require_tensor(std::string_view name) const {
  const TensorDesc* desc = find_tensor(name);
  if (!desc) {
    throw std::runtime_error("drama3 gguf: missing tensor '" + std::string(name) + "'");
  }
  return *desc;
}

void Drama3WeightStore::verify_owned_tensor(const TensorDesc& desc) const {
  if (!buffer_data_ || data_offset_bytes_ > buffer_size_bytes_) {
    throw std::runtime_error("drama3 gguf: weight store has no backing buffer");
  }
  const std::size_t payload_bytes = buffer_size_bytes_ - data_offset_bytes_;
  const std::size_t expected_bytes = compute_tensor_bytes(desc.type, desc.ggml_dims);
  if (expected_bytes != desc.size_bytes) {
    throw std::runtime_error("drama3 gguf: tensor byte extent mismatch for '" + desc.name + "'");
  }
  if (desc.offset_bytes > payload_bytes ||
      desc.size_bytes > payload_bytes - static_cast<std::size_t>(desc.offset_bytes)) {
    throw std::runtime_error("drama3 gguf: tensor '" + desc.name + "' out of store bounds");
  }
  const std::byte* expected_ptr =
      buffer_data_ + data_offset_bytes_ + static_cast<std::size_t>(desc.offset_bytes);
  if (desc.data != expected_ptr) {
    throw std::runtime_error("drama3 gguf: tensor '" + desc.name + "' pointer does not belong to store");
  }
}

std::vector<float> Drama3WeightStore::read_tensor_fp32(std::string_view name) const {
  const TensorDesc& desc = require_tensor(name);
  verify_owned_tensor(desc);
  const std::uint64_t n64 = desc.numel();
  if (n64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("drama3 gguf: tensor '" + desc.name + "' numel exceeds size_t");
  }
  std::vector<float> out(static_cast<std::size_t>(n64));
  dequant_to_fp32(desc.type, desc.data, out.size(), out.data());
  return out;
}

void Drama3WeightStore::read_tensor_fp32(std::string_view name, float* dst, std::size_t dst_elems) const {
  const TensorDesc& desc = require_tensor(name);
  verify_owned_tensor(desc);
  const std::uint64_t n64 = desc.numel();
  if (n64 != dst_elems) {
    throw std::invalid_argument("drama3 gguf: destination element count mismatch for '" + desc.name + "'");
  }
  dequant_to_fp32(desc.type, desc.data, dst_elems, dst);
}

void Drama3WeightStore::read_tensor_row_fp32(std::string_view name, std::int64_t row_index,
                                             float* dst, std::size_t dst_elems) const {
  const TensorDesc& desc = require_tensor(name);
  verify_owned_tensor(desc);
  if (desc.shape.size() < 2u) {
    throw std::invalid_argument("drama3 gguf: read_tensor_row_fp32 requires rank >= 2 for '" + desc.name + "'");
  }
  const std::int64_t cols = desc.ggml_dims[0];
  std::uint64_t total_rows = 1u;
  for (std::size_t i = 1; i < desc.ggml_dims.size(); ++i) {
    total_rows = checked_mul_u64(total_rows, static_cast<std::uint64_t>(desc.ggml_dims[i]), "tensor rows");
  }
  if (row_index < 0 || static_cast<std::uint64_t>(row_index) >= total_rows) {
    throw std::out_of_range("drama3 gguf: row_index out of range for '" + desc.name + "'");
  }
  if (static_cast<std::uint64_t>(cols) != dst_elems) {
    throw std::invalid_argument("drama3 gguf: row width mismatch for '" + desc.name + "'");
  }
  const std::size_t row_bytes = compute_tensor_bytes(desc.type, {cols});
  const std::uint64_t byte_off =
      checked_mul_u64(static_cast<std::uint64_t>(row_index), static_cast<std::uint64_t>(row_bytes), "row byte offset");
  if (byte_off > desc.size_bytes || row_bytes > desc.size_bytes - static_cast<std::size_t>(byte_off)) {
    throw std::runtime_error("drama3 gguf: row slice exceeds tensor bounds for '" + desc.name + "'");
  }
  dequant_to_fp32(desc.type, desc.data + static_cast<std::size_t>(byte_off), dst_elems, dst);
}

std::vector<std::uint16_t> Drama3WeightStore::read_tensor_fp16(std::string_view name) const {
  const TensorDesc& desc = require_tensor(name);
  verify_owned_tensor(desc);
  const std::uint64_t n64 = desc.numel();
  if (n64 > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("drama3 gguf: tensor '" + desc.name + "' numel exceeds size_t");
  }
  std::vector<std::uint16_t> out(static_cast<std::size_t>(n64));
  dequant_to_fp16(desc.type, desc.data, out.size(), out.data());
  return out;
}

void Drama3WeightStore::read_tensor_fp16(std::string_view name, std::uint16_t* dst, std::size_t dst_elems) const {
  const TensorDesc& desc = require_tensor(name);
  verify_owned_tensor(desc);
  const std::uint64_t n64 = desc.numel();
  if (n64 != dst_elems) {
    throw std::invalid_argument("drama3 gguf: destination element count mismatch for '" + desc.name + "'");
  }
  dequant_to_fp16(desc.type, desc.data, dst_elems, dst);
}

ExpertRawSlice Drama3WeightStore::find_expert_raw_slice(std::string_view tensor_name, int expert_index) const {
  const TensorDesc& desc = require_tensor(tensor_name);
  verify_owned_tensor(desc);
  if (desc.shape.size() != 3u && desc.shape.size() != 2u) {
    throw std::invalid_argument("drama3 gguf: expert tensor '" + desc.name + "' must be 2D [E, C] or 3D [E, R, C]");
  }
  const std::int64_t num_experts = desc.shape[0];
  if (expert_index < 0 || static_cast<std::int64_t>(expert_index) >= num_experts) {
    throw std::out_of_range("drama3 gguf: expert index " + std::to_string(expert_index) + " out of range [0, " +
                            std::to_string(num_experts) + ") for '" + desc.name + "'");
  }

  const std::int64_t rows = (desc.shape.size() == 3u) ? desc.shape[1] : 1;
  const std::int64_t cols = (desc.shape.size() == 3u) ? desc.shape[2] : desc.shape[1];
  const std::size_t slice_bytes = compute_tensor_bytes(desc.type, {cols, rows});
  const std::uint64_t byte_off =
      checked_mul_u64(static_cast<std::uint64_t>(expert_index), static_cast<std::uint64_t>(slice_bytes),
                      "expert slice byte offset");
  if (byte_off > desc.size_bytes || slice_bytes > desc.size_bytes - static_cast<std::size_t>(byte_off)) {
    throw std::runtime_error("drama3 gguf: expert slice exceeds tensor bounds for '" + desc.name + "'");
  }

  ExpertRawSlice slice;
  slice.data = desc.data + static_cast<std::size_t>(byte_off);
  slice.size_bytes = slice_bytes;
  slice.type = desc.type;
  slice.rows = rows;
  slice.cols = cols;
  slice.expert_index = expert_index;
  return slice;
}

std::vector<float> Drama3WeightStore::read_expert_slice(std::string_view tensor_name, int expert_index) const {
  const ExpertRawSlice slice = find_expert_raw_slice(tensor_name, expert_index);
  const std::uint64_t elems =
      checked_mul_u64(static_cast<std::uint64_t>(slice.rows), static_cast<std::uint64_t>(slice.cols), "expert elems");
  if (elems > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("drama3 gguf: expert slice element count exceeds size_t");
  }
  std::vector<float> out(static_cast<std::size_t>(elems));
  dequant_to_fp32(slice.type, slice.data, out.size(), out.data());
  return out;
}

void Drama3WeightStore::read_expert_slice(std::string_view tensor_name, int expert_index, float* dst,
                                          std::size_t dst_elems) const {
  const ExpertRawSlice slice = find_expert_raw_slice(tensor_name, expert_index);
  const std::uint64_t elems =
      checked_mul_u64(static_cast<std::uint64_t>(slice.rows), static_cast<std::uint64_t>(slice.cols), "expert elems");
  if (elems != dst_elems) {
    throw std::invalid_argument("drama3 gguf: destination element count mismatch in read_expert_slice");
  }
  dequant_to_fp32(slice.type, slice.data, dst_elems, dst);
}

std::vector<std::uint16_t> Drama3WeightStore::read_expert_slice_fp16(std::string_view tensor_name,
                                                                     int expert_index) const {
  const ExpertRawSlice slice = find_expert_raw_slice(tensor_name, expert_index);
  const std::uint64_t elems =
      checked_mul_u64(static_cast<std::uint64_t>(slice.rows), static_cast<std::uint64_t>(slice.cols), "expert elems");
  if (elems > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
    throw std::runtime_error("drama3 gguf: expert slice element count exceeds size_t");
  }
  std::vector<std::uint16_t> out(static_cast<std::size_t>(elems));
  dequant_to_fp16(slice.type, slice.data, out.size(), out.data());
  return out;
}

}  // namespace h3::drama3
