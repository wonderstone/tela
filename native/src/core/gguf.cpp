#include "core/gguf.h"

#include "core/hadamard.h"
#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace h3::gguf {

namespace {

constexpr std::uint32_t k_gguf_magic = 0x46554747u;  // "GGUF" little-endian
constexpr std::uint32_t k_meta_uint8 = 0;
constexpr std::uint32_t k_meta_int8 = 1;
constexpr std::uint32_t k_meta_uint16 = 2;
constexpr std::uint32_t k_meta_int16 = 3;
constexpr std::uint32_t k_meta_uint32 = 4;
constexpr std::uint32_t k_meta_int32 = 5;
constexpr std::uint32_t k_meta_float32 = 6;
constexpr std::uint32_t k_meta_bool = 7;
constexpr std::uint32_t k_meta_string = 8;
constexpr std::uint32_t k_meta_array = 9;
constexpr std::uint32_t k_meta_uint64 = 10;
constexpr std::uint32_t k_meta_int64 = 11;
constexpr std::uint32_t k_meta_float64 = 12;

class Reader {
 public:
  Reader(const std::byte* data, std::size_t size) : data_(data), size_(size) {}

  std::size_t pos() const { return pos_; }

  template <class T>
  T read() {
    if (pos_ + sizeof(T) > size_) throw std::runtime_error("gguf: unexpected end of file");
    T v{};
    std::memcpy(&v, data_ + pos_, sizeof(T));
    pos_ += sizeof(T);
    return v;
  }

  std::string read_string() {
    const std::uint64_t len = read<std::uint64_t>();
    if (len > size_ - pos_ || len > (std::size_t(64) << 20))
      throw std::runtime_error("gguf: invalid string length");
    std::string out(reinterpret_cast<const char*>(data_ + pos_), std::size_t(len));
    pos_ += std::size_t(len);
    return out;
  }

  void skip_value(std::uint32_t vtype, int depth = 0) {
    if (depth > 8) throw std::runtime_error("gguf: metadata nesting too deep");
    switch (vtype) {
      case k_meta_uint8:
      case k_meta_int8:
      case k_meta_bool:
        (void)read<std::uint8_t>();
        return;
      case k_meta_uint16:
      case k_meta_int16:
        (void)read<std::uint16_t>();
        return;
      case k_meta_uint32:
      case k_meta_int32:
      case k_meta_float32:
        (void)read<std::uint32_t>();
        return;
      case k_meta_uint64:
      case k_meta_int64:
      case k_meta_float64:
        (void)read<std::uint64_t>();
        return;
      case k_meta_string:
        (void)read_string();
        return;
      case k_meta_array: {
        const std::uint32_t elem_type = read<std::uint32_t>();
        const std::uint64_t count = read<std::uint64_t>();
        if (count > size_) throw std::runtime_error("gguf: invalid array length");
        for (std::uint64_t i = 0; i < count; ++i) skip_value(elem_type, depth + 1);
        return;
      }
      default:
        throw std::runtime_error("gguf: unknown metadata type " + std::to_string(vtype));
    }
  }

  MetadataValue read_value(std::uint32_t vtype) {
    MetadataValue mv;
    mv.type = vtype;
    switch (vtype) {
      case k_meta_uint8: mv.u64_val = read<std::uint8_t>(); mv.i64_val = std::int64_t(mv.u64_val); break;
      case k_meta_int8: mv.i64_val = read<std::int8_t>(); break;
      case k_meta_uint16: mv.u64_val = read<std::uint16_t>(); mv.i64_val = std::int64_t(mv.u64_val); break;
      case k_meta_int16: mv.i64_val = read<std::int16_t>(); break;
      case k_meta_uint32: mv.u64_val = read<std::uint32_t>(); mv.i64_val = std::int64_t(mv.u64_val); break;
      case k_meta_int32: mv.i64_val = read<std::int32_t>(); break;
      case k_meta_uint64: mv.u64_val = read<std::uint64_t>(); break;
      case k_meta_int64: mv.i64_val = read<std::int64_t>(); break;
      case k_meta_float32: mv.f64_val = double(read<float>()); break;
      case k_meta_float64: mv.f64_val = read<double>(); break;
      case k_meta_bool: mv.bool_val = read<std::uint8_t>() != 0; break;
      case k_meta_string: mv.str_val = read_string(); break;
      case k_meta_array: skip_value(vtype); break;
      default:
        throw std::runtime_error("gguf: unknown metadata type " + std::to_string(vtype));
    }
    return mv;
  }

 private:
  const std::byte* data_;
  std::size_t size_;
  std::size_t pos_ = 0;
};

// IEEE 754 binary16 -> float32 (exact for normals, subnormals, inf, nan).
float fp16_to_f32(std::uint16_t h) {
  const std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      float f = std::ldexp(float(mant), -24);
      return sign ? -f : f;
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

float bf16_to_f32(std::uint16_t b) {
  const std::uint32_t bits = std::uint32_t(b) << 16;
  float out = 0.f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::uint16_t f32_to_bf16_rn(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return std::uint16_t((bits >> 16) | 0x0040u);  // NaN
  const std::uint32_t lsb = (bits >> 16) & 1u;
  const std::uint32_t rounding_bias = 0x7FFFu + lsb;
  return std::uint16_t((bits + rounding_bias) >> 16);
}

inline void get_scale_min_k4(int j, const std::uint8_t* q, std::uint8_t& d, std::uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63;
    m = q[j + 4] & 63;
  } else {
    d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

void dequant_q8_0(const std::byte* src, std::size_t numel, float* dst) {
  constexpr std::size_t qk = 32;
  constexpr std::size_t bbytes = 34;  // 2 (fp16 d) + 32 (int8 qs)
  const std::size_t nb = numel / qk;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::byte* blk = src + b * bbytes;
    std::uint16_t d_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    const float d = fp16_to_f32(d_bits);
    const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
    float* y = dst + b * qk;
    for (std::size_t i = 0; i < qk; ++i) y[i] = d * float(qs[i]);
  }
}

void dequant_q4_k(const std::byte* src, std::size_t numel, float* dst) {
  constexpr std::size_t qk = 256;
  constexpr std::size_t bbytes = 144;  // 2(d) + 2(dmin) + 12(scales) + 128(qs)
  const std::size_t nb = numel / qk;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::byte* blk = src + b * bbytes;
    std::uint16_t d_bits = 0, dmin_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    std::memcpy(&dmin_bits, blk + 2, 2);
    const float d = fp16_to_f32(d_bits);
    const float min_val = fp16_to_f32(dmin_bits);
    const auto* scales = reinterpret_cast<const std::uint8_t*>(blk + 4);
    const auto* q = reinterpret_cast<const std::uint8_t*>(blk + 16);
    float* y = dst + b * qk;

    int is = 0;
    for (int j = 0; j < 256; j += 64) {
      std::uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      get_scale_min_k4(is + 0, scales, sc1, m1);
      get_scale_min_k4(is + 1, scales, sc2, m2);
      const float d1 = d * float(sc1), dm1 = min_val * float(m1);
      const float d2 = d * float(sc2), dm2 = min_val * float(m2);
      for (int l = 0; l < 32; ++l) y[j + l] = d1 * float(q[l] & 0x0Fu) - dm1;
      for (int l = 0; l < 32; ++l) y[j + 32 + l] = d2 * float(q[l] >> 4) - dm2;
      q += 32;
      is += 2;
    }
  }
}

void dequant_q5_k(const std::byte* src, std::size_t numel, float* dst) {
  constexpr std::size_t qk = 256;
  constexpr std::size_t bbytes = 176;  // 2(d) + 2(dmin) + 12(scales) + 32(qh) + 128(qs)
  const std::size_t nb = numel / qk;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::byte* blk = src + b * bbytes;
    std::uint16_t d_bits = 0, dmin_bits = 0;
    std::memcpy(&d_bits, blk, 2);
    std::memcpy(&dmin_bits, blk + 2, 2);
    const float d = fp16_to_f32(d_bits);
    const float min_val = fp16_to_f32(dmin_bits);
    const auto* scales = reinterpret_cast<const std::uint8_t*>(blk + 4);
    const auto* qh = reinterpret_cast<const std::uint8_t*>(blk + 16);
    const auto* q = reinterpret_cast<const std::uint8_t*>(blk + 48);
    float* y = dst + b * qk;

    int is = 0;
    std::uint8_t u1 = 1u, u2 = 2u;
    for (int j = 0; j < 256; j += 64) {
      std::uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      get_scale_min_k4(is + 0, scales, sc1, m1);
      get_scale_min_k4(is + 1, scales, sc2, m2);
      const float d1 = d * float(sc1), dm1 = min_val * float(m1);
      const float d2 = d * float(sc2), dm2 = min_val * float(m2);
      for (int l = 0; l < 32; ++l) {
        const std::uint8_t ql = (q[l] & 0x0Fu) | ((qh[l] & u1) ? 16u : 0u);
        y[j + l] = d1 * float(ql) - dm1;
      }
      for (int l = 0; l < 32; ++l) {
        const std::uint8_t qh_hi = (q[l] >> 4) | ((qh[l] & u2) ? 16u : 0u);
        y[j + 32 + l] = d2 * float(qh_hi) - dm2;
      }
      q += 32;
      is += 2;
      u1 <<= 2;
      u2 <<= 2;
    }
  }
}

void dequant_q6_k(const std::byte* src, std::size_t numel, float* dst) {
  constexpr std::size_t qk = 256;
  constexpr std::size_t bbytes = 210;  // 128(ql) + 64(qh) + 16(scales) + 2(d)
  const std::size_t nb = numel / qk;
  for (std::size_t b = 0; b < nb; ++b) {
    const std::byte* blk = src + b * bbytes;
    const auto* ql = reinterpret_cast<const std::uint8_t*>(blk);
    const auto* qh = reinterpret_cast<const std::uint8_t*>(blk + 128);
    const auto* sc = reinterpret_cast<const std::int8_t*>(blk + 192);
    std::uint16_t d_bits = 0;
    std::memcpy(&d_bits, blk + 208, 2);
    const float d = fp16_to_f32(d_bits);
    float* y = dst + b * qk;

    for (int n = 0; n < 256; n += 128) {
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        const int q1 = int((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
        const int q2 = int((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
        const int q3 = int((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
        const int q4 = int((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
        y[l + 0] = d * float(sc[is + 0]) * float(q1);
        y[l + 32] = d * float(sc[is + 2]) * float(q2);
        y[l + 64] = d * float(sc[is + 4]) * float(q3);
        y[l + 96] = d * float(sc[is + 6]) * float(q4);
      }
      y += 128;
      ql += 64;
      qh += 32;
      sc += 8;
    }
  }
}

std::uint64_t checked_mul_u64(std::uint64_t a, std::uint64_t b, const char* what) {
  if (a != 0 && b > (std::numeric_limits<std::uint64_t>::max() / a))
    throw std::runtime_error(std::string("gguf: integer overflow in ") + what);
  return a * b;
}

bool is_supported_type(std::uint32_t raw_type) {
  switch (raw_type) {
    case std::uint32_t(TensorType::f32):
    case std::uint32_t(TensorType::f16):
    case std::uint32_t(TensorType::bf16):
    case std::uint32_t(TensorType::q8_0):
    case std::uint32_t(TensorType::q4_k):
    case std::uint32_t(TensorType::q5_k):
    case std::uint32_t(TensorType::q6_k):
      return true;
    default:
      return false;
  }
}

bool is_quantized_type(std::uint32_t raw_type) {
  return raw_type == std::uint32_t(TensorType::q8_0) ||
         raw_type == std::uint32_t(TensorType::q4_k) ||
         raw_type == std::uint32_t(TensorType::q5_k) ||
         raw_type == std::uint32_t(TensorType::q6_k);
}

std::string strip_weight_suffix(std::string_view name) {
  constexpr std::string_view suffix = ".weight";
  if (name.size() > suffix.size() && name.substr(name.size() - suffix.size()) == suffix)
    return std::string(name.substr(0, name.size() - suffix.size()));
  return std::string(name);
}

}  // namespace

std::uint64_t TensorInfo::numel() const {
  std::uint64_t n = 1;
  for (std::int64_t d : ggml_dims) {
    if (d < 0) throw std::runtime_error("gguf: negative tensor dimension");
    n = checked_mul_u64(n, std::uint64_t(d), "tensor numel");
  }
  return n;
}

std::string_view tensor_type_name(std::uint32_t raw_type) {
  switch (raw_type) {
    case std::uint32_t(TensorType::f32): return "F32";
    case std::uint32_t(TensorType::f16): return "F16";
    case std::uint32_t(TensorType::q8_0): return "Q8_0";
    case std::uint32_t(TensorType::q4_k): return "Q4_K";
    case std::uint32_t(TensorType::q5_k): return "Q5_K";
    case std::uint32_t(TensorType::q6_k): return "Q6_K";
    case std::uint32_t(TensorType::bf16): return "BF16";
    default: return "UNKNOWN";
  }
}

std::size_t block_size_for_type(std::uint32_t raw_type) {
  switch (raw_type) {
    case std::uint32_t(TensorType::f32):
    case std::uint32_t(TensorType::f16):
    case std::uint32_t(TensorType::bf16): return 1;
    case std::uint32_t(TensorType::q8_0): return 32;
    case std::uint32_t(TensorType::q4_k):
    case std::uint32_t(TensorType::q5_k):
    case std::uint32_t(TensorType::q6_k): return 256;
    default:
      throw std::runtime_error("gguf: unsupported GGML tensor type " + std::to_string(raw_type));
  }
}

std::size_t type_size_for_type(std::uint32_t raw_type) {
  switch (raw_type) {
    case std::uint32_t(TensorType::f32): return 4;
    case std::uint32_t(TensorType::f16):
    case std::uint32_t(TensorType::bf16): return 2;
    case std::uint32_t(TensorType::q8_0): return 34;
    case std::uint32_t(TensorType::q4_k): return 144;
    case std::uint32_t(TensorType::q5_k): return 176;
    case std::uint32_t(TensorType::q6_k): return 210;
    default:
      throw std::runtime_error("gguf: unsupported GGML tensor type " + std::to_string(raw_type));
  }
}

std::size_t tensor_nbytes(std::uint32_t raw_type, const std::vector<std::int64_t>& ggml_dims) {
  if (ggml_dims.empty()) return 0;
  bool any_zero = false;
  for (std::int64_t d : ggml_dims) {
    if (d < 0) throw std::runtime_error("gguf: negative tensor dimension");
    if (d == 0) any_zero = true;
  }
  if (any_zero) return 0;
  const std::uint64_t ne0 = std::uint64_t(ggml_dims[0]);
  const std::size_t blck = block_size_for_type(raw_type);
  const std::size_t tsz = type_size_for_type(raw_type);
  if (ne0 % blck != 0)
    throw std::runtime_error("gguf: inner dimension " + std::to_string(ne0) +
                             " is not divisible by block size " + std::to_string(blck));
  std::uint64_t rows = 1;
  for (std::size_t i = 1; i < ggml_dims.size(); ++i)
    rows = checked_mul_u64(rows, std::uint64_t(ggml_dims[i]), "tensor rows");
  const std::uint64_t row_bytes = checked_mul_u64(ne0 / blck, std::uint64_t(tsz), "tensor row bytes");
  const std::uint64_t total = checked_mul_u64(row_bytes, rows, "tensor nbytes");
  if (total > std::uint64_t(std::numeric_limits<std::size_t>::max()))
    throw std::runtime_error("gguf: tensor byte size exceeds size_t");
  return std::size_t(total);
}

void dequantize_to_f32(std::uint32_t raw_type, const std::byte* src, std::size_t numel, float* dst) {
  switch (raw_type) {
    case std::uint32_t(TensorType::f32):
      std::memcpy(dst, src, numel * sizeof(float));
      return;
    case std::uint32_t(TensorType::f16): {
      const auto* p = reinterpret_cast<const std::uint16_t*>(src);
      for (std::size_t i = 0; i < numel; ++i) dst[i] = fp16_to_f32(p[i]);
      return;
    }
    case std::uint32_t(TensorType::bf16): {
      const auto* p = reinterpret_cast<const std::uint16_t*>(src);
      for (std::size_t i = 0; i < numel; ++i) dst[i] = bf16_to_f32(p[i]);
      return;
    }
    case std::uint32_t(TensorType::q8_0):
      if (numel % 32 != 0) throw std::invalid_argument("gguf: Q8_0 numel must be multiple of 32");
      dequant_q8_0(src, numel, dst);
      return;
    case std::uint32_t(TensorType::q4_k):
      if (numel % 256 != 0) throw std::invalid_argument("gguf: Q4_K numel must be multiple of 256");
      dequant_q4_k(src, numel, dst);
      return;
    case std::uint32_t(TensorType::q5_k):
      if (numel % 256 != 0) throw std::invalid_argument("gguf: Q5_K numel must be multiple of 256");
      dequant_q5_k(src, numel, dst);
      return;
    case std::uint32_t(TensorType::q6_k):
      if (numel % 256 != 0) throw std::invalid_argument("gguf: Q6_K numel must be multiple of 256");
      dequant_q6_k(src, numel, dst);
      return;
    default:
      throw std::runtime_error("gguf: dequantize_to_f32 unsupported type " + std::to_string(raw_type));
  }
}

GgufFile::GgufFile(const std::filesystem::path& path) : file_(path) {
  Reader r(file_.data(), file_.size());
  const std::uint32_t magic = r.read<std::uint32_t>();
  if (magic != k_gguf_magic) throw std::runtime_error("gguf: invalid magic (not a GGUF file)");
  version_ = r.read<std::uint32_t>();
  if (version_ != 2 && version_ != 3)
    throw std::runtime_error("gguf: unsupported version " + std::to_string(version_));

  const std::uint64_t tensor_count = r.read<std::uint64_t>();
  const std::uint64_t kv_count = r.read<std::uint64_t>();
  if (tensor_count > 1000000 || kv_count > 1000000)
    throw std::runtime_error("gguf: implausible tensor or metadata count");

  metadata_.reserve(std::size_t(kv_count));
  for (std::uint64_t i = 0; i < kv_count; ++i) {
    std::string key = r.read_string();
    const std::uint32_t vtype = r.read<std::uint32_t>();
    metadata_[std::move(key)] = r.read_value(vtype);
  }

  if (const auto align_opt = metadata_u64("general.alignment")) {
    const std::uint64_t a = *align_opt;
    if (a == 0 || (a & (a - 1)) != 0) throw std::runtime_error("gguf: invalid general.alignment");
    alignment_ = a;
  }

  tensors_.reserve(std::size_t(tensor_count));
  tensor_index_.reserve(std::size_t(tensor_count));
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    TensorInfo info;
    info.name = r.read_string();
    const std::uint32_t n_dims = r.read<std::uint32_t>();
    if (n_dims == 0 || n_dims > 8)
      throw std::runtime_error("gguf: invalid tensor rank " + std::to_string(n_dims) + " for " + info.name);
    info.ggml_dims.resize(n_dims);
    for (std::uint32_t d = 0; d < n_dims; ++d) {
      const std::uint64_t dim = r.read<std::uint64_t>();
      if (dim > std::uint64_t(std::numeric_limits<std::int64_t>::max()))
        throw std::runtime_error("gguf: invalid dimension for " + info.name);
      info.ggml_dims[d] = std::int64_t(dim);
    }
    info.shape.assign(info.ggml_dims.rbegin(), info.ggml_dims.rend());
    info.raw_type = r.read<std::uint32_t>();
    info.offset = r.read<std::uint64_t>();
    const std::size_t idx = tensors_.size();
    tensor_index_[info.name] = idx;
    tensors_.push_back(std::move(info));
  }

  const std::size_t header_end = r.pos();
  const std::size_t rem = header_end % std::size_t(alignment_);
  data_offset_ = rem == 0 ? header_end : header_end + (std::size_t(alignment_) - rem);
  if (data_offset_ > file_.size()) throw std::runtime_error("gguf: header exceeds file size");

  for (TensorInfo& t : tensors_) {
    // Validate numel overflow for all tensors; validate exact byte bounds for supported types.
    (void)t.numel();
    const std::size_t nbytes = is_supported_type(t.raw_type) ? tensor_nbytes(t.raw_type, t.ggml_dims) : 0;
    if (t.offset > file_.size() - data_offset_ || nbytes > (file_.size() - data_offset_ - t.offset))
      throw std::runtime_error("gguf: tensor '" + t.name + "' out of file bounds");
    t.bytes = nbytes;
    t.data = file_.data() + data_offset_ + std::size_t(t.offset);
  }
}

bool GgufFile::has_metadata(std::string_view key) const {
  return metadata_.find(std::string(key)) != metadata_.end();
}

std::optional<std::string> GgufFile::metadata_string(std::string_view key) const {
  auto it = metadata_.find(std::string(key));
  if (it == metadata_.end() || it->second.type != k_meta_string) return std::nullopt;
  return it->second.str_val;
}

std::optional<std::uint64_t> GgufFile::metadata_u64(std::string_view key) const {
  auto it = metadata_.find(std::string(key));
  if (it == metadata_.end()) return std::nullopt;
  const auto t = it->second.type;
  if (t == k_meta_uint8 || t == k_meta_uint16 || t == k_meta_uint32 || t == k_meta_uint64) return it->second.u64_val;
  if ((t == k_meta_int8 || t == k_meta_int16 || t == k_meta_int32 || t == k_meta_int64) && it->second.i64_val >= 0)
    return std::uint64_t(it->second.i64_val);
  return std::nullopt;
}

std::optional<std::int64_t> GgufFile::metadata_i64(std::string_view key) const {
  auto it = metadata_.find(std::string(key));
  if (it == metadata_.end()) return std::nullopt;
  const auto t = it->second.type;
  if (t == k_meta_int8 || t == k_meta_int16 || t == k_meta_int32 || t == k_meta_int64 ||
      t == k_meta_uint8 || t == k_meta_uint16 || t == k_meta_uint32)
    return it->second.i64_val;
  return std::nullopt;
}

std::optional<double> GgufFile::metadata_f64(std::string_view key) const {
  auto it = metadata_.find(std::string(key));
  if (it == metadata_.end()) return std::nullopt;
  if (it->second.type == k_meta_float32 || it->second.type == k_meta_float64) return it->second.f64_val;
  return std::nullopt;
}

bool GgufFile::has_tensor(std::string_view name) const {
  return tensor_index_.find(std::string(name)) != tensor_index_.end();
}

const TensorInfo& GgufFile::tensor(std::string_view name) const {
  auto it = tensor_index_.find(std::string(name));
  if (it == tensor_index_.end()) throw std::runtime_error("gguf: missing tensor '" + std::string(name) + "'");
  return tensors_[it->second];
}

std::vector<float> GgufFile::read_f32(std::string_view name) const {
  const TensorInfo& t = tensor(name);
  const std::uint64_t n64 = t.numel();
  if (n64 > std::uint64_t(std::numeric_limits<std::size_t>::max()))
    throw std::runtime_error("gguf: tensor numel exceeds size_t");
  const std::size_t expected_bytes = tensor_nbytes(t.raw_type, t.ggml_dims);
  if (t.bytes < expected_bytes)
    throw std::runtime_error("gguf: tensor '" + t.name + "' byte size smaller than required");
  const std::size_t n = std::size_t(n64);
  std::vector<float> out(n);
  if (n > 0) dequantize_to_f32(t.raw_type, t.data, n, out.data());
  return out;
}

QwenImageArch detect_qwen_image_arch(const GgufFile& file) {
  if (const auto arch = file.metadata_string("general.architecture")) {
    if (*arch == "qwen_image_2.1" || *arch == "qwen_image_2_1" || *arch == "qwen21")
      return QwenImageArch::qwen_image_2_1;
  }

  bool has_add_q = false;
  bool has_v21_mlp = false;
  bool has_v21_txt_norm = false;
  for (const TensorInfo& t : file.tensors()) {
    if (t.name.find("add_q_proj") != std::string::npos || t.name.find("txt_mlp.") != std::string::npos)
      has_add_q = true;
    if (t.name.find("img_mlp.gate_up") != std::string::npos || t.name.find("img_mlp.gate_layer") != std::string::npos)
      has_v21_mlp = true;
    if (t.name.find("txt_in.text_norm") != std::string::npos)
      has_v21_txt_norm = true;
  }
  if (has_v21_mlp || has_v21_txt_norm) return QwenImageArch::qwen_image_2_1;
  if (has_add_q) return QwenImageArch::qwen_image_1x;
  if (const auto arch = file.metadata_string("general.architecture"); arch && *arch == "qwen_image")
    return QwenImageArch::qwen_image_1x;
  return QwenImageArch::unknown;
}

void require_qwen_image_2_1(const GgufFile& file) {
  const QwenImageArch arch = detect_qwen_image_arch(file);
  if (arch == QwenImageArch::qwen_image_2_1) return;
  if (arch == QwenImageArch::qwen_image_1x)
    throw std::runtime_error(
        "gguf: file is Qwen-Image 1.x (architecture=qwen_image / add_q_proj), which is incompatible with Qwen-Image-2.1");
  throw std::runtime_error("gguf: unrecognized architecture (expected Qwen-Image-2.1)");
}

UnpackCacheResult unpack_to_convrot_safetensors(const std::filesystem::path& gguf_path,
                                                const std::filesystem::path& cache_path,
                                                bool require_qwen21) {
  const GgufFile src(gguf_path);
  if (require_qwen21) require_qwen_image_2_1(src);

  std::error_code ec;
  const std::uint64_t src_bytes = std::filesystem::file_size(gguf_path, ec);
  const std::uint64_t src_mtime =
      static_cast<std::uint64_t>(std::filesystem::last_write_time(gguf_path, ec).time_since_epoch().count());

  // Cache hit check via Safetensors __metadata__
  if (std::filesystem::is_regular_file(cache_path, ec)) {
    try {
      std::ifstream in(cache_path, std::ios::binary);
      std::uint64_t hlen = 0;
      if (in.read(reinterpret_cast<char*>(&hlen), 8) && hlen > 0 && hlen < (std::size_t(64) << 20)) {
        std::string hstr(std::size_t(hlen), '\0');
        if (in.read(hstr.data(), std::streamsize(hlen))) {
          const auto hdr = nlohmann::json::parse(hstr);
          if (hdr.contains("__metadata__") && hdr["__metadata__"].is_object()) {
            const auto& meta = hdr["__metadata__"];
            if (meta.value("tela_gguf_cache_version", "") == "1" &&
                meta.value("source_bytes", "") == std::to_string(src_bytes) &&
                meta.value("source_mtime", "") == std::to_string(src_mtime)) {
              UnpackCacheResult hit;
              hit.cache_path = cache_path;
              hit.cache_hit = true;
              hit.tensor_count = hdr.size() - 1;
              hit.total_bytes = std::size_t(std::filesystem::file_size(cache_path, ec));
              return hit;
            }
          }
        }
      }
    } catch (...) {
      // Corrupt or stale cache: rebuild below.
    }
  }

  struct OutTensor {
    std::string name;
    std::string dtype;
    std::vector<std::int64_t> shape;
    std::vector<std::byte> bytes;
  };

  constexpr std::string_view k_comfy_quant = R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})";

  std::vector<OutTensor> out_tensors;
  out_tensors.reserve(src.tensors().size() * 2);

  UnpackCacheResult result;
  result.cache_path = cache_path;
  result.cache_hit = false;

  for (const TensorInfo& t : src.tensors()) {
    const std::uint64_t n64 = t.numel();
    if (n64 > std::uint64_t(std::numeric_limits<std::size_t>::max()))
      throw std::runtime_error("gguf: tensor numel exceeds size_t");
    const std::size_t expected_bytes = tensor_nbytes(t.raw_type, t.ggml_dims);
    if (t.bytes < expected_bytes)
      throw std::runtime_error("gguf: tensor '" + t.name + "' byte size smaller than required");
    const std::size_t n = std::size_t(n64);
    std::vector<float> f32(n);
    if (n > 0) dequantize_to_f32(t.raw_type, t.data, n, f32.data());

    const bool do_convrot_i8 =
        is_quantized_type(t.raw_type) && t.shape.size() == 2 && (t.shape[1] % 256 == 0);

    if (do_convrot_i8) {
      const std::int64_t rows = t.shape[0];
      const std::int64_t cols = t.shape[1];
      OutTensor w_out{t.name, "I8", {rows, cols}, std::vector<std::byte>(std::size_t(rows) * std::size_t(cols))};
      OutTensor s_out{strip_weight_suffix(t.name) + ".weight_scale", "F32", {rows, 1},
                      std::vector<std::byte>(std::size_t(rows) * sizeof(float))};
      OutTensor q_out{strip_weight_suffix(t.name) + ".comfy_quant", "U8", {std::int64_t(k_comfy_quant.size())},
                      std::vector<std::byte>(k_comfy_quant.size())};
      std::memcpy(q_out.bytes.data(), k_comfy_quant.data(), k_comfy_quant.size());

      auto* w_dst = reinterpret_cast<std::int8_t*>(w_out.bytes.data());
      auto* s_dst = reinterpret_cast<float*>(s_out.bytes.data());

      for (std::int64_t r = 0; r < rows; ++r) {
        float* row_ptr = f32.data() + std::size_t(r) * std::size_t(cols);
        h3::convrot_h256(row_ptr, std::size_t(cols));
        float peak = 0.f;
        for (std::int64_t c = 0; c < cols; ++c) peak = std::max(peak, std::fabs(row_ptr[c]));
        const float scale = peak > 0.f ? (peak / 127.f) : 1.f;
        const float inv = peak > 0.f ? (127.f / peak) : 0.f;
        s_dst[r] = scale;
        std::int8_t* dst_row = w_dst + std::size_t(r) * std::size_t(cols);
        for (std::int64_t c = 0; c < cols; ++c) {
          const int qv = std::clamp(int(std::lrintf(row_ptr[c] * inv)), -127, 127);
          dst_row[c] = static_cast<std::int8_t>(qv);
        }
      }

      out_tensors.push_back(std::move(w_out));
      out_tensors.push_back(std::move(s_out));
      out_tensors.push_back(std::move(q_out));
      ++result.convrot_int8_tensors;
    } else {
      OutTensor b_out{t.name, "BF16", t.shape, std::vector<std::byte>(n * sizeof(std::uint16_t))};
      auto* dst = reinterpret_cast<std::uint16_t*>(b_out.bytes.data());
      for (std::size_t i = 0; i < n; ++i) dst[i] = f32_to_bf16_rn(f32[i]);
      out_tensors.push_back(std::move(b_out));
      ++result.bf16_tensors;
    }
  }

  nlohmann::json header;
  header["__metadata__"] = {
      {"tela_gguf_cache_version", "1"},
      {"source_bytes", std::to_string(src_bytes)},
      {"source_mtime", std::to_string(src_mtime)},
      {"source_file", gguf_path.filename().string()},
  };
  std::uint64_t offset = 0;
  for (const OutTensor& ot : out_tensors) {
    const std::uint64_t end = offset + ot.bytes.size();
    header[ot.name] = {{"dtype", ot.dtype}, {"shape", ot.shape}, {"data_offsets", {offset, end}}};
    offset = end;
  }

  std::string header_json = header.dump();
  while ((header_json.size() % 8) != 0) header_json.push_back(' ');
  const std::uint64_t header_len = header_json.size();

  if (cache_path.has_parent_path()) std::filesystem::create_directories(cache_path.parent_path(), ec);
  const std::filesystem::path tmp_path = cache_path.string() + ".tmp";
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("gguf: failed to create cache file " + tmp_path.string());
    out.write(reinterpret_cast<const char*>(&header_len), 8);
    out.write(header_json.data(), std::streamsize(header_json.size()));
    for (const OutTensor& ot : out_tensors) {
      if (!ot.bytes.empty())
        out.write(reinterpret_cast<const char*>(ot.bytes.data()), std::streamsize(ot.bytes.size()));
    }
    out.close();
    if (!out) {
      std::filesystem::remove(tmp_path, ec);
      throw std::runtime_error("gguf: failed writing cache file " + tmp_path.string());
    }
  }
  std::filesystem::rename(tmp_path, cache_path, ec);
  if (ec) {
    std::filesystem::remove(cache_path, ec);
    std::filesystem::rename(tmp_path, cache_path, ec);
    if (ec) {
      std::filesystem::remove(tmp_path, ec);
      throw std::runtime_error("gguf: failed to move cache file into place: " + ec.message());
    }
  }

  result.tensor_count = out_tensors.size();
  result.total_bytes = std::size_t(8 + header_len + offset);
  return result;
}

}
