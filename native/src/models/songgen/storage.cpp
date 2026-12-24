#include "models/songgen/storage.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace h3::songgen {

const char* storage_name(Storage storage) noexcept {
  switch (storage) {
    case Storage::bf16: return "bf16";
    case Storage::f16: return "f16";
    case Storage::f32: break;
  }
  return "f32";
}

Storage parse_storage(std::string_view text) {
  if (text == "f32" || text == "fp32") return Storage::f32;
  if (text == "bf16") return Storage::bf16;
  if (text == "f16" || text == "fp16") return Storage::f16;
  throw std::invalid_argument("songgen: storage must be f32, bf16 or f16, got '" + std::string(text) + "'");
}

namespace storage {

namespace {

constexpr float k_f16_max = 65504.0f;

}  // namespace

std::uint16_t to_bf16(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return static_cast<std::uint16_t>(bits >> 16);
}

std::uint16_t to_f16(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::uint32_t abs = bits & 0x7fffffffu;
  if (abs >= 0x477ff000u)  // >= 65520 rounds past the largest half: inf (NaN stays NaN)
    return static_cast<std::uint16_t>(sign | (abs > 0x7f800000u ? 0x7e00u : 0x7c00u));
  if (abs < 0x38800000u) {  // below 2^-14: half subnormal (or zero)
    if (abs < 0x33000000u) return static_cast<std::uint16_t>(sign);  // at most half the smallest subnormal
    const std::uint32_t mant = (abs & 0x7fffffu) | 0x800000u;
    const int shift = 126 - static_cast<int>(abs >> 23);  // in [14, 24]
    const std::uint32_t q = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
    std::uint32_t out = q;
    if (rem > halfway || (rem == halfway && (q & 1u))) ++out;
    return static_cast<std::uint16_t>(sign | out);
  }
  std::uint32_t out = (abs >> 13) - (112u << 10);  // rebias 127 -> 15
  const std::uint32_t rem = abs & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;  // a carry into the exponent is still correct
  return static_cast<std::uint16_t>(sign | out);
}

void narrow(const float* src, std::size_t n, Storage format, std::uint16_t* dst, const std::string& what) {
  if (format == Storage::f32) throw std::logic_error("songgen storage: narrow() needs bf16 or f16");
  const bool half = format == Storage::f16;
  for (std::size_t i = 0; i < n; ++i) {
    const float v = src[i];
    if (!std::isfinite(v)) throw std::runtime_error("songgen storage: " + what + " holds a non-finite weight");
    if (half && std::fabs(v) > k_f16_max)
      throw std::runtime_error("songgen storage: " + what + " exceeds the f16 range; load it as bf16 or f32");
    dst[i] = half ? to_f16(v) : to_bf16(v);
  }
}

}  // namespace storage

}  // namespace h3::songgen
