// Host-side rounding of FP32 weights to the 16-bit storage formats of h3/songgen_storage.h.
#pragma once

#include "h3/songgen_storage.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace h3::songgen::storage {

// FP32 -> BF16 bits, round to nearest even (NaN stays a quiet NaN).
std::uint16_t to_bf16(float v);
// FP32 -> IEEE half bits, round to nearest even, subnormals kept; |v| >= 65520 rounds to inf.
std::uint16_t to_f16(float v);

// dst[i] = 16-bit src[i] in `format` (bf16 or f16). Non-finite weights, and under f16 weights past the half range,
// throw naming `what`.
void narrow(const float* src, std::size_t n, Storage format, std::uint16_t* dst, const std::string& what);

}  // namespace h3::songgen::storage
