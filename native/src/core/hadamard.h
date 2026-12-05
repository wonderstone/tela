#pragma once

#include <cstddef>
#include <stdexcept>

namespace h3 {

// Regular Hadamard H256 = H4^{\otimes 4} / 16 (symmetric, orthogonal, self-inverse: H256^2 = I),
// matching kernels/linear/int8.cu (rotate_group16) and ComfyUI/sd.cpp ConvRot-256.
// H4 = [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]] / 2.
template <int N>
inline void convrot_group(float* x) {
  static_assert(N == 64 || N == 256, "ConvRot group size must be 64 or 256");
  constexpr float inv_sqrt_n = (N == 64) ? 0.125f : 0.0625f;
  for (int stride = 1; stride < N; stride <<= 2) {
    const int step = stride << 2;
    for (int base = 0; base < N; base += step) {
      for (int offset = 0; offset < stride; ++offset) {
        const int i0 = base + offset;
        const int i1 = i0 + stride;
        const int i2 = i1 + stride;
        const int i3 = i2 + stride;
        const float a0 = x[i0], a1 = x[i1], a2 = x[i2], a3 = x[i3];
        const float s = (a0 + a1) + (a2 + a3);
        x[i0] = s - 2.f * a3;
        x[i1] = s - 2.f * a2;
        x[i2] = s - 2.f * a1;
        x[i3] = s - 2.f * a0;
      }
    }
  }
  for (int i = 0; i < N; ++i) x[i] *= inv_sqrt_n;
}

inline void convrot_h64(float* data, std::size_t count) {
  if (count % 64 != 0)
    throw std::invalid_argument("convrot_h64: length must be a multiple of 64");
  for (std::size_t off = 0; off < count; off += 64) convrot_group<64>(data + off);
}

inline void convrot_h256_group(float* x) { convrot_group<256>(x); }

inline void convrot_h256(float* data, std::size_t count) {
  if (count % 256 != 0)
    throw std::invalid_argument("convrot_h256: length must be a multiple of 256");
  for (std::size_t off = 0; off < count; off += 256) convrot_group<256>(data + off);
}

}
