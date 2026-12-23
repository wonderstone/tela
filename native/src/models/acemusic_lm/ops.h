#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace h3::acemusic::lm::ops {

// Rows the head scores per call (the hidden rows sit in shared memory).
inline constexpr int k_head_rows = 4;

// out[r, c] = the FP32 value of table[ids[r], c]; table is a BF16 [vocab, width] matrix.
void embed(const std::uint16_t* table, int width, const std::int32_t* ids, int rows, float* out, cudaStream_t stream);

// out[r, v] = sum_c table[begin + v, c] * x[r, c] for v < count, r < rows <= k_head_rows; FP32 accumulation over the
// widened BF16 rows. width must be a multiple of 8, table 16-byte aligned.
void head(const std::uint16_t* table, int width, const float* x, int rows, int begin, int count, float* out,
          cudaStream_t stream);

}  // namespace h3::acemusic::lm::ops
