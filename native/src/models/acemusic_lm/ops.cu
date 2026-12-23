#include "models/acemusic_lm/ops.h"

#include "core/check.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace h3::acemusic::lm::ops {

namespace {

constexpr int k_threads = 256;
constexpr int k_head_threads = 256;
constexpr int k_head_max_blocks = 2048;
constexpr std::size_t k_head_smem_limit = 48u * 1024u;

void launched() { CUDA_CHECK(cudaGetLastError()); }

__device__ __forceinline__ float bf16_low(unsigned int pair) { return __uint_as_float(pair << 16); }
__device__ __forceinline__ float bf16_high(unsigned int pair) { return __uint_as_float(pair & 0xffff0000u); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

__global__ void embed_kernel(const std::uint16_t* __restrict__ table, int width, const std::int32_t* __restrict__ ids,
                             int rows, float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= std::size_t(rows) * width) return;
  const int r = int(idx / width), c = int(idx % width);
  const unsigned int bits = table[std::size_t(ids[r]) * width + c];
  out[idx] = __uint_as_float(bits << 16);
}

// One warp per vocabulary row: each lane reads 8 BF16 weights (16 bytes) per step and dots them with every hidden row.
__global__ void head_kernel(const std::uint16_t* __restrict__ table, int width, const float* __restrict__ x, int rows,
                            int begin, int count, float* __restrict__ out) {
  extern __shared__ float xs[];
  for (int i = threadIdx.x; i < rows * width; i += blockDim.x) xs[i] = x[i];
  __syncthreads();
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
  const int groups = width / 8;
  for (int v = blockIdx.x * warps + warp; v < count; v += gridDim.x * warps) {
    const uint4* row = reinterpret_cast<const uint4*>(table + std::size_t(begin + v) * width);
    float acc[k_head_rows] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = lane; g < groups; g += 32) {
      const uint4 q = __ldg(row + g);
      const float w[8] = {bf16_low(q.x), bf16_high(q.x), bf16_low(q.y), bf16_high(q.y),
                          bf16_low(q.z), bf16_high(q.z), bf16_low(q.w), bf16_high(q.w)};
#pragma unroll
      for (int r = 0; r < k_head_rows; ++r) {
        if (r < rows) {
          const float* xr = xs + std::size_t(r) * width + std::size_t(g) * 8;
          float s = acc[r];
#pragma unroll
          for (int j = 0; j < 8; ++j) s += w[j] * xr[j];
          acc[r] = s;
        }
      }
    }
#pragma unroll
    for (int r = 0; r < k_head_rows; ++r) {
      const float total = warp_sum(acc[r]);
      if (lane == 0 && r < rows) out[std::size_t(r) * count + v] = total;
    }
  }
}

}  // namespace

void embed(const std::uint16_t* table, int width, const std::int32_t* ids, int rows, float* out, cudaStream_t stream) {
  if (rows <= 0 || width <= 0) throw std::invalid_argument("acemusic lm embed: empty rows");
  const std::size_t n = std::size_t(rows) * width;
  embed_kernel<<<unsigned((n + k_threads - 1) / k_threads), k_threads, 0, stream>>>(table, width, ids, rows, out);
  launched();
}

void head(const std::uint16_t* table, int width, const float* x, int rows, int begin, int count, float* out,
          cudaStream_t stream) {
  if (rows <= 0 || rows > k_head_rows) throw std::invalid_argument("acemusic lm head: rows outside [1, 4]");
  if (width <= 0 || width % 8 != 0) throw std::invalid_argument("acemusic lm head: width must be a multiple of 8");
  if (begin < 0 || count <= 0) throw std::invalid_argument("acemusic lm head: empty row range");
  const std::size_t smem = std::size_t(rows) * width * sizeof(float);
  if (smem > k_head_smem_limit)
    throw std::invalid_argument("acemusic lm head: " + std::to_string(rows) + " rows of width " +
                                std::to_string(width) + " exceed shared memory");
  const int warps = k_head_threads / 32;
  const int blocks = std::min((count + warps - 1) / warps, k_head_max_blocks);
  head_kernel<<<blocks, k_head_threads, smem, stream>>>(table, width, x, rows, begin, count, out);
  launched();
}

}  // namespace h3::acemusic::lm::ops
