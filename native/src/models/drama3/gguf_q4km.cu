#ifdef __CUDACC__

#include "models/drama3/gguf_q4km.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace h3::drama3 {

namespace {

inline void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("drama3 gguf cuda: ") + what + ": " + cudaGetErrorString(err));
  }
}

__device__ __forceinline__ float d_fp16_bits_to_f32(std::uint16_t bits) {
  __half h = __ushort_as_half(bits);
  return __half2float(h);
}

__device__ __forceinline__ void d_unpack_scale_min_k4(int sub, const std::uint8_t* scales, std::uint8_t& sc,
                                                      std::uint8_t& mn) {
  if (sub < 4) {
    sc = scales[sub] & 63u;
    mn = scales[sub + 4] & 63u;
  } else {
    sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
    mn = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
  }
}

// One 32-thread warp per 32-element Q8_0 block (SM86 coalesced writes).
__global__ void dequant_q8_0_kernel(const BlockQ8_0* __restrict__ blocks, std::size_t num_blocks,
                                    float* __restrict__ dst) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x) * 8u + static_cast<std::size_t>(threadIdx.x >> 5);
  if (b >= num_blocks) return;
  const int lane = static_cast<int>(threadIdx.x & 31);
  const BlockQ8_0& blk = blocks[b];
  const float d = d_fp16_bits_to_f32(blk.d);
  dst[b * k_qk8_0 + static_cast<std::size_t>(lane)] = d * static_cast<float>(blk.qs[lane]);
}

// SM86 warp-cooperative Q8_0 matvec: 1 warp (32 threads) per output row.
__global__ void matvec_q8_0_f32_kernel(const BlockQ8_0* __restrict__ weights, const float* __restrict__ x,
                                       float* __restrict__ y, int rows, int blocks_per_row) {
  constexpr int k_warps_per_block = 4;
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const BlockQ8_0* row_blocks = weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row);
  float acc = 0.0f;
  for (int b = 0; b < blocks_per_row; ++b) {
    const BlockQ8_0& blk = row_blocks[b];
    const float d = d_fp16_bits_to_f32(blk.d);
    const float xv = x[static_cast<std::size_t>(b) * k_qk8_0 + static_cast<std::size_t>(lane)];
    acc = fmaf(d * static_cast<float>(blk.qs[lane]), xv, acc);
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
  }
  if (lane == 0) {
    y[row] = acc;
  }
}

// One 256-thread block per 256-element Q4_K super-block (SM86 coalesced writes).
template <typename OutT>
__global__ void dequant_q4_k_kernel(const BlockQ4K* __restrict__ blocks, std::size_t num_blocks,
                                    OutT* __restrict__ dst) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= num_blocks) return;

  __shared__ float s_d[8];
  __shared__ float s_dm[8];

  const BlockQ4K& blk = blocks[b];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < 8) {
    const float d = d_fp16_bits_to_f32(blk.d);
    const float dmin = d_fp16_bits_to_f32(blk.dmin);
    std::uint8_t sc = 0, mn = 0;
    d_unpack_scale_min_k4(tid, blk.scales, sc, mn);
    s_d[tid] = d * static_cast<float>(sc);
    s_dm[tid] = dmin * static_cast<float>(mn);
  }
  __syncthreads();

  const int sub = tid >> 5;
  const int chunk64 = tid >> 6;
  const int in_chunk = tid & 63;
  const int lane32 = in_chunk & 31;
  const std::uint8_t packed = blk.qs[chunk64 * 32 + lane32];
  const std::uint8_t qv = (in_chunk < 32) ? (packed & 0x0Fu) : (packed >> 4);
  const float val = fmaf(s_d[sub], static_cast<float>(qv), -s_dm[sub]);

  const std::size_t out_idx = b * k_qk_k + static_cast<std::size_t>(tid);
  if constexpr (sizeof(OutT) == sizeof(float)) {
    dst[out_idx] = val;
  } else {
    dst[out_idx] = __float2half_rn(val);
  }
}

// One 256-thread block per 256-element Q6_K super-block.
template <typename OutT>
__global__ void dequant_q6_k_kernel(const BlockQ6K* __restrict__ blocks, std::size_t num_blocks,
                                    OutT* __restrict__ dst) {
  const std::size_t b = static_cast<std::size_t>(blockIdx.x);
  if (b >= num_blocks) return;

  const BlockQ6K& blk = blocks[b];
  const int tid = static_cast<int>(threadIdx.x);
  const float d = d_fp16_bits_to_f32(blk.d);

  const int half = tid >> 7;
  const int rem = tid & 127;
  const int quad = rem >> 5;
  const int l = rem & 31;
  const int is = (l >> 4) + quad * 2;
  const std::int8_t sc = blk.scales[half * 8 + is];

  const std::uint8_t* ql = blk.ql + half * 64;
  const std::uint8_t* qh = blk.qh + half * 32;
  const std::uint8_t ql_v = ql[l + (quad & 1) * 32];
  const std::uint8_t low4 = (quad < 2) ? (ql_v & 0x0Fu) : (ql_v >> 4);
  const std::uint8_t hi2 = (qh[l] >> (quad * 2)) & 3u;
  const int q = static_cast<int>(low4 | (hi2 << 4)) - 32;
  const float val = d * static_cast<float>(sc) * static_cast<float>(q);

  const std::size_t out_idx = b * k_qk_k + static_cast<std::size_t>(tid);
  if constexpr (sizeof(OutT) == sizeof(float)) {
    dst[out_idx] = val;
  } else {
    dst[out_idx] = __float2half_rn(val);
  }
}

// SM86 warp-cooperative Q4_K matvec: 1 warp (32 threads) per output row.
// Each lane l processes 8 elements per 256-element super-block (4 chunks * {low, high} nibble).
__global__ void matvec_q4_k_f32_kernel(const BlockQ4K* __restrict__ weights, const float* __restrict__ x,
                                       float* __restrict__ y, int rows, int blocks_per_row) {
  constexpr int k_warps_per_block = 4;
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const BlockQ4K* row_blocks = weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row);
  float acc = 0.0f;

  for (int b = 0; b < blocks_per_row; ++b) {
    const BlockQ4K& blk = row_blocks[b];
    const float d = d_fp16_bits_to_f32(blk.d);
    const float dmin = d_fp16_bits_to_f32(blk.dmin);
    const float* xb = x + static_cast<std::size_t>(b) * k_qk_k;

    for (int g = 0; g < 4; ++g) {
      std::uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      d_unpack_scale_min_k4(g * 2 + 0, blk.scales, sc1, m1);
      d_unpack_scale_min_k4(g * 2 + 1, blk.scales, sc2, m2);
      const float d1 = d * static_cast<float>(sc1);
      const float dm1 = dmin * static_cast<float>(m1);
      const float d2 = d * static_cast<float>(sc2);
      const float dm2 = dmin * static_cast<float>(m2);

      const std::uint8_t packed = blk.qs[g * 32 + lane];
      const float w_lo = fmaf(d1, static_cast<float>(packed & 0x0Fu), -dm1);
      const float w_hi = fmaf(d2, static_cast<float>(packed >> 4), -dm2);
      acc = fmaf(w_lo, xb[g * 64 + lane], acc);
      acc = fmaf(w_hi, xb[g * 64 + 32 + lane], acc);
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
  }
  if (lane == 0) {
    y[row] = acc;
  }
}

}  // namespace

void cuda_dequant_q8_0_fp32(const BlockQ8_0* d_blocks, std::size_t num_blocks, float* d_dst, cudaStream_t stream) {
  if (num_blocks == 0) return;
  if (!d_blocks || !d_dst) throw std::invalid_argument("drama3 gguf cuda: null pointer in cuda_dequant_q8_0_fp32");
  const std::size_t grid = (num_blocks + 7u) / 8u;
  if (grid > 0x7FFFFFFFu) throw std::invalid_argument("drama3 gguf cuda: num_blocks exceeds gridDim.x");
  dequant_q8_0_kernel<<<static_cast<unsigned int>(grid), 256, 0, stream>>>(d_blocks, num_blocks, d_dst);
  check_cuda(cudaGetLastError(), "dequant_q8_0_kernel");
}

void cuda_dequant_q4_k_fp32(const BlockQ4K* d_blocks, std::size_t num_blocks, float* d_dst, cudaStream_t stream) {
  if (num_blocks == 0) return;
  if (!d_blocks || !d_dst) throw std::invalid_argument("drama3 gguf cuda: null pointer in cuda_dequant_q4_k_fp32");
  if (num_blocks > 0x7FFFFFFFu) throw std::invalid_argument("drama3 gguf cuda: num_blocks exceeds gridDim.x");
  dequant_q4_k_kernel<float><<<static_cast<unsigned int>(num_blocks), k_qk_k, 0, stream>>>(d_blocks, num_blocks, d_dst);
  check_cuda(cudaGetLastError(), "dequant_q4_k_kernel<float>");
}

void cuda_dequant_q4_k_fp16(const BlockQ4K* d_blocks, std::size_t num_blocks, __half* d_dst, cudaStream_t stream) {
  if (num_blocks == 0) return;
  if (!d_blocks || !d_dst) throw std::invalid_argument("drama3 gguf cuda: null pointer in cuda_dequant_q4_k_fp16");
  if (num_blocks > 0x7FFFFFFFu) throw std::invalid_argument("drama3 gguf cuda: num_blocks exceeds gridDim.x");
  dequant_q4_k_kernel<__half><<<static_cast<unsigned int>(num_blocks), k_qk_k, 0, stream>>>(d_blocks, num_blocks, d_dst);
  check_cuda(cudaGetLastError(), "dequant_q4_k_kernel<__half>");
}

void cuda_dequant_q6_k_fp32(const BlockQ6K* d_blocks, std::size_t num_blocks, float* d_dst, cudaStream_t stream) {
  if (num_blocks == 0) return;
  if (!d_blocks || !d_dst) throw std::invalid_argument("drama3 gguf cuda: null pointer in cuda_dequant_q6_k_fp32");
  if (num_blocks > 0x7FFFFFFFu) throw std::invalid_argument("drama3 gguf cuda: num_blocks exceeds gridDim.x");
  dequant_q6_k_kernel<float><<<static_cast<unsigned int>(num_blocks), k_qk_k, 0, stream>>>(d_blocks, num_blocks, d_dst);
  check_cuda(cudaGetLastError(), "dequant_q6_k_kernel<float>");
}

void cuda_dequant_q6_k_fp16(const BlockQ6K* d_blocks, std::size_t num_blocks, __half* d_dst, cudaStream_t stream) {
  if (num_blocks == 0) return;
  if (!d_blocks || !d_dst) throw std::invalid_argument("drama3 gguf cuda: null pointer in cuda_dequant_q6_k_fp16");
  if (num_blocks > 0x7FFFFFFFu) throw std::invalid_argument("drama3 gguf cuda: num_blocks exceeds gridDim.x");
  dequant_q6_k_kernel<__half><<<static_cast<unsigned int>(num_blocks), k_qk_k, 0, stream>>>(d_blocks, num_blocks, d_dst);
  check_cuda(cudaGetLastError(), "dequant_q6_k_kernel<__half>");
}

void cuda_matvec_q8_0_fp32(const BlockQ8_0* d_weights, const float* d_x, float* d_y, int rows, int cols,
                           cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || cols % k_qk8_0 != 0) {
    throw std::invalid_argument("drama3 gguf cuda: invalid rows/cols in cuda_matvec_q8_0_fp32");
  }
  if (!d_weights || !d_x || !d_y) {
    throw std::invalid_argument("drama3 gguf cuda: null pointer in cuda_matvec_q8_0_fp32");
  }
  constexpr int k_warps_per_block = 4;
  constexpr int k_threads = k_warps_per_block * 32;
  const unsigned int grid = static_cast<unsigned int>((rows + k_warps_per_block - 1) / k_warps_per_block);
  matvec_q8_0_f32_kernel<<<grid, k_threads, 0, stream>>>(d_weights, d_x, d_y, rows, cols / k_qk8_0);
  check_cuda(cudaGetLastError(), "matvec_q8_0_f32_kernel");
}

void cuda_matvec_q4_k_fp32(const BlockQ4K* d_weights, const float* d_x, float* d_y, int rows, int cols,
                           cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || cols % k_qk_k != 0) {
    throw std::invalid_argument("drama3 gguf cuda: invalid rows/cols in cuda_matvec_q4_k_fp32");
  }
  if (!d_weights || !d_x || !d_y) {
    throw std::invalid_argument("drama3 gguf cuda: null pointer in cuda_matvec_q4_k_fp32");
  }
  constexpr int k_warps_per_block = 4;
  constexpr int k_threads = k_warps_per_block * 32;
  const unsigned int grid = static_cast<unsigned int>((rows + k_warps_per_block - 1) / k_warps_per_block);
  matvec_q4_k_f32_kernel<<<grid, k_threads, 0, stream>>>(d_weights, d_x, d_y, rows, cols / k_qk_k);
  check_cuda(cudaGetLastError(), "matvec_q4_k_f32_kernel");
}

}  // namespace h3::drama3

#endif  // __CUDACC__
