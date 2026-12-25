#include "models/drama3/drama3_cuda_backend.h"

#if defined(H3_HAS_CUDA) || defined(TELA_HAS_CUDA) || defined(__CUDACC__)

#include "core/bump.h"
#include "core/check.h"
#include "core/os.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3::drama3 {

namespace {

constexpr std::size_t k_align_bytes = 256u;
constexpr std::size_t k_default_expert_cache_cap_bytes = std::size_t(10u) << 30;  // 10 GiB
constexpr std::size_t k_vram_headroom_bytes = std::size_t(1536u) << 20;           // 1.5 GiB
constexpr std::size_t k_host_ram_reserve_bytes = std::size_t(512u) << 20;         // 512 MiB
constexpr int k_warps_per_block = 4;
constexpr int k_warp_size = 32;

inline std::size_t align_up_256(std::size_t bytes) noexcept {
  return (bytes + k_align_bytes - 1u) & ~(k_align_bytes - 1u);
}

inline unsigned int grid_for_rows(int rows) {
  const std::size_t blocks =
      (static_cast<std::size_t>(rows) + static_cast<std::size_t>(k_warps_per_block) - 1u) /
      static_cast<std::size_t>(k_warps_per_block);
  if (blocks > 0x7FFFFFFFu) {
    throw std::overflow_error("drama3 cuda: gridDim.x exceeds CUDA launch limit");
  }
  return static_cast<unsigned int>(blocks);
}

inline unsigned int grid_for_count(std::size_t n, int threads = 256) {
  if (n == 0u) return 0u;
  const std::size_t t = static_cast<std::size_t>(threads);
  const std::size_t blocks = (n + t - 1u) / t;
  if (blocks > 0x7FFFFFFFu) {
    throw std::overflow_error("drama3 cuda: gridDim.x exceeds CUDA launch limit");
  }
  return static_cast<unsigned int>(blocks);
}

inline unsigned int grid_for_elems(int n, int threads = 256) {
  return grid_for_count(static_cast<std::size_t>(n), threads);
}

// C++17 RAII device buffer (avoids C++20 std::span dependency for standalone NVCC builds).
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() noexcept { release(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void release() noexcept {
    if (base_ != nullptr) {
      cudaFree(base_);  // perf-lint-ok: cold-path buffer teardown
      base_ = nullptr;
      capacity_ = 0;
    }
  }

  void resize(std::size_t bytes) {
    if (bytes == capacity_) return;
    release();
    if (bytes == 0) return;
    void* fresh = nullptr;
    CUDA_CHECK(cudaMalloc(&fresh, bytes));  // perf-lint-ok: cold-path buffer init
    base_ = static_cast<std::byte*>(fresh);
    capacity_ = bytes;
  }

  bool try_resize(std::size_t bytes) {
    if (bytes == capacity_) return true;
    release();
    if (bytes == 0) return true;
    void* fresh = nullptr;
    const cudaError_t err = cudaMalloc(&fresh, bytes);  // perf-lint-ok: cold-path budget probe
    if (err != cudaSuccess) {
      if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        return false;
      }
      CUDA_CHECK(err);
    }
    base_ = static_cast<std::byte*>(fresh);
    capacity_ = bytes;
    return true;
  }

  std::byte* data() const noexcept { return base_; }
  std::byte* at(std::size_t offset) const noexcept { return base_ + offset; }
  std::size_t capacity() const noexcept { return capacity_; }

 private:
  std::byte* base_ = nullptr;
  std::size_t capacity_ = 0;
};

// Bounded host staging buffer: prefers page-locked cudaHostAlloc when host RAM permits,
// falling back to pageable memory with a single [tela:perf] telemetry notice if unavailable.
class StagingBuffer {
 public:
  StagingBuffer() = default;
  ~StagingBuffer() noexcept { release(); }
  StagingBuffer(const StagingBuffer&) = delete;
  StagingBuffer& operator=(const StagingBuffer&) = delete;

  void release() noexcept {
    if (pinned_ptr_ != nullptr) {
      cudaFreeHost(pinned_ptr_);
      pinned_ptr_ = nullptr;
    }
    pageable_.clear();
    pageable_.shrink_to_fit();
  }

  void allocate(std::size_t bytes) {
    release();
    if (bytes == 0) return;
    const std::size_t avail = h3::os::host_mem_available_bytes();
    const bool ram_allows = (avail == 0u) || (avail > bytes + k_host_ram_reserve_bytes);
    if (ram_allows) {
      void* ptr = nullptr;
      const cudaError_t err = cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault);
      if (err == cudaSuccess && ptr != nullptr) {
        pinned_ptr_ = static_cast<std::byte*>(ptr);
        return;
      }
      (void)cudaGetLastError();
    }
    pageable_.resize(bytes);
    std::fprintf(stderr,
                 "[tela:perf] event=drama3_staging_pageable bytes=%zu reason=host_pin_unavailable\n",
                 bytes);
  }

  std::byte* data() noexcept { return pinned_ptr_ != nullptr ? pinned_ptr_ : pageable_.data(); }

 private:
  std::byte* pinned_ptr_ = nullptr;
  std::vector<std::byte> pageable_;
};

// ---- SM86 Device Conversion & Warp-Reduce Helpers ----

__device__ __forceinline__ float d_fp16_bits_to_f32(std::uint16_t bits) {
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float d_bf16_bits_to_f32(std::uint16_t bits) {
  return __uint_as_float(static_cast<unsigned int>(bits) << 16);
}

__device__ __forceinline__ float d_warp_reduce_sum(float val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ void d_unpack_scale_min_k4(int sub, const std::uint8_t* scales,
                                                      std::uint8_t& sc, std::uint8_t& mn) {
  if (sub < 4) {
    sc = scales[sub] & 63u;
    mn = scales[sub + 4] & 63u;
  } else {
    sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
    mn = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
  }
}

// ---- Fused SM86 Warp-Reduce Matvec Kernels (1 warp per output row, zero dequant buffer) ----

__global__ void d3_matvec_q4_k_f32_kernel(const BlockQ4K* __restrict__ weights,
                                          const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int blocks_per_row) {
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const BlockQ4K* row_blocks =
      weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row);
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

  acc = d_warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void d3_matvec_q8_0_f32_kernel(const BlockQ8_0* __restrict__ weights,
                                          const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int blocks_per_row) {
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const BlockQ8_0* row_blocks =
      weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row);
  float acc = 0.0f;

  for (int b = 0; b < blocks_per_row; ++b) {
    const BlockQ8_0& blk = row_blocks[b];
    const float d = d_fp16_bits_to_f32(blk.d);
    const float xv = x[static_cast<std::size_t>(b) * k_qk8_0 + static_cast<std::size_t>(lane)];
    acc = fmaf(d * static_cast<float>(blk.qs[lane]), xv, acc);
  }

  acc = d_warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void d3_matvec_q5_k_f32_kernel(const BlockQ5K* __restrict__ weights,
                                          const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int blocks_per_row) {
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const BlockQ5K* row_blocks =
      weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row);
  float acc = 0.0f;

  for (int b = 0; b < blocks_per_row; ++b) {
    const BlockQ5K& blk = row_blocks[b];
    const float d = d_fp16_bits_to_f32(blk.d);
    const float dmin = d_fp16_bits_to_f32(blk.dmin);
    const std::uint8_t qh_byte = blk.qh[lane];
    const float* xb = x + static_cast<std::size_t>(b) * k_qk_k;

    for (int g = 0; g < 4; ++g) {
      std::uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      d_unpack_scale_min_k4(g * 2 + 0, blk.scales, sc1, m1);
      d_unpack_scale_min_k4(g * 2 + 1, blk.scales, sc2, m2);
      const float d1 = d * static_cast<float>(sc1);
      const float dm1 = dmin * static_cast<float>(m1);
      const float d2 = d * static_cast<float>(sc2);
      const float dm2 = dmin * static_cast<float>(m2);

      const std::uint8_t u1 = static_cast<std::uint8_t>(1u << (2 * g));
      const std::uint8_t u2 = static_cast<std::uint8_t>(2u << (2 * g));
      const std::uint8_t packed = blk.qs[g * 32 + lane];
      const std::uint8_t q_lo =
          static_cast<std::uint8_t>((packed & 0x0Fu) | ((qh_byte & u1) ? 16u : 0u));
      const std::uint8_t q_hi =
          static_cast<std::uint8_t>((packed >> 4) | ((qh_byte & u2) ? 16u : 0u));
      const float w_lo = fmaf(d1, static_cast<float>(q_lo), -dm1);
      const float w_hi = fmaf(d2, static_cast<float>(q_hi), -dm2);
      acc = fmaf(w_lo, xb[g * 64 + lane], acc);
      acc = fmaf(w_hi, xb[g * 64 + 32 + lane], acc);
    }
  }

  acc = d_warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void d3_matvec_q6_k_f32_kernel(const BlockQ6K* __restrict__ weights,
                                          const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int blocks_per_row) {
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const BlockQ6K* row_blocks =
      weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(blocks_per_row);
  float acc = 0.0f;
  const int is = lane >> 4;

  for (int b = 0; b < blocks_per_row; ++b) {
    const BlockQ6K& blk = row_blocks[b];
    const float d = d_fp16_bits_to_f32(blk.d);
    const float* xb = x + static_cast<std::size_t>(b) * k_qk_k;

    for (int h = 0; h < 2; ++h) {
      const std::uint8_t* ql = blk.ql + h * 64;
      const std::uint8_t* qh = blk.qh + h * 32;
      const std::int8_t* sc = blk.scales + h * 8;
      const float* xh = xb + h * 128;

      const std::uint8_t ql0 = ql[lane];
      const std::uint8_t ql1 = ql[lane + 32];
      const std::uint8_t qhv = qh[lane];
      const int q1 = static_cast<int>((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32;
      const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
      const int q3 = static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
      const int q4 = static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;

      acc = fmaf(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1), xh[lane + 0], acc);
      acc = fmaf(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2), xh[lane + 32], acc);
      acc = fmaf(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3), xh[lane + 64], acc);
      acc = fmaf(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4), xh[lane + 96], acc);
    }
  }

  acc = d_warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void d3_matvec_bf16_f32_kernel(const std::uint16_t* __restrict__ weights,
                                          const float* __restrict__ x, float* __restrict__ y,
                                          int rows, int cols) {
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const std::uint16_t* w_row =
      weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols);
  float acc = 0.0f;

  const bool vec2 = ((cols & 1) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(w_row) & 3u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u);
  if (vec2) {
    const std::uint32_t* w2 = reinterpret_cast<const std::uint32_t*>(w_row);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    const int pairs = cols >> 1;
    for (int p = lane; p < pairs; p += k_warp_size) {
      const std::uint32_t packed = w2[p];
      const float2 xv = x2[p];
      const float w0 = d_bf16_bits_to_f32(static_cast<std::uint16_t>(packed & 0xFFFFu));
      const float w1 = d_bf16_bits_to_f32(static_cast<std::uint16_t>(packed >> 16));
      acc = fmaf(w0, xv.x, acc);
      acc = fmaf(w1, xv.y, acc);
    }
  } else {
    for (int c = lane; c < cols; c += k_warp_size) {
      acc = fmaf(d_bf16_bits_to_f32(w_row[c]), x[c], acc);
    }
  }

  acc = d_warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void d3_matvec_f16_f32_kernel(const std::uint16_t* __restrict__ weights,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int rows, int cols) {
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const std::uint16_t* w_row =
      weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols);
  float acc = 0.0f;

  const bool vec2 = ((cols & 1) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(w_row) & 3u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(x) & 7u) == 0u);
  if (vec2) {
    const std::uint32_t* w2 = reinterpret_cast<const std::uint32_t*>(w_row);
    const float2* x2 = reinterpret_cast<const float2*>(x);
    const int pairs = cols >> 1;
    for (int p = lane; p < pairs; p += k_warp_size) {
      const std::uint32_t packed = w2[p];
      const float2 xv = x2[p];
      const float w0 = d_fp16_bits_to_f32(static_cast<std::uint16_t>(packed & 0xFFFFu));
      const float w1 = d_fp16_bits_to_f32(static_cast<std::uint16_t>(packed >> 16));
      acc = fmaf(w0, xv.x, acc);
      acc = fmaf(w1, xv.y, acc);
    }
  } else {
    for (int c = lane; c < cols; c += k_warp_size) {
      acc = fmaf(d_fp16_bits_to_f32(w_row[c]), x[c], acc);
    }
  }

  acc = d_warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void d3_matvec_f32_f32_kernel(const float* __restrict__ weights,
                                         const float* __restrict__ x, float* __restrict__ y,
                                         int rows, int cols) {
  const int warp_in_block = static_cast<int>(threadIdx.x >> 5);
  const int lane = static_cast<int>(threadIdx.x & 31);
  const int row = static_cast<int>(blockIdx.x) * k_warps_per_block + warp_in_block;
  if (row >= rows) return;

  const float* w_row = weights + static_cast<std::size_t>(row) * static_cast<std::size_t>(cols);
  float acc = 0.0f;

  const bool vec4 = ((cols & 3) == 0) &&
                    ((reinterpret_cast<std::uintptr_t>(w_row) & 15u) == 0u) &&
                    ((reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u);
  if (vec4) {
    const float4* w4 = reinterpret_cast<const float4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int quads = cols >> 2;
    for (int q = lane; q < quads; q += k_warp_size) {
      const float4 wv = w4[q];
      const float4 xv = x4[q];
      acc = fmaf(wv.x, xv.x, acc);
      acc = fmaf(wv.y, xv.y, acc);
      acc = fmaf(wv.z, xv.z, acc);
      acc = fmaf(wv.w, xv.w, acc);
    }
  } else {
    for (int c = lane; c < cols; c += k_warp_size) {
      acc = fmaf(w_row[c], x[c], acc);
    }
  }

  acc = d_warp_reduce_sum(acc);
  if (lane == 0) y[row] = acc;
}

__global__ void d3_swiglu_mul_inplace_kernel(float* __restrict__ gate, const float* __restrict__ up,
                                             int n) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                static_cast<int>(threadIdx.x);
  if (i >= n) return;
  const float g = gate[i];
  const float sig = (g >= 0.0f) ? (1.0f / (1.0f + expf(-g))) : (expf(g) / (1.0f + expf(g)));
  gate[i] = (g * sig) * up[i];
}

__global__ void d3_axpy_f32_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                   float alpha, int n) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                static_cast<int>(threadIdx.x);
  if (i >= n) return;
  dst[i] = fmaf(alpha, src[i], dst[i]);
}

void launch_matvec_device(TensorType type, const std::byte* d_weights, const float* d_x,
                          float* d_y, int rows, int cols, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0 || !d_weights || !d_x || !d_y) {
    throw std::invalid_argument("drama3 cuda: invalid arguments to launch_matvec_device");
  }
  constexpr int k_threads = k_warps_per_block * k_warp_size;
  const unsigned int grid = grid_for_rows(rows);

  switch (type) {
    case TensorType::q4_k:
      if (cols % k_qk_k != 0) {
        throw std::invalid_argument("drama3 cuda: Q4_K matvec requires cols divisible by 256");
      }
      d3_matvec_q4_k_f32_kernel<<<grid, k_threads, 0, stream>>>(
          reinterpret_cast<const BlockQ4K*>(d_weights), d_x, d_y, rows, cols / k_qk_k);
      CUDA_CHECK(cudaGetLastError());
      return;
    case TensorType::q8_0:
      if (cols % k_qk8_0 != 0) {
        throw std::invalid_argument("drama3 cuda: Q8_0 matvec requires cols divisible by 32");
      }
      d3_matvec_q8_0_f32_kernel<<<grid, k_threads, 0, stream>>>(
          reinterpret_cast<const BlockQ8_0*>(d_weights), d_x, d_y, rows, cols / k_qk8_0);
      CUDA_CHECK(cudaGetLastError());
      return;
    case TensorType::q5_k:
      if (cols % k_qk_k != 0) {
        throw std::invalid_argument("drama3 cuda: Q5_K matvec requires cols divisible by 256");
      }
      d3_matvec_q5_k_f32_kernel<<<grid, k_threads, 0, stream>>>(
          reinterpret_cast<const BlockQ5K*>(d_weights), d_x, d_y, rows, cols / k_qk_k);
      CUDA_CHECK(cudaGetLastError());
      return;
    case TensorType::q6_k:
      if (cols % k_qk_k != 0) {
        throw std::invalid_argument("drama3 cuda: Q6_K matvec requires cols divisible by 256");
      }
      d3_matvec_q6_k_f32_kernel<<<grid, k_threads, 0, stream>>>(
          reinterpret_cast<const BlockQ6K*>(d_weights), d_x, d_y, rows, cols / k_qk_k);
      CUDA_CHECK(cudaGetLastError());
      return;
    case TensorType::bf16:
      d3_matvec_bf16_f32_kernel<<<grid, k_threads, 0, stream>>>(
          reinterpret_cast<const std::uint16_t*>(d_weights), d_x, d_y, rows, cols);
      CUDA_CHECK(cudaGetLastError());
      return;
    case TensorType::f16:
      d3_matvec_f16_f32_kernel<<<grid, k_threads, 0, stream>>>(
          reinterpret_cast<const std::uint16_t*>(d_weights), d_x, d_y, rows, cols);
      CUDA_CHECK(cudaGetLastError());
      return;
    case TensorType::f32:
      d3_matvec_f32_f32_kernel<<<grid, k_threads, 0, stream>>>(
          reinterpret_cast<const float*>(d_weights), d_x, d_y, rows, cols);
      CUDA_CHECK(cudaGetLastError());
      return;
  }
  throw std::runtime_error("drama3 cuda: unsupported tensor type in launch_matvec_device");
}

// ---- SM86 Fish DAC / ConvNeXt Vocoder Kernels ----

template <TensorType WType>
struct WeightTraits;

template <>
struct WeightTraits<TensorType::f32> {
  using Storage = float;
  __device__ __forceinline__ static float load(const float* p, std::size_t idx) { return p[idx]; }
};

template <>
struct WeightTraits<TensorType::bf16> {
  using Storage = std::uint16_t;
  __device__ __forceinline__ static float load(const std::uint16_t* p, std::size_t idx) {
    return d_bf16_bits_to_f32(p[idx]);
  }
};

template <>
struct WeightTraits<TensorType::f16> {
  using Storage = std::uint16_t;
  __device__ __forceinline__ static float load(const std::uint16_t* p, std::size_t idx) {
    return d_fp16_bits_to_f32(p[idx]);
  }
};

// Shared-memory tiled implicit-GEMM causal conv1d (groups == 1):
// Tile = 32 output channels x 32 output frames, 16 input channels per K-step; blockDim = (32, 8).
template <TensorType WType>
__global__ void d3_causal_conv1d_tiled_kernel(
    const float* __restrict__ x_ct,
    const typename WeightTraits<WType>::Storage* __restrict__ weight_oik,
    const float* __restrict__ bias_o, int in_channels, int out_channels, int in_frames,
    int out_frames, int kernel_size, int stride, int dilation, int left_pad,
    float* __restrict__ out_ct) {
  __shared__ float smem_x[16][33];
  __shared__ float smem_w[32][17];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tid = ty * 32 + tx;
  const int t_base = static_cast<int>(blockIdx.x) * 32;
  const int oc_base = static_cast<int>(blockIdx.y) * 32;
  const int to = t_base + tx;

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  const std::int64_t base_t =
      static_cast<std::int64_t>(to) * static_cast<std::int64_t>(stride) -
      static_cast<std::int64_t>(left_pad);

  for (int k = 0; k < kernel_size; ++k) {
    const std::int64_t ti =
        base_t + static_cast<std::int64_t>(k) * static_cast<std::int64_t>(dilation);
    const bool t_valid =
        (to < out_frames) && (ti >= 0) && (ti < static_cast<std::int64_t>(in_frames));

    for (int ic_base = 0; ic_base < in_channels; ic_base += 16) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int ic_local = ty + r * 8;
        const int ic = ic_base + ic_local;
        float xv = 0.0f;
        if (t_valid && ic < in_channels) {
          xv = x_ct[static_cast<std::size_t>(ic) * static_cast<std::size_t>(in_frames) +
                    static_cast<std::size_t>(ti)];
        }
        smem_x[ic_local][tx] = xv;
      }

#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int widx = tid + r * 256;
        const int wm = widx >> 4;
        const int wk = widx & 15;
        const int oc = oc_base + wm;
        const int ic = ic_base + wk;
        float wv = 0.0f;
        if (oc < out_channels && ic < in_channels) {
          const std::size_t off =
              (static_cast<std::size_t>(oc) * static_cast<std::size_t>(in_channels) +
               static_cast<std::size_t>(ic)) *
                  static_cast<std::size_t>(kernel_size) +
              static_cast<std::size_t>(k);
          wv = WeightTraits<WType>::load(weight_oik, off);
        }
        smem_w[wm][wk] = wv;
      }

      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const float xv = smem_x[kk][tx];
        acc0 = fmaf(smem_w[ty + 0][kk], xv, acc0);
        acc1 = fmaf(smem_w[ty + 8][kk], xv, acc1);
        acc2 = fmaf(smem_w[ty + 16][kk], xv, acc2);
        acc3 = fmaf(smem_w[ty + 24][kk], xv, acc3);
      }

      __syncthreads();
    }
  }

  if (to < out_frames) {
    const int oc0 = oc_base + ty;
    const int oc1 = oc_base + ty + 8;
    const int oc2 = oc_base + ty + 16;
    const int oc3 = oc_base + ty + 24;
    if (oc0 < out_channels) {
      out_ct[static_cast<std::size_t>(oc0) * static_cast<std::size_t>(out_frames) +
             static_cast<std::size_t>(to)] = acc0 + (bias_o ? bias_o[oc0] : 0.0f);
    }
    if (oc1 < out_channels) {
      out_ct[static_cast<std::size_t>(oc1) * static_cast<std::size_t>(out_frames) +
             static_cast<std::size_t>(to)] = acc1 + (bias_o ? bias_o[oc1] : 0.0f);
    }
    if (oc2 < out_channels) {
      out_ct[static_cast<std::size_t>(oc2) * static_cast<std::size_t>(out_frames) +
             static_cast<std::size_t>(to)] = acc2 + (bias_o ? bias_o[oc2] : 0.0f);
    }
    if (oc3 < out_channels) {
      out_ct[static_cast<std::size_t>(oc3) * static_cast<std::size_t>(out_frames) +
             static_cast<std::size_t>(to)] = acc3 + (bias_o ? bias_o[oc3] : 0.0f);
    }
  }
}

// Causal depthwise conv1d (groups == channels), coalesced along time.
template <TensorType WType>
__global__ void d3_causal_depthwise_conv1d_kernel(
    const float* __restrict__ x_ct,
    const typename WeightTraits<WType>::Storage* __restrict__ weight_ck,
    const float* __restrict__ bias_c, int channels, int in_frames, int out_frames, int kernel_size,
    int stride, int dilation, int left_pad, float* __restrict__ out_ct) {
  const int to = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                 static_cast<int>(threadIdx.x);
  if (to >= out_frames) return;

  const std::int64_t base_t =
      static_cast<std::int64_t>(to) * static_cast<std::int64_t>(stride) -
      static_cast<std::int64_t>(left_pad);

  for (int c = static_cast<int>(blockIdx.y); c < channels; c += static_cast<int>(gridDim.y)) {
    const float* x_row = x_ct + static_cast<std::size_t>(c) * static_cast<std::size_t>(in_frames);
    const std::size_t w_base =
        static_cast<std::size_t>(c) * static_cast<std::size_t>(kernel_size);
    float acc = bias_c ? bias_c[c] : 0.0f;
    for (int k = 0; k < kernel_size; ++k) {
      const std::int64_t ti =
          base_t + static_cast<std::int64_t>(k) * static_cast<std::int64_t>(dilation);
      if (ti >= 0 && ti < static_cast<std::int64_t>(in_frames)) {
        acc = fmaf(x_row[static_cast<std::size_t>(ti)],
                   WeightTraits<WType>::load(weight_ck, w_base + static_cast<std::size_t>(k)), acc);
      }
    }
    out_ct[static_cast<std::size_t>(c) * static_cast<std::size_t>(out_frames) +
           static_cast<std::size_t>(to)] = acc;
  }
}

// Phase-tiled causal conv_transpose1d (left_pad == 0, right_pad == max(0, kernel_size - stride)):
// grid.z selects phase r in [0, stride), so all 32 tx lanes read consecutive ti = q - p.
template <TensorType WType>
__global__ void d3_causal_conv_transpose1d_tiled_kernel(
    const float* __restrict__ x_ct,
    const typename WeightTraits<WType>::Storage* __restrict__ weight_iok,
    const float* __restrict__ bias_o, int in_channels, int out_channels, int in_frames,
    int out_frames, int kernel_size, int stride, float* __restrict__ out_ct) {
  __shared__ float smem_x[16][33];
  __shared__ float smem_w[32][17];

  const int tx = static_cast<int>(threadIdx.x);
  const int ty = static_cast<int>(threadIdx.y);
  const int tid = ty * 32 + tx;
  const int phase = static_cast<int>(blockIdx.z);
  const int q_base = static_cast<int>(blockIdx.x) * 32;
  const int oc_base = static_cast<int>(blockIdx.y) * 32;
  const int q = q_base + tx;
  const std::int64_t to64 =
      static_cast<std::int64_t>(q) * static_cast<std::int64_t>(stride) +
      static_cast<std::int64_t>(phase);
  const bool to_valid = (to64 >= 0) && (to64 < static_cast<std::int64_t>(out_frames));

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  float acc2 = 0.0f;
  float acc3 = 0.0f;

  int p = 0;
  for (int k = phase; k < kernel_size; k += stride, ++p) {
    const int ti = q - p;
    const bool t_valid = to_valid && (ti >= 0) && (ti < in_frames);

    for (int ic_base = 0; ic_base < in_channels; ic_base += 16) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int ic_local = ty + r * 8;
        const int ic = ic_base + ic_local;
        float xv = 0.0f;
        if (t_valid && ic < in_channels) {
          xv = x_ct[static_cast<std::size_t>(ic) * static_cast<std::size_t>(in_frames) +
                    static_cast<std::size_t>(ti)];
        }
        smem_x[ic_local][tx] = xv;
      }

#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int widx = tid + r * 256;
        const int wm = widx >> 4;
        const int wk = widx & 15;
        const int oc = oc_base + wm;
        const int ic = ic_base + wk;
        float wv = 0.0f;
        if (oc < out_channels && ic < in_channels) {
          const std::size_t off =
              (static_cast<std::size_t>(ic) * static_cast<std::size_t>(out_channels) +
               static_cast<std::size_t>(oc)) *
                  static_cast<std::size_t>(kernel_size) +
              static_cast<std::size_t>(k);
          wv = WeightTraits<WType>::load(weight_iok, off);
        }
        smem_w[wm][wk] = wv;
      }

      __syncthreads();

#pragma unroll
      for (int kk = 0; kk < 16; ++kk) {
        const float xv = smem_x[kk][tx];
        acc0 = fmaf(smem_w[ty + 0][kk], xv, acc0);
        acc1 = fmaf(smem_w[ty + 8][kk], xv, acc1);
        acc2 = fmaf(smem_w[ty + 16][kk], xv, acc2);
        acc3 = fmaf(smem_w[ty + 24][kk], xv, acc3);
      }

      __syncthreads();
    }
  }

  if (to_valid) {
    const std::size_t to_sz = static_cast<std::size_t>(to64);
    const int oc0 = oc_base + ty;
    const int oc1 = oc_base + ty + 8;
    const int oc2 = oc_base + ty + 16;
    const int oc3 = oc_base + ty + 24;
    if (oc0 < out_channels) {
      out_ct[static_cast<std::size_t>(oc0) * static_cast<std::size_t>(out_frames) + to_sz] =
          acc0 + (bias_o ? bias_o[oc0] : 0.0f);
    }
    if (oc1 < out_channels) {
      out_ct[static_cast<std::size_t>(oc1) * static_cast<std::size_t>(out_frames) + to_sz] =
          acc1 + (bias_o ? bias_o[oc1] : 0.0f);
    }
    if (oc2 < out_channels) {
      out_ct[static_cast<std::size_t>(oc2) * static_cast<std::size_t>(out_frames) + to_sz] =
          acc2 + (bias_o ? bias_o[oc2] : 0.0f);
    }
    if (oc3 < out_channels) {
      out_ct[static_cast<std::size_t>(oc3) * static_cast<std::size_t>(out_frames) + to_sz] =
          acc3 + (bias_o ? bias_o[oc3] : 0.0f);
    }
  }
}

__global__ void d3_snake_activation_kernel(const float* src_ct, float* dst_ct,
                                           const float* __restrict__ alpha_c,
                                           const float* __restrict__ beta_c, int channels,
                                           int frames) {
  const int t = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                static_cast<int>(threadIdx.x);
  if (t >= frames) return;

  for (int c = static_cast<int>(blockIdx.y); c < channels; c += static_cast<int>(gridDim.y)) {
    const std::size_t idx =
        static_cast<std::size_t>(c) * static_cast<std::size_t>(frames) + static_cast<std::size_t>(t);
    const float x = src_ct[idx];
    if (!beta_c) {
      const float a = alpha_c[c];
      if (fabsf(a) < 1e-12f) {
        dst_ct[idx] = x;
      } else {
        const float s = sinf(a * x);
        dst_ct[idx] = fmaf(s * s, 1.0f / a, x);
      }
    } else {
      const float ac = fminf(fmaxf(alpha_c[c], -10.0f), 10.0f);
      const float bc = fminf(fmaxf(beta_c[c], -10.0f), 10.0f);
      const float a = expf(ac);
      const float inv_b = expf(-bc);
      const float s = sinf(a * x);
      dst_ct[idx] = fmaf(s * s, inv_b, x);
    }
  }
}

__global__ void d3_layer_norm_channels_ct_kernel(float* __restrict__ x_ct,
                                                 const float* __restrict__ w_c,
                                                 const float* __restrict__ b_c, int channels,
                                                 int frames, float eps) {
  __shared__ double s_buf[256];
  const int t = static_cast<int>(blockIdx.x);
  if (t >= frames) return;
  const int tid = static_cast<int>(threadIdx.x);

  double sum = 0.0;
  for (int c = tid; c < channels; c += 256) {
    sum += static_cast<double>(
        x_ct[static_cast<std::size_t>(c) * static_cast<std::size_t>(frames) +
             static_cast<std::size_t>(t)]);
  }
  s_buf[tid] = sum;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_buf[tid] += s_buf[tid + stride];
    __syncthreads();
  }
  const double mean = s_buf[0] / static_cast<double>(channels);
  __syncthreads();

  double var = 0.0;
  for (int c = tid; c < channels; c += 256) {
    const double d = static_cast<double>(
                         x_ct[static_cast<std::size_t>(c) * static_cast<std::size_t>(frames) +
                              static_cast<std::size_t>(t)]) -
                     mean;
    var += d * d;
  }
  s_buf[tid] = var;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_buf[tid] += s_buf[tid + stride];
    __syncthreads();
  }
  const float mean_f = static_cast<float>(mean);
  const float inv_std =
      static_cast<float>(1.0 / sqrt(s_buf[0] / static_cast<double>(channels) +
                                    static_cast<double>(eps)));
  __syncthreads();

  for (int c = tid; c < channels; c += 256) {
    const std::size_t idx =
        static_cast<std::size_t>(c) * static_cast<std::size_t>(frames) +
        static_cast<std::size_t>(t);
    x_ct[idx] = (x_ct[idx] - mean_f) * inv_std * w_c[c] + b_c[c];
  }
}

__global__ void d3_gelu_inplace_kernel(float* __restrict__ x, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (i >= count) return;
  const float v = x[i];
  const float v3 = v * v * v;
  x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608028654f * (v + 0.044715f * v3)));
}

__global__ void d3_add_scaled_residual_ct_kernel(float* __restrict__ dst_ct,
                                                 const float* __restrict__ src_ct,
                                                 const float* __restrict__ gamma_c, int channels,
                                                 int frames) {
  const int t = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                static_cast<int>(threadIdx.x);
  if (t >= frames) return;
  for (int c = static_cast<int>(blockIdx.y); c < channels; c += static_cast<int>(gridDim.y)) {
    const std::size_t idx =
        static_cast<std::size_t>(c) * static_cast<std::size_t>(frames) +
        static_cast<std::size_t>(t);
    dst_ct[idx] = fmaf(gamma_c[c], src_ct[idx], dst_ct[idx]);
  }
}

__global__ void d3_add_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src,
                                      std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (i < count) dst[i] += src[i];
}

__global__ void d3_tanh_inplace_kernel(float* __restrict__ x, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * static_cast<std::size_t>(blockDim.x) +
      static_cast<std::size_t>(threadIdx.x);
  if (i < count) x[i] = tanhf(x[i]);
}

void launch_causal_conv1d_device(TensorType w_type, const std::byte* d_w, const float* d_bias,
                                 const float* d_x, int in_channels, int out_channels,
                                 int in_frames, int kernel_size, int stride, int dilation,
                                 int groups, float* d_out, cudaStream_t stream) {
  if (!d_w || !d_x || !d_out || in_channels <= 0 || out_channels <= 0 || in_frames <= 0 ||
      kernel_size <= 0 || stride <= 0 || dilation <= 0) {
    throw std::invalid_argument("drama3 cuda: invalid arguments to launch_causal_conv1d_device");
  }
  const int out_frames = causal_conv1d_out_frames(in_frames, stride);
  const int left_pad = (kernel_size - 1) * dilation;

  if (groups == 1) {
    const unsigned int gx = grid_for_elems(out_frames, 32);
    const std::size_t gy_sz = (static_cast<std::size_t>(out_channels) + 31u) / 32u;
    if (gy_sz > 65535u) {
      throw std::overflow_error("drama3 cuda: conv1d out_channels exceeds gridDim.y limit");
    }
    const dim3 grid(gx, static_cast<unsigned int>(gy_sz));
    const dim3 block(32u, 8u);
    switch (w_type) {
      case TensorType::f32:
        d3_causal_conv1d_tiled_kernel<TensorType::f32><<<grid, block, 0, stream>>>(
            d_x, reinterpret_cast<const float*>(d_w), d_bias, in_channels, out_channels, in_frames,
            out_frames, kernel_size, stride, dilation, left_pad, d_out);
        CUDA_CHECK(cudaGetLastError());
        return;
      case TensorType::bf16:
        d3_causal_conv1d_tiled_kernel<TensorType::bf16><<<grid, block, 0, stream>>>(
            d_x, reinterpret_cast<const std::uint16_t*>(d_w), d_bias, in_channels, out_channels,
            in_frames, out_frames, kernel_size, stride, dilation, left_pad, d_out);
        CUDA_CHECK(cudaGetLastError());
        return;
      case TensorType::f16:
        d3_causal_conv1d_tiled_kernel<TensorType::f16><<<grid, block, 0, stream>>>(
            d_x, reinterpret_cast<const std::uint16_t*>(d_w), d_bias, in_channels, out_channels,
            in_frames, out_frames, kernel_size, stride, dilation, left_pad, d_out);
        CUDA_CHECK(cudaGetLastError());
        return;
      default:
        throw std::runtime_error("drama3 cuda: unsupported conv1d weight dtype");
    }
  }

  if (groups == in_channels && in_channels == out_channels) {
    const unsigned int gx = grid_for_elems(out_frames, 256);
    const unsigned int gy = static_cast<unsigned int>(std::min(out_channels, 65535));
    const dim3 grid(gx, gy);
    switch (w_type) {
      case TensorType::f32:
        d3_causal_depthwise_conv1d_kernel<TensorType::f32><<<grid, 256u, 0, stream>>>(
            d_x, reinterpret_cast<const float*>(d_w), d_bias, out_channels, in_frames, out_frames,
            kernel_size, stride, dilation, left_pad, d_out);
        CUDA_CHECK(cudaGetLastError());
        return;
      case TensorType::bf16:
        d3_causal_depthwise_conv1d_kernel<TensorType::bf16><<<grid, 256u, 0, stream>>>(
            d_x, reinterpret_cast<const std::uint16_t*>(d_w), d_bias, out_channels, in_frames,
            out_frames, kernel_size, stride, dilation, left_pad, d_out);
        CUDA_CHECK(cudaGetLastError());
        return;
      case TensorType::f16:
        d3_causal_depthwise_conv1d_kernel<TensorType::f16><<<grid, 256u, 0, stream>>>(
            d_x, reinterpret_cast<const std::uint16_t*>(d_w), d_bias, out_channels, in_frames,
            out_frames, kernel_size, stride, dilation, left_pad, d_out);
        CUDA_CHECK(cudaGetLastError());
        return;
      default:
        throw std::runtime_error("drama3 cuda: unsupported depthwise conv1d weight dtype");
    }
  }

  throw std::invalid_argument(
      "drama3 cuda: causal_conv1d only supports groups == 1 or depthwise groups == channels");
}

void launch_causal_conv_transpose1d_device(TensorType w_type, const std::byte* d_w,
                                           const float* d_bias, const float* d_x, int in_channels,
                                           int out_channels, int in_frames, int kernel_size,
                                           int stride, float* d_out, cudaStream_t stream) {
  if (!d_w || !d_x || !d_out || in_channels <= 0 || out_channels <= 0 || in_frames <= 0 ||
      kernel_size <= 0 || stride <= 0) {
    throw std::invalid_argument(
        "drama3 cuda: invalid arguments to launch_causal_conv_transpose1d_device");
  }
  const int out_frames = causal_conv_transpose1d_out_frames(in_frames, kernel_size, stride);
  if (out_frames <= 0) {
    throw std::invalid_argument("drama3 cuda: empty output in launch_causal_conv_transpose1d_device");
  }
  const int num_q = (out_frames + stride - 1) / stride;
  const unsigned int gx = grid_for_elems(num_q, 32);
  const std::size_t gy_sz = (static_cast<std::size_t>(out_channels) + 31u) / 32u;
  if (gy_sz > 65535u || stride > 65535) {
    throw std::overflow_error("drama3 cuda: conv_transpose1d dims exceed CUDA grid limits");
  }
  const dim3 grid(gx, static_cast<unsigned int>(gy_sz), static_cast<unsigned int>(stride));
  const dim3 block(32u, 8u);

  switch (w_type) {
    case TensorType::f32:
      d3_causal_conv_transpose1d_tiled_kernel<TensorType::f32><<<grid, block, 0, stream>>>(
          d_x, reinterpret_cast<const float*>(d_w), d_bias, in_channels, out_channels, in_frames,
          out_frames, kernel_size, stride, d_out);
      CUDA_CHECK(cudaGetLastError());
      return;
    case TensorType::bf16:
      d3_causal_conv_transpose1d_tiled_kernel<TensorType::bf16><<<grid, block, 0, stream>>>(
          d_x, reinterpret_cast<const std::uint16_t*>(d_w), d_bias, in_channels, out_channels,
          in_frames, out_frames, kernel_size, stride, d_out);
      CUDA_CHECK(cudaGetLastError());
      return;
    case TensorType::f16:
      d3_causal_conv_transpose1d_tiled_kernel<TensorType::f16><<<grid, block, 0, stream>>>(
          d_x, reinterpret_cast<const std::uint16_t*>(d_w), d_bias, in_channels, out_channels,
          in_frames, out_frames, kernel_size, stride, d_out);
      CUDA_CHECK(cudaGetLastError());
      return;
    default:
      throw std::runtime_error("drama3 cuda: unsupported conv_transpose1d weight dtype");
  }
}

void launch_snake_activation_device(const float* d_src, float* d_dst, const float* d_alpha,
                                    const float* d_beta, int channels, int frames,
                                    cudaStream_t stream) {
  if (!d_src || !d_dst || !d_alpha || channels <= 0 || frames <= 0) {
    throw std::invalid_argument("drama3 cuda: invalid arguments to launch_snake_activation_device");
  }
  const unsigned int gx = grid_for_elems(frames, 256);
  const unsigned int gy = static_cast<unsigned int>(std::min(channels, 65535));
  d3_snake_activation_kernel<<<dim3(gx, gy), 256u, 0, stream>>>(d_src, d_dst, d_alpha, d_beta,
                                                                channels, frames);
  CUDA_CHECK(cudaGetLastError());
}

// ---- Drama3CudaBackend: Resident Weight Manager + GPU LRU Expert Cache ----

class Drama3CudaBackend final : public Drama3Backend {
 public:
  Drama3CudaBackend(const Drama3MainSchema& main_schema, const Drama3MmprojSchema& mmproj_schema,
                    const Drama3CudaConfig& cfg)
      : main_cfg_(main_schema.config), cfg_(cfg) {
    int device_count = 0;
    const cudaError_t dev_err = cudaGetDeviceCount(&device_count);
    if (dev_err != cudaSuccess || device_count <= 0) {
      throw std::runtime_error("drama3 cuda: no CUDA device available");
    }

    CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
    try {
      upload_resident_weights(main_schema, mmproj_schema);
      init_expert_cache(main_schema);
      init_scratch_and_staging();
    } catch (...) {
      cleanup_cuda();
      throw;
    }

    stats_.backend_name = "cuda";
    stats_.threads_used = 1;
    stats_.resident_vram_bytes = resident_arena_.capacity();
    stats_.expert_cache_vram_bytes = expert_cache_arena_.capacity();
    stats_.scratch_vram_bytes = scratch_arena_.capacity();
    stats_.total_vram_bytes = stats_.resident_vram_bytes + stats_.expert_cache_vram_bytes +
                              stats_.scratch_vram_bytes;
    stats_.expert_cache_capacity_slots = num_cache_slots_;
  }

  ~Drama3CudaBackend() noexcept override { cleanup_cuda(); }

  bool is_cuda() const noexcept override { return true; }
  const char* name() const noexcept override { return "cuda"; }

  void reset_stats() noexcept override {
    stats_.expert_cache_lookups = 0;
    stats_.expert_cache_hits = 0;
    stats_.expert_cache_misses = 0;
    stats_.expert_cache_evictions = 0;
    stats_.expert_h2d_bytes = 0;
  }

  Drama3BackendStats stats() const noexcept override {
    Drama3BackendStats s = stats_;
    s.expert_cache_occupied_slots = static_cast<int>(key_to_slot_.size());
    s.scratch_vram_bytes = scratch_arena_.capacity() + vocoder_scratch_arena_.capacity();
    s.total_vram_bytes = s.resident_vram_bytes + s.expert_cache_vram_bytes + s.scratch_vram_bytes;
    return s;
  }

  void matvec_desc(const TensorDesc& desc, const float* x, float* y) override {
    const bool is_2d = (desc.shape.size() == 2u);
    const bool is_3d_k1 = (desc.shape.size() == 3u && desc.shape[2] == 1);
    if (!is_2d && !is_3d_k1) {
      throw std::invalid_argument(
          "drama3 cuda: matvec_desc requires 2D or [out, in, 1] tensor '" + desc.name + "'");
    }
    const int rows = static_cast<int>(desc.shape[0]);
    const int cols = static_cast<int>(desc.shape[1]);
    const std::byte* d_w = require_resident(&desc);
    run_single_matvec(desc.type, d_w, x, y, rows, cols);
  }

  void matvec_desc_row_range(const TensorDesc& desc, int row_start, int num_rows, const float* x,
                             float* y) override {
    const bool is_2d = (desc.shape.size() == 2u);
    const bool is_3d_k1 = (desc.shape.size() == 3u && desc.shape[2] == 1);
    if (!is_2d && !is_3d_k1) {
      throw std::invalid_argument(
          "drama3 cuda: matvec_desc_row_range requires 2D or [out, in, 1] tensor '" + desc.name +
          "'");
    }
    const int total_rows = static_cast<int>(desc.shape[0]);
    const int cols = static_cast<int>(desc.shape[1]);
    if (row_start < 0 || num_rows <= 0 || row_start + num_rows > total_rows) {
      throw std::out_of_range("drama3 cuda: row range out of bounds for '" + desc.name + "'");
    }
    const std::size_t row_bytes = compute_tensor_bytes(desc.type, {cols});
    const std::size_t off = static_cast<std::size_t>(row_start) * row_bytes;
    const std::size_t span_bytes = static_cast<std::size_t>(num_rows) * row_bytes;
    if (off > desc.size_bytes || span_bytes > desc.size_bytes - off) {
      throw std::out_of_range("drama3 cuda: row byte range out of bounds for '" + desc.name + "'");
    }
    const std::byte* d_w = require_resident(&desc) + off;
    run_single_matvec(desc.type, d_w, x, y, num_rows, cols);
  }

  void matvec_slice_3d(const TensorDesc& desc, int slice_idx, const float* x, float* y) override {
    if (desc.shape.size() != 3u) {
      throw std::invalid_argument("drama3 cuda: matvec_slice_3d requires 3D tensor '" + desc.name +
                                  "'");
    }
    if (slice_idx < 0 || slice_idx >= desc.shape[0]) {
      throw std::out_of_range("drama3 cuda: 3D slice index out of bounds for '" + desc.name + "'");
    }
    const int rows = static_cast<int>(desc.shape[1]);
    const int cols = static_cast<int>(desc.shape[2]);
    const std::size_t slice_bytes = compute_tensor_bytes(desc.type, {cols, rows});
    const std::size_t off = static_cast<std::size_t>(slice_idx) * slice_bytes;
    if (off > desc.size_bytes || slice_bytes > desc.size_bytes - off) {
      throw std::out_of_range("drama3 cuda: 3D slice byte offset out of bounds for '" + desc.name +
                              "'");
    }
    const std::byte* d_w = require_resident(&desc) + off;
    run_single_matvec(desc.type, d_w, x, y, rows, cols);
  }

  void moe_experts_forward(int layer_idx, const int* expert_ids, const float* expert_weights,
                           int top_k, const float* x_normed, float* y_moe_acc) override {
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layer_experts_.size())) {
      throw std::out_of_range("drama3 cuda: moe_experts_forward layer_idx out of bounds");
    }
    if (!expert_ids || !expert_weights || !x_normed || !y_moe_acc || top_k <= 0) {
      throw std::invalid_argument("drama3 cuda: invalid arguments to moe_experts_forward");
    }
    if (num_cache_slots_ == 0) {
      vocoder_scratch_arena_.release();
      allocate_expert_cache_slots();
    }
    if (top_k > num_cache_slots_) {
      throw std::runtime_error("drama3 cuda: top_k (" + std::to_string(top_k) +
                               ") exceeds expert cache slot capacity (" +
                               std::to_string(num_cache_slots_) + ")");
    }

    const auto& lay = layer_experts_[static_cast<std::size_t>(layer_idx)];
    const int H = main_cfg_.embedding_length;
    const int exp_ffn = main_cfg_.expert_feed_forward_length;

    std::memcpy(h_x_, x_normed, static_cast<std::size_t>(H) * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_x_, h_x_, static_cast<std::size_t>(H) * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemsetAsync(d_moe_acc_, 0, static_cast<std::size_t>(H) * sizeof(float), stream_));

    active_slots_.clear();
    struct PinGuard {
      Drama3CudaBackend* self;
      bool synced = false;
      ~PinGuard() noexcept {
        if (!synced && !self->active_slots_.empty()) {
          h3::gpu::drain_teardown(self->stream_);
        }
        for (int s : self->active_slots_) {
          if (s >= 0 && self->slots_[static_cast<std::size_t>(s)].pin_count > 0) {
            --self->slots_[static_cast<std::size_t>(s)].pin_count;
          }
        }
        self->active_slots_.clear();
      }
    } pin_guard{this, false};

    int miss_count = 0;
    for (int k_i = 0; k_i < top_k; ++k_i) {
      const int exp_id = expert_ids[k_i];
      if (exp_id < 0 || exp_id >= main_cfg_.expert_count) {
        throw std::out_of_range("drama3 cuda: expert_id out of bounds");
      }
      const int slot_idx =
          acquire_expert_slot(layer_idx, exp_id, miss_count, top_k > staging_slots_);
      active_slots_.push_back(slot_idx);

      const std::byte* slot_dev =
          expert_cache_arena_.at(static_cast<std::size_t>(slot_idx) * slot_stride_bytes_);
      const std::byte* d_gate = slot_dev + lay.gate_off;
      const std::byte* d_up = slot_dev + lay.up_off;
      const std::byte* d_down = slot_dev + lay.down_off;

      launch_matvec_device(lay.gate_type, d_gate, d_x_, d_exp_gate_, exp_ffn, H, stream_);
      launch_matvec_device(lay.up_type, d_up, d_x_, d_exp_up_, exp_ffn, H, stream_);
      d3_swiglu_mul_inplace_kernel<<<grid_for_elems(exp_ffn), 256, 0, stream_>>>(
          d_exp_gate_, d_exp_up_, exp_ffn);
      CUDA_CHECK(cudaGetLastError());
      launch_matvec_device(lay.down_type, d_down, d_exp_gate_, d_exp_out_, H, exp_ffn, stream_);
      d3_axpy_f32_kernel<<<grid_for_elems(H), 256, 0, stream_>>>(
          d_moe_acc_, d_exp_out_, expert_weights[k_i], H);
      CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaMemcpyAsync(h_y_, d_moe_acc_, static_cast<std::size_t>(H) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    h3::gpu::sync_download(stream_);
    pin_guard.synced = true;
    std::memcpy(y_moe_acc, h_y_, static_cast<std::size_t>(H) * sizeof(float));
  }

  void shared_expert_swiglu_forward(int layer_idx, const float* x_normed,
                                    float* y_sh_out) override {
    if (layer_idx < 0 || layer_idx >= static_cast<int>(layer_shared_.size())) {
      throw std::out_of_range("drama3 cuda: shared_expert_swiglu_forward layer_idx out of bounds");
    }
    if (!x_normed || !y_sh_out) {
      throw std::invalid_argument("drama3 cuda: null pointer in shared_expert_swiglu_forward");
    }
    const auto& sh = layer_shared_[static_cast<std::size_t>(layer_idx)];
    const int H = main_cfg_.embedding_length;
    const int sh_ffn = main_cfg_.expert_shared_feed_forward_length;

    std::memcpy(h_x_, x_normed, static_cast<std::size_t>(H) * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_x_, h_x_, static_cast<std::size_t>(H) * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));

    launch_matvec_device(sh.gate_type, sh.d_gate, d_x_, d_sh_gate_, sh_ffn, H, stream_);
    launch_matvec_device(sh.up_type, sh.d_up, d_x_, d_sh_up_, sh_ffn, H, stream_);
    d3_swiglu_mul_inplace_kernel<<<grid_for_elems(sh_ffn), 256, 0, stream_>>>(
        d_sh_gate_, d_sh_up_, sh_ffn);
    CUDA_CHECK(cudaGetLastError());
    launch_matvec_device(sh.down_type, sh.d_down, d_sh_gate_, d_sh_out_, H, sh_ffn, stream_);

    CUDA_CHECK(cudaMemcpyAsync(h_y_, d_sh_out_, static_cast<std::size_t>(H) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    h3::gpu::sync_download(stream_);
    std::memcpy(y_sh_out, h_y_, static_cast<std::size_t>(H) * sizeof(float));
  }

  void causal_conv1d(const float* x_ct, int in_channels, int out_channels, int in_frames,
                     const float* weight, const float* bias_o, int kernel_size, int stride,
                     int dilation, int groups, float* out_ct) override {
    if (!x_ct || !weight || !out_ct || in_channels <= 0 || out_channels <= 0 || in_frames <= 0 ||
        kernel_size <= 0 || stride <= 0 || dilation <= 0) {
      throw std::invalid_argument("drama3 cuda: invalid arguments to causal_conv1d");
    }
    const bool depthwise = (groups == in_channels && in_channels == out_channels);
    if (groups != 1 && !depthwise) {
      throw std::invalid_argument("drama3 cuda: causal_conv1d unsupported groups value");
    }
    const int out_frames = causal_conv1d_out_frames(in_frames, stride);
    const std::size_t x_elems =
        static_cast<std::size_t>(in_channels) * static_cast<std::size_t>(in_frames);
    const std::size_t out_elems =
        static_cast<std::size_t>(out_channels) * static_cast<std::size_t>(out_frames);
    const std::size_t w_elems =
        depthwise ? (static_cast<std::size_t>(out_channels) * static_cast<std::size_t>(kernel_size))
                  : (static_cast<std::size_t>(out_channels) * static_cast<std::size_t>(in_channels) *
                     static_cast<std::size_t>(kernel_size));
    const std::size_t b_elems = bias_o ? static_cast<std::size_t>(out_channels) : 0u;

    Bump m = Bump::measure();
    (void)m.alloc<float>(x_elems);
    (void)m.alloc<float>(w_elems);
    if (b_elems > 0u) (void)m.alloc<float>(b_elems);
    (void)m.alloc<float>(out_elems);
    ensure_vocoder_scratch(m.bytes());

    Bump b = Bump::over(vocoder_scratch_arena_.data(), vocoder_scratch_arena_.capacity());
    float* d_x = b.alloc<float>(x_elems);
    float* d_w = b.alloc<float>(w_elems);
    float* d_b = (b_elems > 0u) ? b.alloc<float>(b_elems) : nullptr;
    float* d_o = b.alloc<float>(out_elems);

    CUDA_CHECK(cudaMemcpyAsync(d_x, x_ct, x_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(
        cudaMemcpyAsync(d_w, weight, w_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (d_b) {
      CUDA_CHECK(
          cudaMemcpyAsync(d_b, bias_o, b_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    launch_causal_conv1d_device(TensorType::f32, reinterpret_cast<const std::byte*>(d_w), d_b, d_x,
                                in_channels, out_channels, in_frames, kernel_size, stride, dilation,
                                groups, d_o, stream_);
    CUDA_CHECK(
        cudaMemcpyAsync(out_ct, d_o, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    h3::gpu::sync_download(stream_);
  }

  void causal_conv_transpose1d(const float* x_ct, int in_channels, int out_channels, int in_frames,
                               const float* weight, const float* bias_o, int kernel_size,
                               int stride, float* out_ct) override {
    if (!x_ct || !weight || !out_ct || in_channels <= 0 || out_channels <= 0 || in_frames <= 0 ||
        kernel_size <= 0 || stride <= 0) {
      throw std::invalid_argument("drama3 cuda: invalid arguments to causal_conv_transpose1d");
    }
    const int out_frames = causal_conv_transpose1d_out_frames(in_frames, kernel_size, stride);
    if (out_frames <= 0) {
      throw std::invalid_argument("drama3 cuda: empty output in causal_conv_transpose1d");
    }
    const std::size_t x_elems =
        static_cast<std::size_t>(in_channels) * static_cast<std::size_t>(in_frames);
    const std::size_t out_elems =
        static_cast<std::size_t>(out_channels) * static_cast<std::size_t>(out_frames);
    const std::size_t w_elems = static_cast<std::size_t>(in_channels) *
                                static_cast<std::size_t>(out_channels) *
                                static_cast<std::size_t>(kernel_size);
    const std::size_t b_elems = bias_o ? static_cast<std::size_t>(out_channels) : 0u;

    Bump m = Bump::measure();
    (void)m.alloc<float>(x_elems);
    (void)m.alloc<float>(w_elems);
    if (b_elems > 0u) (void)m.alloc<float>(b_elems);
    (void)m.alloc<float>(out_elems);
    ensure_vocoder_scratch(m.bytes());

    Bump b = Bump::over(vocoder_scratch_arena_.data(), vocoder_scratch_arena_.capacity());
    float* d_x = b.alloc<float>(x_elems);
    float* d_w = b.alloc<float>(w_elems);
    float* d_b = (b_elems > 0u) ? b.alloc<float>(b_elems) : nullptr;
    float* d_o = b.alloc<float>(out_elems);

    CUDA_CHECK(cudaMemcpyAsync(d_x, x_ct, x_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(
        cudaMemcpyAsync(d_w, weight, w_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (d_b) {
      CUDA_CHECK(
          cudaMemcpyAsync(d_b, bias_o, b_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    launch_causal_conv_transpose1d_device(TensorType::f32, reinterpret_cast<const std::byte*>(d_w),
                                          d_b, d_x, in_channels, out_channels, in_frames,
                                          kernel_size, stride, d_o, stream_);
    CUDA_CHECK(
        cudaMemcpyAsync(out_ct, d_o, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    h3::gpu::sync_download(stream_);
  }

  void snake_activation(float* x_ct, int channels, int frames, const float* alpha_c,
                        const float* beta_c) override {
    if (!x_ct || !alpha_c || channels <= 0 || frames <= 0) {
      throw std::invalid_argument("drama3 cuda: invalid arguments to snake_activation");
    }
    const std::size_t x_elems =
        static_cast<std::size_t>(channels) * static_cast<std::size_t>(frames);
    const std::size_t c_elems = static_cast<std::size_t>(channels);

    Bump m = Bump::measure();
    (void)m.alloc<float>(x_elems);
    (void)m.alloc<float>(c_elems);
    if (beta_c) (void)m.alloc<float>(c_elems);
    ensure_vocoder_scratch(m.bytes());

    Bump b = Bump::over(vocoder_scratch_arena_.data(), vocoder_scratch_arena_.capacity());
    float* d_x = b.alloc<float>(x_elems);
    float* d_a = b.alloc<float>(c_elems);
    float* d_beta = beta_c ? b.alloc<float>(c_elems) : nullptr;

    CUDA_CHECK(cudaMemcpyAsync(d_x, x_ct, x_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(
        cudaMemcpyAsync(d_a, alpha_c, c_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    if (d_beta) {
      CUDA_CHECK(
          cudaMemcpyAsync(d_beta, beta_c, c_elems * sizeof(float), cudaMemcpyHostToDevice, stream_));
    }
    launch_snake_activation_device(d_x, d_x, d_a, d_beta, channels, frames, stream_);
    CUDA_CHECK(cudaMemcpyAsync(x_ct, d_x, x_elems * sizeof(float), cudaMemcpyDeviceToHost, stream_));
    h3::gpu::sync_download(stream_);
  }

  void decode_vocoder_latents(const float* latents_ct, int frames,
                              std::vector<float>& out_pcm) override {
    if (frames <= 0) {
      out_pcm.clear();
      return;
    }
    if (!latents_ct) {
      throw std::invalid_argument("drama3 cuda: null latents_ct in decode_vocoder_latents");
    }

    // 1. Pre-compute peak activation element count across Stage 3 + Stage 4.
    const auto& vp = vocoder_plan_;
    int sim_ch = vp.latent_dim;
    int sim_frames = frames;
    std::size_t max_act_elems =
        static_cast<std::size_t>(sim_ch) * static_cast<std::size_t>(sim_frames);

    for (const auto& ub : vp.up_blocks) {
      const int next_frames = ub.conv_is_transpose
                                  ? causal_conv_transpose1d_out_frames(sim_frames, ub.conv_kernel,
                                                                       ub.conv_stride)
                                  : causal_conv1d_out_frames(sim_frames, 1);
      max_act_elems = std::max(
          max_act_elems,
          static_cast<std::size_t>(ub.out_channels) * static_cast<std::size_t>(next_frames));
      max_act_elems = std::max(
          max_act_elems,
          static_cast<std::size_t>(ub.pw_dim) * static_cast<std::size_t>(next_frames));
      sim_ch = ub.out_channels;
      sim_frames = next_frames;
    }
    sim_ch = vp.dac_decoder_dim;
    sim_frames = causal_conv1d_out_frames(sim_frames, 1);
    max_act_elems = std::max(
        max_act_elems, static_cast<std::size_t>(sim_ch) * static_cast<std::size_t>(sim_frames));

    for (const auto& db : vp.dac_blocks) {
      sim_frames = causal_conv_transpose1d_out_frames(sim_frames, db.up_kernel, db.up_stride);
      sim_ch = db.out_channels;
      max_act_elems = std::max(
          max_act_elems, static_cast<std::size_t>(sim_ch) * static_cast<std::size_t>(sim_frames));
    }
    const int final_frames = causal_conv1d_out_frames(sim_frames, 1);
    const std::size_t final_elems =
        static_cast<std::size_t>(vp.out_channels) * static_cast<std::size_t>(final_frames);
    max_act_elems = std::max(max_act_elems, final_elems);

    Bump m = Bump::measure();
    (void)m.alloc<float>(max_act_elems);
    (void)m.alloc<float>(max_act_elems);
    (void)m.alloc<float>(max_act_elems);
    ensure_vocoder_scratch(m.bytes());

    Bump b = Bump::over(vocoder_scratch_arena_.data(), vocoder_scratch_arena_.capacity());
    float* d_buf_a = b.alloc<float>(max_act_elems);
    float* d_buf_b = b.alloc<float>(max_act_elems);
    float* d_buf_c = b.alloc<float>(max_act_elems);

    // 2. Single H2D upload of latents_ct [latent_dim, frames].
    int cur_ch = vp.latent_dim;
    int cur_frames = frames;
    CUDA_CHECK(cudaMemcpyAsync(
        d_buf_a, latents_ct,
        static_cast<std::size_t>(cur_ch) * static_cast<std::size_t>(cur_frames) * sizeof(float),
        cudaMemcpyHostToDevice, stream_));

    // 3. Stage 3: Causal ConvNeXt Upsampler (100% GPU resident).
    for (const auto& ub : vp.up_blocks) {
      int next_frames = cur_frames;
      if (ub.conv_is_transpose) {
        next_frames =
            causal_conv_transpose1d_out_frames(cur_frames, ub.conv_kernel, ub.conv_stride);
        launch_causal_conv_transpose1d_device(ub.conv_w.type, ub.conv_w.d_ptr, ub.d_conv_bias,
                                              d_buf_a, ub.in_channels, ub.out_channels, cur_frames,
                                              ub.conv_kernel, ub.conv_stride, d_buf_b, stream_);
      } else {
        next_frames = causal_conv1d_out_frames(cur_frames, 1);
        launch_causal_conv1d_device(ub.conv_w.type, ub.conv_w.d_ptr, ub.d_conv_bias, d_buf_a,
                                    ub.in_channels, ub.out_channels, cur_frames, ub.conv_kernel, 1,
                                    1, 1, d_buf_b, stream_);
      }

      const int C = ub.out_channels;
      launch_causal_conv1d_device(ub.dwconv_w.type, ub.dwconv_w.d_ptr, ub.d_dwconv_bias, d_buf_b, C,
                                  C, next_frames, ub.dwconv_kernel, 1, 1, C, d_buf_a, stream_);

      d3_layer_norm_channels_ct_kernel<<<static_cast<unsigned int>(next_frames), 256u, 0,
                                         stream_>>>(d_buf_a, ub.d_norm_weight, ub.d_norm_bias, C,
                                                    next_frames, vp.rms_norm_eps);
      CUDA_CHECK(cudaGetLastError());

      launch_causal_conv1d_device(ub.pw1_w.type, ub.pw1_w.d_ptr, ub.d_pw1_bias, d_buf_a, C,
                                  ub.pw_dim, next_frames, 1, 1, 1, 1, d_buf_c, stream_);
      const std::size_t pw_mid_elems =
          static_cast<std::size_t>(ub.pw_dim) * static_cast<std::size_t>(next_frames);
      d3_gelu_inplace_kernel<<<grid_for_count(pw_mid_elems), 256u, 0, stream_>>>(d_buf_c,
                                                                                 pw_mid_elems);
      CUDA_CHECK(cudaGetLastError());

      launch_causal_conv1d_device(ub.pw2_w.type, ub.pw2_w.d_ptr, ub.d_pw2_bias, d_buf_c, ub.pw_dim,
                                  C, next_frames, 1, 1, 1, 1, d_buf_a, stream_);

      const unsigned int gx = grid_for_elems(next_frames, 256);
      const unsigned int gy = static_cast<unsigned int>(std::min(C, 65535));
      d3_add_scaled_residual_ct_kernel<<<dim3(gx, gy), 256u, 0, stream_>>>(
          d_buf_b, d_buf_a, ub.d_gamma, C, next_frames);
      CUDA_CHECK(cudaGetLastError());

      std::swap(d_buf_a, d_buf_b);
      cur_ch = C;
      cur_frames = next_frames;
    }

    // 4. Stage 4: Causal 4-Stage SnakeBeta / ConvT DAC Decoder (100% GPU resident).
    {
      const int entry_frames = causal_conv1d_out_frames(cur_frames, 1);
      launch_causal_conv1d_device(vp.entry_w.type, vp.entry_w.d_ptr, vp.d_entry_bias, d_buf_a,
                                  cur_ch, vp.dac_decoder_dim, cur_frames, vp.entry_kernel, 1, 1, 1,
                                  d_buf_b, stream_);
      std::swap(d_buf_a, d_buf_b);
      cur_ch = vp.dac_decoder_dim;
      cur_frames = entry_frames;
    }

    static constexpr int k_dilations[3] = {1, 3, 9};
    for (const auto& db : vp.dac_blocks) {
      launch_snake_activation_device(d_buf_a, d_buf_a, db.d_snake_alpha, db.d_snake_beta, cur_ch,
                                     cur_frames, stream_);

      const int up_frames =
          causal_conv_transpose1d_out_frames(cur_frames, db.up_kernel, db.up_stride);
      launch_causal_conv_transpose1d_device(db.conv_w.type, db.conv_w.d_ptr, db.d_conv_bias,
                                            d_buf_a, db.in_channels, db.out_channels, cur_frames,
                                            db.up_kernel, db.up_stride, d_buf_b, stream_);
      std::swap(d_buf_a, d_buf_b);
      cur_ch = db.out_channels;
      cur_frames = up_frames;
      const std::size_t cur_elems =
          static_cast<std::size_t>(cur_ch) * static_cast<std::size_t>(cur_frames);

      for (std::size_t r = 0; r < db.res_units.size(); ++r) {
        const auto& ru = db.res_units[r];
        const int dil = (r < 3u) ? k_dilations[r] : 1;

        // Out-of-place Snake1 reads d_buf_a (skip) into d_buf_b (avoiding D2D copy).
        launch_snake_activation_device(d_buf_a, d_buf_b, ru.d_act1_alpha, ru.d_act1_beta, cur_ch,
                                       cur_frames, stream_);
        launch_causal_conv1d_device(ru.conv1_w.type, ru.conv1_w.d_ptr, ru.d_conv1_bias, d_buf_b,
                                    cur_ch, cur_ch, cur_frames, ru.conv1_kernel, 1, dil, 1, d_buf_c,
                                    stream_);
        launch_snake_activation_device(d_buf_c, d_buf_c, ru.d_act2_alpha, ru.d_act2_beta, cur_ch,
                                       cur_frames, stream_);
        launch_causal_conv1d_device(ru.conv2_w.type, ru.conv2_w.d_ptr, ru.d_conv2_bias, d_buf_c,
                                    cur_ch, cur_ch, cur_frames, ru.conv2_kernel, 1, 1, 1, d_buf_b,
                                    stream_);
        d3_add_inplace_kernel<<<grid_for_count(cur_elems), 256u, 0, stream_>>>(d_buf_a, d_buf_b,
                                                                               cur_elems);
        CUDA_CHECK(cudaGetLastError());
      }
    }

    launch_snake_activation_device(d_buf_a, d_buf_a, vp.d_post_snake_alpha, vp.d_post_snake_beta,
                                   cur_ch, cur_frames, stream_);
    launch_causal_conv1d_device(vp.post_conv_w.type, vp.post_conv_w.d_ptr, vp.d_post_conv_bias,
                                d_buf_a, cur_ch, vp.out_channels, cur_frames, vp.post_conv_kernel,
                                1, 1, 1, d_buf_b, stream_);
    d3_tanh_inplace_kernel<<<grid_for_count(final_elems), 256u, 0, stream_>>>(d_buf_b, final_elems);
    CUDA_CHECK(cudaGetLastError());

    // 5. Single final D2H copy of PCM samples.
    out_pcm.resize(final_elems);
    CUDA_CHECK(cudaMemcpyAsync(out_pcm.data(), d_buf_b, final_elems * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    h3::gpu::sync_download(stream_);
  }

 private:
  struct VocoderWeightView {
    const std::byte* d_ptr = nullptr;
    TensorType type = TensorType::f32;
  };

  struct VocoderUpBlockGpu {
    int in_channels = 0;
    int out_channels = 0;
    int conv_kernel = 0;
    int conv_stride = 1;
    bool conv_is_transpose = true;
    int dwconv_kernel = 0;
    int pw_dim = 0;
    VocoderWeightView conv_w{};
    const float* d_conv_bias = nullptr;
    VocoderWeightView dwconv_w{};
    const float* d_dwconv_bias = nullptr;
    const float* d_norm_weight = nullptr;
    const float* d_norm_bias = nullptr;
    VocoderWeightView pw1_w{};
    const float* d_pw1_bias = nullptr;
    VocoderWeightView pw2_w{};
    const float* d_pw2_bias = nullptr;
    const float* d_gamma = nullptr;
  };

  struct VocoderDacResGpu {
    int conv1_kernel = 0;
    int conv2_kernel = 0;
    const float* d_act1_alpha = nullptr;
    const float* d_act1_beta = nullptr;
    VocoderWeightView conv1_w{};
    const float* d_conv1_bias = nullptr;
    const float* d_act2_alpha = nullptr;
    const float* d_act2_beta = nullptr;
    VocoderWeightView conv2_w{};
    const float* d_conv2_bias = nullptr;
  };

  struct VocoderDacBlockGpu {
    int in_channels = 0;
    int out_channels = 0;
    int up_kernel = 0;
    int up_stride = 1;
    const float* d_snake_alpha = nullptr;
    const float* d_snake_beta = nullptr;
    VocoderWeightView conv_w{};
    const float* d_conv_bias = nullptr;
    std::vector<VocoderDacResGpu> res_units;
  };

  struct VocoderGpuPlan {
    int latent_dim = 0;
    int dac_decoder_dim = 0;
    int out_channels = 1;
    float rms_norm_eps = 1e-6f;
    std::vector<VocoderUpBlockGpu> up_blocks;
    int entry_kernel = 0;
    VocoderWeightView entry_w{};
    const float* d_entry_bias = nullptr;
    std::vector<VocoderDacBlockGpu> dac_blocks;
    const float* d_post_snake_alpha = nullptr;
    const float* d_post_snake_beta = nullptr;
    int post_conv_kernel = 0;
    VocoderWeightView post_conv_w{};
    const float* d_post_conv_bias = nullptr;
  };
  struct LayerExpertLayout {
    TensorType gate_type = TensorType::q4_k;
    TensorType up_type = TensorType::q4_k;
    TensorType down_type = TensorType::q4_k;
    const std::byte* gate_host = nullptr;
    const std::byte* up_host = nullptr;
    const std::byte* down_host = nullptr;
    std::size_t gate_slice_bytes = 0;
    std::size_t up_slice_bytes = 0;
    std::size_t down_slice_bytes = 0;
    std::size_t gate_off = 0;
    std::size_t up_off = 0;
    std::size_t down_off = 0;
    std::size_t total_bytes = 0;
  };

  struct LayerSharedPtrs {
    TensorType gate_type = TensorType::q4_k;
    TensorType up_type = TensorType::q4_k;
    TensorType down_type = TensorType::q4_k;
    const std::byte* d_gate = nullptr;
    const std::byte* d_up = nullptr;
    const std::byte* d_down = nullptr;
  };

  struct CacheSlot {
    std::uint64_t key = 0;
    int prev = -1;
    int next = -1;
    int pin_count = 0;
    bool occupied = false;
  };

  static std::uint64_t pack_expert_key(int layer_idx, int expert_id) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(layer_idx)) << 32) |
           static_cast<std::uint32_t>(expert_id);
  }

  void cleanup_cuda() noexcept {
    if (stream_) {
      h3::gpu::drain_teardown(stream_);
    }
    for (cudaEvent_t ev : staging_events_) {
      if (ev) cudaEventDestroy(ev);
    }
    staging_events_.clear();
    if (stream_) {
      cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
    io_staging_.release();
    expert_staging_.release();
    vocoder_scratch_arena_.release();
    scratch_arena_.release();
    expert_cache_arena_.release();
    resident_arena_.release();
  }

  void release_expert_cache() {
    if (stream_) {
      (void)cudaStreamSynchronize(stream_);
    }
    expert_cache_arena_.release();
    slots_.clear();
    key_to_slot_.clear();
    active_slots_.clear();
    num_cache_slots_ = 0;
    free_head_ = -1;
    lru_head_ = -1;
    lru_tail_ = -1;
  }

  void ensure_vocoder_scratch(std::size_t need_bytes) {
    if (need_bytes <= vocoder_scratch_arena_.capacity()) return;
    if (vocoder_scratch_arena_.try_resize(need_bytes)) return;
    // Token generation is complete when entering Fish DAC; reclaim the MoE expert cache
    // so long utterances (>48s / >1024 frames) never OOM after decoding.
    if (expert_cache_arena_.capacity() > 0u) {
      release_expert_cache();
      if (vocoder_scratch_arena_.try_resize(need_bytes)) return;
    }
    throw std::runtime_error("drama3 cuda: insufficient VRAM for vocoder scratch (" +
                             std::to_string((need_bytes + (1u << 20) - 1u) >> 20) + " MiB)");
  }

  const std::byte* require_resident(const TensorDesc* desc) const {
    const auto it = resident_ptrs_.find(desc);
    if (it == resident_ptrs_.end()) {
      throw std::runtime_error("drama3 cuda: tensor '" + (desc ? desc->name : "<null>") +
                               "' is not resident in VRAM");
    }
    return it->second;
  }

  void run_single_matvec(TensorType type, const std::byte* d_w, const float* x, float* y, int rows,
                         int cols) {
    if (!x || !y || rows <= 0 || cols <= 0) {
      throw std::invalid_argument("drama3 cuda: invalid arguments to run_single_matvec");
    }
    if (static_cast<std::size_t>(cols) > max_x_elems_ ||
        static_cast<std::size_t>(rows) > max_y_elems_) {
      throw std::out_of_range("drama3 cuda: matvec dims exceed pre-allocated scratch capacity");
    }
    std::memcpy(h_x_, x, static_cast<std::size_t>(cols) * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(d_x_, h_x_, static_cast<std::size_t>(cols) * sizeof(float),
                               cudaMemcpyHostToDevice, stream_));
    launch_matvec_device(type, d_w, d_x_, d_y_, rows, cols, stream_);
    CUDA_CHECK(cudaMemcpyAsync(h_y_, d_y_, static_cast<std::size_t>(rows) * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    h3::gpu::sync_download(stream_);
    std::memcpy(y, h_y_, static_cast<std::size_t>(rows) * sizeof(float));
  }

  void upload_resident_weights(const Drama3MainSchema& main_schema,
                               const Drama3MmprojSchema& mmproj_schema) {
    struct UploadItem {
      const TensorDesc* desc = nullptr;
      const std::byte* host_src = nullptr;
      int conv_idx = -1;
      std::size_t bytes = 0;
      TensorType dev_type = TensorType::f32;
      std::size_t offset = 0;
    };

    std::vector<UploadItem> items;
    items.reserve(main_schema.blocks.size() * 10u + mmproj_schema.code_blocks.size() * 10u +
                  mmproj_schema.wav_tfm_blocks.size() * 8u + mmproj_schema.wav_up_blocks.size() * 11u +
                  mmproj_schema.wav_dac_blocks.size() * 32u + 16u);
    std::vector<std::vector<float>> converted_f32;
    std::unordered_map<const TensorDesc*, std::size_t> matvec_idx;
    std::unordered_map<const TensorDesc*, std::size_t> vocoder_w_idx;
    std::unordered_map<const TensorDesc*, std::size_t> vocoder_f32_idx;
    matvec_idx.reserve(items.capacity());

    auto is_dense_conv_dtype = [](TensorType t) noexcept {
      return t == TensorType::f32 || t == TensorType::bf16 || t == TensorType::f16;
    };

    auto add_matvec = [&](const TensorDesc* t) {
      if (!t || !t->data || t->size_bytes == 0) return;
      if (matvec_idx.find(t) != matvec_idx.end()) return;
      const std::size_t idx = items.size();
      items.push_back(UploadItem{t, t->data, -1, t->size_bytes, t->type, 0u});
      matvec_idx.emplace(t, idx);
      if (is_dense_conv_dtype(t->type)) {
        vocoder_w_idx.emplace(t, idx);
      }
      if (t->shape.size() == 2u || (t->shape.size() == 3u && t->shape[2] == 1)) {
        max_y_elems_ = std::max(max_y_elems_, static_cast<std::size_t>(t->shape[0]));
        max_x_elems_ = std::max(max_x_elems_, static_cast<std::size_t>(t->shape[1]));
      } else if (t->shape.size() == 3u) {
        max_y_elems_ = std::max(max_y_elems_, static_cast<std::size_t>(t->shape[1]));
        max_x_elems_ = std::max(max_x_elems_, static_cast<std::size_t>(t->shape[2]));
      }
    };

    auto add_vocoder_weight = [&](const TensorDesc* t) {
      if (!t || !t->data || t->size_bytes == 0) return;
      if (vocoder_w_idx.find(t) != vocoder_w_idx.end()) return;
      if (is_dense_conv_dtype(t->type)) {
        const std::size_t idx = items.size();
        items.push_back(UploadItem{t, t->data, -1, t->size_bytes, t->type, 0u});
        vocoder_w_idx.emplace(t, idx);
      } else {
        const std::size_t n = static_cast<std::size_t>(t->numel());
        const int cidx = static_cast<int>(converted_f32.size());
        converted_f32.emplace_back(n);
        dequant_to_fp32(t->type, t->data, n, converted_f32.back().data());
        const std::size_t idx = items.size();
        items.push_back(UploadItem{t, nullptr, cidx, n * sizeof(float), TensorType::f32, 0u});
        vocoder_w_idx.emplace(t, idx);
      }
    };

    auto add_vocoder_f32 = [&](const TensorDesc* t) {
      if (!t || !t->data || t->size_bytes == 0) return;
      if (vocoder_f32_idx.find(t) != vocoder_f32_idx.end()) return;
      if (t->type == TensorType::f32) {
        const std::size_t idx = items.size();
        items.push_back(UploadItem{t, t->data, -1, t->size_bytes, TensorType::f32, 0u});
        vocoder_f32_idx.emplace(t, idx);
      } else {
        const std::size_t n = static_cast<std::size_t>(t->numel());
        const int cidx = static_cast<int>(converted_f32.size());
        converted_f32.emplace_back(n);
        dequant_to_fp32(t->type, t->data, n, converted_f32.back().data());
        const std::size_t idx = items.size();
        items.push_back(UploadItem{t, nullptr, cidx, n * sizeof(float), TensorType::f32, 0u});
        vocoder_f32_idx.emplace(t, idx);
      }
    };

    // Main backbone non-expert weights (token_embd stays on host mmap; *_exps go through LRU cache).
    add_matvec(main_schema.output);
    for (const auto& blk : main_schema.blocks) {
      if (blk.is_full_attention) {
        add_matvec(blk.attn_q);
        add_matvec(blk.attn_k);
        add_matvec(blk.attn_v);
        add_matvec(blk.attn_output);
      } else {
        add_matvec(blk.attn_qkv);
        add_matvec(blk.attn_gate);
        add_matvec(blk.ssm_alpha);
        add_matvec(blk.ssm_beta);
        add_matvec(blk.ssm_out);
      }
      add_matvec(blk.ffn_gate_inp);
      add_matvec(blk.ffn_gate_shexp);
      add_matvec(blk.ffn_up_shexp);
      add_matvec(blk.ffn_down_shexp);
    }

    // mmproj code-tower + pre-DAC transformer + ConvNeXt upsampler + Fish DAC vocoder weights.
    add_matvec(mmproj_schema.code_head);
    for (const auto& cb : mmproj_schema.code_blocks) {
      add_matvec(cb.eh_proj);
      add_matvec(cb.attn_q);
      add_matvec(cb.attn_k);
      add_matvec(cb.attn_v);
      add_matvec(cb.attn_out);
      add_matvec(cb.attn_gate);
      add_matvec(cb.ffn_gate);
      add_matvec(cb.ffn_up);
      add_matvec(cb.ffn_down);
    }
    for (const auto& tb : mmproj_schema.wav_tfm_blocks) {
      add_matvec(tb.attn_q);
      add_matvec(tb.attn_k);
      add_matvec(tb.attn_v);
      add_matvec(tb.attn_out);
      add_matvec(tb.ffn_gate);
      add_matvec(tb.ffn_up);
      add_matvec(tb.ffn_down);
    }
    for (const auto& ub : mmproj_schema.wav_up_blocks) {
      add_matvec(ub.pw1_weight);
      add_matvec(ub.pw2_weight);
      add_vocoder_weight(ub.conv_weight);
      add_vocoder_f32(ub.conv_bias);
      add_vocoder_weight(ub.dwconv_weight);
      add_vocoder_f32(ub.dwconv_bias);
      add_vocoder_f32(ub.norm_weight);
      add_vocoder_f32(ub.norm_bias);
      add_vocoder_weight(ub.pw1_weight);
      add_vocoder_f32(ub.pw1_bias);
      add_vocoder_weight(ub.pw2_weight);
      add_vocoder_f32(ub.pw2_bias);
      add_vocoder_f32(ub.gamma);
    }
    add_vocoder_weight(mmproj_schema.wav_dac_entry_weight);
    add_vocoder_f32(mmproj_schema.wav_dac_entry_bias);
    for (const auto& db : mmproj_schema.wav_dac_blocks) {
      add_vocoder_f32(db.snake_alpha);
      add_vocoder_f32(db.snake_beta);
      add_vocoder_weight(db.conv_weight);
      add_vocoder_f32(db.conv_bias);
      for (const auto& ru : db.res_units) {
        add_vocoder_f32(ru.act1_alpha);
        add_vocoder_f32(ru.act1_beta);
        add_vocoder_weight(ru.conv1_weight);
        add_vocoder_f32(ru.conv1_bias);
        add_vocoder_f32(ru.act2_alpha);
        add_vocoder_f32(ru.act2_beta);
        add_vocoder_weight(ru.conv2_weight);
        add_vocoder_f32(ru.conv2_bias);
      }
    }
    add_vocoder_f32(mmproj_schema.wav_dac_post_snake_alpha);
    add_vocoder_f32(mmproj_schema.wav_dac_post_snake_beta);
    add_vocoder_weight(mmproj_schema.wav_dac_post_conv_weight);
    add_vocoder_f32(mmproj_schema.wav_dac_post_conv_bias);

    std::size_t total_bytes = 0;
    for (auto& item : items) {
      total_bytes = align_up_256(total_bytes);
      item.offset = total_bytes;
      total_bytes += item.bytes;
    }
    total_bytes = align_up_256(total_bytes);

    resident_arena_.resize(total_bytes);
    resident_ptrs_.reserve(matvec_idx.size() * 2u);
    for (const auto& item : items) {
      std::byte* dst = resident_arena_.at(item.offset);
      const std::byte* src =
          (item.conv_idx >= 0)
              ? reinterpret_cast<const std::byte*>(
                    converted_f32[static_cast<std::size_t>(item.conv_idx)].data())
              : item.host_src;
      CUDA_CHECK(cudaMemcpyAsync(dst, src, item.bytes, cudaMemcpyHostToDevice, stream_));
    }
    h3::gpu::sync_setup(stream_);

    for (const auto& kv : matvec_idx) {
      resident_ptrs_.emplace(kv.first, resident_arena_.at(items[kv.second].offset));
    }

    auto resolve_vw = [&](const TensorDesc* t) -> VocoderWeightView {
      const auto it = vocoder_w_idx.find(t);
      if (it == vocoder_w_idx.end()) {
        throw std::runtime_error("drama3 cuda: missing resident vocoder weight '" +
                                 (t ? t->name : "<null>") + "'");
      }
      const auto& item = items[it->second];
      return VocoderWeightView{resident_arena_.at(item.offset), item.dev_type};
    };
    auto resolve_f32 = [&](const TensorDesc* t) -> const float* {
      if (!t) return nullptr;
      const auto it = vocoder_f32_idx.find(t);
      if (it == vocoder_f32_idx.end()) {
        throw std::runtime_error("drama3 cuda: missing resident vocoder vector '" + t->name + "'");
      }
      return reinterpret_cast<const float*>(resident_arena_.at(items[it->second].offset));
    };

    // Build O(1) device pointer plan for Stage 3 + Stage 4 vocoder decode.
    vocoder_plan_ = VocoderGpuPlan{};
    vocoder_plan_.latent_dim = mmproj_schema.config.wav_latent_dim;
    vocoder_plan_.dac_decoder_dim = mmproj_schema.config.wav_dac_decoder_dim;
    vocoder_plan_.out_channels = mmproj_schema.config.wav_out_channels;
    vocoder_plan_.rms_norm_eps = mmproj_schema.config.rms_norm_eps;

    vocoder_plan_.up_blocks.resize(mmproj_schema.wav_up_blocks.size());
    for (std::size_t i = 0; i < mmproj_schema.wav_up_blocks.size(); ++i) {
      const auto& src = mmproj_schema.wav_up_blocks[i];
      auto& dst = vocoder_plan_.up_blocks[i];
      dst.in_channels = src.in_channels;
      dst.out_channels = src.out_channels;
      dst.conv_kernel = src.conv_kernel;
      dst.conv_stride = (src.conv_is_transpose && src.conv_kernel >= 2) ? 2 : 1;
      dst.conv_is_transpose = src.conv_is_transpose;
      dst.dwconv_kernel = src.dwconv_kernel;
      dst.pw_dim = src.pw_dim;
      dst.conv_w = resolve_vw(src.conv_weight);
      dst.d_conv_bias = resolve_f32(src.conv_bias);
      dst.dwconv_w = resolve_vw(src.dwconv_weight);
      dst.d_dwconv_bias = resolve_f32(src.dwconv_bias);
      dst.d_norm_weight = resolve_f32(src.norm_weight);
      dst.d_norm_bias = resolve_f32(src.norm_bias);
      dst.pw1_w = resolve_vw(src.pw1_weight);
      dst.d_pw1_bias = resolve_f32(src.pw1_bias);
      dst.pw2_w = resolve_vw(src.pw2_weight);
      dst.d_pw2_bias = resolve_f32(src.pw2_bias);
      dst.d_gamma = resolve_f32(src.gamma);
    }

    vocoder_plan_.entry_kernel = static_cast<int>(mmproj_schema.wav_dac_entry_weight->shape[2]);
    vocoder_plan_.entry_w = resolve_vw(mmproj_schema.wav_dac_entry_weight);
    vocoder_plan_.d_entry_bias = resolve_f32(mmproj_schema.wav_dac_entry_bias);

    vocoder_plan_.dac_blocks.resize(mmproj_schema.wav_dac_blocks.size());
    for (std::size_t i = 0; i < mmproj_schema.wav_dac_blocks.size(); ++i) {
      const auto& src = mmproj_schema.wav_dac_blocks[i];
      auto& dst = vocoder_plan_.dac_blocks[i];
      dst.in_channels = src.in_channels;
      dst.out_channels = src.out_channels;
      dst.up_kernel = src.up_kernel;
      dst.up_stride = src.up_stride;
      dst.d_snake_alpha = resolve_f32(src.snake_alpha);
      dst.d_snake_beta = resolve_f32(src.snake_beta);
      dst.conv_w = resolve_vw(src.conv_weight);
      dst.d_conv_bias = resolve_f32(src.conv_bias);
      dst.res_units.resize(src.res_units.size());
      for (std::size_t r = 0; r < src.res_units.size(); ++r) {
        const auto& rsrc = src.res_units[r];
        auto& rdst = dst.res_units[r];
        rdst.conv1_kernel = static_cast<int>(rsrc.conv1_weight->shape[2]);
        rdst.conv2_kernel = static_cast<int>(rsrc.conv2_weight->shape[2]);
        rdst.d_act1_alpha = resolve_f32(rsrc.act1_alpha);
        rdst.d_act1_beta = resolve_f32(rsrc.act1_beta);
        rdst.conv1_w = resolve_vw(rsrc.conv1_weight);
        rdst.d_conv1_bias = resolve_f32(rsrc.conv1_bias);
        rdst.d_act2_alpha = resolve_f32(rsrc.act2_alpha);
        rdst.d_act2_beta = resolve_f32(rsrc.act2_beta);
        rdst.conv2_w = resolve_vw(rsrc.conv2_weight);
        rdst.d_conv2_bias = resolve_f32(rsrc.conv2_bias);
      }
    }

    vocoder_plan_.d_post_snake_alpha = resolve_f32(mmproj_schema.wav_dac_post_snake_alpha);
    vocoder_plan_.d_post_snake_beta = resolve_f32(mmproj_schema.wav_dac_post_snake_beta);
    vocoder_plan_.post_conv_kernel =
        static_cast<int>(mmproj_schema.wav_dac_post_conv_weight->shape[2]);
    vocoder_plan_.post_conv_w = resolve_vw(mmproj_schema.wav_dac_post_conv_weight);
    vocoder_plan_.d_post_conv_bias = resolve_f32(mmproj_schema.wav_dac_post_conv_bias);

    // Cache resolved shared-expert device pointers per layer for O(1) dispatch.
    layer_shared_.resize(main_schema.blocks.size());
    for (std::size_t l = 0; l < main_schema.blocks.size(); ++l) {
      const auto& blk = main_schema.blocks[l];
      auto& sh = layer_shared_[l];
      sh.gate_type = blk.ffn_gate_shexp->type;
      sh.up_type = blk.ffn_up_shexp->type;
      sh.down_type = blk.ffn_down_shexp->type;
      sh.d_gate = require_resident(blk.ffn_gate_shexp);
      sh.d_up = require_resident(blk.ffn_up_shexp);
      sh.d_down = require_resident(blk.ffn_down_shexp);
    }
  }

  void init_expert_cache(const Drama3MainSchema& main_schema) {
    const int H = main_cfg_.embedding_length;
    const int exp_ffn = main_cfg_.expert_feed_forward_length;
    const std::size_t L = main_schema.blocks.size();

    layer_experts_.resize(L);
    slot_stride_bytes_ = 0;
    for (std::size_t l = 0; l < L; ++l) {
      const auto& blk = main_schema.blocks[l];
      auto& lay = layer_experts_[l];
      lay.gate_type = blk.ffn_gate_exps->type;
      lay.up_type = blk.ffn_up_exps->type;
      lay.down_type = blk.ffn_down_exps->type;
      lay.gate_host = blk.ffn_gate_exps->data;
      lay.up_host = blk.ffn_up_exps->data;
      lay.down_host = blk.ffn_down_exps->data;
      lay.gate_slice_bytes = compute_tensor_bytes(lay.gate_type, {H, exp_ffn});
      lay.up_slice_bytes = compute_tensor_bytes(lay.up_type, {H, exp_ffn});
      lay.down_slice_bytes = compute_tensor_bytes(lay.down_type, {exp_ffn, H});

      lay.gate_off = 0;
      lay.up_off = align_up_256(lay.gate_slice_bytes);
      lay.down_off = align_up_256(lay.up_off + lay.up_slice_bytes);
      lay.total_bytes = align_up_256(lay.down_off + lay.down_slice_bytes);
      slot_stride_bytes_ = std::max(slot_stride_bytes_, lay.total_bytes);
    }
    if (slot_stride_bytes_ == 0) {
      throw std::runtime_error("drama3 cuda: expert slot size computed as zero");
    }
    allocate_expert_cache_slots();
  }

  void allocate_expert_cache_slots() {
    std::size_t free_vram = 0;
    std::size_t total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));

    const std::size_t headroom =
        (total_vram >= (std::size_t(8u) << 30)) ? k_vram_headroom_bytes : (total_vram / 8u);
    const std::size_t available_vram = (free_vram > headroom) ? (free_vram - headroom) : 0u;
    std::size_t target_budget =
        (cfg_.expert_cache_budget_bytes > 0u)
            ? std::min(cfg_.expert_cache_budget_bytes, available_vram)
            : std::min(k_default_expert_cache_cap_bytes, available_vram);

    const std::size_t min_slots = static_cast<std::size_t>(std::max(1, main_cfg_.expert_used_count));
    const std::size_t total_experts =
        static_cast<std::size_t>(main_cfg_.block_count) *
        static_cast<std::size_t>(main_cfg_.expert_count);

    std::size_t desired_slots = target_budget / slot_stride_bytes_;
    if (cfg_.max_expert_slots_override > 0) {
      desired_slots = std::min(desired_slots, static_cast<std::size_t>(cfg_.max_expert_slots_override));
    }
    desired_slots = std::min(desired_slots, total_experts);
    desired_slots = std::max(desired_slots, min_slots);

    // Gracefully back off on WDDM fragmentation down to min_slots.
    while (desired_slots >= min_slots) {
      if (expert_cache_arena_.try_resize(desired_slots * slot_stride_bytes_)) {
        break;
      }
      if (desired_slots == min_slots) {
        throw std::runtime_error("drama3 cuda: insufficient VRAM for minimum " +
                                 std::to_string(min_slots) + " expert cache slots (" +
                                 std::to_string((min_slots * slot_stride_bytes_) >> 20) + " MiB)");
      }
      desired_slots = std::max(min_slots, desired_slots / 2u);
    }

    num_cache_slots_ = static_cast<int>(desired_slots);
    slots_.assign(static_cast<std::size_t>(num_cache_slots_), CacheSlot{});
    for (int i = 0; i < num_cache_slots_; ++i) {
      slots_[static_cast<std::size_t>(i)].next = (i + 1 < num_cache_slots_) ? (i + 1) : -1;
    }
    free_head_ = 0;
    lru_head_ = -1;
    lru_tail_ = -1;
    key_to_slot_.reserve(static_cast<std::size_t>(num_cache_slots_) * 2u);
    active_slots_.reserve(static_cast<std::size_t>(std::max(8, main_cfg_.expert_used_count)));
  }

  void init_scratch_and_staging() {
    const std::size_t H = static_cast<std::size_t>(main_cfg_.embedding_length);
    const std::size_t exp_ffn = static_cast<std::size_t>(main_cfg_.expert_feed_forward_length);
    const std::size_t sh_ffn = static_cast<std::size_t>(main_cfg_.expert_shared_feed_forward_length);

    max_x_elems_ = std::max(max_x_elems_, std::max(H, std::max(exp_ffn, sh_ffn)));
    max_y_elems_ = std::max(max_y_elems_, std::max(H, std::max(exp_ffn, sh_ffn)));

    Bump m = Bump::measure();
    (void)m.alloc<float>(max_x_elems_);
    (void)m.alloc<float>(max_y_elems_);
    (void)m.alloc<float>(exp_ffn);
    (void)m.alloc<float>(exp_ffn);
    (void)m.alloc<float>(H);
    (void)m.alloc<float>(H);
    (void)m.alloc<float>(sh_ffn);
    (void)m.alloc<float>(sh_ffn);
    (void)m.alloc<float>(H);
    scratch_arena_.resize(m.bytes());

    Bump b = Bump::over(scratch_arena_.data(), scratch_arena_.capacity());
    d_x_ = b.alloc<float>(max_x_elems_);
    d_y_ = b.alloc<float>(max_y_elems_);
    d_exp_gate_ = b.alloc<float>(exp_ffn);
    d_exp_up_ = b.alloc<float>(exp_ffn);
    d_exp_out_ = b.alloc<float>(H);
    d_moe_acc_ = b.alloc<float>(H);
    d_sh_gate_ = b.alloc<float>(sh_ffn);
    d_sh_up_ = b.alloc<float>(sh_ffn);
    d_sh_out_ = b.alloc<float>(H);

    // Pinned I/O staging for vector x and y.
    const std::size_t x_bytes = align_up_256(max_x_elems_ * sizeof(float));
    const std::size_t y_bytes = align_up_256(max_y_elems_ * sizeof(float));
    io_staging_.allocate(x_bytes + y_bytes);
    h_x_ = reinterpret_cast<float*>(io_staging_.data());
    h_y_ = reinterpret_cast<float*>(io_staging_.data() + x_bytes);

    // Pinned expert H2D staging ring (bounded <= 64 MiB, at least 1 slot).
    constexpr std::size_t k_max_staging_bytes = std::size_t(64u) << 20;
    const int desired_ring = std::max(8, main_cfg_.expert_used_count);
    const std::size_t max_ring = std::max<std::size_t>(1u, k_max_staging_bytes / slot_stride_bytes_);
    staging_slots_ = static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(desired_ring), max_ring));
    expert_staging_.allocate(static_cast<std::size_t>(staging_slots_) * slot_stride_bytes_);

    staging_events_.assign(static_cast<std::size_t>(staging_slots_), nullptr);
    for (int i = 0; i < staging_slots_; ++i) {
      CUDA_CHECK(cudaEventCreateWithFlags(&staging_events_[static_cast<std::size_t>(i)],
                                          cudaEventDisableTiming));
    }
  }

  void lru_detach(int slot_idx) noexcept {
    CacheSlot& s = slots_[static_cast<std::size_t>(slot_idx)];
    if (s.prev >= 0) {
      slots_[static_cast<std::size_t>(s.prev)].next = s.next;
    } else if (lru_head_ == slot_idx) {
      lru_head_ = s.next;
    }
    if (s.next >= 0) {
      slots_[static_cast<std::size_t>(s.next)].prev = s.prev;
    } else if (lru_tail_ == slot_idx) {
      lru_tail_ = s.prev;
    }
    s.prev = -1;
    s.next = -1;
  }

  void lru_push_front(int slot_idx) noexcept {
    CacheSlot& s = slots_[static_cast<std::size_t>(slot_idx)];
    s.prev = -1;
    s.next = lru_head_;
    if (lru_head_ >= 0) {
      slots_[static_cast<std::size_t>(lru_head_)].prev = slot_idx;
    } else {
      lru_tail_ = slot_idx;
    }
    lru_head_ = slot_idx;
  }

  int acquire_expert_slot(int layer_idx, int expert_id, int& miss_count,
                          bool record_staging_event) {
    ++stats_.expert_cache_lookups;
    const std::uint64_t key = pack_expert_key(layer_idx, expert_id);
    const auto it = key_to_slot_.find(key);
    if (it != key_to_slot_.end()) {
      ++stats_.expert_cache_hits;
      const int slot_idx = it->second;
      if (lru_head_ != slot_idx) {
        lru_detach(slot_idx);
        lru_push_front(slot_idx);
      }
      ++slots_[static_cast<std::size_t>(slot_idx)].pin_count;
      return slot_idx;
    }

    ++stats_.expert_cache_misses;
    int slot_idx = -1;
    if (free_head_ >= 0) {
      slot_idx = free_head_;
      free_head_ = slots_[static_cast<std::size_t>(slot_idx)].next;
      slots_[static_cast<std::size_t>(slot_idx)].next = -1;
    } else {
      int cand = lru_tail_;
      while (cand >= 0 && slots_[static_cast<std::size_t>(cand)].pin_count > 0) {
        cand = slots_[static_cast<std::size_t>(cand)].prev;
      }
      if (cand < 0) {
        throw std::runtime_error("drama3 cuda: all expert cache slots are pinned");
      }
      slot_idx = cand;
      lru_detach(slot_idx);
      key_to_slot_.erase(slots_[static_cast<std::size_t>(slot_idx)].key);
      ++stats_.expert_cache_evictions;
    }

    const int staging_idx = miss_count % staging_slots_;
    const bool wait_staging_event = (miss_count >= staging_slots_);
    if (wait_staging_event) {
      CUDA_CHECK(cudaEventSynchronize(staging_events_[static_cast<std::size_t>(staging_idx)]));
    }

    const auto& lay = layer_experts_[static_cast<std::size_t>(layer_idx)];
    std::byte* h_stage =
        expert_staging_.data() + static_cast<std::size_t>(staging_idx) * slot_stride_bytes_;
    std::memcpy(h_stage + lay.gate_off,
                lay.gate_host + static_cast<std::size_t>(expert_id) * lay.gate_slice_bytes,
                lay.gate_slice_bytes);
    std::memcpy(h_stage + lay.up_off,
                lay.up_host + static_cast<std::size_t>(expert_id) * lay.up_slice_bytes,
                lay.up_slice_bytes);
    std::memcpy(h_stage + lay.down_off,
                lay.down_host + static_cast<std::size_t>(expert_id) * lay.down_slice_bytes,
                lay.down_slice_bytes);

    std::byte* d_slot =
        expert_cache_arena_.at(static_cast<std::size_t>(slot_idx) * slot_stride_bytes_);
    CUDA_CHECK(cudaMemcpyAsync(d_slot, h_stage, lay.total_bytes, cudaMemcpyHostToDevice, stream_));
    if (record_staging_event) {
      CUDA_CHECK(cudaEventRecord(staging_events_[static_cast<std::size_t>(staging_idx)], stream_));
    }
    ++miss_count;
    stats_.expert_h2d_bytes += lay.total_bytes;

    CacheSlot& slot = slots_[static_cast<std::size_t>(slot_idx)];
    slot.key = key;
    slot.occupied = true;
    slot.pin_count = 1;
    lru_push_front(slot_idx);
    key_to_slot_.emplace(key, slot_idx);
    return slot_idx;
  }

  Drama3MainConfig main_cfg_{};
  Drama3CudaConfig cfg_{};
  cudaStream_t stream_ = nullptr;

  DeviceBuffer resident_arena_;
  std::unordered_map<const TensorDesc*, const std::byte*> resident_ptrs_;
  std::vector<LayerSharedPtrs> layer_shared_;
  VocoderGpuPlan vocoder_plan_{};
  DeviceBuffer vocoder_scratch_arena_;

  std::vector<LayerExpertLayout> layer_experts_;
  std::size_t slot_stride_bytes_ = 0;
  int num_cache_slots_ = 0;
  DeviceBuffer expert_cache_arena_;
  std::vector<CacheSlot> slots_;
  std::unordered_map<std::uint64_t, int> key_to_slot_;
  int free_head_ = -1;
  int lru_head_ = -1;
  int lru_tail_ = -1;
  std::vector<int> active_slots_;

  std::size_t max_x_elems_ = 0;
  std::size_t max_y_elems_ = 0;
  DeviceBuffer scratch_arena_;
  float* d_x_ = nullptr;
  float* d_y_ = nullptr;
  float* d_exp_gate_ = nullptr;
  float* d_exp_up_ = nullptr;
  float* d_exp_out_ = nullptr;
  float* d_moe_acc_ = nullptr;
  float* d_sh_gate_ = nullptr;
  float* d_sh_up_ = nullptr;
  float* d_sh_out_ = nullptr;

  StagingBuffer io_staging_;
  float* h_x_ = nullptr;
  float* h_y_ = nullptr;

  int staging_slots_ = 1;
  StagingBuffer expert_staging_;
  std::vector<cudaEvent_t> staging_events_;

  Drama3BackendStats stats_{};
};

}  // namespace

bool drama3_cuda_compiled() noexcept { return true; }

bool drama3_cuda_available() noexcept {
  int count = 0;
  const cudaError_t err = cudaGetDeviceCount(&count);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return count > 0;
}

std::unique_ptr<Drama3Backend> create_drama3_cuda_backend(const Drama3MainSchema& main_schema,
                                                          const Drama3MmprojSchema& mmproj_schema,
                                                          const Drama3CudaConfig& cfg) {
  return std::make_unique<Drama3CudaBackend>(main_schema, mmproj_schema, cfg);
}

void drama3_cuda_matvec_host_test(TensorType type, const std::byte* host_weights,
                                  std::size_t weight_bytes, const float* host_x, float* host_y,
                                  int rows, int cols) {
  if (!host_weights || !host_x || !host_y || rows <= 0 || cols <= 0 || weight_bytes == 0) {
    throw std::invalid_argument("drama3 cuda: invalid arguments to drama3_cuda_matvec_host_test");
  }
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  struct StreamGuard {
    cudaStream_t s;
    ~StreamGuard() noexcept {
      if (s) {
        h3::gpu::drain_teardown(s);
        cudaStreamDestroy(s);
      }
    }
  } guard{stream};

  DeviceBuffer buf;
  const std::size_t w_off = 0;
  const std::size_t x_off = align_up_256(weight_bytes);
  const std::size_t y_off = align_up_256(x_off + static_cast<std::size_t>(cols) * sizeof(float));
  const std::size_t total = align_up_256(y_off + static_cast<std::size_t>(rows) * sizeof(float));
  buf.resize(total);

  std::byte* d_w = buf.at(w_off);
  float* d_x = reinterpret_cast<float*>(buf.at(x_off));
  float* d_y = reinterpret_cast<float*>(buf.at(y_off));

  CUDA_CHECK(cudaMemcpyAsync(d_w, host_weights, weight_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_x, host_x, static_cast<std::size_t>(cols) * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  launch_matvec_device(type, d_w, d_x, d_y, rows, cols, stream);
  CUDA_CHECK(cudaMemcpyAsync(host_y, d_y, static_cast<std::size_t>(rows) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  h3::gpu::sync_download(stream);
}

}  // namespace h3::drama3

#endif  // H3_HAS_CUDA || TELA_HAS_CUDA || __CUDACC__
