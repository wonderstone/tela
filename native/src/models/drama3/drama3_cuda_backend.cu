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

inline unsigned int grid_for_elems(int n, int threads = 256) {
  const std::size_t blocks =
      (static_cast<std::size_t>(n) + static_cast<std::size_t>(threads) - 1u) /
      static_cast<std::size_t>(threads);
  if (blocks > 0x7FFFFFFFu) {
    throw std::overflow_error("drama3 cuda: gridDim.x exceeds CUDA launch limit");
  }
  return static_cast<unsigned int>(blocks);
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
    size_ = 0;
    pinned_ = false;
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
        size_ = bytes;
        pinned_ = true;
        return;
      }
      (void)cudaGetLastError();
    }
    pageable_.resize(bytes);
    size_ = bytes;
    pinned_ = false;
    std::fprintf(stderr,
                 "[tela:perf] event=drama3_staging_pageable bytes=%zu reason=host_pin_unavailable\n",
                 bytes);
  }

  std::byte* data() noexcept { return pinned_ ? pinned_ptr_ : pageable_.data(); }
  const std::byte* data() const noexcept { return pinned_ ? pinned_ptr_ : pageable_.data(); }
  std::size_t size() const noexcept { return size_; }
  bool is_pinned() const noexcept { return pinned_; }

 private:
  std::byte* pinned_ptr_ = nullptr;
  std::vector<std::byte> pageable_;
  std::size_t size_ = 0;
  bool pinned_ = false;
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
    return s;
  }

  void matvec_desc(const TensorDesc& desc, const float* x, float* y) override {
    if (desc.shape.size() != 2u) {
      throw std::invalid_argument("drama3 cuda: matvec_desc requires 2D tensor '" + desc.name + "'");
    }
    const int rows = static_cast<int>(desc.shape[0]);
    const int cols = static_cast<int>(desc.shape[1]);
    const std::byte* d_w = require_resident(&desc);
    run_single_matvec(desc.type, d_w, x, y, rows, cols);
  }

  void matvec_desc_row_range(const TensorDesc& desc, int row_start, int num_rows, const float* x,
                             float* y) override {
    if (desc.shape.size() != 2u) {
      throw std::invalid_argument("drama3 cuda: matvec_desc_row_range requires 2D tensor '" +
                                  desc.name + "'");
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

 private:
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
    scratch_arena_.release();
    expert_cache_arena_.release();
    resident_arena_.release();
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
    std::vector<const TensorDesc*> list;
    list.reserve(main_schema.blocks.size() * 10u + mmproj_schema.code_blocks.size() * 10u +
                 mmproj_schema.wav_tfm_blocks.size() * 8u + mmproj_schema.wav_up_blocks.size() * 2u +
                 4u);
    std::unordered_map<const TensorDesc*, bool> seen;
    seen.reserve(list.capacity() * 2u);

    auto add = [&](const TensorDesc* t) {
      if (!t || !t->data || t->size_bytes == 0) return;
      if (!seen.emplace(t, true).second) return;
      list.push_back(t);
      if (t->shape.size() == 2u) {
        max_y_elems_ = std::max(max_y_elems_, static_cast<std::size_t>(t->shape[0]));
        max_x_elems_ = std::max(max_x_elems_, static_cast<std::size_t>(t->shape[1]));
      } else if (t->shape.size() == 3u) {
        max_y_elems_ = std::max(max_y_elems_, static_cast<std::size_t>(t->shape[1]));
        max_x_elems_ = std::max(max_x_elems_, static_cast<std::size_t>(t->shape[2]));
      }
    };

    // Main backbone non-expert weights (token_embd stays on host mmap; *_exps go through LRU cache).
    add(main_schema.output);
    for (const auto& blk : main_schema.blocks) {
      if (blk.is_full_attention) {
        add(blk.attn_q);
        add(blk.attn_k);
        add(blk.attn_v);
        add(blk.attn_output);
      } else {
        add(blk.attn_qkv);
        add(blk.attn_gate);
        add(blk.ssm_alpha);
        add(blk.ssm_beta);
        add(blk.ssm_out);
      }
      add(blk.ffn_gate_inp);
      add(blk.ffn_gate_shexp);
      add(blk.ffn_up_shexp);
      add(blk.ffn_down_shexp);
    }

    // mmproj code-tower + pre-DAC transformer + ConvNeXt PW weights.
    add(mmproj_schema.code_head);
    for (const auto& cb : mmproj_schema.code_blocks) {
      add(cb.eh_proj);
      add(cb.attn_q);
      add(cb.attn_k);
      add(cb.attn_v);
      add(cb.attn_out);
      add(cb.attn_gate);
      add(cb.ffn_gate);
      add(cb.ffn_up);
      add(cb.ffn_down);
    }
    for (const auto& tb : mmproj_schema.wav_tfm_blocks) {
      add(tb.attn_q);
      add(tb.attn_k);
      add(tb.attn_v);
      add(tb.attn_out);
      add(tb.ffn_gate);
      add(tb.ffn_up);
      add(tb.ffn_down);
    }
    for (const auto& ub : mmproj_schema.wav_up_blocks) {
      add(ub.pw1_weight);
      add(ub.pw2_weight);
    }

    std::size_t total_bytes = 0;
    std::vector<std::size_t> offsets(list.size(), 0);
    for (std::size_t i = 0; i < list.size(); ++i) {
      total_bytes = align_up_256(total_bytes);
      offsets[i] = total_bytes;
      total_bytes += list[i]->size_bytes;
    }
    total_bytes = align_up_256(total_bytes);

    resident_arena_.resize(total_bytes);
    resident_ptrs_.reserve(list.size() * 2u);
    for (std::size_t i = 0; i < list.size(); ++i) {
      std::byte* dst = resident_arena_.at(offsets[i]);
      CUDA_CHECK(cudaMemcpyAsync(dst, list[i]->data, list[i]->size_bytes, cudaMemcpyHostToDevice,
                                 stream_));
      resident_ptrs_.emplace(list[i], dst);
    }
    h3::gpu::sync_setup(stream_);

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
