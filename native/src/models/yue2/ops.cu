#include "models/yue2/ops.h"

#include "core/check.h"

#include <cmath>
#include <cstdint>

namespace h3::yue2::ops {
namespace {

int blocks_for(std::size_t n, int threads = 256) {
  return static_cast<int>((n + threads - 1) / threads);
}

__global__ void timestep_sinusoid_kernel(float t_shifted, __nv_bfloat16* __restrict__ out, int half) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= half) return;
  const float freq = expf(-9.210340371976184f * float(i) / float(half));  // -log(10000) * i / half
  const float ang = t_shifted * freq;
  out[i] = __float2bfloat16_rn(cosf(ang));
  out[half + i] = __float2bfloat16_rn(sinf(ang));
}

__global__ void pad_latent_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                       int t_lat, int lat_dim) {
  const std::size_t total = std::size_t(t_lat + 2) * lat_dim;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / lat_dim);
  const int c = static_cast<int>(idx % lat_dim);
  if (r == 0 || r == t_lat + 1) {
    dst[idx] = __float2bfloat16_rn(0.0f);
  } else {
    dst[idx] = src[std::size_t(r - 1) * lat_dim + c];
  }
}

__global__ void add_bias_time_pos_kernel(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ bias_h,
                                         const __nv_bfloat16* __restrict__ time_h,
                                         const __nv_bfloat16* __restrict__ pos_emb,
                                         int nar_len, int hidden, int max_lat) {
  const std::size_t total = std::size_t(nar_len) * hidden;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / hidden);
  const int c = static_cast<int>(idx % hidden);
  const int pos_r = (r < max_lat) ? r : (max_lat - 1);
  // Match PyTorch: x = vae2llm(x_nar) -> x + time_emb -> x + pos_emb (each step rounded to BF16)
  const float x0 = __bfloat162float(x[idx]) + (bias_h ? __bfloat162float(bias_h[c]) : 0.0f);
  const __nv_bfloat16 xb = __float2bfloat16_rn(x0);
  const __nv_bfloat16 xt = __float2bfloat16_rn(__bfloat162float(xb) + __bfloat162float(time_h[c]));
  const __nv_bfloat16 xp = __float2bfloat16_rn(__bfloat162float(xt) +
                                               __bfloat162float(pos_emb[std::size_t(pos_r) * hidden + c]));
  x[idx] = xp;
}

__global__ void euler_sub_bf16_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ base,
                                      const __nv_bfloat16* __restrict__ vel, float scale, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  const __nv_bfloat16 sv = __float2bfloat16_rn(__bfloat162float(vel[idx]) * scale);
  dst[idx] = __float2bfloat16_rn(__bfloat162float(base[idx]) - __bfloat162float(sv));
}

__global__ void cfg_combine_f32_kernel(const float* __restrict__ cond, const float* __restrict__ uncond,
                                       float cfg_scale, bool bf16_round, float* __restrict__ out, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  if (bf16_round) {
    const __nv_bfloat16 c = __float2bfloat16_rn(cond[idx]);
    const __nv_bfloat16 u = __float2bfloat16_rn(uncond[idx]);
    const __nv_bfloat16 diff = __float2bfloat16_rn(__bfloat162float(c) - __bfloat162float(u));
    const __nv_bfloat16 scaled = __float2bfloat16_rn(__bfloat162float(diff) * __bfloat162float(__float2bfloat16_rn(cfg_scale)));
    out[idx] = __bfloat162float(__float2bfloat16_rn(__bfloat162float(u) + __bfloat162float(scaled)));
  } else {
    out[idx] = uncond[idx] + cfg_scale * (cond[idx] - uncond[idx]);
  }
}

}  // namespace

void yue2_timestep_sinusoid_bf16(float t_shifted, __nv_bfloat16* out_bf16, int freq_dim, cudaStream_t stream) {
  const int half = freq_dim / 2;
  timestep_sinusoid_kernel<<<blocks_for(half), 256, 0, stream>>>(t_shifted, out_bf16, half);
  CUDA_CHECK(cudaGetLastError());
}

void yue2_pad_latent_bf16(const __nv_bfloat16* state_bf16, __nv_bfloat16* x_nar_bf16,
                          int t_lat, int lat_dim, cudaStream_t stream) {
  const std::size_t total = std::size_t(t_lat + 2) * lat_dim;
  pad_latent_bf16_kernel<<<blocks_for(total), 256, 0, stream>>>(state_bf16, x_nar_bf16, t_lat, lat_dim);
  CUDA_CHECK(cudaGetLastError());
}

void yue2_add_bias_time_pos_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias_h,
                                 const __nv_bfloat16* time_emb_h, const __nv_bfloat16* pos_emb,
                                 int nar_len, int hidden, int max_latent_frames, cudaStream_t stream) {
  const std::size_t total = std::size_t(nar_len) * hidden;
  add_bias_time_pos_kernel<<<blocks_for(total), 256, 0, stream>>>(
      x, bias_h, time_emb_h, pos_emb, nar_len, hidden, max_latent_frames);
  CUDA_CHECK(cudaGetLastError());
}

void yue2_euler_sub_bf16(__nv_bfloat16* dst, const __nv_bfloat16* base, const __nv_bfloat16* vel,
                         float scale, std::size_t n, cudaStream_t stream) {
  euler_sub_bf16_kernel<<<blocks_for(n), 256, 0, stream>>>(dst, base, vel, scale, n);
  CUDA_CHECK(cudaGetLastError());
}

void yue2_cfg_combine_f32(const float* cond, const float* uncond, float cfg_scale,
                          bool bf16_round, float* out, std::size_t n, cudaStream_t stream) {
  cfg_combine_f32_kernel<<<blocks_for(n), 256, 0, stream>>>(cond, uncond, cfg_scale, bf16_round, out, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::yue2::ops
