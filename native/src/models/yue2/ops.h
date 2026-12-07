#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace h3::yue2::ops {

// Sinusoidal timestep embedding [cos(args), sin(args)] -> BF16
void yue2_timestep_sinusoid_bf16(float t_shifted, __nv_bfloat16* out_bf16, int freq_dim, cudaStream_t stream);

// Build [t_lat + 2, lat_dim] padded NAR state with zero rows at 0 and t_lat + 1.
void yue2_pad_latent_bf16(const __nv_bfloat16* state_bf16, __nv_bfloat16* x_nar_bf16,
                          int t_lat, int lat_dim, cudaStream_t stream);

// Add vae2llm bias + time_emb[H] + pos_emb[min(row, max_lat-1), H] inplace into x[nar_len, H].
void yue2_add_bias_time_pos_bf16(__nv_bfloat16* x, const __nv_bfloat16* bias_h,
                                 const __nv_bfloat16* time_emb_h, const __nv_bfloat16* pos_emb,
                                 int nar_len, int hidden, int max_latent_frames, cudaStream_t stream);

// dst[i] = __float2bfloat16(base[i] - scale * vel[i]) in BF16 matching PyTorch BF16 Euler update.
void yue2_euler_sub_bf16(__nv_bfloat16* dst, const __nv_bfloat16* base, const __nv_bfloat16* vel,
                         float scale, std::size_t n, cudaStream_t stream);

// BF16 CFG combine on device: uncond + cfg_scale * (cond - uncond).
void yue2_cfg_combine_f32(const float* cond, const float* uncond, float cfg_scale,
                          bool bf16_round, float* out, std::size_t n, cudaStream_t stream);

}  // namespace h3::yue2::ops
