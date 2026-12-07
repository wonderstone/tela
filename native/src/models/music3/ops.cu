#include "models/music3/ops.h"

#include "core/check.h"
#include "core/math.h"

#include <cmath>
#include <stdexcept>

namespace h3::music3::ops {
namespace {

__global__ void f16_to_bf16_k(const __half* src, __nv_bfloat16* dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(__half2float(src[i]));
}

__global__ void f16_to_f32_k(const __half* src, float* dst, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void ar_embed_frame_sum_k(const __nv_bfloat16* c0_table, int c0_row,
                                       const __nv_bfloat16* extra_table, const std::int32_t* extra_codes_7,
                                       int audio_vocab, float scale, int hidden, __nv_bfloat16* out_b2) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hidden) return;
  float sum = __bfloat162float(c0_table[std::size_t(c0_row) * hidden + c]);
#pragma unroll
  for (int j = 0; j < 7; ++j) {
    const int row = j * audio_vocab + extra_codes_7[j];
    sum += __bfloat162float(extra_table[std::size_t(row) * hidden + c]);
  }
  const __nv_bfloat16 v = __float2bfloat16_rn(sum * scale);
  out_b2[c] = v;
  out_b2[hidden + c] = v;
}

__global__ void depth_add_pos_k(const __nv_bfloat16* pos_table, int seq_len, int batch, int hidden,
                                  __nv_bfloat16* hidden_bf16) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  const int b = blockIdx.z;
  if (col >= hidden || t >= seq_len || b >= batch) return;
  const std::size_t idx = (std::size_t(b) * seq_len + t) * hidden + col;
  const float v = __bfloat162float(hidden_bf16[idx]) + __bfloat162float(pos_table[std::size_t(t) * hidden + col]);
  hidden_bf16[idx] = __float2bfloat16_rn(v);
}

// One block per (q_t, head, batch) with 256 threads handling head_dim = 256.
__global__ void depth_causal_mha_d256_k(const __nv_bfloat16* qkv, int seq_len, int heads, int head_dim,
                                          __nv_bfloat16* out) {
  const int q_t = blockIdx.x;
  const int h = blockIdx.y;
  const int b = blockIdx.z;
  const int tid = threadIdx.x;
  if (q_t >= seq_len || h >= heads || tid >= head_dim) return;

  const int total_h = heads * head_dim;
  const std::size_t row_stride = std::size_t(3) * total_h;
  const std::size_t base_q = (std::size_t(b) * seq_len + q_t) * row_stride + std::size_t(h) * head_dim;
  const float qv = __bfloat162float(qkv[base_q + tid]);
  const float scale = rsqrtf(static_cast<float>(head_dim));

  __shared__ float warp_sums[8];
  __shared__ float scores[32];  // max_position_embeddings = 16

  const int warp = tid >> 5;
  const int lane = tid & 31;

  for (int s = 0; s <= q_t; ++s) {
    const std::size_t base_k =
        (std::size_t(b) * seq_len + s) * row_stride + std::size_t(total_h) + std::size_t(h) * head_dim;
    float p = qv * __bfloat162float(qkv[base_k + tid]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
    if (lane == 0) warp_sums[warp] = p;
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
      for (int w = 0; w < 8; ++w) tot += warp_sums[w];
      scores[s] = tot * scale;
    }
    __syncthreads();
  }

  if (tid == 0) {
    float mx = -1e30f;
    for (int s = 0; s <= q_t; ++s) mx = fmaxf(mx, scores[s]);
    float den = 0.f;
    for (int s = 0; s <= q_t; ++s) {
      scores[s] = expf(scores[s] - mx);
      den += scores[s];
    }
    const float inv_den = 1.f / fmaxf(den, 1e-12f);
    for (int s = 0; s <= q_t; ++s) scores[s] *= inv_den;
  }
  __syncthreads();

  float acc = 0.f;
  for (int s = 0; s <= q_t; ++s) {
    const std::size_t base_v =
        (std::size_t(b) * seq_len + s) * row_stride + std::size_t(2) * total_h + std::size_t(h) * head_dim;
    acc += scores[s] * __bfloat162float(qkv[base_v + tid]);
  }
  out[((std::size_t(b) * seq_len + q_t) * heads + h) * head_dim + tid] = __float2bfloat16_rn(acc);
}

__global__ void cond_mix_layers_planar_f32_k(const __nv_bfloat16* frame_hiddens, const float* w,
                                             float scale, int frames, int num_layers, int hidden,
                                             float* out_planar) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= hidden || t >= frames) return;
  const __nv_bfloat16* row = frame_hiddens + std::size_t(t) * num_layers * hidden;
  float acc = 0.f;
  for (int l = 0; l < num_layers; ++l) {
    acc += w[l] * __bfloat162float(row[std::size_t(l) * hidden + c]);
  }
  out_planar[std::size_t(c) * frames + t] = acc * scale;
}

__global__ void cond_nearest_resample_to_row_bf16_k(const float* src_planar, int channels, int in_len, int out_len,
                                                    __nv_bfloat16* out_row) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  if (c >= channels || t >= out_len) return;
  const int src_t = min(in_len - 1, static_cast<int>((std::int64_t(t) * in_len) / out_len));
  out_row[std::size_t(t) * channels + c] = __float2bfloat16_rn(src_planar[std::size_t(c) * in_len + src_t]);
}

__global__ void dit_build_rope_table_partial_k(float2* out_cos_sin, int seq_len, int batch,
                                               const float* inv_freq, int rot_pairs) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (j >= rot_pairs || r >= seq_len * batch) return;
  const int pos = r % seq_len;
  const float angle = static_cast<float>(pos) * inv_freq[j];
  out_cos_sin[std::size_t(r) * rot_pairs + j] = make_float2(cosf(angle), sinf(angle));
}

__global__ void dit_concat_latent_cond_k(const float* lat_ch_major, const __nv_bfloat16* cond_row_major,
                                         int channels, int seq_len, int cond_dim, bool zero_cond,
                                         __nv_bfloat16* out_row_major) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  const int total_c = 2 * channels + cond_dim;
  if (c >= total_c || t >= seq_len) return;
  __nv_bfloat16 val = __float2bfloat16_rn(0.f);
  if (c < channels) {
    val = __float2bfloat16_rn(lat_ch_major[std::size_t(c) * seq_len + t]);
  } else if (c >= 2 * channels && !zero_cond) {
    val = cond_row_major[std::size_t(t) * cond_dim + (c - 2 * channels)];
  }
  out_row_major[std::size_t(t) * total_c + c] = val;
}

__global__ void dit_fourier_features_k(float t_scalar, const __nv_bfloat16* weight, int half_dim,
                                       __nv_bfloat16* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= half_dim) return;
  constexpr float kTwoPi = 6.28318530717958647692f;
  const float angle = kTwoPi * t_scalar * __bfloat162float(weight[i]);
  out[i] = __float2bfloat16_rn(cosf(angle));
  out[half_dim + i] = __float2bfloat16_rn(sinf(angle));
}

__global__ void dit_silu_bias_inplace_k(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int dim,
                                        bool apply_silu) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= dim || row >= rows) return;
  float v = __bfloat162float(x[std::size_t(row) * dim + col]);
  if (bias) v += __bfloat162float(bias[col]);
  if (apply_silu) v = v / (1.f + expf(-v));
  x[std::size_t(row) * dim + col] = __float2bfloat16_rn(v);
}

__global__ void dit_prepend_temb_k(const __nv_bfloat16* temb, const __nv_bfloat16* proj_in, int batch,
                                   int seq_len, int hidden, __nv_bfloat16* out_seq_plus1) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  const int b = blockIdx.z;
  if (col >= hidden || t > seq_len || b >= batch) return;
  const std::size_t dst_idx = (std::size_t(b) * (seq_len + 1) + t) * hidden + col;
  if (t == 0) {
    out_seq_plus1[dst_idx] = temb[col];
  } else {
    out_seq_plus1[dst_idx] = proj_in[(std::size_t(b) * seq_len + (t - 1)) * hidden + col];
  }
}

__global__ void dit_strip_first_token_k(const __nv_bfloat16* hidden_seq_plus1, int batch, int seq_len,
                                        int hidden, __nv_bfloat16* out_seq) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = blockIdx.y;
  const int b = blockIdx.z;
  if (col >= hidden || t >= seq_len || b >= batch) return;
  out_seq[(std::size_t(b) * seq_len + t) * hidden + col] =
      hidden_seq_plus1[(std::size_t(b) * (seq_len + 1) + (t + 1)) * hidden + col];
}

// 1 block per row, 256 threads
__global__ void dit_layernorm_bf16_k(const __nv_bfloat16* x, const __nv_bfloat16* gamma,
                                     const __nv_bfloat16* beta, __nv_bfloat16* out,
                                     int rows, int dim, float eps) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const __nv_bfloat16* r_in = x + std::size_t(row) * dim;
  __nv_bfloat16* r_out = out + std::size_t(row) * dim;

  float s1 = 0.f, s2 = 0.f;
  for (int c = tid; c < dim; c += blockDim.x) {
    const float v = __bfloat162float(r_in[c]);
    s1 += v;
    s2 += v * v;
  }
  __shared__ float sm1[8], sm2[8];
  const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    s1 += __shfl_xor_sync(0xffffffffu, s1, off);
    s2 += __shfl_xor_sync(0xffffffffu, s2, off);
  }
  if (lane == 0) {
    sm1[warp] = s1;
    sm2[warp] = s2;
  }
  __syncthreads();
  __shared__ float sh_mean, sh_inv;
  if (tid == 0) {
    float t1 = 0.f, t2 = 0.f;
    for (int w = 0; w < 8; ++w) {
      t1 += sm1[w];
      t2 += sm2[w];
    }
    const float mean = t1 / static_cast<float>(dim);
    const float var = fmaxf(0.f, t2 / static_cast<float>(dim) - mean * mean);
    sh_mean = mean;
    sh_inv = rsqrtf(var + eps);
  }
  __syncthreads();
  const float mean = sh_mean, inv = sh_inv;
  for (int c = tid; c < dim; c += blockDim.x) {
    const float v = (__bfloat162float(r_in[c]) - mean) * inv * __bfloat162float(gamma[c]) + __bfloat162float(beta[c]);
    r_out[c] = __float2bfloat16_rn(v);
  }
}

__global__ void dit_glu_silu_second_k(const __nv_bfloat16* val_gate, __nv_bfloat16* out,
                                      int rows, int ffn_dim) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y;
  if (col >= ffn_dim || row >= rows) return;
  const __nv_bfloat16* r = val_gate + std::size_t(row) * (2 * ffn_dim);
  const float val = __bfloat162float(r[col]);
  const float g = __bfloat162float(r[ffn_dim + col]);
  const float silu_g = g / (1.f + expf(-g));
  out[std::size_t(row) * ffn_dim + col] = __float2bfloat16_rn(val * silu_g);
}

__global__ void dit_add_residual_to_bf16_k(__nv_bfloat16* dst, const __nv_bfloat16* src, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}

__global__ void dit_cfg_euler_step_k(float* lat_ch_major, const __nv_bfloat16* v_cond_row_major,
                                     const __nv_bfloat16* v_uncond_row_major, float cfg_scale, float dt,
                                     int channels, int seq_len) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = blockIdx.y;
  if (t >= seq_len || c >= channels) return;
  const std::size_t row_idx = std::size_t(t) * channels + c;
  const float vc = __bfloat162float(v_cond_row_major[row_idx]);
  const float vel = v_uncond_row_major
                        ? (__bfloat162float(v_uncond_row_major[row_idx]) +
                           cfg_scale * (vc - __bfloat162float(v_uncond_row_major[row_idx])))
                        : vc;
  lat_ch_major[std::size_t(c) * seq_len + t] += dt * vel;
}

__global__ void dit_blend_overlap_k(float* lat_ch_major, const float* noise_prompt_ch_major,
                                      const float* prev_lat_ch_major, float t_val,
                                      int channels, int total_len, int overlap) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = blockIdx.y;
  if (t >= overlap || c >= channels) return;
  const float np = noise_prompt_ch_major[std::size_t(c) * overlap + t];
  const float pl = prev_lat_ch_major[std::size_t(c) * overlap + t];
  lat_ch_major[std::size_t(c) * total_len + t] = (1.f - (1.f - 1e-6f) * t_val) * np + t_val * pl;
}

__global__ void dav_tanh_k(float* x, std::size_t n) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) x[i] = tanhf(x[i]);
}

}  // namespace

void f16_to_bf16(const __half* src, __nv_bfloat16* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f16_to_bf16_k<<<static_cast<unsigned>(div_up(n, std::size_t(256))), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void f16_to_f32(const __half* src, float* dst, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  f16_to_f32_k<<<static_cast<unsigned>(div_up(n, std::size_t(256))), 256, 0, stream>>>(src, dst, n);
  CUDA_CHECK(cudaGetLastError());
}

void ar_embed_frame_sum(const __nv_bfloat16* c0_table, int c0_offset, const __nv_bfloat16* extra_table,
                        int c0, const std::int32_t* extra_codes_7, int audio_vocab, float scale,
                        int hidden, __nv_bfloat16* out_bf16_b2, cudaStream_t stream) {
  ar_embed_frame_sum_k<<<div_up(hidden, 256), 256, 0, stream>>>(
      c0_table, c0 + c0_offset, extra_table, extra_codes_7, audio_vocab, scale, hidden, out_bf16_b2);
  CUDA_CHECK(cudaGetLastError());
}

void depth_add_pos(const __nv_bfloat16* pos_table, int seq_len, int batch, int hidden,
                   __nv_bfloat16* hidden_bf16, cudaStream_t stream) {
  if (seq_len <= 0 || batch <= 0) return;
  const dim3 grid(div_up(hidden, 256), seq_len, batch);
  depth_add_pos_k<<<grid, 256, 0, stream>>>(pos_table, seq_len, batch, hidden, hidden_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void depth_causal_mha_d256(const __nv_bfloat16* qkv, int batch, int seq_len, int heads, int head_dim,
                           __nv_bfloat16* out, cudaStream_t stream) {
  if (seq_len <= 0 || seq_len > 32) throw std::invalid_argument("music3 depth_causal_mha: seq_len out of range 1..32");
  if (head_dim != 256) throw std::invalid_argument("music3 depth_causal_mha: expected head_dim=256");
  const dim3 grid(seq_len, heads, batch);
  depth_causal_mha_d256_k<<<grid, 256, 0, stream>>>(qkv, seq_len, heads, head_dim, out);
  CUDA_CHECK(cudaGetLastError());
}

void cond_mix_layers_planar_f32(const __nv_bfloat16* frame_hiddens_bf16, const float* d_layer_weights_8,
                                 float layer_scale, int frames, int num_layers, int hidden,
                                 float* out_planar_f32, cudaStream_t stream) {
  if (frames <= 0) return;
  const dim3 grid(div_up(hidden, 256), frames);
  cond_mix_layers_planar_f32_k<<<grid, 256, 0, stream>>>(
      frame_hiddens_bf16, d_layer_weights_8, layer_scale, frames, num_layers, hidden, out_planar_f32);
  CUDA_CHECK(cudaGetLastError());
}

void cond_nearest_resample_to_row_bf16(const float* src_planar_f32, int channels, int in_len, int out_len,
                                       __nv_bfloat16* out_row_bf16, cudaStream_t stream) {
  if (in_len <= 0 || out_len <= 0) return;
  const dim3 grid(div_up(channels, 256), out_len);
  cond_nearest_resample_to_row_bf16_k<<<grid, 256, 0, stream>>>(
      src_planar_f32, channels, in_len, out_len, out_row_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void dit_build_rope_table_partial(float2* out_cos_sin, int seq_len, int batch, const float* d_inv_freq,
                                  int rot_pairs, cudaStream_t stream) {
  if (seq_len <= 0 || batch <= 0) return;
  const dim3 grid(div_up(rot_pairs, 32), seq_len * batch);
  dit_build_rope_table_partial_k<<<grid, 32, 0, stream>>>(out_cos_sin, seq_len, batch, d_inv_freq, rot_pairs);
  CUDA_CHECK(cudaGetLastError());
}

void dit_concat_latent_cond(const float* lat_ch_major, const __nv_bfloat16* cond_row_major,
                            int channels, int seq_len, int cond_dim, bool zero_cond,
                            __nv_bfloat16* out_row_major, cudaStream_t stream) {
  if (seq_len <= 0) return;
  const int total_c = 2 * channels + cond_dim;
  const dim3 grid(div_up(total_c, 256), seq_len);
  dit_concat_latent_cond_k<<<grid, 256, 0, stream>>>(
      lat_ch_major, cond_row_major, channels, seq_len, cond_dim, zero_cond, out_row_major);
  CUDA_CHECK(cudaGetLastError());
}

void dit_fourier_features(float t_scalar, const __nv_bfloat16* d_weight_half_by_1, int half_dim,
                          __nv_bfloat16* out_bf16, cudaStream_t stream) {
  dit_fourier_features_k<<<div_up(half_dim, 128), 128, 0, stream>>>(t_scalar, d_weight_half_by_1, half_dim, out_bf16);
  CUDA_CHECK(cudaGetLastError());
}

void dit_silu_bias_inplace(__nv_bfloat16* x, const __nv_bfloat16* bias_opt, int rows, int dim,
                           bool apply_silu, cudaStream_t stream) {
  if (rows <= 0 || dim <= 0) return;
  const dim3 grid(div_up(dim, 256), rows);
  dit_silu_bias_inplace_k<<<grid, 256, 0, stream>>>(x, bias_opt, rows, dim, apply_silu);
  CUDA_CHECK(cudaGetLastError());
}

void dit_prepend_temb(const __nv_bfloat16* temb, const __nv_bfloat16* proj_in, int batch, int seq_len,
                      int hidden, __nv_bfloat16* out_seq_plus1, cudaStream_t stream) {
  const dim3 grid(div_up(hidden, 256), seq_len + 1, batch);
  dit_prepend_temb_k<<<grid, 256, 0, stream>>>(temb, proj_in, batch, seq_len, hidden, out_seq_plus1);
  CUDA_CHECK(cudaGetLastError());
}

void dit_strip_first_token(const __nv_bfloat16* hidden_seq_plus1, int batch, int seq_len, int hidden,
                           __nv_bfloat16* out_seq, cudaStream_t stream) {
  if (seq_len <= 0) return;
  const dim3 grid(div_up(hidden, 256), seq_len, batch);
  dit_strip_first_token_k<<<grid, 256, 0, stream>>>(hidden_seq_plus1, batch, seq_len, hidden, out_seq);
  CUDA_CHECK(cudaGetLastError());
}

void dit_layernorm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* gamma, const __nv_bfloat16* beta,
                        __nv_bfloat16* out, int rows, int dim, float eps, cudaStream_t stream) {
  if (rows <= 0) return;
  dit_layernorm_bf16_k<<<rows, 256, 0, stream>>>(x, gamma, beta, out, rows, dim, eps);
  CUDA_CHECK(cudaGetLastError());
}

void dit_glu_silu_second(const __nv_bfloat16* val_gate, __nv_bfloat16* out, int rows, int ffn_dim,
                         cudaStream_t stream) {
  if (rows <= 0) return;
  const dim3 grid(div_up(ffn_dim, 256), rows);
  dit_glu_silu_second_k<<<grid, 256, 0, stream>>>(val_gate, out, rows, ffn_dim);
  CUDA_CHECK(cudaGetLastError());
}

void dit_add_residual_to_bf16(__nv_bfloat16* dst_row, const __nv_bfloat16* src_row, int rows, int dim,
                              cudaStream_t stream) {
  const std::size_t n = std::size_t(rows) * dim;
  if (n == 0) return;
  dit_add_residual_to_bf16_k<<<static_cast<unsigned>(div_up(n, std::size_t(256))), 256, 0, stream>>>(
      dst_row, src_row, n);
  CUDA_CHECK(cudaGetLastError());
}

void dit_cfg_euler_step(float* lat_ch_major, const __nv_bfloat16* v_cond_row_major,
                        const __nv_bfloat16* v_uncond_row_major, float cfg_scale, float dt,
                        int channels, int seq_len, cudaStream_t stream) {
  if (seq_len <= 0) return;
  const dim3 grid(div_up(seq_len, 256), channels);
  dit_cfg_euler_step_k<<<grid, 256, 0, stream>>>(
      lat_ch_major, v_cond_row_major, v_uncond_row_major, cfg_scale, dt, channels, seq_len);
  CUDA_CHECK(cudaGetLastError());
}

void dit_blend_overlap_ch_major(float* lat_ch_major, const float* noise_prompt_ch_major,
                                const float* prev_lat_ch_major, float t_val,
                                int channels, int total_len, int overlap, cudaStream_t stream) {
  if (overlap <= 0) return;
  const dim3 grid(div_up(overlap, 256), channels);
  dit_blend_overlap_k<<<grid, 256, 0, stream>>>(
      lat_ch_major, noise_prompt_ch_major, prev_lat_ch_major, t_val, channels, total_len, overlap);
  CUDA_CHECK(cudaGetLastError());
}

void dav_tanh_inplace_f32(float* x, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  dav_tanh_k<<<static_cast<unsigned>(div_up(n, std::size_t(256))), 256, 0, stream>>>(x, n);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::music3::ops
