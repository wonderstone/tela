#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::vae::crisp {

using bf16 = __nv_bfloat16;

inline constexpr int k_dim = 2048, k_heads = 32, k_head_dim = 64, k_qkv_dim = 3 * k_dim, k_ff_half = 4 * k_dim;
inline constexpr int k_latent = 24, k_anchor_ch = 512, k_anchor_heads = 4, k_anchor_key = 64, k_anchor_feat = 3 * k_dim;
inline constexpr int k_proj_out = 3 * 4 * 16 * 16, k_detail_ch = 48, k_detail_in = k_detail_ch * 4 * 4 * 4;
inline constexpr float k_eps = 1e-5f;

struct Layout {
  int frames = 1, channels = 0, pixels = 0;
  long long frame_stride = 0;
  int c_stride = 0, p_stride = 0;
};

Layout nchw(int frames, int channels, int pixels);
Layout nhwc(int channels, int pixels);

void launch_embed_prep(const float* z, int T, int HW, const bf16* post_w, const bf16* post_b, bf16* out,
                       cudaStream_t stream);
void launch_rms_norm(const bf16* x, const bf16* w, int rows, bf16* out, cudaStream_t stream);
void launch_layer_norm(const bf16* x, const bf16* w, const bf16* b, int rows, bf16* out, cudaStream_t stream);

struct RopeSpan {
  int tokens = 0, rows = 0, t0 = 0, HW = 0, W = 0, t_shift = 0, xy_shift = 0;
  const float* table = nullptr;
};
void launch_qk_rope(bf16* qkv, const RopeSpan& span, cudaStream_t stream);

void launch_gather_rows(const bf16* src, const std::int32_t* idx, int n, int cols, bf16* dst, cudaStream_t stream);
void launch_scatter_rows(const bf16* src, const std::int32_t* idx, int n, int cols, bf16* dst, cudaStream_t stream);
void launch_residual(bf16* x, const bf16* y, const bf16* scale, int rows, cudaStream_t stream);
void launch_add(bf16* x, const bf16* y, long long count, cudaStream_t stream);
void launch_swiglu(const bf16* h, int rows, bf16* out, cudaStream_t stream);

void launch_anchor_logits(const bf16* kk, const bf16* query, int n, float* logits, cudaStream_t stream);
void launch_anchor_softmax(float* logits, int T, int HW, cudaStream_t stream);
void launch_anchor_stats(const bf16* x, const float* weights, int T, int HW, int slot_rows, bf16* feat,
                         cudaStream_t stream);
void launch_im2col3(const bf16* a, int H, int W, int C, bf16* col, cudaStream_t stream);

void launch_group_stats(const bf16* y, const Layout& l, int groups, float2* stats, cudaStream_t stream);
void launch_group_silu_res(bf16* x, const bf16* y, const Layout& l, int groups, const float2* stats,
                           const bf16* gamma, const bf16* beta, cudaStream_t stream);

void launch_tap_concat(const bf16* x, const bf16* anchor, int rows, int hw0, int HW, bf16* out, cudaStream_t stream);
void launch_tap_gate(const bf16* gate, const bf16* anchor, int rows, int hw0, int HW, bf16* out, cudaStream_t stream);

void launch_unpatch(const bf16* proj, int n, int H, int W, int C, int p, int trim, bf16* out, cudaStream_t stream);

struct Plane {
  int frames = 0, channels = 0, h = 0, w = 0;
  __host__ __device__ long long pixels() const { return (long long)h * w; }
  __host__ __device__ long long elems() const { return (long long)frames * channels * h * w; }
};

void launch_rgb_inject(const bf16* src, const bf16* rgb, int pool, const bf16* w, const bf16* b, const Plane& p,
                       bf16* out, cudaStream_t stream);
void launch_conv3(const bf16* in, const bf16* w, const bf16* b, const Plane& in_p, int c_out, int dil, bf16* out,
                  cudaStream_t stream);
void launch_dwconv3(const bf16* in, const bf16* w, const bf16* b, const Plane& p, bf16* out, cudaStream_t stream);
void launch_temporal_mix(const bf16* x, const bf16* state, const bf16* w, const bf16* b, const Plane& p, bf16* out,
                         cudaStream_t stream);
void launch_shuffle_up(const bf16* in, const bf16* w, const bf16* b, const Plane& in_p, int c_out, bf16* out,
                       cudaStream_t stream);
void launch_dw_tail(bf16* x, const bf16* y, const bf16* state, const bf16* tdw, const bf16* pw1, const bf16* pw1_b,
                    const bf16* pw2, const bf16* pw2_b, const Plane& p, cudaStream_t stream);
void launch_finalize(const bf16* base, const bf16* delta, int frames, int H, int W, std::uint8_t* out_u8,
                     float* out_f32, cudaStream_t stream);

}
