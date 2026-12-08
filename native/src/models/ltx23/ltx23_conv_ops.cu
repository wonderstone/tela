#include "models/ltx23/ltx23_conv_ops.cuh"

#include "core/check.h"
#include "core/math.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace h3::ltx23::conv {
namespace {

constexpr int k_threads = 256;

inline int blocks_for(std::size_t n, int threads = k_threads) {
  return static_cast<int>((n + threads - 1) / threads);
}

__device__ __forceinline__ int reflect_coord(int x, int limit) {
  if (limit <= 1) return 0;
  while (x < 0 || x >= limit) {
    if (x < 0) x = -x;
    if (x >= limit) x = 2 * limit - 2 - x;
  }
  return x;
}

__global__ void conv3d_im2col_kernel(const float* __restrict__ x, const float* __restrict__ prefix_t,
                                     int prefix_frames, int in_c, int t_in, int h_in, int w_in, int k_t, int k_h,
                                     int k_w, int s_t, int s_h, int s_w, int t_pad_l, int h_pad, int w_pad,
                                     bool causal_t, bool temporal_replicate, int spatial_pad_mode, int h_out,
                                     int w_out, int v0, int v_count, float* __restrict__ col_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int k_vol = k_t * k_h * k_w;
  const std::size_t k_dim = std::size_t(in_c) * k_vol;
  const std::size_t total = k_dim * v_count;
  if (idx >= total) return;

  const int v_rel = static_cast<int>(idx % v_count);
  const int v = v0 + v_rel;
  const int k_flat = static_cast<int>(idx / v_count);
  const int c = k_flat / k_vol;
  const int k_rem = k_flat % k_vol;
  const int kt = k_rem / (k_h * k_w);
  const int khw = k_rem % (k_h * k_w);
  const int kh = khw / k_w;
  const int kw = khw % k_w;

  const int ow = v % w_out;
  const int oh = (v / w_out) % h_out;
  const int ot = v / (w_out * h_out);

  int sh = oh * s_h - h_pad + kh;
  int sw = ow * s_w - w_pad + kw;
  if (sh < 0 || sh >= h_in || sw < 0 || sw >= w_in) {
    if (spatial_pad_mode == 1) {
      sh = reflect_coord(sh, h_in);
      sw = reflect_coord(sw, w_in);
    } else {
      col_out[idx] = 0.0f;
      return;
    }
  }

  const int st = ot * s_t - t_pad_l + kt;
  const std::size_t hw = std::size_t(h_in) * w_in;
  if (st >= 0 && st < t_in) {
    col_out[idx] = x[(std::size_t(c) * t_in + st) * hw + std::size_t(sh) * w_in + sw];
    return;
  }
  if (causal_t && st < 0) {
    if (prefix_t != nullptr && prefix_frames + st >= 0) {
      const int pt = prefix_frames + st;
      col_out[idx] = prefix_t[(std::size_t(c) * prefix_frames + pt) * hw + std::size_t(sh) * w_in + sw];
    } else {
      col_out[idx] = x[std::size_t(c) * t_in * hw + std::size_t(sh) * w_in + sw];
    }
    return;
  }
  if (temporal_replicate) {
    const int clamp_t = (st < 0) ? 0 : (t_in - 1);
    col_out[idx] = x[(std::size_t(c) * t_in + clamp_t) * hw + std::size_t(sh) * w_in + sw];
    return;
  }
  col_out[idx] = 0.0f;
}

__global__ void prepend_first_frame_3d_kernel(const float* __restrict__ x, int c, int t_in, std::size_t hw,
                                              float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int t_out = t_in + 1;
  const std::size_t total = std::size_t(c) * t_out * hw;
  if (idx >= total) return;
  const std::size_t pos = idx % (std::size_t(t_out) * hw);
  const int ch = static_cast<int>(idx / (std::size_t(t_out) * hw));
  const int ot = static_cast<int>(pos / hw);
  const std::size_t spat = pos % hw;
  const int it = (ot == 0) ? 0 : (ot - 1);
  out[idx] = x[(std::size_t(ch) * t_in + it) * hw + spat];
}

__global__ void conv2d_im2col_kernel(const float* __restrict__ x, int in_c, int h_in, int w_in, int k_h, int k_w,
                                     int s_h, int s_w, int pad_top, int pad_left, bool reflect_w, int h_out, int w_out,
                                     int v0, int v_count, float* __restrict__ col_out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int k_area = k_h * k_w;
  const std::size_t total = std::size_t(in_c) * k_area * v_count;
  if (idx >= total) return;

  const int v_rel = static_cast<int>(idx % v_count);
  const int v = v0 + v_rel;
  const int k_flat = static_cast<int>(idx / v_count);
  const int c = k_flat / k_area;
  const int khw = k_flat % k_area;
  const int kh = khw / k_w;
  const int kw = khw % k_w;

  const int ow = v % w_out;
  const int oh = v / w_out;
  const int sh = oh * s_h - pad_top + kh;
  int sw = ow * s_w - pad_left + kw;
  if (sh < 0 || sh >= h_in) {
    col_out[idx] = 0.0f;
    return;
  }
  if (sw < 0 || sw >= w_in) {
    if (!reflect_w) {
      col_out[idx] = 0.0f;
      return;
    }
    sw = reflect_coord(sw, w_in);
  }
  col_out[idx] = x[(std::size_t(c) * h_in + sh) * w_in + sw];
}

__global__ void add_channel_bias_kernel(float* __restrict__ out, const float* __restrict__ bias, int outer, int c,
                                        int inner) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(outer) * c * inner;
  if (idx >= total) return;
  const int ch = static_cast<int>((idx / inner) % c);
  out[idx] += bias[ch];
}

__global__ void pixel_norm_warp_kernel(const float* __restrict__ x, int outer, int c, int inner, float eps,
                                       float* __restrict__ out) {
  const int warp_id = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
  const int total_vecs = outer * inner;
  if (warp_id >= total_vecs) return;

  const int o = warp_id / inner;
  const int i = warp_id % inner;
  const std::size_t base = std::size_t(o) * c * inner + i;

  float sq = 0.0f;
  for (int ch = lane; ch < c; ch += 32) {
    const float v = x[base + std::size_t(ch) * inner];
    sq += v * v;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq += __shfl_down_sync(0xFFFFFFFFu, sq, offset);
  }
  const float inv_rms = rsqrtf(__shfl_sync(0xFFFFFFFFu, sq, 0) / static_cast<float>(c) + eps);
  for (int ch = lane; ch < c; ch += 32) {
    const std::size_t pos = base + std::size_t(ch) * inner;
    out[pos] = x[pos] * inv_rms;
  }
}

__global__ void group_norm_kernel(const float* __restrict__ x, int n, int c, int spatial, int groups, float eps,
                                  const float* __restrict__ weight, const float* __restrict__ bias, bool apply_silu,
                                  float* __restrict__ out) {
  const int ng = static_cast<int>(blockIdx.x);
  const int ni = ng / groups;
  const int g = ng % groups;
  const int c_per_g = c / groups;
  const int c0 = g * c_per_g;
  const int group_elems = c_per_g * spatial;
  const int tid = threadIdx.x;

  float sum = 0.0f;
  float sq = 0.0f;
  const std::size_t batch_base = std::size_t(ni) * c * spatial;
  for (int idx = tid; idx < group_elems; idx += blockDim.x) {
    const int lc = idx / spatial;
    const int sp = idx % spatial;
    const float v = x[batch_base + std::size_t(c0 + lc) * spatial + sp];
    sum += v;
    sq += v * v;
  }

  __shared__ float s_sum[8];
  __shared__ float s_sq[8];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  for (int offset = 16; offset > 0; offset >>= 1) {
    sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    sq += __shfl_down_sync(0xFFFFFFFFu, sq, offset);
  }
  if (lane == 0) {
    s_sum[warp] = sum;
    s_sq[warp] = sq;
  }
  __syncthreads();

  if (warp == 0) {
    float bs = (lane < (blockDim.x >> 5)) ? s_sum[lane] : 0.0f;
    float bq = (lane < (blockDim.x >> 5)) ? s_sq[lane] : 0.0f;
    for (int offset = 16; offset > 0; offset >>= 1) {
      bs += __shfl_down_sync(0xFFFFFFFFu, bs, offset);
      bq += __shfl_down_sync(0xFFFFFFFFu, bq, offset);
    }
    if (lane == 0) {
      const float mean = bs / static_cast<float>(group_elems);
      const float var = fmaxf(bq / static_cast<float>(group_elems) - mean * mean, 0.0f);
      s_sum[0] = mean;
      s_sq[0] = rsqrtf(var + eps);
    }
  }
  __syncthreads();

  const float mean = s_sum[0];
  const float inv_std = s_sq[0];
  for (int idx = tid; idx < group_elems; idx += blockDim.x) {
    const int lc = idx / spatial;
    const int sp = idx % spatial;
    const int ch = c0 + lc;
    const std::size_t pos = batch_base + std::size_t(ch) * spatial + sp;
    float y = (x[pos] - mean) * inv_std;
    if (weight) y *= weight[ch];
    if (bias) y += bias[ch];
    if (apply_silu) y = y / (1.0f + expf(-y));
    out[pos] = y;
  }
}

__global__ void silu_f32_kernel(const float* __restrict__ x, float* __restrict__ out, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < n) {
    const float v = x[idx];
    out[idx] = v / (1.0f + expf(-v));
  }
}

__global__ void add_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out,
                               std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < n) out[idx] = a[idx] + b[idx];
}

__global__ void scale_bias_f32_kernel(float* __restrict__ x, int outer, int c, int inner,
                                      const float* __restrict__ scale, const float* __restrict__ bias) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(outer) * c * inner;
  if (idx >= total) return;
  const int ch = static_cast<int>((idx / inner) % c);
  float v = x[idx];
  if (scale) v *= scale[ch];
  if (bias) v += bias[ch];
  x[idx] = v;
}

__global__ void patchify_spatial_kernel(const float* __restrict__ x, int c, int t, int h, int w, int patch,
                                        float* __restrict__ out) {
  // Maps [c, t, h_lat * p, w_lat * p] -> [c * p * p, t, h_lat, w_lat]
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int h_lat = h / patch;
  const int w_lat = w / patch;
  const std::size_t total = std::size_t(c) * t * h * w;
  if (idx >= total) return;

  const std::size_t lat_vox = std::size_t(t) * h_lat * w_lat;
  const int oc = static_cast<int>(idx / lat_vox);
  const std::size_t rem = idx % lat_vox;
  const int ot = static_cast<int>(rem / (std::size_t(h_lat) * w_lat));
  const int ohw = static_cast<int>(rem % (std::size_t(h_lat) * w_lat));
  const int oh = ohw / w_lat;
  const int ow = ohw % w_lat;

  const int pp = patch * patch;
  const int ic = oc / pp;
  const int sub = oc % pp;
  // PyTorch LTX VideoVAE patchify: b c (h q) (w r) -> b (c r q) h w (pw outer, ph inner).
  const int pw = sub / patch;
  const int ph = sub % patch;
  out[idx] = x[((std::size_t(ic) * t + ot) * h + (oh * patch + ph)) * w + (ow * patch + pw)];
}

__global__ void unpatchify_spatial_kernel(const float* __restrict__ x, int c_out, int t, int h_lat, int w_lat, int patch,
                                          float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int h = h_lat * patch;
  const int w = w_lat * patch;
  const std::size_t total = std::size_t(c_out) * t * h * w;
  if (idx >= total) return;

  const std::size_t out_vox = std::size_t(t) * h * w;
  const int oc = static_cast<int>(idx / out_vox);
  const std::size_t rem = idx % out_vox;
  const int ot = static_cast<int>(rem / (std::size_t(h) * w));
  const int ohw = static_cast<int>(rem % (std::size_t(h) * w));
  const int oh = ohw / w;
  const int ow = ohw % w;

  const int ih = oh / patch;
  const int ph = oh % patch;
  const int iw = ow / patch;
  const int pw = ow % patch;
  const int ic = (oc * patch + pw) * patch + ph;
  out[idx] = x[((std::size_t(ic) * t + ot) * h_lat + ih) * w_lat + iw];
}

__global__ void space_to_depth_3d_kernel(const float* __restrict__ x, int c, int t_in, int h_in, int w_in, int st,
                                         int sh, int sw, int pad_t0, int t_out, int h_out, int w_out,
                                         float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int factor = st * sh * sw;
  const int c_out = c * factor;
  const std::size_t vox_out = std::size_t(t_out) * h_out * w_out;
  const std::size_t total = std::size_t(c_out) * vox_out;
  if (idx >= total) return;

  const int oc = static_cast<int>(idx / vox_out);
  const std::size_t rem = idx % vox_out;
  const int ot = static_cast<int>(rem / (std::size_t(h_out) * w_out));
  const int ohw = static_cast<int>(rem % (std::size_t(h_out) * w_out));
  const int oh = ohw / w_out;
  const int ow = ohw % w_out;

  const int ic = oc / factor;
  const int sub = oc % factor;
  const int pt = sub / (sh * sw);
  const int phw = sub % (sh * sw);
  const int ph = phw / sw;
  const int pw = phw % sw;

  int it = ot * st + pt - pad_t0;
  if (it < 0) it = 0;
  const int ih = oh * sh + ph;
  const int iw = ow * sw + pw;
  out[idx] = x[((std::size_t(ic) * t_in + it) * h_in + ih) * w_in + iw];
}

__global__ void depth_to_space_3d_kernel(const float* __restrict__ x, int c_in, int t_in, int h_in, int w_in, int st,
                                         int sh, int sw, bool drop_first, int t_out, int h_out, int w_out,
                                         float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int factor = st * sh * sw;
  const int c_out = c_in / factor;
  const std::size_t vox_out = std::size_t(t_out) * h_out * w_out;
  const std::size_t total = std::size_t(c_out) * vox_out;
  if (idx >= total) return;

  const int oc = static_cast<int>(idx / vox_out);
  const std::size_t rem = idx % vox_out;
  const int ot = static_cast<int>(rem / (std::size_t(h_out) * w_out));
  const int ohw = static_cast<int>(rem % (std::size_t(h_out) * w_out));
  const int oh = ohw / w_out;
  const int ow = ohw % w_out;

  const int eff_ot = ot + (drop_first ? 1 : 0);
  const int it = eff_ot / st;
  const int pt = eff_ot % st;
  const int ih = oh / sh;
  const int ph = oh % sh;
  const int iw = ow / sw;
  const int pw = ow % sw;

  const int ic = oc * factor + (pt * sh + ph) * sw + pw;
  out[idx] = x[((std::size_t(ic) * t_in + it) * h_in + ih) * w_in + iw];
}

__global__ void grouped_channel_mean_add_kernel(const float* __restrict__ s2d_x, int group_size, int out_c,
                                                std::size_t voxels, float* __restrict__ dst) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(out_c) * voxels;
  if (idx >= total) return;
  const int oc = static_cast<int>(idx / voxels);
  const std::size_t v = idx % voxels;
  float acc = 0.0f;
  const int c0 = oc * group_size;
  for (int g = 0; g < group_size; ++g) {
    acc += s2d_x[std::size_t(c0 + g) * voxels + v];
  }
  dst[idx] += acc / static_cast<float>(group_size);
}

__global__ void replicate_channel_residual_add_kernel(const float* __restrict__ skip, int in_c, int out_c,
                                                      std::size_t voxels, float* __restrict__ dst) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(out_c) * voxels;
  if (idx >= total) return;
  const int oc = static_cast<int>(idx / voxels);
  const std::size_t v = idx % voxels;
  dst[idx] += skip[std::size_t(oc % in_c) * voxels + v];
}

__global__ void upsample_nearest2d_kernel(const float* __restrict__ x, int n, int c, int h_in, int w_in, int factor,
                                          bool drop_first_h, int h_out, int w_out, float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(n) * c * h_out * w_out;
  if (idx >= total) return;
  const int ow = static_cast<int>(idx % w_out);
  const int oh = static_cast<int>((idx / w_out) % h_out);
  const int nc = static_cast<int>(idx / (std::size_t(h_out) * w_out));
  const int ih = (oh + (drop_first_h ? 1 : 0)) / factor;
  const int iw = ow / factor;
  out[idx] = x[(std::size_t(nc) * h_in + ih) * w_in + iw];
}

__global__ void upsample_nearest3d_kernel(const float* __restrict__ x, int c, int t_in, int h_in, int w_in, int st,
                                          int sh, int sw, bool drop_first_t, int t_out, int h_out, int w_out,
                                          float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t vox = std::size_t(t_out) * h_out * w_out;
  const std::size_t total = std::size_t(c) * vox;
  if (idx >= total) return;
  const int ch = static_cast<int>(idx / vox);
  const std::size_t rem = idx % vox;
  const int ot = static_cast<int>(rem / (std::size_t(h_out) * w_out));
  const int ohw = static_cast<int>(rem % (std::size_t(h_out) * w_out));
  const int oh = ohw / w_out;
  const int ow = ohw % w_out;
  const int it = (ot + (drop_first_t ? 1 : 0)) / st;
  const int ih = oh / sh;
  const int iw = ow / sw;
  out[idx] = x[((std::size_t(ch) * t_in + it) * h_in + ih) * w_in + iw];
}

__global__ void pixel_shuffle_2d_kernel(const float* __restrict__ x, int n, int c_out, int h_in, int w_in, int r,
                                        float* __restrict__ out) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int h_out = h_in * r;
  const int w_out = w_in * r;
  const std::size_t total = std::size_t(n) * c_out * h_out * w_out;
  if (idx >= total) return;

  const int ow = static_cast<int>(idx % w_out);
  const int oh = static_cast<int>((idx / w_out) % h_out);
  const int oc_all = static_cast<int>(idx / (std::size_t(h_out) * w_out));
  const int ni = oc_all / c_out;
  const int oc = oc_all % c_out;

  const int ih = oh / r;
  const int rh = oh % r;
  const int iw = ow / r;
  const int rw = ow % r;
  const int ic = (oc * r + rh) * r + rw;
  out[idx] = x[(((std::size_t(ni) * (c_out * r * r) + ic) * h_in + ih) * w_in) + iw];
}

__global__ void snakebeta_exp_kernel(float* __restrict__ x_ct, const float* __restrict__ alpha_log_c,
                                     const float* __restrict__ beta_log_c, int channels, int t_len) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_len;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_len);
  const float a = expf(alpha_log_c[c]);
  const float b = expf(beta_log_c[c]);
  const float v = x_ct[idx];
  const float s = sinf(a * v);
  x_ct[idx] = v + (1.0f / (b + 1e-9f)) * (s * s);
}

__global__ void activation_upsample1d_x2_kernel(const float* __restrict__ x_ct, int channels, int t_in,
                                                const float* __restrict__ filter_12, float* __restrict__ out_ct) {
  // Matches UpSample1d(ratio=2, kernel_size=12, stride=2, pad=5, pad_left=15, pad_right=15):
  // Replicate-pads input by (5, 5), applies transposed conv (stride=2, weight=2*filter_12), crops [15 : -15].
  // Algebraic closed form: src_t = clamp((o + 5 - k) >> 1, 0, t_in - 1) for (o + 5 - k) even.
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int t_out = t_in * 2;
  const std::size_t total = std::size_t(channels) * t_out;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_out);
  const int o = static_cast<int>(idx % t_out);
  const int pos = o + 5;
  float acc = 0.0f;
  const float* row = x_ct + std::size_t(c) * t_in;
  for (int k = pos & 1; k < 12; k += 2) {
    const int x_idx = (pos - k) >> 1;
    const int src_t = max(0, min(t_in - 1, x_idx));
    acc += 2.0f * filter_12[k] * row[src_t];
  }
  out_ct[idx] = acc;
}

__global__ void activation_downsample1d_x2_kernel(const float* __restrict__ x_ct, int channels, int t_in,
                                                  const float* __restrict__ lowpass_12, float* __restrict__ out_ct) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const int t_out = (t_in + 1) / 2;
  const std::size_t total = std::size_t(channels) * t_out;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_out);
  const int o = static_cast<int>(idx % t_out);
  const float* row = x_ct + std::size_t(c) * t_in;
  const int start = o * 2 - 5;
  float acc = 0.0f;
  for (int k = 0; k < 12; ++k) {
    const int src_t = max(0, min(t_in - 1, start + k));
    acc += lowpass_12[k] * row[src_t];
  }
  out_ct[idx] = acc;
}

__global__ void leaky_relu_kernel(float* __restrict__ x, float slope, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < n) {
    const float v = x[idx];
    if (v < 0.0f) x[idx] = v * slope;
  }
}

__global__ void stft_mag_kernel(const float* __restrict__ stft_ri, int freq_bins, int frames, float* __restrict__ mag) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(freq_bins) * frames;
  if (idx >= total) return;
  const float re = stft_ri[idx];
  const float im = stft_ri[total + idx];
  mag[idx] = sqrtf(re * re + im * im + 1e-9f);
}

__global__ void log_clamp_mel_kernel(float* __restrict__ mel, std::size_t n) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (idx < n) {
    mel[idx] = logf(fmaxf(mel[idx], 1e-5f));
  }
}

__global__ void cthw_f32_to_rgb24_kernel(const float* __restrict__ src, int t, int h, int w,
                                         std::uint8_t* __restrict__ dst) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t spatial = std::size_t(t) * h * w;
  if (idx >= spatial) return;
  for (int c = 0; c < 3; ++c) {
    const float v = fminf(fmaxf((src[std::size_t(c) * spatial + idx] + 1.0f) * 0.5f, 0.0f), 1.0f);
    dst[idx * 3 + c] = static_cast<std::uint8_t>(lrintf(v * 255.0f));
  }
}

__global__ void rgb24_to_cthw_f32_kernel(const std::uint8_t* __restrict__ src, int t, int h, int w,
                                         float* __restrict__ dst) {
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t spatial = std::size_t(t) * h * w;
  if (idx >= spatial) return;
  for (int c = 0; c < 3; ++c) {
    dst[std::size_t(c) * spatial + idx] = static_cast<float>(src[idx * 3 + c]) * (2.0f / 255.0f) - 1.0f;
  }
}

__device__ __forceinline__ double dev_bessel_i0(double x) {
  double sum = 1.0;
  double u = 1.0;
  const double halfx = 0.5 * x;
  for (int n = 1; n < 32; ++n) {
    u *= (halfx / n) * (halfx / n);
    sum += u;
    if (u < 1e-16 * sum) break;
  }
  return sum;
}

__global__ void kaiser_resample_analytic_kernel(const float* __restrict__ x_ct, int channels, int t_in, int orig_r,
                                                int new_r, int t_out, float* __restrict__ out_ct) {
  // Exact torchaudio kaiser_windowed_sinc rational resampler (width=6, rolloff=0.99, beta=14.769656459379492).
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_out;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_out);
  const int o = static_cast<int>(idx % t_out);
  const float* src = x_ct + std::size_t(c) * t_in;

  constexpr double k_beta = 14.769656459379492;
  constexpr double k_width = 6.0;
  constexpr double k_pi = 3.14159265358979323846;
  const double base_freq = 0.99 * (orig_r < new_r ? orig_r : new_r);
  const double scale = base_freq / static_cast<double>(orig_r);
  const double radius = k_width / scale;
  const double exact_in = (static_cast<double>(o) * orig_r) / static_cast<double>(new_r);
  const int center = static_cast<int>(floor(exact_in));
  const int i_min = center - static_cast<int>(ceil(radius));
  const int i_max = center + static_cast<int>(ceil(radius));
  const double i0_beta = dev_bessel_i0(k_beta);

  double acc = 0.0;
  for (int i = i_min; i <= i_max; ++i) {
    const double t = (static_cast<double>(i) - exact_in) * scale;
    if (fabs(t) <= k_width) {
      const double x_win = t / k_width;
      const double w = dev_bessel_i0(k_beta * sqrt(fmax(0.0, 1.0 - x_win * x_win))) / i0_beta;
      const double arg = k_pi * t;
      const double sinc = (fabs(arg) < 1e-9) ? 1.0 : (sin(arg) / arg);
      if (i >= 0 && i < t_in) {
        acc += static_cast<double>(src[i]) * sinc * w;
      }
    }
  }
  out_ct[idx] = static_cast<float>(acc * scale);
}

__global__ void hann_sinc_resample_kernel(const float* __restrict__ x_ct, int channels, int t_in, int orig_r, int new_r,
                                          int t_out, float* __restrict__ out_ct) {
  // Matches ComfyUI UpSample1d(ratio, window_type="hann"): replicate boundary padding + Hann^2 windowed sinc.
  const std::size_t idx = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  const std::size_t total = std::size_t(channels) * t_out;
  if (idx >= total) return;
  const int c = static_cast<int>(idx / t_out);
  const int o = static_cast<int>(idx % t_out);
  const float* src = x_ct + std::size_t(c) * t_in;

  constexpr double k_rolloff = 0.99;
  constexpr double k_width = 6.0;
  constexpr double k_pi = 3.14159265358979323846;
  const int pad_width = 7;  // ceil(6.0 / 0.99)
  const double center = (static_cast<double>(o) * orig_r) / static_cast<double>(new_r);
  const int i_min = static_cast<int>(ceil(center - static_cast<double>(pad_width)));
  const int i_max = static_cast<int>(floor(center + static_cast<double>(pad_width)));

  double acc = 0.0;
  for (int i = i_min; i <= i_max; ++i) {
    const double t = (static_cast<double>(o) * orig_r / static_cast<double>(new_r) - static_cast<double>(i)) *
                     k_rolloff;
    const double t_c = fmin(k_width, fmax(-k_width, t));
    const double cw = cos(t_c * k_pi / k_width / 2.0);
    const double win = cw * cw;
    const double arg = k_pi * t;
    const double sinc = (fabs(arg) < 1e-12) ? 1.0 : (sin(arg) / arg);
    const int src_i = max(0, min(t_in - 1, i));
    acc += static_cast<double>(src[src_i]) * sinc * win * k_rolloff;
  }
  out_ct[idx] = static_cast<float>(acc);
}

}  // namespace

void conv3d_out_dims(int t_in, int h_in, int w_in, const Conv3dDesc& d, int& t_out, int& h_out, int& w_out) {
  const int h_pad = (d.k_h - 1) / 2;
  const int w_pad = (d.k_w - 1) / 2;
  h_out = (h_in + 2 * h_pad - d.k_h) / d.s_h + 1;
  w_out = (w_in + 2 * w_pad - d.k_w) / d.s_w + 1;
  if (d.causal_t) {
    t_out = (t_in + (d.k_t - 1) - d.k_t) / d.s_t + 1;
  } else {
    const int t_pad = (d.k_t - 1) / 2;
    t_out = (t_in + 2 * t_pad - d.k_t) / d.s_t + 1;
  }
}

void run_conv3d_f32(const float* x, int t_in, int h_in, int w_in, const Conv3dDesc& d, float* out, float* col_buf,
                    std::size_t col_cap_floats, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream,
                    const float* prefix_t, int prefix_frames) {
  int t_out = 0, h_out = 0, w_out = 0;
  conv3d_out_dims(t_in, h_in, w_in, d, t_out, h_out, w_out);
  if (t_out <= 0 || h_out <= 0 || w_out <= 0) return;

  const std::size_t n_vox = std::size_t(t_out) * h_out * w_out;
  if (d.k_t == 1 && d.k_h == 1 && d.k_w == 1 && d.s_t == 1 && d.s_h == 1 && d.s_w == 1) {
    linear::sgemm_rm(false, false, d.out_c, static_cast<int>(n_vox), d.in_c, 1.0f, d.weight, d.in_c, x,
                     static_cast<int>(n_vox), 0.0f, out, static_cast<int>(n_vox), d.use_tf32, blas_ws,
                     blas_ws_bytes, stream);
  } else {
    const int k_dim = d.in_c * d.k_t * d.k_h * d.k_w;
    const int max_vox = static_cast<int>(col_cap_floats / k_dim);
    if (max_vox <= 0) throw std::runtime_error("ltx23 conv3d: col_buf too small for kernel width");
    const int t_pad_l = d.causal_t ? (d.k_t - 1) : ((d.k_t - 1) / 2);
    const int h_pad = (d.k_h - 1) / 2;
    const int w_pad = (d.k_w - 1) / 2;
    for (int v0 = 0; v0 < static_cast<int>(n_vox); v0 += max_vox) {
      const int vc = std::min(max_vox, static_cast<int>(n_vox) - v0);
      const std::size_t total_im2col = std::size_t(k_dim) * vc;
      conv3d_im2col_kernel<<<blocks_for(total_im2col), k_threads, 0, stream>>>(
          x, prefix_t, prefix_frames, d.in_c, t_in, h_in, w_in, d.k_t, d.k_h, d.k_w, d.s_t, d.s_h, d.s_w, t_pad_l,
          h_pad, w_pad, d.causal_t, d.temporal_replicate, static_cast<int>(d.spatial_pad), h_out, w_out, v0, vc,
          col_buf);
      CUDA_CHECK(cudaGetLastError());
      linear::sgemm_rm(false, false, d.out_c, vc, k_dim, 1.0f, d.weight, k_dim, col_buf, vc, 0.0f, out + v0,
                       static_cast<int>(n_vox), d.use_tf32, blas_ws, blas_ws_bytes, stream);
    }
  }
  if (d.bias != nullptr) {
    const std::size_t total = std::size_t(d.out_c) * n_vox;
    add_channel_bias_kernel<<<blocks_for(total), k_threads, 0, stream>>>(out, d.bias, 1, d.out_c,
                                                                         static_cast<int>(n_vox));
    CUDA_CHECK(cudaGetLastError());
  }
}

void prepend_first_frame_3d_f32(const float* x, int c, int t_in, int h, int w, float* out, cudaStream_t stream) {
  const std::size_t hw = std::size_t(h) * w;
  const std::size_t total = std::size_t(c) * (t_in + 1) * hw;
  if (total == 0) return;
  prepend_first_frame_3d_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x, c, t_in, hw, out);
  CUDA_CHECK(cudaGetLastError());
}

void run_conv2d_f32(const float* x, int n, int h_in, int w_in, const Conv2dDesc& d, float* out, float* col_buf,
                    std::size_t col_cap_floats, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  const int h_out = (h_in + d.pad_top + d.pad_bot - d.k_h) / d.s_h + 1;
  const int w_out = (w_in + d.pad_left + d.pad_right - d.k_w) / d.s_w + 1;
  if (n <= 0 || h_out <= 0 || w_out <= 0) return;

  const int n_vox = h_out * w_out;
  const int k_dim = d.in_c * d.k_h * d.k_w;
  for (int bi = 0; bi < n; ++bi) {
    const float* x_b = x + std::size_t(bi) * d.in_c * h_in * w_in;
    float* out_b = out + std::size_t(bi) * d.out_c * n_vox;
    if (d.k_h == 1 && d.k_w == 1 && d.s_h == 1 && d.s_w == 1 && d.pad_top == 0 && d.pad_bot == 0 &&
        d.pad_left == 0 && d.pad_right == 0) {
      linear::sgemm_rm(false, false, d.out_c, n_vox, d.in_c, 1.0f, d.weight, d.in_c, x_b, n_vox, 0.0f, out_b, n_vox,
                       d.use_tf32, blas_ws, blas_ws_bytes, stream);
    } else {
      const int max_vox = static_cast<int>(col_cap_floats / k_dim);
      if (max_vox <= 0) throw std::runtime_error("ltx23 conv2d: col_buf too small");
      for (int v0 = 0; v0 < n_vox; v0 += max_vox) {
        const int vc = std::min(max_vox, n_vox - v0);
        const std::size_t total = std::size_t(k_dim) * vc;
        conv2d_im2col_kernel<<<blocks_for(total), k_threads, 0, stream>>>(
            x_b, d.in_c, h_in, w_in, d.k_h, d.k_w, d.s_h, d.s_w, d.pad_top, d.pad_left, d.reflect_w, h_out, w_out, v0,
            vc, col_buf);
        CUDA_CHECK(cudaGetLastError());
        linear::sgemm_rm(false, false, d.out_c, vc, k_dim, 1.0f, d.weight, k_dim, col_buf, vc, 0.0f, out_b + v0,
                         n_vox, d.use_tf32, blas_ws, blas_ws_bytes, stream);
      }
    }
  }
  if (d.bias != nullptr) {
    const std::size_t total = std::size_t(n) * d.out_c * n_vox;
    add_channel_bias_kernel<<<blocks_for(total), k_threads, 0, stream>>>(out, d.bias, n, d.out_c, n_vox);
    CUDA_CHECK(cudaGetLastError());
  }
}

void pixel_norm_f32(const float* x, int outer, int c, int inner, float eps, float* out, cudaStream_t stream) {
  if (outer <= 0 || c <= 0 || inner <= 0) return;
  const int warps = outer * inner;
  const int blocks = (warps + 7) / 8;
  pixel_norm_warp_kernel<<<blocks, k_threads, 0, stream>>>(x, outer, c, inner, eps, out);
  CUDA_CHECK(cudaGetLastError());
}

void group_norm_f32(const float* x, int n, int c, int spatial, int groups, float eps, const float* weight,
                    const float* bias, bool apply_silu, float* out, cudaStream_t stream) {
  if (n <= 0 || c <= 0 || spatial <= 0 || groups <= 0 || (c % groups) != 0) {
    throw std::invalid_argument("ltx23 group_norm: invalid shape");
  }
  group_norm_kernel<<<n * groups, k_threads, 0, stream>>>(x, n, c, spatial, groups, eps, weight, bias, apply_silu,
                                                          out);
  CUDA_CHECK(cudaGetLastError());
}

void silu_f32(const float* x, float* out, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  silu_f32_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void add_f32(const float* a, const float* b, float* out, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  add_f32_kernel<<<blocks_for(n), k_threads, 0, stream>>>(a, b, out, n);
  CUDA_CHECK(cudaGetLastError());
}

void scale_bias_f32(float* x, int outer, int c, int inner, const float* scale, const float* bias,
                    cudaStream_t stream) {
  const std::size_t total = std::size_t(outer) * c * inner;
  if (total == 0) return;
  scale_bias_f32_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x, outer, c, inner, scale, bias);
  CUDA_CHECK(cudaGetLastError());
}

void patchify_spatial_f32(const float* x_cthw, int c, int t, int h, int w, int patch, float* out_cthw,
                          cudaStream_t stream) {
  const std::size_t total = std::size_t(c) * t * h * w;
  if (total == 0) return;
  patchify_spatial_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x_cthw, c, t, h, w, patch, out_cthw);
  CUDA_CHECK(cudaGetLastError());
}

void unpatchify_spatial_f32(const float* x_cthw, int c_out, int t, int h_lat, int w_lat, int patch, float* out_cthw,
                            cudaStream_t stream) {
  const std::size_t total = std::size_t(c_out) * t * h_lat * patch * w_lat * patch;
  if (total == 0) return;
  unpatchify_spatial_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x_cthw, c_out, t, h_lat, w_lat, patch,
                                                                         out_cthw);
  CUDA_CHECK(cudaGetLastError());
}

void space_to_depth_3d_f32(const float* x, int c, int t_in, int h_in, int w_in, int st, int sh, int sw,
                           bool causal_replicate_t0, float* out, cudaStream_t stream) {
  const int pad_t0 = (st > 1 && causal_replicate_t0) ? 1 : 0;
  const int t_eff = t_in + pad_t0;
  const int t_out = t_eff / st;
  const int h_out = h_in / sh;
  const int w_out = w_in / sw;
  const std::size_t total = std::size_t(c) * st * sh * sw * t_out * h_out * w_out;
  if (total == 0) return;
  space_to_depth_3d_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x, c, t_in, h_in, w_in, st, sh, sw, pad_t0,
                                                                        t_out, h_out, w_out, out);
  CUDA_CHECK(cudaGetLastError());
}

void depth_to_space_3d_f32(const float* x, int c_in, int t_in, int h_in, int w_in, int st, int sh, int sw,
                           bool drop_first_frame, float* out, cudaStream_t stream) {
  const int factor = st * sh * sw;
  const int c_out = c_in / factor;
  const int t_out = t_in * st - ((st > 1 && drop_first_frame) ? 1 : 0);
  const int h_out = h_in * sh;
  const int w_out = w_in * sw;
  const std::size_t total = std::size_t(c_out) * t_out * h_out * w_out;
  if (total == 0) return;
  depth_to_space_3d_kernel<<<blocks_for(total), k_threads, 0, stream>>>(
      x, c_in, t_in, h_in, w_in, st, sh, sw, (st > 1 && drop_first_frame), t_out, h_out, w_out, out);
  CUDA_CHECK(cudaGetLastError());
}

void grouped_channel_mean_add_f32(const float* s2d_x, int in_c_s2d, int out_c, std::size_t voxels,
                                  float* dst_accum, cudaStream_t stream) {
  const int group_size = in_c_s2d / out_c;
  const std::size_t total = std::size_t(out_c) * voxels;
  if (total == 0) return;
  grouped_channel_mean_add_kernel<<<blocks_for(total), k_threads, 0, stream>>>(s2d_x, group_size, out_c, voxels,
                                                                               dst_accum);
  CUDA_CHECK(cudaGetLastError());
}

void replicate_channel_residual_add_f32(const float* d2s_skip, int in_c, int out_c, std::size_t voxels,
                                        float* dst_accum, cudaStream_t stream) {
  const std::size_t total = std::size_t(out_c) * voxels;
  if (total == 0) return;
  replicate_channel_residual_add_kernel<<<blocks_for(total), k_threads, 0, stream>>>(d2s_skip, in_c, out_c, voxels,
                                                                                     dst_accum);
  CUDA_CHECK(cudaGetLastError());
}

void upsample_nearest2d_f32(const float* x, int n, int c, int h_in, int w_in, int factor, bool drop_first_h,
                            float* out, cudaStream_t stream) {
  const int h_out = h_in * factor - (drop_first_h ? 1 : 0);
  const int w_out = w_in * factor;
  const std::size_t total = std::size_t(n) * c * h_out * w_out;
  if (total == 0) return;
  upsample_nearest2d_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x, n, c, h_in, w_in, factor, drop_first_h,
                                                                         h_out, w_out, out);
  CUDA_CHECK(cudaGetLastError());
}

void upsample_nearest3d_f32(const float* x, int c, int t_in, int h_in, int w_in, int st, int sh, int sw,
                            bool drop_first_t, float* out, cudaStream_t stream) {
  const int t_out = t_in * st - ((st > 1 && drop_first_t) ? 1 : 0);
  const int h_out = h_in * sh;
  const int w_out = w_in * sw;
  const std::size_t total = std::size_t(c) * t_out * h_out * w_out;
  if (total == 0) return;
  upsample_nearest3d_kernel<<<blocks_for(total), k_threads, 0, stream>>>(
      x, c, t_in, h_in, w_in, st, sh, sw, (st > 1 && drop_first_t), t_out, h_out, w_out, out);
  CUDA_CHECK(cudaGetLastError());
}

void pixel_shuffle_2d_f32(const float* x, int n, int c_out, int h_in, int w_in, int r, float* out,
                          cudaStream_t stream) {
  const std::size_t total = std::size_t(n) * c_out * h_in * r * w_in * r;
  if (total == 0) return;
  pixel_shuffle_2d_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x, n, c_out, h_in, w_in, r, out);
  CUDA_CHECK(cudaGetLastError());
}

void snakebeta_exp_f32(float* x_ct, const float* alpha_log_c, const float* beta_log_c, int channels, int t_len,
                       cudaStream_t stream) {
  const std::size_t total = std::size_t(channels) * t_len;
  if (total == 0) return;
  snakebeta_exp_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x_ct, alpha_log_c, beta_log_c, channels, t_len);
  CUDA_CHECK(cudaGetLastError());
}

void activation_upsample1d_x2_f32(const float* x_ct, int channels, int t_in, const float* filter_12, float* out_ct,
                                  cudaStream_t stream) {
  const std::size_t total = std::size_t(channels) * t_in * 2;
  if (total == 0) return;
  activation_upsample1d_x2_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x_ct, channels, t_in, filter_12,
                                                                               out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void activation_downsample1d_x2_f32(const float* x_ct, int channels, int t_in, const float* lowpass_12,
                                    float* out_ct, cudaStream_t stream) {
  const int t_out = (t_in + 1) / 2;
  const std::size_t total = std::size_t(channels) * t_out;
  if (total == 0) return;
  activation_downsample1d_x2_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x_ct, channels, t_in, lowpass_12,
                                                                                 out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void leaky_relu_f32(float* x, float slope, std::size_t n, cudaStream_t stream) {
  if (n == 0) return;
  leaky_relu_kernel<<<blocks_for(n), k_threads, 0, stream>>>(x, slope, n);
  CUDA_CHECK(cudaGetLastError());
}

void compute_mel_spectrogram_f32(const float* pcm_nct, int n, int samples, int /*sample_rate*/, int n_fft, int hop,
                                 int mel_bins, float /*fmin*/, float /*fmax*/, MelPadMode pad_mode,
                                 const float* stft_forward_basis, const float* mel_basis, float* out_mel,
                                 float* scratch_f32, std::size_t scratch_floats, cudaStream_t stream) {
  const int freq_bins = n_fft / 2 + 1;
  const bool center_reflect = (pad_mode == MelPadMode::center_reflect);
  const int pad_l = center_reflect ? (n_fft / 2) : std::max(0, n_fft - hop);
  const int pad_r = center_reflect ? (n_fft / 2) : 0;
  const int frames = (samples + pad_l + pad_r - n_fft) / hop + 1;
  if (n <= 0 || frames <= 0) return;

  // Scratch partitioning: [stft_ri: 2*freq_bins*frames] + [mag: freq_bins*frames] + [col: n_fft*frames]
  const std::size_t ri_floats = std::size_t(2) * freq_bins * frames;
  const std::size_t mag_floats = std::size_t(freq_bins) * frames;
  if (scratch_floats < ri_floats + mag_floats + std::size_t(n_fft)) {
    throw std::runtime_error("ltx23 mel_spectrogram: scratch buffer too small");
  }
  float* stft_ri = scratch_f32;
  float* mag = stft_ri + ri_floats;
  float* col = mag + mag_floats;
  const std::size_t col_cap = scratch_floats - ri_floats - mag_floats;

  Conv2dDesc d{};
  d.weight = stft_forward_basis;
  d.in_c = 1;
  d.out_c = 2 * freq_bins;
  d.k_h = 1;
  d.k_w = n_fft;
  d.s_h = 1;
  d.s_w = hop;
  d.pad_top = 0;
  d.pad_bot = 0;
  d.pad_left = pad_l;
  d.pad_right = pad_r;
  d.use_tf32 = false;
  d.reflect_w = center_reflect;

  for (int i = 0; i < n; ++i) {
    const float* x_i = pcm_nct + std::size_t(i) * samples;
    float* mel_i = out_mel + std::size_t(i) * mel_bins * frames;
    run_conv2d_f32(x_i, 1, 1, samples, d, stft_ri, col, col_cap, nullptr, 0, stream);
    stft_mag_kernel<<<blocks_for(mag_floats), k_threads, 0, stream>>>(stft_ri, freq_bins, frames, mag);
    CUDA_CHECK(cudaGetLastError());
    linear::sgemm_rm(false, false, mel_bins, frames, freq_bins, 1.0f, mel_basis, freq_bins, mag, frames, 0.0f,
                     mel_i, frames, false, nullptr, 0, stream);
    const std::size_t m_cnt = std::size_t(mel_bins) * frames;
    log_clamp_mel_kernel<<<blocks_for(m_cnt), k_threads, 0, stream>>>(mel_i, m_cnt);
    CUDA_CHECK(cudaGetLastError());
  }
}

void kaiser_resample_1d_f32(const float* x_ct, int channels, int t_in, int orig_freq, int new_freq, float* out_ct,
                            int* t_out_ptr, cudaStream_t stream) {
  if (channels <= 0 || t_in <= 0) return;
  int gcd = orig_freq;
  int b = new_freq;
  while (b != 0) {
    const int tmp = gcd % b;
    gcd = b;
    b = tmp;
  }
  const int orig_r = orig_freq / gcd;
  const int new_r = new_freq / gcd;
  const int t_out = (t_in * new_r + orig_r - 1) / orig_r;
  if (t_out_ptr != nullptr) *t_out_ptr = t_out;
  if (orig_r == new_r) {
    CUDA_CHECK(cudaMemcpyAsync(out_ct, x_ct, std::size_t(channels) * t_in * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
    return;
  }
  const std::size_t total = std::size_t(channels) * t_out;
  kaiser_resample_analytic_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x_ct, channels, t_in, orig_r, new_r,
                                                                               t_out, out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void hann_sinc_resample_1d_f32(const float* x_ct, int channels, int t_in, int orig_freq, int new_freq, float* out_ct,
                               int* t_out_ptr, cudaStream_t stream) {
  if (channels <= 0 || t_in <= 0) return;
  int gcd = orig_freq;
  int b = new_freq;
  while (b != 0) {
    const int tmp = gcd % b;
    gcd = b;
    b = tmp;
  }
  const int orig_r = orig_freq / gcd;
  const int new_r = new_freq / gcd;
  const int t_out = (t_in * new_r + orig_r - 1) / orig_r;
  if (t_out_ptr != nullptr) *t_out_ptr = t_out;
  if (orig_r == new_r) {
    CUDA_CHECK(cudaMemcpyAsync(out_ct, x_ct, std::size_t(channels) * t_in * sizeof(float), cudaMemcpyDeviceToDevice,
                               stream));
    return;
  }
  const std::size_t total = std::size_t(channels) * t_out;
  hann_sinc_resample_kernel<<<blocks_for(total), k_threads, 0, stream>>>(x_ct, channels, t_in, orig_r, new_r, t_out,
                                                                         out_ct);
  CUDA_CHECK(cudaGetLastError());
}

void cthw_f32_to_rgb24(const float* src_cthw, int t, int h, int w, std::uint8_t* dst_rgb24_gpu, cudaStream_t stream) {
  const std::size_t spatial = std::size_t(t) * h * w;
  if (spatial == 0) return;
  cthw_f32_to_rgb24_kernel<<<blocks_for(spatial), k_threads, 0, stream>>>(src_cthw, t, h, w, dst_rgb24_gpu);
  CUDA_CHECK(cudaGetLastError());
}

void rgb24_to_cthw_f32(const std::uint8_t* src_rgb24_gpu, int t, int h, int w, float* dst_cthw, cudaStream_t stream) {
  const std::size_t spatial = std::size_t(t) * h * w;
  if (spatial == 0) return;
  rgb24_to_cthw_f32_kernel<<<blocks_for(spatial), k_threads, 0, stream>>>(src_rgb24_gpu, t, h, w, dst_cthw);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace h3::ltx23::conv
