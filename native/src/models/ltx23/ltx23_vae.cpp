#include "models/ltx23/ltx23_vae.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "models/ltx23/ltx23_conv_ops.cuh"
#include "models/ltx23/ltx23_ops.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::ltx23 {
namespace {

std::vector<float> read_st_f32(const Safetensors& st, const std::string& key) {
  const auto& tv = st.at(key);
  std::size_t count = 1;
  for (std::int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
  std::vector<float> out(count);
  read_into(st, key, out.data(), count);
  return out;
}

std::vector<float> opt_st_f32(const Safetensors& st, const std::string& key) {
  if (!st.has(key)) return {};
  return read_st_f32(st, key);
}

struct TensorSliceF32 {
  const float* ptr = nullptr;
  int rows = 0;  // outer / out_c
  std::size_t count = 0;
};

struct StageMem {
  Arena arena;
  std::byte* cur = nullptr;
  std::byte* end = nullptr;
  void init(std::size_t bytes) {
    arena.resize(bytes);
    cur = arena.at(0);
    end = cur + bytes;
  }
  void* take(std::size_t bytes) {
    const std::size_t r = round_up(bytes, std::size_t(256));
    const std::size_t avail = (cur != nullptr && end != nullptr && end >= cur) ? static_cast<std::size_t>(end - cur) : 0u;
    if (cur == nullptr || avail < r) {
      throw std::runtime_error("ltx23 StageMem overflow (need=" + std::to_string(r) +
                               ", avail=" + std::to_string(avail) + ")");
    }
    void* p = cur;
    cur += r;
    return p;
  }
  const float* upload(const std::vector<float>& v, cudaStream_t stream) {
    if (v.empty()) return nullptr;
    auto* d = static_cast<float*>(take(v.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    return d;
  }
};

struct Conv3dHost {
  std::vector<float> w;
  std::vector<float> b;
  int in_c = 0;
  int out_c = 0;
  int k_t = 3, k_h = 3, k_w = 3;
};

Conv3dHost load_conv3d_host(const Safetensors& st, const std::string& pfx) {
  const std::string wkey = st.has(pfx + ".conv.weight") ? (pfx + ".conv.weight") : (pfx + ".weight");
  const std::string bkey = st.has(pfx + ".conv.bias") ? (pfx + ".conv.bias") : (pfx + ".bias");
  const auto& tv = st.at(wkey);
  if (tv.shape.size() != 4 && tv.shape.size() != 5) {
    throw std::runtime_error("ltx23 vae: expected 4D or 5D conv weight for '" + wkey + "'");
  }
  for (std::int64_t d : tv.shape) {
    if (d <= 0) throw std::runtime_error("ltx23 vae: non-positive conv dim for '" + wkey + "'");
  }
  Conv3dHost c;
  c.out_c = static_cast<int>(tv.shape[0]);
  c.in_c = static_cast<int>(tv.shape[1]);
  if (tv.shape.size() == 5) {
    c.k_t = static_cast<int>(tv.shape[2]);
    c.k_h = static_cast<int>(tv.shape[3]);
    c.k_w = static_cast<int>(tv.shape[4]);
  } else {
    c.k_t = 1;
    c.k_h = static_cast<int>(tv.shape[2]);
    c.k_w = static_cast<int>(tv.shape[3]);
  }
  c.w = read_st_f32(st, wkey);
  c.b = opt_st_f32(st, bkey);
  if (!c.b.empty() && c.b.size() != static_cast<std::size_t>(c.out_c)) {
    throw std::runtime_error("ltx23 vae: bias size mismatch for '" + bkey + "'");
  }
  return c;
}

struct Conv3dDev {
  const float* w = nullptr;
  const float* b = nullptr;
  int in_c = 0, out_c = 0, k_t = 3, k_h = 3, k_w = 3;
};

Conv3dDev upload_conv3d(const Conv3dHost& h, StageMem& m, cudaStream_t stream) {
  return Conv3dDev{m.upload(h.w, stream), m.upload(h.b, stream), h.in_c, h.out_c, h.k_t, h.k_h, h.k_w};
}

struct ResBlock3dHost {
  Conv3dHost c1;
  Conv3dHost c2;
  std::vector<float> norm1_w, norm1_b;
  std::vector<float> norm2_w, norm2_b;
};

struct ResBlock3dDev {
  Conv3dDev c1, c2;
  const float *norm1_w = nullptr, *norm1_b = nullptr;
  const float *norm2_w = nullptr, *norm2_b = nullptr;
};

void run_resnet3d_pixelnorm(float* x, float* tmp, float* res_out, int c, int t, int h, int w, const ResBlock3dDev& rb,
                            bool causal_t, bool temporal_replicate, conv::SpatialPadMode spad, float eps,
                            float* col_buf, std::size_t col_cap, void* blas_ws, std::size_t blas_bytes,
                            cudaStream_t stream) {
  const int vox = t * h * w;
  const std::size_t elems = std::size_t(c) * vox;
  conv::pixel_norm_f32(x, 1, c, vox, eps, tmp, stream);
  conv::silu_f32(tmp, tmp, elems, stream);
  conv::Conv3dDesc d1{rb.c1.w, rb.c1.b, rb.c1.in_c, rb.c1.out_c, rb.c1.k_t, rb.c1.k_h, rb.c1.k_w,
                      1, 1, 1, causal_t, spad, false, temporal_replicate};
  conv::run_conv3d_f32(tmp, t, h, w, d1, res_out, col_buf, col_cap, blas_ws, blas_bytes, stream);

  conv::pixel_norm_f32(res_out, 1, c, vox, eps, tmp, stream);
  conv::silu_f32(tmp, tmp, elems, stream);
  conv::Conv3dDesc d2{rb.c2.w, rb.c2.b, rb.c2.in_c, rb.c2.out_c, rb.c2.k_t, rb.c2.k_h, rb.c2.k_w,
                      1, 1, 1, causal_t, spad, false, temporal_replicate};
  conv::run_conv3d_f32(tmp, t, h, w, d2, res_out, col_buf, col_cap, blas_ws, blas_bytes, stream);

  conv::add_f32(x, res_out, x, elems, stream);
}

void run_resnet3d_groupnorm(float* x, float* tmp, float* res_out, int c, int t, int h, int w, const ResBlock3dDev& rb,
                            int groups, float* col_buf, std::size_t col_cap, void* blas_ws, std::size_t blas_bytes,
                            cudaStream_t stream) {
  const int vox = t * h * w;
  const std::size_t elems = std::size_t(c) * vox;
  conv::Conv3dDesc d1{rb.c1.w, rb.c1.b, rb.c1.in_c, rb.c1.out_c, rb.c1.k_t, rb.c1.k_h, rb.c1.k_w, 1, 1, 1, false,
                     conv::SpatialPadMode::zeros, false};
  conv::run_conv3d_f32(x, t, h, w, d1, tmp, col_buf, col_cap, blas_ws, blas_bytes, stream);
  conv::group_norm_f32(tmp, 1, c, vox, groups, 1e-5f, rb.norm1_w, rb.norm1_b, true, res_out, stream);

  conv::Conv3dDesc d2{rb.c2.w, rb.c2.b, rb.c2.in_c, rb.c2.out_c, rb.c2.k_t, rb.c2.k_h, rb.c2.k_w, 1, 1, 1, false,
                     conv::SpatialPadMode::zeros, false};
  conv::run_conv3d_f32(res_out, t, h, w, d2, tmp, col_buf, col_cap, blas_ws, blas_bytes, stream);
  conv::group_norm_f32(tmp, 1, c, vox, groups, 1e-5f, rb.norm2_w, rb.norm2_b, false, res_out, stream);

  conv::add_f32(x, res_out, tmp, elems, stream);
  conv::silu_f32(tmp, x, elems, stream);
}

struct Conv2dHost {
  std::vector<float> w, b;
  int in_c = 0, out_c = 0, k_h = 3, k_w = 3;
};

struct Conv2dDev {
  const float *w = nullptr, *b = nullptr;
  int in_c = 0, out_c = 0, k_h = 3, k_w = 3;
};

Conv2dHost load_conv2d_host(const Safetensors& st, const std::string& pfx) {
  const std::string wkey = st.has(pfx + ".conv.weight") ? (pfx + ".conv.weight") : (pfx + ".weight");
  const std::string bkey = st.has(pfx + ".conv.bias") ? (pfx + ".conv.bias") : (pfx + ".bias");
  const auto& tv = st.at(wkey);
  if (tv.shape.size() != 4) {
    throw std::runtime_error("ltx23 audio_vae: expected 4D conv weight for '" + wkey + "'");
  }
  for (std::int64_t d : tv.shape) {
    if (d <= 0) throw std::runtime_error("ltx23 audio_vae: non-positive conv dim for '" + wkey + "'");
  }
  Conv2dHost c;
  c.out_c = static_cast<int>(tv.shape[0]);
  c.in_c = static_cast<int>(tv.shape[1]);
  c.k_h = static_cast<int>(tv.shape[2]);
  c.k_w = static_cast<int>(tv.shape[3]);
  c.w = read_st_f32(st, wkey);
  c.b = opt_st_f32(st, bkey);
  if (!c.b.empty() && c.b.size() != static_cast<std::size_t>(c.out_c)) {
    throw std::runtime_error("ltx23 audio_vae: bias size mismatch for '" + bkey + "'");
  }
  return c;
}

Conv2dDev upload_conv2d(const Conv2dHost& h, StageMem& m, cudaStream_t stream) {
  return Conv2dDev{m.upload(h.w, stream), m.upload(h.b, stream), h.in_c, h.out_c, h.k_h, h.k_w};
}

struct ResBlock2dHost {
  Conv2dHost c1, c2, skip;
  bool has_skip = false;
};

struct ResBlock2dDev {
  Conv2dDev c1, c2, skip;
  bool has_skip = false;
};

void run_resnet2d_audio(const float* x_in, float* out, float* tmp1, float* tmp2, int c_in, int c_out, int h, int w,
                        const ResBlock2dDev& rb, float* col_buf, std::size_t col_cap, void* blas_ws,
                        std::size_t blas_bytes, cudaStream_t stream) {
  const int hw = h * w;
  conv::pixel_norm_f32(x_in, 1, c_in, hw, 1e-6f, tmp1, stream);
  conv::silu_f32(tmp1, tmp1, std::size_t(c_in) * hw, stream);
  conv::Conv2dDesc d1{rb.c1.w, rb.c1.b, c_in, c_out, 3, 3, 1, 1, 2, 0, 1, 1, false};
  conv::run_conv2d_f32(tmp1, 1, h, w, d1, tmp2, col_buf, col_cap, blas_ws, blas_bytes, stream);

  conv::pixel_norm_f32(tmp2, 1, c_out, hw, 1e-6f, tmp1, stream);
  conv::silu_f32(tmp1, tmp1, std::size_t(c_out) * hw, stream);
  conv::Conv2dDesc d2{rb.c2.w, rb.c2.b, c_out, c_out, 3, 3, 1, 1, 2, 0, 1, 1, false};
  conv::run_conv2d_f32(tmp1, 1, h, w, d2, out, col_buf, col_cap, blas_ws, blas_bytes, stream);

  if (rb.has_skip) {
    conv::Conv2dDesc ds{rb.skip.w, rb.skip.b, c_in, c_out, 1, 1, 1, 1, 0, 0, 0, 0, false};
    conv::run_conv2d_f32(x_in, 1, h, w, ds, tmp1, col_buf, col_cap, blas_ws, blas_bytes, stream);
    conv::add_f32(out, tmp1, out, std::size_t(c_out) * hw, stream);
  } else {
    conv::add_f32(out, x_in, out, std::size_t(c_out) * hw, stream);
  }
}

void build_hann_stft_and_slaney_mel(int n_fft, int mel_bins, int sample_rate, float fmin, float fmax,
                                      std::vector<float>& stft_basis, std::vector<float>& mel_basis) {
  const int freq_bins = n_fft / 2 + 1;
  stft_basis.resize(std::size_t(2) * freq_bins * n_fft);
  constexpr double k_pi = 3.14159265358979323846;
  std::vector<double> win(n_fft);
  for (int n = 0; n < n_fft; ++n) {
    win[n] = 0.5 * (1.0 - std::cos(2.0 * k_pi * n / n_fft));
  }
  for (int k = 0; k < freq_bins; ++k) {
    for (int n = 0; n < n_fft; ++n) {
      const double ang = 2.0 * k_pi * k * n / n_fft;
      stft_basis[std::size_t(k) * n_fft + n] = static_cast<float>(win[n] * std::cos(ang));
      stft_basis[std::size_t(freq_bins + k) * n_fft + n] = static_cast<float>(-win[n] * std::sin(ang));
    }
  }

  auto hz_to_mel = [](double f) -> double {
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    return (f >= min_log_hz) ? (min_log_mel + std::log(f / min_log_hz) / logstep) : (f / f_sp);
  };
  auto mel_to_hz = [](double m) -> double {
    constexpr double f_sp = 200.0 / 3.0;
    constexpr double min_log_hz = 1000.0;
    constexpr double min_log_mel = min_log_hz / f_sp;
    const double logstep = std::log(6.4) / 27.0;
    return (m >= min_log_mel) ? (min_log_hz * std::exp(logstep * (m - min_log_mel))) : (f_sp * m);
  };

  const double m_min = hz_to_mel(fmin);
  const double m_max = hz_to_mel(fmax);
  std::vector<double> fpts(mel_bins + 2);
  for (int i = 0; i < mel_bins + 2; ++i) {
    fpts[i] = mel_to_hz(m_min + (m_max - m_min) * static_cast<double>(i) / (mel_bins + 1));
  }
  mel_basis.assign(std::size_t(mel_bins) * freq_bins, 0.0f);
  for (int m = 0; m < mel_bins; ++m) {
    const double f0 = fpts[m];
    const double f1 = fpts[m + 1];
    const double f2 = fpts[m + 2];
    const double norm = 2.0 / (f2 - f0);
    for (int k = 0; k < freq_bins; ++k) {
      const double f = static_cast<double>(k) * sample_rate / n_fft;
      if (f > f0 && f <= f1) {
        mel_basis[std::size_t(m) * freq_bins + k] = static_cast<float>(norm * (f - f0) / (f1 - f0));
      } else if (f > f1 && f < f2) {
        mel_basis[std::size_t(m) * freq_bins + k] = static_cast<float>(norm * (f2 - f) / (f2 - f1));
      }
    }
  }
}

struct Act1dHost {
  std::vector<float> alpha, beta, up_filter, down_filter;
};
struct Act1dDev {
  const float *alpha = nullptr, *beta = nullptr, *up_filter = nullptr, *down_filter = nullptr;
};

Act1dHost load_act1d_host(const Safetensors& st, const std::string& pfx) {
  Act1dHost h;
  h.alpha = read_st_f32(st, pfx + ".act.alpha");
  h.beta = read_st_f32(st, pfx + ".act.beta");
  h.up_filter = read_st_f32(st, pfx + ".upsample.filter");
  h.down_filter = read_st_f32(st, pfx + ".downsample.lowpass.filter");
  return h;
}

Act1dDev upload_act1d(const Act1dHost& h, StageMem& m, cudaStream_t stream) {
  return Act1dDev{m.upload(h.alpha, stream), m.upload(h.beta, stream), m.upload(h.up_filter, stream),
                  m.upload(h.down_filter, stream)};
}

struct VocoderResBlockHost {
  std::vector<Act1dHost> acts1, acts2;
  std::vector<std::vector<float>> conv1_w, conv1_b, conv2_w, conv2_b;
  int kernel_size = 3;
  std::vector<int> dilations;
};

struct VocoderStageHost {
  std::vector<float> conv_pre_w, conv_pre_b;
  std::vector<std::vector<float>> ups_w, ups_b;
  std::vector<VocoderResBlockHost> resblocks;
  Act1dHost act_post;
  std::vector<float> conv_post_w, conv_post_b;
  std::size_t total_floats() const {
    std::size_t n = conv_pre_w.size() + conv_pre_b.size() + conv_post_w.size() + conv_post_b.size() +
                    act_post.alpha.size() + act_post.beta.size() + act_post.up_filter.size() +
                    act_post.down_filter.size();
    for (const auto& v : ups_w) n += v.size();
    for (const auto& v : ups_b) n += v.size();
    for (const auto& rb : resblocks) {
      for (const auto& a : rb.acts1) n += a.alpha.size() + a.beta.size() + a.up_filter.size() + a.down_filter.size();
      for (const auto& a : rb.acts2) n += a.alpha.size() + a.beta.size() + a.up_filter.size() + a.down_filter.size();
      for (const auto& v : rb.conv1_w) n += v.size();
      for (const auto& v : rb.conv1_b) n += v.size();
      for (const auto& v : rb.conv2_w) n += v.size();
      for (const auto& v : rb.conv2_b) n += v.size();
    }
    return n;
  }
};

VocoderStageHost load_vocoder_stage(const Safetensors& st, const std::string& pfx, const VocoderStageConfig& cfg) {
  VocoderStageHost s;
  s.conv_pre_w = read_st_f32(st, pfx + ".conv_pre.weight");
  s.conv_pre_b = opt_st_f32(st, pfx + ".conv_pre.bias");
  for (std::size_t i = 0; i < cfg.upsample_rates.size(); ++i) {
    const std::string up_p = pfx + ".ups." + std::to_string(i);
    s.ups_w.push_back(read_st_f32(st, up_p + ".weight"));
    s.ups_b.push_back(opt_st_f32(st, up_p + ".bias"));
  }
  const int n_ups = static_cast<int>(cfg.upsample_rates.size());
  const int n_k = static_cast<int>(cfg.resblock_kernel_sizes.size());
  for (int idx = 0; idx < n_ups * n_k; ++idx) {
    const int k_idx = idx % n_k;
    VocoderResBlockHost rb;
    rb.kernel_size = cfg.resblock_kernel_sizes[static_cast<std::size_t>(k_idx)];
    rb.dilations = cfg.resblock_dilation_sizes[static_cast<std::size_t>(k_idx)];
    const std::string rp = pfx + ".resblocks." + std::to_string(idx);
    for (std::size_t j = 0; j < rb.dilations.size(); ++j) {
      const std::string js = std::to_string(j);
      rb.acts1.push_back(load_act1d_host(st, rp + ".acts1." + js));
      rb.acts2.push_back(load_act1d_host(st, rp + ".acts2." + js));
      rb.conv1_w.push_back(read_st_f32(st, rp + ".convs1." + js + ".weight"));
      rb.conv1_b.push_back(opt_st_f32(st, rp + ".convs1." + js + ".bias"));
      rb.conv2_w.push_back(read_st_f32(st, rp + ".convs2." + js + ".weight"));
      rb.conv2_b.push_back(opt_st_f32(st, rp + ".convs2." + js + ".bias"));
    }
    s.resblocks.push_back(std::move(rb));
  }
  s.act_post = load_act1d_host(st, pfx + ".act_post");
  s.conv_post_w = read_st_f32(st, pfx + ".conv_post.weight");
  s.conv_post_b = opt_st_f32(st, pfx + ".conv_post.bias");
  return s;
}

void run_activation1d_f32(const float* x_ct, int channels, int t_len, const Act1dDev& act, float* up_buf,
                          float* out_ct, cudaStream_t stream) {
  conv::activation_upsample1d_x2_f32(x_ct, channels, t_len, act.up_filter, up_buf, stream);
  conv::snakebeta_exp_f32(up_buf, act.alpha, act.beta, channels, t_len * 2, stream);
  conv::activation_downsample1d_x2_f32(up_buf, channels, t_len * 2, act.down_filter, out_ct, stream);
}

// ConvTranspose1d helper modeled as conv1d_pad_0? Using a small CUDA kernel via Conv2dDesc?
// Wait: audio_codec::ops::run_transconv1d ALREADY implements exact strided ConvTranspose1d!
// Here we implement clean local GEMM + overlap-add over Conv1d/ConvTranspose1d weight [C_in, C_out, K] ->
// actually check Vocoder ups: [C_in, C_out, K]!
}  // namespace
}  // namespace h3::ltx23

#include "models/audio_codec/ops.h"

namespace h3::ltx23 {
namespace {

int run_vocoder_stage_f32(const float* d_in_128_t, int t_in, const VocoderStageHost& host,
                          const VocoderStageConfig& cfg, float* out_pcm_2_t, int max_t_out, void* blas_ws,
                          std::size_t blas_bytes, cudaStream_t stream) {
  int total_rate = 1;
  for (int r : cfg.upsample_rates) total_rate *= r;
  const int final_t = t_in * total_rate;
  if (final_t > max_t_out) throw std::runtime_error("ltx23 vocoder: output PCM buffer overflow");

  const int ch0 = cfg.upsample_initial_channel;
  const std::size_t col_cap_floats = std::size_t(16) << 20;  // 64 MiB col strip buffer
  // Bounded scratch: [w_mem] + [buf_a] + [buf_b] + [buf_sum] + [up_act] + [col_buf]
  const std::size_t act_elems = std::size_t(ch0) * t_in * 2 +
                                std::size_t(cfg.upsample_initial_channel / 2) * final_t + 16384u;
  (void)act_elems;

  StageMem mem;
  // Exact worst-case buffer sizing across upsampling stages (each stage divides channels by 2 and multiplies time by rate).
  std::size_t max_stage_ct = std::size_t(ch0) * t_in;
  int cur_c = ch0;
  int cur_t = t_in;
  for (int r : cfg.upsample_rates) {
    cur_c /= 2;
    cur_t *= r;
    max_stage_ct = std::max(max_stage_ct, std::size_t(cur_c) * cur_t);
  }
  const std::size_t total_mem_bytes =
      round_up(host.total_floats() * sizeof(float) + (std::size_t(2) << 20), std::size_t(256)) +
      round_up(max_stage_ct * sizeof(float) * 5u, std::size_t(256)) +
      round_up(max_stage_ct * 2u * sizeof(float), std::size_t(256)) +
      round_up(col_cap_floats * sizeof(float), std::size_t(256));
  mem.init(total_mem_bytes);

  auto* col_buf = static_cast<float*>(mem.take(col_cap_floats * sizeof(float)));
  auto* buf_a = static_cast<float*>(mem.take(max_stage_ct * sizeof(float)));
  auto* buf_b = static_cast<float*>(mem.take(max_stage_ct * sizeof(float)));
  auto* buf_c = static_cast<float*>(mem.take(max_stage_ct * sizeof(float)));
  auto* buf_d = static_cast<float*>(mem.take(max_stage_ct * sizeof(float)));
  auto* buf_sum = static_cast<float*>(mem.take(max_stage_ct * sizeof(float)));
  auto* buf_up2x = static_cast<float*>(mem.take(max_stage_ct * 2u * sizeof(float)));

  const float* conv_pre_w = mem.upload(host.conv_pre_w, stream);
  const float* conv_pre_b = mem.upload(host.conv_pre_b, stream);

  cur_c = ch0;
  cur_t = t_in;
  audio_codec::ops::run_conv1d(d_in_128_t, t_in,
                               audio_codec::ops::Conv1dF32{conv_pre_w, conv_pre_b, cfg.in_channels, ch0, 7, 1, 1, 3, 3,
                                                           audio_codec::ops::PadMode::zero},
                               buf_a, col_buf, col_cap_floats, blas_ws, blas_bytes, false, stream);

  const int n_ups = static_cast<int>(cfg.upsample_rates.size());
  const int n_k = static_cast<int>(cfg.resblock_kernel_sizes.size());
  for (int i = 0; i < n_ups; ++i) {
    const int rate = cfg.upsample_rates[static_cast<std::size_t>(i)];
    const int k_up = cfg.upsample_kernel_sizes[static_cast<std::size_t>(i)];
    const int next_c = cur_c / 2;
    const int next_t = cur_t * rate;
    const int pad_up = (k_up - rate) / 2;

    const float* up_w = mem.upload(host.ups_w[static_cast<std::size_t>(i)], stream);
    const float* up_b = mem.upload(host.ups_b[static_cast<std::size_t>(i)], stream);
    audio_codec::ops::TransConv1dF32 tc{up_w, up_b, cur_c, next_c, k_up, rate, pad_up, pad_up, 0};
    audio_codec::ops::run_transconv1d(buf_a, cur_t, tc, buf_b, col_buf, col_cap_floats, blas_ws, blas_bytes, false,
                                      stream);

    cur_c = next_c;
    cur_t = next_t;
    const std::size_t stage_elems = std::size_t(cur_c) * cur_t;
    CUDA_CHECK(cudaMemsetAsync(buf_sum, 0, stage_elems * sizeof(float), stream));

    for (int ki = 0; ki < n_k; ++ki) {
      const auto& rb = host.resblocks[static_cast<std::size_t>(i * n_k + ki)];
      CUDA_CHECK(cudaMemcpyAsync(buf_c, buf_b, stage_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      for (std::size_t j = 0; j < rb.dilations.size(); ++j) {
        const int dil = rb.dilations[j];
        const int pad = (rb.kernel_size * dil - dil) / 2;
        const Act1dDev a1 = upload_act1d(rb.acts1[j], mem, stream);
        const Act1dDev a2 = upload_act1d(rb.acts2[j], mem, stream);
        const float* c1w = mem.upload(rb.conv1_w[j], stream);
        const float* c1b = mem.upload(rb.conv1_b[j], stream);
        const float* c2w = mem.upload(rb.conv2_w[j], stream);
        const float* c2b = mem.upload(rb.conv2_b[j], stream);

        // Non-aliasing ping-pong chain: buf_c -> buf_a -> buf_d -> buf_a -> buf_d, then buf_c += buf_d.
        run_activation1d_f32(buf_c, cur_c, cur_t, a1, buf_up2x, buf_a, stream);
        audio_codec::ops::run_conv1d(
            buf_a, cur_t,
            audio_codec::ops::Conv1dF32{c1w, c1b, cur_c, cur_c, rb.kernel_size, 1, dil, pad, pad,
                                        audio_codec::ops::PadMode::zero},
            buf_d, col_buf, col_cap_floats, blas_ws, blas_bytes, false, stream);
        run_activation1d_f32(buf_d, cur_c, cur_t, a2, buf_up2x, buf_a, stream);
        audio_codec::ops::run_conv1d(
            buf_a, cur_t,
            audio_codec::ops::Conv1dF32{c2w, c2b, cur_c, cur_c, rb.kernel_size, 1, 1, (rb.kernel_size - 1) / 2,
                                        (rb.kernel_size - 1) / 2, audio_codec::ops::PadMode::zero},
            buf_d, col_buf, col_cap_floats, blas_ws, blas_bytes, false, stream);
        conv::add_f32(buf_c, buf_d, buf_c, stage_elems, stream);
      }
      conv::add_f32(buf_sum, buf_c, buf_sum, stage_elems, stream);
    }

    const float inv_nk = 1.0f / static_cast<float>(n_k);
    CUDA_CHECK(cudaMemcpyAsync(buf_a, buf_sum, stage_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    auto* d_inv = static_cast<float*>(mem.take(sizeof(float)));
    CUDA_CHECK(cudaMemcpyAsync(d_inv, &inv_nk, sizeof(float), cudaMemcpyHostToDevice, stream));
    conv::scale_bias_f32(buf_a, 1, 1, static_cast<int>(stage_elems), d_inv, nullptr, stream);
  }

  const Act1dDev apost = upload_act1d(host.act_post, mem, stream);
  run_activation1d_f32(buf_a, cur_c, cur_t, apost, buf_up2x, buf_b, stream);

  const int out_ch = cfg.stereo ? 2 : 1;
  const float* cp_w = mem.upload(host.conv_post_w, stream);
  const float* cp_b = mem.upload(host.conv_post_b, stream);
  audio_codec::ops::run_conv1d(
      buf_b, cur_t,
      audio_codec::ops::Conv1dF32{cp_w, cp_b, cur_c, out_ch, 7, 1, 1, 3, 3, audio_codec::ops::PadMode::zero},
      out_pcm_2_t, col_buf, col_cap_floats, blas_ws, blas_bytes, false, stream);
  if (cfg.apply_final_activation && !cfg.use_tanh_at_final) {
    audio_codec::ops::clamp_f32(out_pcm_2_t, -1.0f, 1.0f, std::size_t(out_ch) * cur_t, stream);
  }
  gpu::sync_setup(stream);
  return cur_t;
}

}  // namespace

// -------------------- VideoVae --------------------

struct VideoVae::Impl {
  VideoVaeConfig cfg;
  std::vector<float> mean;
  std::vector<float> std_dev;

  Conv3dHost enc_conv_in, enc_conv_out;
  struct EncBlock {
    std::string kind;
    int multiplier = 1;
    std::vector<ResBlock3dHost> res;
    Conv3dHost downsample;
  };
  std::vector<EncBlock> enc_blocks;

  Conv3dHost dec_conv_in, dec_conv_out;
  struct DecBlock {
    std::string kind;
    int multiplier = 1;
    bool residual = false;
    std::vector<ResBlock3dHost> res;
    Conv3dHost upsample;
  };
  std::vector<DecBlock> dec_blocks;

  Impl(const std::filesystem::path& path, const VideoVaeConfig& c) : cfg(c) {
    Safetensors file(path);
    mean = read_st_f32(file, "vae.per_channel_statistics.mean-of-means");
    std_dev = read_st_f32(file, "vae.per_channel_statistics.std-of-means");
    if (mean.size() != 128 || std_dev.size() != 128) {
      throw std::runtime_error("ltx23 video_vae: expected 128 per-channel normalization entries");
    }
    for (std::size_t ch = 0; ch < 128; ++ch) {
      if (!std::isfinite(mean[ch]) || !std::isfinite(std_dev[ch]) || std_dev[ch] <= 0.0f) {
        throw std::runtime_error("ltx23 video_vae: non-finite or non-positive per-channel std_dev");
      }
    }

    enc_conv_in = load_conv3d_host(file, "vae.encoder.conv_in");
    enc_conv_out = load_conv3d_host(file, "vae.encoder.conv_out");
    const int patch_c = 3 * cfg.patch_size * cfg.patch_size;
    if (enc_conv_in.in_c != patch_c || enc_conv_out.out_c < 128 || enc_conv_in.k_t != 3 ||
        enc_conv_in.k_h != 3 || enc_conv_in.k_w != 3 || enc_conv_out.k_t != 3 || enc_conv_out.k_h != 3 ||
        enc_conv_out.k_w != 3) {
      throw std::runtime_error("ltx23 video_vae: unexpected encoder input/output channels or kernel");
    }
    int enc_c = enc_conv_in.out_c;
    for (std::size_t bi = 0; bi < cfg.encoder_blocks.size(); ++bi) {
      const auto& sp = cfg.encoder_blocks[bi];
      const std::string bp = "vae.encoder.down_blocks." + std::to_string(bi);
      EncBlock eb;
      eb.kind = sp.kind;
      eb.multiplier = sp.multiplier;
      if (sp.kind == "res_x") {
        for (int li = 0; li < sp.num_layers; ++li) {
          ResBlock3dHost rb;
          rb.c1 = load_conv3d_host(file, bp + ".res_blocks." + std::to_string(li) + ".conv1");
          rb.c2 = load_conv3d_host(file, bp + ".res_blocks." + std::to_string(li) + ".conv2");
          if (rb.c1.in_c != enc_c || rb.c1.out_c != enc_c || rb.c2.in_c != enc_c || rb.c2.out_c != enc_c) {
            throw std::runtime_error("ltx23 video_vae: encoder res_block channel mismatch");
          }
          eb.res.push_back(std::move(rb));
        }
      } else {
        eb.downsample = load_conv3d_host(file, bp + ".conv");
        if (eb.downsample.in_c != enc_c || eb.downsample.k_t != 3 || eb.downsample.k_h != 3 ||
            eb.downsample.k_w != 3) {
          throw std::runtime_error("ltx23 video_vae: encoder downsample channel or kernel mismatch");
        }
        enc_c *= std::max(1, sp.multiplier);
      }
      enc_blocks.push_back(std::move(eb));
    }
    if (enc_conv_out.in_c != enc_c) {
      throw std::runtime_error("ltx23 video_vae: encoder conv_out input channel mismatch");
    }

    dec_conv_in = load_conv3d_host(file, "vae.decoder.conv_in");
    dec_conv_out = load_conv3d_host(file, "vae.decoder.conv_out");
    if (dec_conv_in.in_c != 128 || dec_conv_out.out_c != patch_c || dec_conv_in.k_t != 3 ||
        dec_conv_in.k_h != 3 || dec_conv_in.k_w != 3 || dec_conv_out.k_t != 3 || dec_conv_out.k_h != 3 ||
        dec_conv_out.k_w != 3) {
      throw std::runtime_error("ltx23 video_vae: unexpected decoder input/output channels or kernel");
    }
    int dec_c = dec_conv_in.out_c;
    // CausalVideoAutoencoder builds decoder up_blocks in reverse order of cfg.decoder_blocks.
    const std::size_t n_dec = cfg.decoder_blocks.size();
    for (std::size_t ui = 0; ui < n_dec; ++ui) {
      const auto& sp = cfg.decoder_blocks[n_dec - 1 - ui];
      const std::string bp = "vae.decoder.up_blocks." + std::to_string(ui);
      DecBlock db;
      db.kind = sp.kind;
      db.multiplier = sp.multiplier;
      db.residual = sp.residual;
      if (sp.kind == "res_x") {
        for (int li = 0; li < sp.num_layers; ++li) {
          ResBlock3dHost rb;
          rb.c1 = load_conv3d_host(file, bp + ".res_blocks." + std::to_string(li) + ".conv1");
          rb.c2 = load_conv3d_host(file, bp + ".res_blocks." + std::to_string(li) + ".conv2");
          if (rb.c1.in_c != dec_c || rb.c1.out_c != dec_c || rb.c2.in_c != dec_c || rb.c2.out_c != dec_c) {
            throw std::runtime_error("ltx23 video_vae: decoder res_block channel mismatch");
          }
          db.res.push_back(std::move(rb));
        }
      } else {
        db.upsample = load_conv3d_host(file, bp + ".conv");
        const int st = (sp.kind.find("time") != std::string::npos || sp.kind.find("all") != std::string::npos) ? 2 : 1;
        const int sh = (sp.kind.find("space") != std::string::npos || sp.kind.find("all") != std::string::npos) ? 2 : 1;
        const int d2s = st * sh * sh;
        if (db.upsample.in_c != dec_c || db.upsample.out_c <= 0 || (db.upsample.out_c % d2s) != 0 ||
            db.upsample.k_t != 3 || db.upsample.k_h != 3 || db.upsample.k_w != 3) {
          throw std::runtime_error("ltx23 video_vae: decoder upsample channel or kernel mismatch");
        }
        dec_c = db.upsample.out_c / d2s;
      }
      dec_blocks.push_back(std::move(db));
    }
    if (dec_conv_out.in_c != dec_c) {
      throw std::runtime_error("ltx23 video_vae: decoder conv_out input channel mismatch");
    }
    file.advise_dontneed();
  }
};

VideoVae::VideoVae() = default;
VideoVae::~VideoVae() = default;

void VideoVae::load(const std::filesystem::path& safetensors_path, const VideoVaeConfig& cfg) {
  impl_ = std::make_unique<Impl>(safetensors_path, cfg);
}

bool VideoVae::is_loaded() const noexcept { return impl_ != nullptr; }
void VideoVae::release() noexcept { impl_.reset(); }

const std::vector<float>& VideoVae::mean() const {
  if (!impl_) throw std::runtime_error("ltx23 video_vae: not loaded");
  return impl_->mean;
}

const std::vector<float>& VideoVae::std_dev() const {
  if (!impl_) throw std::runtime_error("ltx23 video_vae: not loaded");
  return impl_->std_dev;
}

std::vector<float> VideoVae::denormalize_host(const VideoLatent& lat) const {
  if (!impl_) throw std::runtime_error("ltx23 video_vae: not loaded");
  if (lat.channels != static_cast<int>(impl_->mean.size()) || lat.t <= 0 || lat.h <= 0 || lat.w <= 0) {
    throw std::invalid_argument("ltx23 video_vae::denormalize_host: invalid latent dimensions");
  }
  const int vox = lat.t * lat.h * lat.w;
  if (lat.data.size() != static_cast<std::size_t>(lat.channels) * vox) {
    throw std::invalid_argument("ltx23 video_vae::denormalize_host: latent buffer size mismatch");
  }
  std::vector<float> out(lat.data.size());
  for (int c = 0; c < lat.channels; ++c) {
    const float m = impl_->mean[static_cast<std::size_t>(c)];
    const float s = impl_->std_dev[static_cast<std::size_t>(c)];
    const std::size_t base = std::size_t(c) * vox;
    for (int i = 0; i < vox; ++i) out[base + i] = lat.data[base + i] * s + m;
  }
  return out;
}

VideoLatent VideoVae::normalize_host(const std::vector<float>& raw, int t, int h, int w) const {
  if (!impl_) throw std::runtime_error("ltx23 video_vae: not loaded");
  if (t <= 0 || h <= 0 || w <= 0 || raw.size() != std::size_t(128) * t * h * w) {
    throw std::invalid_argument("ltx23 video_vae::normalize_host: latent shape mismatch");
  }
  VideoLatent lat;
  lat.channels = 128;
  lat.t = t;
  lat.h = h;
  lat.w = w;
  lat.data.resize(raw.size());
  const int vox = t * h * w;
  for (int c = 0; c < 128; ++c) {
    const float m = impl_->mean[static_cast<std::size_t>(c)];
    const float inv_s = 1.0f / impl_->std_dev[static_cast<std::size_t>(c)];
    const std::size_t base = std::size_t(c) * vox;
    for (int i = 0; i < vox; ++i) lat.data[base + i] = (raw[base + i] - m) * inv_s;
  }
  return lat;
}

VideoLatent VideoVae::encode(const std::uint8_t* rgb24, int t_pix, int h_pix, int w_pix, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 video_vae: not loaded");
  if ((h_pix % 32) != 0 || (w_pix % 32) != 0 || (t_pix < 1) || ((t_pix - 1) % 8 != 0)) {
    throw std::invalid_argument("ltx23 video_vae::encode: dimensions must satisfy T=1+8k, H%32==0, W%32==0");
  }

  const int hp = h_pix / impl_->cfg.patch_size;
  const int wp = w_pix / impl_->cfg.patch_size;
  const std::size_t rgb_bytes = std::size_t(t_pix) * h_pix * w_pix * 3u;
  const std::size_t col_cap = std::size_t(32) << 20;  // 128 MiB im2col strip

  std::size_t max_feat_vox = std::size_t(impl_->enc_conv_in.out_c) * t_pix * hp * wp;
  {
    int sc = impl_->enc_conv_in.out_c, st_dim = t_pix, sh_dim = hp, sw_dim = wp;
    for (const auto& blk : impl_->enc_blocks) {
      if (blk.kind == "res_x") {
        max_feat_vox = std::max(max_feat_vox, std::size_t(sc) * st_dim * sh_dim * sw_dim);
      } else {
        const int st = (blk.kind.find("time") != std::string::npos || blk.kind.find("all") != std::string::npos) ? 2 : 1;
        const int sh = (blk.kind.find("space") != std::string::npos || blk.kind.find("all") != std::string::npos) ? 2 : 1;
        const int t_pad = (st == 2) ? (st_dim + 1) : st_dim;
        const int t_next = (st_dim - 1) / st + 1;
        const int h_next = sh_dim / sh;
        const int w_next = sw_dim / sh;
        const int out_c = sc * std::max(1, blk.multiplier);
        max_feat_vox = std::max(max_feat_vox, std::size_t(std::max(sc, blk.downsample.out_c)) * t_pad * sh_dim * sw_dim);
        max_feat_vox = std::max(max_feat_vox, std::size_t(sc * st * sh * sh) * t_next * h_next * w_next);
        max_feat_vox = std::max(max_feat_vox, std::size_t(out_c) * t_next * h_next * w_next);
        sc = out_c;
        st_dim = t_next;
        sh_dim = h_next;
        sw_dim = w_next;
      }
    }
    max_feat_vox = std::max(max_feat_vox, std::size_t(impl_->enc_conv_out.out_c) * st_dim * sh_dim * sw_dim);
  }

  std::size_t weight_floats = impl_->enc_conv_in.w.size() + impl_->enc_conv_in.b.size() + impl_->enc_conv_out.w.size() +
                              impl_->enc_conv_out.b.size();
  for (const auto& b : impl_->enc_blocks) {
    weight_floats += b.downsample.w.size() + b.downsample.b.size();
    for (const auto& rb : b.res) {
      weight_floats += rb.c1.w.size() + rb.c1.b.size() + rb.c2.w.size() + rb.c2.b.size();
    }
  }

  StageMem m;
  m.init(round_up(weight_floats * sizeof(float) + 65536u, std::size_t(256)) +
         round_up(max_feat_vox * sizeof(float) * 4u, std::size_t(256)) +
         round_up(rgb_bytes, std::size_t(256)) + round_up(col_cap * sizeof(float), std::size_t(256)) +
         (std::size_t(32) << 20));
  void* blas_ws = m.take(std::size_t(32) << 20);
  auto* col_buf = static_cast<float*>(m.take(col_cap * sizeof(float)));
  auto* d_rgb = static_cast<std::uint8_t*>(m.take(rgb_bytes));
  auto* d_a = static_cast<float*>(m.take(max_feat_vox * sizeof(float)));
  auto* d_b = static_cast<float*>(m.take(max_feat_vox * sizeof(float)));
  auto* d_tmp = static_cast<float*>(m.take(max_feat_vox * sizeof(float)));
  auto* d_res = static_cast<float*>(m.take(max_feat_vox * sizeof(float)));

  const Conv3dDev cin = upload_conv3d(impl_->enc_conv_in, m, stream);
  const Conv3dDev cout = upload_conv3d(impl_->enc_conv_out, m, stream);

  CUDA_CHECK(cudaMemcpyAsync(d_rgb, rgb24, rgb_bytes, cudaMemcpyHostToDevice, stream));
  conv::rgb24_to_cthw_f32(d_rgb, t_pix, h_pix, w_pix, d_b, stream);
  conv::patchify_spatial_f32(d_b, 3, t_pix, h_pix, w_pix, impl_->cfg.patch_size, d_a, stream);

  int c = cin.in_c, t = t_pix, h = hp, w = wp;
  conv::run_conv3d_f32(d_a, t, h, w,
                       conv::Conv3dDesc{cin.w, cin.b, cin.in_c, cin.out_c, 3, 3, 3, 1, 1, 1, true,
                                        conv::SpatialPadMode::zeros, false, true},
                       d_b, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
  std::swap(d_a, d_b);
  c = cin.out_c;

  for (const auto& blk : impl_->enc_blocks) {
    if (blk.kind == "res_x") {
      for (const auto& rb_h : blk.res) {
        ResBlock3dDev rbd{upload_conv3d(rb_h.c1, m, stream), upload_conv3d(rb_h.c2, m, stream)};
        run_resnet3d_pixelnorm(d_a, d_tmp, d_res, c, t, h, w, rbd, true, true, conv::SpatialPadMode::zeros, 1e-8f,
                               col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
      }
    } else {
      const Conv3dDev ds = upload_conv3d(blk.downsample, m, stream);
      const int st = (blk.kind.find("time") != std::string::npos || blk.kind.find("all") != std::string::npos) ? 2 : 1;
      const int sh = (blk.kind.find("space") != std::string::npos || blk.kind.find("all") != std::string::npos) ? 2 : 1;
      const int sw = sh;
      const int t_next = (t - 1) / st + 1;
      const int h_next = h / sh;
      const int w_next = w / sw;
      const int out_c = c * std::max(1, blk.multiplier);

      if (st == 2) {
        // SpaceToDepthDownsample prepends frame 0 once BEFORE calling CausalConv3d(causal=True).
        conv::prepend_first_frame_3d_f32(d_a, c, t, h, w, d_tmp, stream);
        conv::run_conv3d_f32(d_tmp, t + 1, h, w,
                             conv::Conv3dDesc{ds.w, ds.b, ds.in_c, ds.out_c, 3, 3, 3, 1, 1, 1, true,
                                              conv::SpatialPadMode::zeros, false, true},
                             d_res, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
        conv::space_to_depth_3d_f32(d_res, ds.out_c, t + 1, h, w, st, sh, sw, false, d_b, stream);
      } else {
        conv::run_conv3d_f32(d_a, t, h, w,
                             conv::Conv3dDesc{ds.w, ds.b, ds.in_c, ds.out_c, 3, 3, 3, 1, 1, 1, true,
                                              conv::SpatialPadMode::zeros, false, true},
                             d_tmp, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
        conv::space_to_depth_3d_f32(d_tmp, ds.out_c, t, h, w, st, sh, sw, true, d_b, stream);
      }

      // Residual SpaceToDepth + grouped channel mean branch
      conv::space_to_depth_3d_f32(d_a, c, t, h, w, st, sh, sw, true, d_res, stream);
      const std::size_t next_vox = std::size_t(t_next) * h_next * w_next;
      conv::grouped_channel_mean_add_f32(d_res, c * st * sh * sw, out_c, next_vox, d_b, stream);

      std::swap(d_a, d_b);
      c = out_c;
      t = t_next;
      h = h_next;
      w = w_next;
    }
  }

  const int lat_vox = t * h * w;
  conv::pixel_norm_f32(d_a, 1, c, lat_vox, 1e-8f, d_tmp, stream);
  conv::silu_f32(d_tmp, d_tmp, std::size_t(c) * lat_vox, stream);
  conv::run_conv3d_f32(d_tmp, t, h, w,
                       conv::Conv3dDesc{cout.w, cout.b, cout.in_c, cout.out_c, 3, 3, 3, 1, 1, 1, true,
                                        conv::SpatialPadMode::zeros, false, true},
                       d_b, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);

  std::vector<float> raw_lat(std::size_t(128) * lat_vox);
  CUDA_CHECK(cudaMemcpyAsync(raw_lat.data(), d_b, raw_lat.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return normalize_host(raw_lat, t, h, w);
}

std::vector<std::uint8_t> VideoVae::decode(const VideoLatent& lat, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 video_vae: not loaded");
  const int t_pix = 1 + 8 * (lat.t - 1);
  const int hp = lat.h * 8;
  const int wp = lat.w * 8;
  const int h_pix = lat.h * 32;
  const int w_pix = lat.w * 32;

  // Spatial tiling check for oversized high-res / long sequences to guarantee zero OOM inside 24 GB VRAM.
  const std::size_t peak_voxels = std::size_t(128) * t_pix * hp * wp;
  if (peak_voxels > std::size_t(200) << 20) {
    // 2x2 spatial tile decode with 2-latent-pixel overlap + cosine feather blend on host.
    const int ol = 2;
    const int hx = lat.h / 2;
    const int wx = lat.w / 2;
    std::vector<std::uint8_t> full_rgb(std::size_t(t_pix) * h_pix * w_pix * 3u);
    std::vector<float> acc_f32(full_rgb.size(), 0.0f);
    std::vector<float> w_acc(std::size_t(t_pix) * h_pix * w_pix, 0.0f);
    for (int ty = 0; ty < 2; ++ty) {
      for (int tx = 0; tx < 2; ++tx) {
        const int y0 = (ty == 0) ? 0 : std::max(0, hx - ol);
        const int y1 = (ty == 0) ? std::min(lat.h, hx + ol) : lat.h;
        const int x0 = (tx == 0) ? 0 : std::max(0, wx - ol);
        const int x1 = (tx == 0) ? std::min(lat.w, wx + ol) : lat.w;
        VideoLatent tile;
        tile.channels = lat.channels;
        tile.t = lat.t;
        tile.h = y1 - y0;
        tile.w = x1 - x0;
        tile.data.resize(std::size_t(128) * tile.t * tile.h * tile.w);
        for (int ch = 0; ch < 128; ++ch) {
          for (int tt = 0; tt < tile.t; ++tt) {
            for (int yy = 0; yy < tile.h; ++yy) {
              const float* src =
                  &lat.data[((std::size_t(ch) * lat.t + tt) * lat.h + (y0 + yy)) * lat.w + x0];
              float* dst = &tile.data[((std::size_t(ch) * tile.t + tt) * tile.h + yy) * tile.w];
              std::memcpy(dst, src, static_cast<std::size_t>(tile.w) * sizeof(float));
            }
          }
        }
        const std::vector<std::uint8_t> tile_rgb = decode(tile, stream);
        const int py0 = y0 * 32;
        const int px0 = x0 * 32;
        const int th = tile.h * 32;
        const int tw = tile.w * 32;
        const int feather = ol * 64;
        for (int tt = 0; tt < t_pix; ++tt) {
          for (int yy = 0; yy < th; ++yy) {
            float wy = 1.0f;
            if (ty == 1 && yy < feather) wy = static_cast<float>(yy + 1) / (feather + 1);
            if (ty == 0 && th - 1 - yy < feather) wy = static_cast<float>(th - yy) / (feather + 1);
            for (int xx = 0; xx < tw; ++xx) {
              float wx_f = 1.0f;
              if (tx == 1 && xx < feather) wx_f = static_cast<float>(xx + 1) / (feather + 1);
              if (tx == 0 && tw - 1 - xx < feather) wx_f = static_cast<float>(tw - xx) / (feather + 1);
              const float wtot = wy * wx_f;
              const std::size_t sidx = (std::size_t(tt) * th + yy) * tw + xx;
              const std::size_t didx = (std::size_t(tt) * h_pix + (py0 + yy)) * w_pix + (px0 + xx);
              w_acc[didx] += wtot;
              for (int ch = 0; ch < 3; ++ch) acc_f32[didx * 3 + ch] += tile_rgb[sidx * 3 + ch] * wtot;
            }
          }
        }
      }
    }
    for (std::size_t i = 0; i < w_acc.size(); ++i) {
      const float inv = 1.0f / std::max(w_acc[i], 1e-6f);
      for (int ch = 0; ch < 3; ++ch) {
        full_rgb[i * 3 + ch] = static_cast<std::uint8_t>(std::clamp(std::lround(acc_f32[i * 3 + ch] * inv), 0L, 255L));
      }
    }
    return full_rgb;
  }

  const std::vector<float> raw_lat = denormalize_host(lat);
  const std::size_t col_cap = std::size_t(32) << 20;
  std::size_t weight_floats = impl_->dec_conv_in.w.size() + impl_->dec_conv_in.b.size() + impl_->dec_conv_out.w.size() +
                              impl_->dec_conv_out.b.size();
  for (const auto& b : impl_->dec_blocks) {
    weight_floats += b.upsample.w.size() + b.upsample.b.size();
    for (const auto& rb : b.res) {
      weight_floats += rb.c1.w.size() + rb.c1.b.size() + rb.c2.w.size() + rb.c2.b.size();
    }
  }

  // Exact worst-case intermediate buffer sizing across all decoder upsampling stages.
  std::size_t max_feat_elems = std::size_t(impl_->dec_conv_in.out_c) * lat.t * lat.h * lat.w;
  {
    int sc = impl_->dec_conv_in.out_c, st_dim = lat.t, sh_dim = lat.h, sw_dim = lat.w;
    for (const auto& blk : impl_->dec_blocks) {
      if (blk.kind == "res_x") {
        max_feat_elems = std::max(max_feat_elems, std::size_t(sc) * st_dim * sh_dim * sw_dim);
      } else {
        const int st = (blk.kind.find("time") != std::string::npos || blk.kind.find("all") != std::string::npos) ? 2 : 1;
        const int sh = (blk.kind.find("space") != std::string::npos || blk.kind.find("all") != std::string::npos) ? 2 : 1;
        max_feat_elems = std::max(max_feat_elems, std::size_t(blk.upsample.out_c) * st_dim * sh_dim * sw_dim);
        sc = blk.upsample.out_c / (st * sh * sh);
        st_dim = (st > 1) ? (2 * st_dim - 1) : st_dim;
        sh_dim *= sh;
        sw_dim *= sh;
        max_feat_elems = std::max(max_feat_elems, std::size_t(sc) * st_dim * sh_dim * sw_dim);
      }
    }
    max_feat_elems = std::max(max_feat_elems, std::size_t(impl_->dec_conv_out.out_c) * st_dim * sh_dim * sw_dim);
  }
  const std::size_t rgb_bytes = std::size_t(t_pix) * h_pix * w_pix * 3u;

  StageMem m;
  m.init(round_up(weight_floats * sizeof(float) + 65536u, std::size_t(256)) +
         round_up(max_feat_elems * sizeof(float) * 4u, std::size_t(256)) + round_up(rgb_bytes, std::size_t(256)) +
         round_up(col_cap * sizeof(float), std::size_t(256)) + (std::size_t(32) << 20));
  void* blas_ws = m.take(std::size_t(32) << 20);
  auto* col_buf = static_cast<float*>(m.take(col_cap * sizeof(float)));
  auto* d_rgb = static_cast<std::uint8_t*>(m.take(rgb_bytes));
  auto* d_a = static_cast<float*>(m.take(max_feat_elems * sizeof(float)));
  auto* d_b = static_cast<float*>(m.take(max_feat_elems * sizeof(float)));
  auto* d_tmp = static_cast<float*>(m.take(max_feat_elems * sizeof(float)));
  auto* d_res = static_cast<float*>(m.take(max_feat_elems * sizeof(float)));

  const Conv3dDev cin = upload_conv3d(impl_->dec_conv_in, m, stream);
  const Conv3dDev cout = upload_conv3d(impl_->dec_conv_out, m, stream);
  CUDA_CHECK(cudaMemcpyAsync(d_b, raw_lat.data(), raw_lat.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

  const bool causal_dec = impl_->cfg.causal_decoder;
  const conv::SpatialPadMode spad =
      (impl_->cfg.spatial_padding_mode == "reflect") ? conv::SpatialPadMode::reflect : conv::SpatialPadMode::zeros;

  int c = cin.in_c, t = lat.t, h = lat.h, w = lat.w;
  conv::run_conv3d_f32(d_b, t, h, w,
                       conv::Conv3dDesc{cin.w, cin.b, cin.in_c, cin.out_c, 3, 3, 3, 1, 1, 1, causal_dec, spad, false,
                                        true},
                       d_a, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
  c = cin.out_c;

  for (const auto& blk : impl_->dec_blocks) {
    if (blk.kind == "res_x") {
      for (const auto& rb_h : blk.res) {
        ResBlock3dDev rbd{upload_conv3d(rb_h.c1, m, stream), upload_conv3d(rb_h.c2, m, stream)};
        run_resnet3d_pixelnorm(d_a, d_tmp, d_res, c, t, h, w, rbd, causal_dec, true, spad, 1e-8f, col_buf, col_cap,
                               blas_ws, std::size_t(32) << 20, stream);
      }
    } else {
      const Conv3dDev us = upload_conv3d(blk.upsample, m, stream);
      const int st = (blk.kind.find("time") != std::string::npos || blk.kind.find("all") != std::string::npos) ? 2 : 1;
      const int sh = (blk.kind.find("space") != std::string::npos || blk.kind.find("all") != std::string::npos) ? 2 : 1;
      const int sw = sh;

      conv::run_conv3d_f32(d_a, t, h, w,
                           conv::Conv3dDesc{us.w, us.b, us.in_c, us.out_c, 3, 3, 3, 1, 1, 1, causal_dec, spad, false,
                                            true},
                           d_tmp, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
      conv::depth_to_space_3d_f32(d_tmp, us.out_c, t, h, w, st, sh, sw, st > 1, d_b, stream);

      const int out_c = us.out_c / (st * sh * sw);
      const int t_next = (st > 1) ? (2 * t - 1) : t;
      const int h_next = h * sh;
      const int w_next = w * sw;

      if (blk.residual) {
        const std::size_t next_vox = std::size_t(t_next) * h_next * w_next;
        conv::depth_to_space_3d_f32(d_a, c, t, h, w, st, sh, sw, st > 1, d_res, stream);
        conv::replicate_channel_residual_add_f32(d_res, c / (st * sh * sw), out_c, next_vox, d_b, stream);
      }

      std::swap(d_a, d_b);
      c = out_c;
      t = t_next;
      h = h_next;
      w = w_next;
    }
  }

  const int feat_vox = t * h * w;
  conv::pixel_norm_f32(d_a, 1, c, feat_vox, 1e-8f, d_tmp, stream);
  conv::silu_f32(d_tmp, d_tmp, std::size_t(c) * feat_vox, stream);
  conv::run_conv3d_f32(
      d_tmp, t, h, w,
      conv::Conv3dDesc{cout.w, cout.b, cout.in_c, cout.out_c, 3, 3, 3, 1, 1, 1, causal_dec, spad, false, true},
      d_b, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
  conv::unpatchify_spatial_f32(d_b, 3, t, h, w, impl_->cfg.patch_size, d_tmp, stream);
  conv::cthw_f32_to_rgb24(d_tmp, t, h * impl_->cfg.patch_size, w * impl_->cfg.patch_size, d_rgb, stream);

  std::vector<std::uint8_t> out(rgb_bytes);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), d_rgb, rgb_bytes, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return out;
}

// -------------------- AudioVaeVocoder --------------------

struct AudioVaeVocoder::Impl {
  AudioVaeConfig av_cfg;
  VocoderConfig voc_cfg;
  std::vector<float> mean, std_dev;
  std::vector<float> enc_stft_basis, enc_mel_basis;
  std::vector<float> bwe_stft_basis, bwe_mel_basis;

  Conv2dHost enc_conv_in, enc_conv_out;
  struct EncLevel {
    std::vector<ResBlock2dHost> blocks;
    bool has_down = false;
    Conv2dHost downsample;
  };
  std::vector<EncLevel> enc_down;
  ResBlock2dHost enc_mid1, enc_mid2;

  Conv2dHost dec_conv_in, dec_conv_out;
  ResBlock2dHost dec_mid1, dec_mid2;
  struct DecLevel {
    std::vector<ResBlock2dHost> blocks;
    bool has_up = false;
    Conv2dHost upsample;
  };
  std::vector<DecLevel> dec_up;

  VocoderStageHost voc_base, voc_bwe;

  static ResBlock2dHost load_res2d(const Safetensors& st, const std::string& pfx) {
    ResBlock2dHost rb;
    rb.c1 = load_conv2d_host(st, pfx + ".conv1");
    rb.c2 = load_conv2d_host(st, pfx + ".conv2");
    if (rb.c1.k_h != 3 || rb.c1.k_w != 3 || rb.c2.k_h != 3 || rb.c2.k_w != 3) {
      throw std::runtime_error("ltx23 audio_vae: expected 3x3 kernels at '" + pfx + "'");
    }
    if (st.has(pfx + ".nin_shortcut.conv.weight") || st.has(pfx + ".nin_shortcut.weight")) {
      rb.has_skip = true;
      rb.skip = load_conv2d_host(st, pfx + ".nin_shortcut");
      if (rb.skip.k_h != 1 || rb.skip.k_w != 1) {
        throw std::runtime_error("ltx23 audio_vae: expected 1x1 nin_shortcut at '" + pfx + "'");
      }
    }
    return rb;
  }

  Impl(const std::filesystem::path& path, const AudioVaeConfig& av, const VocoderConfig& voc)
      : av_cfg(av), voc_cfg(voc) {
    Safetensors file(path);
    mean = read_st_f32(file, "audio_vae.per_channel_statistics.mean-of-means");
    std_dev = read_st_f32(file, "audio_vae.per_channel_statistics.std-of-means");
    if (mean.size() != 128 || std_dev.size() != 128) {
      throw std::runtime_error("ltx23 audio_vae: expected 128 per-channel normalization entries");
    }
    for (std::size_t c = 0; c < 128; ++c) {
      if (!std::isfinite(mean[c]) || !std::isfinite(std_dev[c]) || std_dev[c] <= 0.0f) {
        throw std::runtime_error("ltx23 audio_vae: invalid per-channel stats");
      }
    }

    build_hann_stft_and_slaney_mel(av_cfg.n_fft, av_cfg.mel_bins, av_cfg.sample_rate, 0.0f, 8000.0f, enc_stft_basis,
                                   enc_mel_basis);

    enc_conv_in = load_conv2d_host(file, "audio_vae.encoder.conv_in");
    enc_conv_out = load_conv2d_host(file, "audio_vae.encoder.conv_out");
    if (enc_conv_in.in_c != 2 || enc_conv_out.out_c < 16 || enc_conv_in.k_h != 3 || enc_conv_in.k_w != 3 ||
        enc_conv_out.k_h != 3 || enc_conv_out.k_w != 3) {
      throw std::runtime_error("ltx23 audio_vae: unexpected encoder input/output channels or kernel");
    }
    enc_mid1 = load_res2d(file, "audio_vae.encoder.mid.block_1");
    enc_mid2 = load_res2d(file, "audio_vae.encoder.mid.block_2");
    for (std::size_t i = 0; i < av_cfg.ch_mult.size(); ++i) {
      const std::string dp = "audio_vae.encoder.down." + std::to_string(i);
      EncLevel el;
      for (int j = 0; j < av_cfg.num_res_blocks; ++j) {
        el.blocks.push_back(load_res2d(file, dp + ".block." + std::to_string(j)));
      }
      if (file.has(dp + ".downsample.conv.weight") || file.has(dp + ".downsample.weight")) {
        el.has_down = true;
        el.downsample = load_conv2d_host(file, dp + ".downsample");
        if (el.downsample.k_h != 3 || el.downsample.k_w != 3 ||
            el.downsample.w.size() != std::size_t(el.downsample.out_c) * el.downsample.in_c * 9u) {
          throw std::runtime_error("ltx23 audio_vae: downsample conv must be 3x3");
        }
      }
      enc_down.push_back(std::move(el));
    }

    dec_conv_in = load_conv2d_host(file, "audio_vae.decoder.conv_in");
    dec_conv_out = load_conv2d_host(file, "audio_vae.decoder.conv_out");
    if (dec_conv_in.in_c <= 0 || (128 % dec_conv_in.in_c) != 0 || dec_conv_out.out_c != 2 ||
        dec_conv_in.k_h != 3 || dec_conv_in.k_w != 3 || dec_conv_out.k_h != 3 || dec_conv_out.k_w != 3) {
      throw std::runtime_error("ltx23 audio_vae: unexpected decoder input/output channels or kernel");
    }
    dec_mid1 = load_res2d(file, "audio_vae.decoder.mid.block_1");
    dec_mid2 = load_res2d(file, "audio_vae.decoder.mid.block_2");
    dec_up.resize(av_cfg.ch_mult.size());
    for (std::size_t i = 0; i < av_cfg.ch_mult.size(); ++i) {
      const std::string up = "audio_vae.decoder.up." + std::to_string(i);
      auto& dl = dec_up[i];
      for (int j = 0; j < av_cfg.num_res_blocks + 1; ++j) {
        dl.blocks.push_back(load_res2d(file, up + ".block." + std::to_string(j)));
      }
      if (file.has(up + ".upsample.conv.conv.weight") || file.has(up + ".upsample.conv.weight")) {
        dl.has_up = true;
        dl.upsample = load_conv2d_host(
            file, file.has(up + ".upsample.conv.conv.weight") ? (up + ".upsample.conv.conv") : (up + ".upsample.conv"));
        if (dl.upsample.k_h != 3 || dl.upsample.k_w != 3 ||
            dl.upsample.w.size() != std::size_t(dl.upsample.out_c) * dl.upsample.in_c * 9u) {
          throw std::runtime_error("ltx23 audio_vae: upsample conv must be 3x3");
        }
      }
    }

    voc_base = load_vocoder_stage(file, "vocoder.vocoder", voc_cfg.base);
    if (voc_cfg.has_bwe && file.has("vocoder.bwe_generator.conv_pre.weight")) {
      voc_bwe = load_vocoder_stage(file, "vocoder.bwe_generator", voc_cfg.bwe);
      bwe_stft_basis = read_st_f32(file, "vocoder.mel_stft.stft_fn.forward_basis");
      bwe_mel_basis = read_st_f32(file, "vocoder.mel_stft.mel_basis");
    } else {
      voc_cfg.has_bwe = false;
    }
    file.advise_dontneed();
  }
};

AudioVaeVocoder::AudioVaeVocoder() = default;
AudioVaeVocoder::~AudioVaeVocoder() = default;

void AudioVaeVocoder::load(const std::filesystem::path& safetensors_path, const AudioVaeConfig& av_cfg,
                           const VocoderConfig& voc_cfg) {
  impl_ = std::make_unique<Impl>(safetensors_path, av_cfg, voc_cfg);
}

bool AudioVaeVocoder::is_loaded() const noexcept { return impl_ != nullptr; }
void AudioVaeVocoder::release() noexcept { impl_.reset(); }

AudioLatent AudioVaeVocoder::encode(const audio_codec::AudioBuffer& audio, int target_latent_frames,
                                    cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 audio_vae: not loaded");
  audio_codec::AudioBuffer resampled =
      (audio.sample_rate == impl_->av_cfg.sample_rate)
          ? audio
          : audio_codec::resample_audio(audio, impl_->av_cfg.sample_rate);
  std::vector<float> stereo_16k;
  const int samples = resampled.frames;
  stereo_16k.resize(std::size_t(2) * samples);
  for (int t = 0; t < samples; ++t) {
    stereo_16k[t] = resampled.planar[t];
    stereo_16k[samples + t] = (resampled.channels > 1) ? resampled.planar[samples + t] : resampled.planar[t];
  }

  const int mel_bins = impl_->av_cfg.mel_bins;
  const int pad = impl_->av_cfg.n_fft / 2;
  const int mel_frames = (samples + 2 * pad - impl_->av_cfg.n_fft) / impl_->av_cfg.hop_length + 1;
  const int max_feat = 512 * mel_frames * mel_bins;

  auto rb2_floats = [](const ResBlock2dHost& rb) -> std::size_t {
    return rb.c1.w.size() + rb.c1.b.size() + rb.c2.w.size() + rb.c2.b.size() +
           (rb.has_skip ? (rb.skip.w.size() + rb.skip.b.size()) : 0u);
  };
  std::size_t enc_w_floats = impl_->enc_stft_basis.size() + impl_->enc_mel_basis.size() +
                             impl_->enc_conv_in.w.size() + impl_->enc_conv_in.b.size() +
                             impl_->enc_conv_out.w.size() + impl_->enc_conv_out.b.size() +
                             rb2_floats(impl_->enc_mid1) + rb2_floats(impl_->enc_mid2);
  for (const auto& el : impl_->enc_down) {
    for (const auto& rb : el.blocks) enc_w_floats += rb2_floats(rb);
    if (el.has_down) enc_w_floats += el.downsample.w.size() + el.downsample.b.size();
  }

  StageMem m;
  const std::size_t col_cap = std::size_t(8) << 20;
  m.init(round_up(stereo_16k.size() * 4u, std::size_t(256)) +
         round_up(std::size_t(max_feat) * 4u * 4u, std::size_t(256)) +
         round_up(enc_w_floats * sizeof(float) + 65536u, std::size_t(256)) +
         round_up(col_cap * 4u, std::size_t(256)) + (std::size_t(32) << 20));
  void* blas_ws = m.take(std::size_t(32) << 20);
  auto* col_buf = static_cast<float*>(m.take(col_cap * 4u));
  auto* d_pcm = static_cast<float*>(m.take(stereo_16k.size() * 4u));
  auto* d_a = static_cast<float*>(m.take(std::size_t(max_feat) * 4u));
  auto* d_b = static_cast<float*>(m.take(std::size_t(max_feat) * 4u));
  auto* d_t1 = static_cast<float*>(m.take(std::size_t(max_feat) * 4u));
  auto* d_t2 = static_cast<float*>(m.take(std::size_t(max_feat) * 4u));

  const float* stft_b = m.upload(impl_->enc_stft_basis, stream);
  const float* mel_b = m.upload(impl_->enc_mel_basis, stream);
  CUDA_CHECK(cudaMemcpyAsync(d_pcm, stereo_16k.data(), stereo_16k.size() * 4u, cudaMemcpyHostToDevice, stream));
  conv::compute_mel_spectrogram_f32(d_pcm, 2, samples, impl_->av_cfg.sample_rate, impl_->av_cfg.n_fft,
                                    impl_->av_cfg.hop_length, mel_bins, 0.0f, 8000.0f,
                                    conv::MelPadMode::center_reflect, stft_b, mel_b, d_b, col_buf, col_cap, stream);

  // Transpose [2, mel_bins, mel_frames] -> [2, mel_frames, mel_bins] on host briefly so Conv2d H=time, W=freq.
  std::vector<float> h_mel(std::size_t(2) * mel_bins * mel_frames);
  CUDA_CHECK(cudaMemcpyAsync(h_mel.data(), d_b, h_mel.size() * 4u, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  std::vector<float> h_mel_t(h_mel.size());
  for (int ch = 0; ch < 2; ++ch) {
    for (int m_i = 0; m_i < mel_bins; ++m_i) {
      for (int t = 0; t < mel_frames; ++t) {
        h_mel_t[(std::size_t(ch) * mel_frames + t) * mel_bins + m_i] =
            h_mel[(std::size_t(ch) * mel_bins + m_i) * mel_frames + t];
      }
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_a, h_mel_t.data(), h_mel_t.size() * 4u, cudaMemcpyHostToDevice, stream));

  auto up_rb = [&](const ResBlock2dHost& h) {
    return ResBlock2dDev{upload_conv2d(h.c1, m, stream), upload_conv2d(h.c2, m, stream),
                         h.has_skip ? upload_conv2d(h.skip, m, stream) : Conv2dDev{}, h.has_skip};
  };
  const Conv2dDev cin = upload_conv2d(impl_->enc_conv_in, m, stream);
  const Conv2dDev cout = upload_conv2d(impl_->enc_conv_out, m, stream);

  int c = cin.in_c, h = mel_frames, w = mel_bins;
  conv::run_conv2d_f32(d_a, 1, h, w, conv::Conv2dDesc{cin.w, cin.b, cin.in_c, cin.out_c, 3, 3, 1, 1, 2, 0, 1, 1}, d_b,
                       col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
  std::swap(d_a, d_b);
  c = cin.out_c;

  for (const auto& lvl : impl_->enc_down) {
    for (const auto& rb_h : lvl.blocks) {
      const ResBlock2dDev rbd = up_rb(rb_h);
      run_resnet2d_audio(d_a, d_b, d_t1, d_t2, c, rbd.c1.out_c, h, w, rbd, col_buf, col_cap, blas_ws,
                         std::size_t(32) << 20, stream);
      std::swap(d_a, d_b);
      c = rbd.c1.out_c;
    }
    if (lvl.has_down) {
      if (lvl.downsample.k_h != 3 || lvl.downsample.k_w != 3 ||
          lvl.downsample.w.size() != std::size_t(lvl.downsample.out_c) * lvl.downsample.in_c * 9u) {
        throw std::runtime_error("ltx23 audio_vae: downsample conv kernel must be 3x3");
      }
      const Conv2dDev ds = upload_conv2d(lvl.downsample, m, stream);
      // CausalityAxis.HEIGHT downsample uses PyTorch pad=(0, 1, 2, 0): pad_t=2, pad_b=0, pad_l=0, pad_r=1.
      conv::run_conv2d_f32(d_a, 1, h, w, conv::Conv2dDesc{ds.w, ds.b, ds.in_c, ds.out_c, 3, 3, 2, 2, 2, 0, 0, 1}, d_b,
                           col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
      std::swap(d_a, d_b);
      h = (h + 2 - 3) / 2 + 1;
      w = (w + 1 - 3) / 2 + 1;
    }
  }

  for (const auto& mid_h : {impl_->enc_mid1, impl_->enc_mid2}) {
    const ResBlock2dDev rbd = up_rb(mid_h);
    run_resnet2d_audio(d_a, d_b, d_t1, d_t2, c, c, h, w, rbd, col_buf, col_cap, blas_ws, std::size_t(32) << 20,
                       stream);
    std::swap(d_a, d_b);
  }

  conv::pixel_norm_f32(d_a, 1, c, h * w, 1e-6f, d_t1, stream);
  conv::silu_f32(d_t1, d_t1, std::size_t(c) * h * w, stream);
  conv::run_conv2d_f32(d_t1, 1, h, w, conv::Conv2dDesc{cout.w, cout.b, cout.in_c, cout.out_c, 3, 3, 1, 1, 2, 0, 1, 1},
                       d_b, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);

  const int zc = impl_->av_cfg.z_channels;
  std::vector<float> raw_z(std::size_t(zc) * h * w);
  CUDA_CHECK(cudaMemcpyAsync(raw_z.data(), d_b, raw_z.size() * 4u, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  const int t_out = (target_latent_frames > 0) ? target_latent_frames : h;
  AudioLatent out;
  out.channels = zc * w;  // 8 * 16 = 128
  out.t = t_out;
  out.data.assign(std::size_t(out.channels) * t_out, 0.0f);
  for (int z = 0; z < zc; ++z) {
    for (int fb = 0; fb < w; ++fb) {
      const int ch = z * w + fb;
      const float mn = impl_->mean[static_cast<std::size_t>(ch)];
      const float inv_s = 1.0f / impl_->std_dev[static_cast<std::size_t>(ch)];
      for (int tt = 0; tt < std::min(h, t_out); ++tt) {
        const float v = raw_z[(std::size_t(z) * h + tt) * w + fb];
        out.data[std::size_t(ch) * t_out + tt] = (v - mn) * inv_s;
      }
    }
  }
  return out;
}

audio_codec::AudioBuffer AudioVaeVocoder::decode_mel_to_pcm(const float* mel_128_t, int t_mel, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 vocoder: not loaded");
  int rate16 = 1;
  for (int r : impl_->voc_cfg.base.upsample_rates) rate16 *= r;
  const int l_16k = t_mel * rate16;

  Arena blas_arena;
  blas_arena.resize(std::size_t(32) << 20);
  Arena pcm_arena;
  pcm_arena.resize(round_up(std::size_t(2) * l_16k * 4u, std::size_t(256)) +
                   round_up(std::size_t(128) * t_mel * 4u, std::size_t(256)));
  auto* d_mel = reinterpret_cast<float*>(pcm_arena.at(0));
  auto* d_pcm16 = d_mel + round_up(std::size_t(128) * t_mel, std::size_t(64));
  CUDA_CHECK(cudaMemcpyAsync(d_mel, mel_128_t, std::size_t(128) * t_mel * 4u, cudaMemcpyHostToDevice, stream));

  const int out16_len =
      run_vocoder_stage_f32(d_mel, t_mel, impl_->voc_base, impl_->voc_cfg.base, d_pcm16, l_16k, blas_arena.at(0),
                            std::size_t(32) << 20, stream);

  if (!impl_->voc_cfg.has_bwe) {
    audio_codec::AudioBuffer out;
    out.channels = 2;
    out.frames = out16_len;
    out.sample_rate = impl_->voc_cfg.input_sample_rate;
    out.planar.resize(std::size_t(2) * out16_len);
    CUDA_CHECK(cudaMemcpyAsync(out.planar.data(), d_pcm16, out.planar.size() * 4u, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    return out;
  }

  // Bandwidth extension: 16 kHz -> causal STFT mel(64, n_fft=512, hop=80) -> bwe_generator -> 48 kHz + Hann-sinc x3 skip.
  const int n_fft = impl_->voc_cfg.bwe_n_fft;
  const int hop = impl_->voc_cfg.bwe_hop_length;
  const int mels = impl_->voc_cfg.bwe_num_mels;
  const int padded16 = ((out16_len + hop - 1) / hop) * hop;
  const int t_bwe_mel = padded16 / hop;
  int rate48 = 1;
  for (int r : impl_->voc_cfg.bwe.upsample_rates) rate48 *= r;
  const int l_48k_max = std::max(t_bwe_mel * rate48, padded16 * 3);
  const int target_48k = out16_len * 3;
  const std::size_t mel_sc_floats = std::size_t(4) << 20;

  Arena bwe_arena;
  bwe_arena.resize(round_up(std::size_t(2) * padded16 * 4u, std::size_t(256)) +
                   round_up(std::size_t(2) * l_48k_max * 4u * 3u, std::size_t(256)) +
                   round_up(std::size_t(128) * t_bwe_mel * 4u, std::size_t(256)) +
                   round_up(impl_->bwe_stft_basis.size() * 4u, std::size_t(256)) +
                   round_up(impl_->bwe_mel_basis.size() * 4u, std::size_t(256)) +
                   round_up(mel_sc_floats * 4u, std::size_t(256)));
  std::byte* bp = bwe_arena.at(0);
  auto take_b = [&](std::size_t bytes) {
    void* p = bp;
    bp += round_up(bytes, std::size_t(256));
    return p;
  };
  auto* d_pcm16_pad = static_cast<float*>(take_b(std::size_t(2) * padded16 * 4u));
  auto* d_bwe_stft = static_cast<float*>(take_b(impl_->bwe_stft_basis.size() * 4u));
  auto* d_bwe_melb = static_cast<float*>(take_b(impl_->bwe_mel_basis.size() * 4u));
  auto* d_bwe_in = static_cast<float*>(take_b(std::size_t(128) * t_bwe_mel * 4u));
  auto* d_bwe_out = static_cast<float*>(take_b(std::size_t(2) * l_48k_max * 4u));
  auto* d_skip48 = static_cast<float*>(take_b(std::size_t(2) * l_48k_max * 4u));
  auto* d_mel_sc = static_cast<float*>(take_b(mel_sc_floats * 4u));

  CUDA_CHECK(cudaMemsetAsync(d_pcm16_pad, 0, std::size_t(2) * padded16 * 4u, stream));
  CUDA_CHECK(cudaMemcpy2DAsync(d_pcm16_pad, std::size_t(padded16) * 4u, d_pcm16, std::size_t(out16_len) * 4u,
                               std::size_t(out16_len) * 4u, 2, cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_bwe_stft, impl_->bwe_stft_basis.data(), impl_->bwe_stft_basis.size() * 4u,
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_bwe_melb, impl_->bwe_mel_basis.data(), impl_->bwe_mel_basis.size() * 4u,
                             cudaMemcpyHostToDevice, stream));
  conv::compute_mel_spectrogram_f32(d_pcm16_pad, 2, padded16, impl_->voc_cfg.input_sample_rate, n_fft, hop, mels, 0.0f,
                                    8000.0f, conv::MelPadMode::causal_zero, d_bwe_stft, d_bwe_melb, d_bwe_in, d_mel_sc,
                                    mel_sc_floats, stream);
  const int bwe_len = run_vocoder_stage_f32(d_bwe_in, t_bwe_mel, impl_->voc_bwe, impl_->voc_cfg.bwe, d_bwe_out,
                                            l_48k_max, blas_arena.at(0), std::size_t(32) << 20, stream);

  int skip_len = 0;
  conv::hann_sinc_resample_1d_f32(d_pcm16_pad, 2, padded16, impl_->voc_cfg.input_sample_rate,
                                  impl_->voc_cfg.output_sample_rate, d_skip48, &skip_len, stream);
  const int out48_len = std::min({target_48k, bwe_len, skip_len});

  audio_codec::AudioBuffer out;
  out.channels = 2;
  out.frames = out48_len;
  out.sample_rate = impl_->voc_cfg.output_sample_rate;
  std::vector<float> h_bwe(std::size_t(2) * bwe_len), h_skip(std::size_t(2) * skip_len);
  CUDA_CHECK(cudaMemcpyAsync(h_bwe.data(), d_bwe_out, h_bwe.size() * 4u, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(h_skip.data(), d_skip48, h_skip.size() * 4u, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  out.planar.resize(std::size_t(2) * out48_len);
  for (int ch = 0; ch < 2; ++ch) {
    for (int t = 0; t < out48_len; ++t) {
      const float s = h_skip[std::size_t(ch) * skip_len + t] + h_bwe[std::size_t(ch) * bwe_len + t];
      out.planar[std::size_t(ch) * out48_len + t] = std::clamp(s, -1.0f, 1.0f);
    }
  }
  return out;
}

audio_codec::AudioBuffer AudioVaeVocoder::decode(const AudioLatent& lat, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 audio_vae: not loaded");
  const int zc = impl_->av_cfg.z_channels;
  const int wf = impl_->av_cfg.latent_freq_bins;
  std::vector<float> z_in(std::size_t(zc) * lat.t * wf);
  for (int z = 0; z < zc; ++z) {
    for (int f = 0; f < wf; ++f) {
      const int ch = z * wf + f;
      const float mn = impl_->mean[static_cast<std::size_t>(ch)];
      const float sd = impl_->std_dev[static_cast<std::size_t>(ch)];
      for (int tt = 0; tt < lat.t; ++tt) {
        z_in[(std::size_t(z) * lat.t + tt) * wf + f] = lat.data[std::size_t(ch) * lat.t + tt] * sd + mn;
      }
    }
  }

  auto rb2_floats = [](const ResBlock2dHost& rb) -> std::size_t {
    return rb.c1.w.size() + rb.c1.b.size() + rb.c2.w.size() + rb.c2.b.size() +
           (rb.has_skip ? (rb.skip.w.size() + rb.skip.b.size()) : 0u);
  };
  std::size_t dec_w_floats = impl_->dec_conv_in.w.size() + impl_->dec_conv_in.b.size() +
                             impl_->dec_conv_out.w.size() + impl_->dec_conv_out.b.size() +
                             rb2_floats(impl_->dec_mid1) + rb2_floats(impl_->dec_mid2);
  for (const auto& dl : impl_->dec_up) {
    for (const auto& rb : dl.blocks) dec_w_floats += rb2_floats(rb);
    if (dl.has_up) dec_w_floats += dl.upsample.w.size() + dl.upsample.b.size();
  }

  const int max_h = lat.t * 4;
  const int max_w = impl_->av_cfg.mel_bins;
  const int max_feat = 512 * max_h * max_w;
  const std::size_t col_cap = std::size_t(8) << 20;

  StageMem m;
  m.init(round_up(std::size_t(max_feat) * 4u * 4u, std::size_t(256)) +
         round_up(dec_w_floats * sizeof(float) + 65536u, std::size_t(256)) +
         round_up(col_cap * 4u, std::size_t(256)) + (std::size_t(32) << 20));
  void* blas_ws = m.take(std::size_t(32) << 20);
  auto* col_buf = static_cast<float*>(m.take(col_cap * 4u));
  auto* d_a = static_cast<float*>(m.take(std::size_t(max_feat) * 4u));
  auto* d_b = static_cast<float*>(m.take(std::size_t(max_feat) * 4u));
  auto* d_t1 = static_cast<float*>(m.take(std::size_t(max_feat) * 4u));
  auto* d_t2 = static_cast<float*>(m.take(std::size_t(max_feat) * 4u));

  CUDA_CHECK(cudaMemcpyAsync(d_b, z_in.data(), z_in.size() * 4u, cudaMemcpyHostToDevice, stream));
  auto up_rb = [&](const ResBlock2dHost& h) {
    return ResBlock2dDev{upload_conv2d(h.c1, m, stream), upload_conv2d(h.c2, m, stream),
                         h.has_skip ? upload_conv2d(h.skip, m, stream) : Conv2dDev{}, h.has_skip};
  };
  const Conv2dDev cin = upload_conv2d(impl_->dec_conv_in, m, stream);
  const Conv2dDev cout = upload_conv2d(impl_->dec_conv_out, m, stream);

  int c = cin.in_c, h = lat.t, w = wf;
  conv::run_conv2d_f32(d_b, 1, h, w, conv::Conv2dDesc{cin.w, cin.b, cin.in_c, cin.out_c, 3, 3, 1, 1, 2, 0, 1, 1}, d_a,
                       col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
  c = cin.out_c;

  for (const auto& mid_h : {impl_->dec_mid1, impl_->dec_mid2}) {
    const ResBlock2dDev rbd = up_rb(mid_h);
    run_resnet2d_audio(d_a, d_b, d_t1, d_t2, c, c, h, w, rbd, col_buf, col_cap, blas_ws, std::size_t(32) << 20,
                       stream);
    std::swap(d_a, d_b);
  }

  for (int i = static_cast<int>(impl_->dec_up.size()) - 1; i >= 0; --i) {
    const auto& lvl = impl_->dec_up[static_cast<std::size_t>(i)];
    for (const auto& rb_h : lvl.blocks) {
      const ResBlock2dDev rbd = up_rb(rb_h);
      run_resnet2d_audio(d_a, d_b, d_t1, d_t2, c, rbd.c1.out_c, h, w, rbd, col_buf, col_cap, blas_ws,
                         std::size_t(32) << 20, stream);
      std::swap(d_a, d_b);
      c = rbd.c1.out_c;
    }
    if (lvl.has_up) {
      if (lvl.upsample.k_h != 3 || lvl.upsample.k_w != 3 ||
          lvl.upsample.w.size() != std::size_t(lvl.upsample.out_c) * lvl.upsample.in_c * 9u) {
        throw std::runtime_error("ltx23 audio_vae: upsample conv kernel must be 3x3");
      }
      conv::upsample_nearest2d_f32(d_a, 1, c, h, w, 2, false, d_b, stream);
      const int h_up = h * 2;
      const int w_up = w * 2;
      const Conv2dDev us = upload_conv2d(lvl.upsample, m, stream);
      conv::run_conv2d_f32(d_b, 1, h_up, w_up,
                           conv::Conv2dDesc{us.w, us.b, us.in_c, us.out_c, 3, 3, 1, 1, 2, 0, 1, 1}, d_t1, col_buf,
                           col_cap, blas_ws, std::size_t(32) << 20, stream);
      h = h_up - 1;
      w = w_up;
      CUDA_CHECK(cudaMemcpy2DAsync(d_a, std::size_t(h) * w * sizeof(float), d_t1 + w,
                                   std::size_t(h_up) * w * sizeof(float), std::size_t(h) * w * sizeof(float),
                                   static_cast<std::size_t>(c), cudaMemcpyDeviceToDevice, stream));
    }
  }

  conv::pixel_norm_f32(d_a, 1, c, h * w, 1e-6f, d_t1, stream);
  conv::silu_f32(d_t1, d_t1, std::size_t(c) * h * w, stream);
  conv::run_conv2d_f32(d_t1, 1, h, w, conv::Conv2dDesc{cout.w, cout.b, cout.in_c, cout.out_c, 3, 3, 1, 1, 2, 0, 1, 1},
                       d_b, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);

  std::vector<float> h_mel(std::size_t(2) * h * w);
  CUDA_CHECK(cudaMemcpyAsync(h_mel.data(), d_b, h_mel.size() * 4u, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  m.arena.release();

  // Rearrange [2, T_mel, 64] -> [128, T_mel] for Vocoder.
  std::vector<float> voc_in(h_mel.size());
  for (int ch = 0; ch < 2; ++ch) {
    for (int f = 0; f < w; ++f) {
      const int vc = ch * w + f;
      for (int tt = 0; tt < h; ++tt) {
        voc_in[std::size_t(vc) * h + tt] = h_mel[(std::size_t(ch) * h + tt) * w + f];
      }
    }
  }
  return decode_mel_to_pcm(voc_in.data(), h, stream);
}

// -------------------- LatentUpsampler --------------------

struct LatentUpsampler::Impl {
  LatentUpsamplerConfig cfg;
  Conv3dHost conv_in, conv_out;
  std::vector<float> norm_in_w, norm_in_b;
  std::vector<ResBlock3dHost> res_pre, res_post;
  std::vector<float> up0_w, up0_b;
  std::vector<int> up0_shape;

  explicit Impl(const std::filesystem::path& path, UpsamplerKind expected_kind) {
    Safetensors file(path);
    const bool has_meta = file.metadata().count("config") > 0;
    cfg = has_meta ? parse_upsampler_config_json(file.metadata().at("config")) : LatentUpsamplerConfig{};
    const int c_mid = cfg.mid_channels;
    auto check_rb = [&](const ResBlock3dHost& rb, const std::string& pfx) {
      if (rb.c1.in_c != c_mid || rb.c1.out_c != c_mid || rb.c2.in_c != c_mid || rb.c2.out_c != c_mid ||
          rb.norm1_w.size() != static_cast<std::size_t>(c_mid) ||
          rb.norm1_b.size() != static_cast<std::size_t>(c_mid) ||
          rb.norm2_w.size() != static_cast<std::size_t>(c_mid) ||
          rb.norm2_b.size() != static_cast<std::size_t>(c_mid)) {
        throw std::runtime_error("ltx23 upsampler: ResBlock shape mismatch at '" + pfx + "'");
      }
    };
    auto load_res = [&](const std::string& pfx) {
      ResBlock3dHost rb;
      rb.c1 = load_conv3d_host(file, pfx + ".conv1");
      rb.c2 = load_conv3d_host(file, pfx + ".conv2");
      rb.norm1_w = read_st_f32(file, pfx + ".norm1.weight");
      rb.norm1_b = read_st_f32(file, pfx + ".norm1.bias");
      rb.norm2_w = read_st_f32(file, pfx + ".norm2.weight");
      rb.norm2_b = read_st_f32(file, pfx + ".norm2.bias");
      check_rb(rb, pfx);
      return rb;
    };
    conv_in = load_conv3d_host(file, "initial_conv");
    norm_in_w = read_st_f32(file, "initial_norm.weight");
    norm_in_b = read_st_f32(file, "initial_norm.bias");
    conv_out = load_conv3d_host(file, "final_conv");
    auto require_k333 = [](const Conv3dHost& c, const char* what) {
      if (c.k_t != 3 || c.k_h != 3 || c.k_w != 3) {
        throw std::runtime_error(std::string("ltx23 upsampler: expected 3x3x3 kernel for ") + what);
      }
    };
    require_k333(conv_in, "initial_conv");
    require_k333(conv_out, "final_conv");
    if (conv_in.in_c != 128 || conv_in.out_c != c_mid || conv_out.in_c != c_mid || conv_out.out_c != 128 ||
        norm_in_w.size() != static_cast<std::size_t>(c_mid) || norm_in_b.size() != static_cast<std::size_t>(c_mid)) {
      throw std::runtime_error("ltx23 upsampler: initial/final layer shape mismatch");
    }
    for (int i = 0; i < cfg.num_blocks_per_stage; ++i) {
      auto r_pre = load_res("res_blocks." + std::to_string(i));
      require_k333(r_pre.c1, "res_blocks.conv1");
      require_k333(r_pre.c2, "res_blocks.conv2");
      res_pre.push_back(std::move(r_pre));
      auto r_post = load_res("post_upsample_res_blocks." + std::to_string(i));
      require_k333(r_post.c1, "post_upsample_res_blocks.conv1");
      require_k333(r_post.c2, "post_upsample_res_blocks.conv2");
      res_post.push_back(std::move(r_post));
    }
    const auto& u0 = file.at("upsampler.0.weight");
    up0_w = read_st_f32(file, "upsampler.0.weight");
    up0_b = opt_st_f32(file, "upsampler.0.bias");
    for (std::int64_t d : u0.shape) up0_shape.push_back(static_cast<int>(d));
    if (up0_shape.size() == 4) {
      if (has_meta && (!cfg.spatial_upsample || cfg.temporal_upsample)) {
        throw std::runtime_error("ltx23 upsampler: 4D spatial weights conflict with metadata");
      }
      if (up0_shape[0] != c_mid * 4 || up0_shape[1] != c_mid || up0_shape[2] != 3 || up0_shape[3] != 3 ||
          (!up0_b.empty() && up0_b.size() != static_cast<std::size_t>(c_mid) * 4u)) {
        throw std::runtime_error("ltx23 upsampler: spatial upsampler.0 shape/kernel mismatch");
      }
      cfg.spatial_upsample = true;
      cfg.temporal_upsample = false;
    } else if (up0_shape.size() == 5) {
      if (has_meta && (!cfg.temporal_upsample || cfg.spatial_upsample)) {
        throw std::runtime_error("ltx23 upsampler: 5D temporal weights conflict with metadata");
      }
      if (up0_shape[0] != c_mid * 2 || up0_shape[1] != c_mid || up0_shape[2] != 3 || up0_shape[3] != 3 ||
          up0_shape[4] != 3 || (!up0_b.empty() && up0_b.size() != static_cast<std::size_t>(c_mid) * 2u)) {
        throw std::runtime_error("ltx23 upsampler: temporal upsampler.0 shape/kernel mismatch");
      }
      cfg.spatial_upsample = false;
      cfg.temporal_upsample = true;
    } else {
      throw std::runtime_error("ltx23 upsampler: unsupported upsampler.0.weight rank");
    }
    if (expected_kind == UpsamplerKind::spatial && (!cfg.spatial_upsample || cfg.temporal_upsample)) {
      throw std::runtime_error("ltx23 upsampler: expected spatial upsampler checkpoint, got temporal");
    }
    if (expected_kind == UpsamplerKind::temporal && (!cfg.temporal_upsample || cfg.spatial_upsample)) {
      throw std::runtime_error("ltx23 upsampler: expected temporal upsampler checkpoint, got spatial");
    }
    file.advise_dontneed();
  }
};

LatentUpsampler::LatentUpsampler() = default;
LatentUpsampler::~LatentUpsampler() = default;

void LatentUpsampler::load(const std::filesystem::path& safetensors_path, UpsamplerKind expected_kind) {
  auto imp = std::make_unique<Impl>(safetensors_path, expected_kind);
  cfg_ = imp->cfg;
  impl_ = std::move(imp);
}

bool LatentUpsampler::is_loaded() const noexcept { return impl_ != nullptr; }
void LatentUpsampler::release() noexcept { impl_.reset(); }

VideoLatent LatentUpsampler::upsample(const VideoLatent& lat, const std::vector<float>& vae_mean,
                                      const std::vector<float>& vae_std, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 upsampler: not loaded");
  if (lat.channels != 128 || lat.t <= 0 || lat.h <= 0 || lat.w <= 0 ||
      lat.data.size() != std::size_t(128) * lat.t * lat.h * lat.w || vae_mean.size() < 128 || vae_std.size() < 128) {
    throw std::invalid_argument("ltx23 upsampler: invalid latent or normalization vector sizes");
  }
  const int c_mid = impl_->cfg.mid_channels;
  const int t_in = lat.t;
  const int h_in = lat.h;
  const int w_in = lat.w;
  const int t_out = impl_->cfg.temporal_upsample ? (t_in * 2 - 1) : t_in;
  const int h_out = impl_->cfg.spatial_upsample ? (h_in * 2) : h_in;
  const int w_out = impl_->cfg.spatial_upsample ? (w_in * 2) : w_in;

  std::vector<float> raw_in(lat.data.size());
  const int vox_in = t_in * h_in * w_in;
  for (int ch = 0; ch < lat.channels; ++ch) {
    for (int i = 0; i < vox_in; ++i) {
      raw_in[std::size_t(ch) * vox_in + i] = lat.data[std::size_t(ch) * vox_in + i] * vae_std[ch] + vae_mean[ch];
    }
  }

  const std::size_t max_elems = std::size_t(c_mid * (impl_->cfg.spatial_upsample ? 4 : 2)) * t_out * h_out * w_out;
  const std::size_t col_cap = std::size_t(24) << 20;

  std::size_t up_w_floats = impl_->conv_in.w.size() + impl_->conv_in.b.size() + impl_->conv_out.w.size() +
                            impl_->conv_out.b.size() + impl_->norm_in_w.size() + impl_->norm_in_b.size() +
                            impl_->up0_w.size() + impl_->up0_b.size();
  auto add_rb = [&](const ResBlock3dHost& rb) {
    up_w_floats += rb.c1.w.size() + rb.c1.b.size() + rb.c2.w.size() + rb.c2.b.size() +
                   rb.norm1_w.size() + rb.norm1_b.size() + rb.norm2_w.size() + rb.norm2_b.size();
  };
  for (const auto& rb : impl_->res_pre) add_rb(rb);
  for (const auto& rb : impl_->res_post) add_rb(rb);

  StageMem m;
  m.init((std::size_t(32) << 20) + round_up(max_elems * 4u * 4u, std::size_t(256)) +
         round_up(col_cap * 4u, std::size_t(256)) +
         round_up(up_w_floats * sizeof(float) + (std::size_t(2) << 20), std::size_t(256)));
  void* blas_ws = m.take(std::size_t(32) << 20);
  auto* col_buf = static_cast<float*>(m.take(col_cap * 4u));
  auto* d_a = static_cast<float*>(m.take(max_elems * 4u));
  auto* d_b = static_cast<float*>(m.take(max_elems * 4u));
  auto* d_tmp = static_cast<float*>(m.take(max_elems * 4u));
  auto* d_res = static_cast<float*>(m.take(max_elems * 4u));

  CUDA_CHECK(cudaMemcpyAsync(d_b, raw_in.data(), raw_in.size() * 4u, cudaMemcpyHostToDevice, stream));
  auto up_rb = [&](const ResBlock3dHost& h) {
    return ResBlock3dDev{upload_conv3d(h.c1, m, stream), upload_conv3d(h.c2, m, stream),
                         m.upload(h.norm1_w, stream),    m.upload(h.norm1_b, stream),
                         m.upload(h.norm2_w, stream),    m.upload(h.norm2_b, stream)};
  };
  const Conv3dDev cin = upload_conv3d(impl_->conv_in, m, stream);
  const Conv3dDev cout = upload_conv3d(impl_->conv_out, m, stream);
  const float* ni_w = m.upload(impl_->norm_in_w, stream);
  const float* ni_b = m.upload(impl_->norm_in_b, stream);

  conv::run_conv3d_f32(
      d_b, t_in, h_in, w_in,
      conv::Conv3dDesc{cin.w, cin.b, cin.in_c, cin.out_c, 3, 3, 3, 1, 1, 1, false, conv::SpatialPadMode::zeros, false},
      d_a, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
  conv::group_norm_f32(d_a, 1, c_mid, t_in * h_in * w_in, 32, 1e-5f, ni_w, ni_b, true, d_a, stream);

  for (const auto& rb : impl_->res_pre) {
    run_resnet3d_groupnorm(d_a, d_tmp, d_res, c_mid, t_in, h_in, w_in, up_rb(rb), 32, col_buf, col_cap, blas_ws,
                           std::size_t(32) << 20, stream);
  }

  const float* u0w = m.upload(impl_->up0_w, stream);
  const float* u0b = m.upload(impl_->up0_b, stream);
  if (impl_->cfg.spatial_upsample) {
    // 2D conv over [T, C, H, W] -> [T, C*4, H, W] followed by PixelShuffle(2) -> [C, T, H*2, W*2].
    // Transpose [C, T, H, W] -> [T, C, H, W] into d_res cleanly via patch/loop on host or per-channel frame copy.
    for (int tt = 0; tt < t_in; ++tt) {
      // Strided [C, T, HW] slice -> pack [C, H, W] per frame tt:
      for (int ch = 0; ch < c_mid; ++ch) {
        CUDA_CHECK(cudaMemcpyAsync(d_res + (std::size_t(tt) * c_mid + ch) * (h_in * w_in),
                                   d_a + (std::size_t(ch) * t_in + tt) * (h_in * w_in),
                                   std::size_t(h_in) * w_in * 4u, cudaMemcpyDeviceToDevice, stream));
      }
    }
    conv::Conv2dDesc d2{u0w, u0b, c_mid, c_mid * 4, 3, 3, 1, 1, 1, 1, 1, 1, false};
    conv::run_conv2d_f32(d_res, t_in, h_in, w_in, d2, d_tmp, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
    conv::pixel_shuffle_2d_f32(d_tmp, t_in, c_mid, h_in, w_in, 2, d_b, stream);
    // Unpack [T, C, H*2, W*2] -> [C, T, H*2, W*2] into d_a:
    for (int tt = 0; tt < t_out; ++tt) {
      for (int ch = 0; ch < c_mid; ++ch) {
        CUDA_CHECK(cudaMemcpyAsync(d_a + (std::size_t(ch) * t_out + tt) * (h_out * w_out),
                                   d_b + (std::size_t(tt) * c_mid + ch) * (h_out * w_out),
                                   std::size_t(h_out) * w_out * 4u, cudaMemcpyDeviceToDevice, stream));
      }
    }
  } else {
    // Temporal upsampler: 3D conv [C -> C*2] -> DepthToSpace(2, 1, 1) with drop_first_frame = true!
    conv::run_conv3d_f32(
        d_a, t_in, h_in, w_in,
        conv::Conv3dDesc{u0w, u0b, c_mid, c_mid * 2, 3, 3, 3, 1, 1, 1, false, conv::SpatialPadMode::zeros, false},
        d_tmp, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);
    conv::depth_to_space_3d_f32(d_tmp, c_mid * 2, t_in, h_in, w_in, 2, 1, 1, true, d_a, stream);
  }

  for (const auto& rb : impl_->res_post) {
    run_resnet3d_groupnorm(d_a, d_tmp, d_res, c_mid, t_out, h_out, w_out, up_rb(rb), 32, col_buf, col_cap, blas_ws,
                           std::size_t(32) << 20, stream);
  }

  conv::run_conv3d_f32(
      d_a, t_out, h_out, w_out,
      conv::Conv3dDesc{cout.w, cout.b, cout.in_c, cout.out_c, 3, 3, 3, 1, 1, 1, false, conv::SpatialPadMode::zeros, false},
      d_b, col_buf, col_cap, blas_ws, std::size_t(32) << 20, stream);

  std::vector<float> raw_out(std::size_t(128) * t_out * h_out * w_out);
  CUDA_CHECK(cudaMemcpyAsync(raw_out.data(), d_b, raw_out.size() * 4u, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  const int vox_out = t_out * h_out * w_out;
  VideoLatent out;
  out.channels = 128;
  out.t = t_out;
  out.h = h_out;
  out.w = w_out;
  out.data.resize(raw_out.size());
  for (int ch = 0; ch < 128; ++ch) {
    const float mn = vae_mean[static_cast<std::size_t>(ch)];
    const float inv_s = 1.0f / vae_std[static_cast<std::size_t>(ch)];
    for (int i = 0; i < vox_out; ++i) {
      out.data[std::size_t(ch) * vox_out + i] = (raw_out[std::size_t(ch) * vox_out + i] - mn) * inv_s;
    }
  }
  return out;
}

}  // namespace h3::ltx23
