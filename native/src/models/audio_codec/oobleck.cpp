#include "models/audio_codec/oobleck.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::audio_codec {

namespace {

std::vector<float> read_f32_vec(const Safetensors& sf, std::string_view name) {
  const TensorView& tv = sf.at(name);
  std::size_t count = 1;
  for (std::int64_t d : tv.shape) count *= static_cast<std::size_t>(d);
  std::vector<float> out(count);
  read_into(sf, name, out.data(), count);
  return out;
}

std::vector<float> load_weight_norm_f32(const Safetensors& sf, const std::string& prefix,
                                        std::int64_t d0, std::int64_t d1, std::int64_t d2) {
  const std::string wg_key = prefix + ".weight_g";
  const std::string wv_key = prefix + ".weight_v";
  if (!sf.has(wg_key) || !sf.has(wv_key)) {
    const std::string w_key = prefix + ".weight";
    if (!sf.has(w_key)) {
      throw std::runtime_error("oobleck: missing weights for " + prefix);
    }
    const TensorView& tv = sf.at(w_key);
    if (tv.shape.size() != 3 || tv.shape[0] != d0 || tv.shape[1] != d1 || tv.shape[2] != d2) {
      throw std::runtime_error("oobleck: unexpected weight shape on " + w_key);
    }
    return read_f32_vec(sf, w_key);
  }

  const TensorView& vg = sf.at(wg_key);
  const TensorView& vv = sf.at(wv_key);
  if (vv.shape.size() != 3 || vv.shape[0] != d0 || vv.shape[1] != d1 || vv.shape[2] != d2) {
    throw std::runtime_error("oobleck: unexpected weight_v shape on " + wv_key);
  }
  if (vg.shape.empty() || vg.shape[0] != d0) {
    throw std::runtime_error("oobleck: unexpected weight_g shape on " + wg_key);
  }

  const std::vector<float> g = read_f32_vec(sf, wg_key);
  std::vector<float> v = read_f32_vec(sf, wv_key);
  const std::size_t row_elems = static_cast<std::size_t>(d1) * static_cast<std::size_t>(d2);
  for (std::int64_t o = 0; o < d0; ++o) {
    const std::size_t off = static_cast<std::size_t>(o) * row_elems;
    double norm2 = 0.0;
    for (std::size_t j = 0; j < row_elems; ++j) {
      const double vj = static_cast<double>(v[off + j]);
      norm2 += vj * vj;
    }
    const double norm = std::sqrt(norm2);
    const double scale = (norm > 0.0) ? (static_cast<double>(g[static_cast<std::size_t>(o)]) / norm) : 0.0;
    for (std::size_t j = 0; j < row_elems; ++j) {
      v[off + j] = static_cast<float>(static_cast<double>(v[off + j]) * scale);
    }
  }
  return v;
}

}  // namespace

int OobleckConfig::hop_length() const {
  int prod = 1;
  for (int r : downsampling_ratios) prod *= r;
  return prod;
}

OobleckConfig load_oobleck_config(const std::filesystem::path& config_json) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) throw std::runtime_error("oobleck: cannot open " + config_json.string());
  const auto j = nlohmann::json::parse(in);
  OobleckConfig c;
  c.audio_channels = j.value("audio_channels", c.audio_channels);
  c.encoder_hidden_size = j.value("encoder_hidden_size", c.encoder_hidden_size);
  c.decoder_channels = j.value("decoder_channels", c.decoder_channels);
  c.decoder_input_channels = j.value("decoder_input_channels", c.decoder_input_channels);
  c.sampling_rate = j.value("sampling_rate", c.sampling_rate);
  if (j.contains("downsampling_ratios")) {
    c.downsampling_ratios = j.at("downsampling_ratios").get<std::vector<int>>();
  }
  if (j.contains("channel_multiples")) {
    c.channel_multiples = j.at("channel_multiples").get<std::vector<int>>();
  }
  if (c.downsampling_ratios.empty() || c.channel_multiples.size() != c.downsampling_ratios.size()) {
    throw std::runtime_error("oobleck: mismatched downsampling_ratios / channel_multiples");
  }
  return c;
}

AutoencoderOobleck::~AutoencoderOobleck() { release(); }

void AutoencoderOobleck::release() {
  loaded_ = false;
  enc_blocks_.clear();
  dec_blocks_.clear();
  work_arena_.release();
  weights_arena_.release();
  ws_ct_cap_ = 0;
  ct_a_ = nullptr;
  ct_b_ = nullptr;
  ct_res_ = nullptr;
  col_buf_ = nullptr;
  blas_ws_ = nullptr;
}

void AutoencoderOobleck::release_workspace() {
  work_arena_.release();
  ws_ct_cap_ = 0;
  ct_a_ = nullptr;
  ct_b_ = nullptr;
  ct_res_ = nullptr;
  col_buf_ = nullptr;
  blas_ws_ = nullptr;
}

void AutoencoderOobleck::load(const std::filesystem::path& vae_dir, cudaStream_t stream) {
  release();
  cfg_ = load_oobleck_config(vae_dir / "config.json");
  hop_length_ = cfg_.hop_length();

  const std::filesystem::path weights_path = vae_dir / "diffusion_pytorch_model.safetensors";
  const Safetensors sf(weights_path);

  struct Upload {
    std::vector<float> host;
    const float** target = nullptr;
  };
  std::vector<Upload> uploads;
  uploads.reserve(256);

  auto add_vec = [&](std::vector<float> v, const float*& ptr) {
    uploads.push_back(Upload{std::move(v), &ptr});
  };

  auto add_snake = [&](const std::string& prefix, int channels, ops::Snake1dF32& s) {
    s.channels = channels;
    std::vector<float> alpha = read_f32_vec(sf, prefix + ".alpha");
    std::vector<float> beta = read_f32_vec(sf, prefix + ".beta");
    if (int(alpha.size()) != channels || int(beta.size()) != channels) {
      throw std::runtime_error("oobleck: unexpected Snake1d size at " + prefix);
    }
    for (int i = 0; i < channels; ++i) {
      alpha[i] = std::exp(alpha[i]);
      beta[i] = 1.0f / (std::exp(beta[i]) + 1e-9f);
    }
    add_vec(std::move(alpha), s.alpha);
    add_vec(std::move(beta), s.inv_beta);
  };

  auto add_conv1d = [&](const std::string& prefix, int in_c, int out_c, int k, int s, int d, int pad,
                        ops::Conv1dF32& c) {
    c.in_c = in_c;
    c.out_c = out_c;
    c.kernel_size = k;
    c.stride = s;
    c.dilation = d;
    c.left_pad = pad;
    c.right_pad = pad;
    c.pad_mode = ops::PadMode::zero;
    add_vec(load_weight_norm_f32(sf, prefix, out_c, in_c, k), c.weight);
    if (sf.has(prefix + ".bias")) {
      add_vec(read_f32_vec(sf, prefix + ".bias"), c.bias);
    } else {
      c.bias = nullptr;
    }
  };

  auto add_transconv1d = [&](const std::string& prefix, int in_c, int out_c, int k, int s, int pad,
                             ops::TransConv1dF32& tc) {
    tc.in_c = in_c;
    tc.out_c = out_c;
    tc.kernel_size = k;
    tc.stride = s;
    tc.left_pad = pad;
    tc.right_pad = pad;
    tc.out_pad = 0;
    add_vec(load_weight_norm_f32(sf, prefix, in_c, out_c, k), tc.weight);
    if (sf.has(prefix + ".bias")) {
      add_vec(read_f32_vec(sf, prefix + ".bias"), tc.bias);
    } else {
      tc.bias = nullptr;
    }
  };

  auto add_res_unit = [&](const std::string& prefix, int dim, int dil, ResidualUnit& ru) {
    add_snake(prefix + ".snake1", dim, ru.snake1);
    add_conv1d(prefix + ".conv1", dim, dim, 7, 1, dil, 3 * dil, ru.conv1);
    add_snake(prefix + ".snake2", dim, ru.snake2);
    add_conv1d(prefix + ".conv2", dim, dim, 1, 1, 1, 0, ru.conv2);
  };

  std::vector<int> ch_mult{1};
  ch_mult.insert(ch_mult.end(), cfg_.channel_multiples.begin(), cfg_.channel_multiples.end());
  const int n_blocks = static_cast<int>(cfg_.downsampling_ratios.size());

  // Encoder
  add_conv1d("encoder.conv1", cfg_.audio_channels, cfg_.encoder_hidden_size, 7, 1, 1, 3, enc_conv1_);
  enc_blocks_.resize(n_blocks);
  constexpr int dilations[3] = {1, 3, 9};
  for (int i = 0; i < n_blocks; ++i) {
    const int in_d = cfg_.encoder_hidden_size * ch_mult[i];
    const int out_d = cfg_.encoder_hidden_size * ch_mult[i + 1];
    const int stride = cfg_.downsampling_ratios[i];
    const int pad = (stride + 1) / 2;
    const std::string p = "encoder.block." + std::to_string(i);
    for (int r = 0; r < 3; ++r) {
      add_res_unit(p + ".res_unit" + std::to_string(r + 1), in_d, dilations[r], enc_blocks_[i].res[r]);
    }
    add_snake(p + ".snake1", in_d, enc_blocks_[i].snake1);
    add_conv1d(p + ".conv1", in_d, out_d, 2 * stride, stride, 1, pad, enc_blocks_[i].conv1);
  }
  const int enc_top_d = cfg_.encoder_hidden_size * ch_mult.back();
  add_snake("encoder.snake1", enc_top_d, enc_snake1_);
  add_conv1d("encoder.conv2", enc_top_d, cfg_.encoder_hidden_size, 3, 1, 1, 1, enc_conv2_);

  // Decoder
  add_conv1d("decoder.conv1", cfg_.decoder_input_channels, cfg_.decoder_channels * ch_mult.back(), 7, 1, 1, 3, dec_conv1_);
  dec_blocks_.resize(n_blocks);
  for (int i = 0; i < n_blocks; ++i) {
    const int stride = cfg_.downsampling_ratios[n_blocks - 1 - i];
    const int pad = (stride + 1) / 2;
    const int in_d = cfg_.decoder_channels * ch_mult[n_blocks - i];
    const int out_d = cfg_.decoder_channels * ch_mult[n_blocks - 1 - i];
    const std::string p = "decoder.block." + std::to_string(i);
    add_snake(p + ".snake1", in_d, dec_blocks_[i].snake1);
    add_transconv1d(p + ".conv_t1", in_d, out_d, 2 * stride, stride, pad, dec_blocks_[i].conv_t1);
    for (int r = 0; r < 3; ++r) {
      add_res_unit(p + ".res_unit" + std::to_string(r + 1), out_d, dilations[r], dec_blocks_[i].res[r]);
    }
  }
  add_snake("decoder.snake1", cfg_.decoder_channels, dec_snake1_);
  add_conv1d("decoder.conv2", cfg_.decoder_channels, cfg_.audio_channels, 7, 1, 1, 3, dec_conv2_);

  Bump mb = Bump::measure();
  for (const auto& u : uploads) mb.alloc<float>(u.host.size());
  weights_arena_.resize(mb.bytes());

  std::vector<float> staged(mb.bytes() / sizeof(float));
  Bump wb = Bump::over(weights_arena_.at(0), weights_arena_.capacity());
  std::size_t off_elems = 0;
  for (const auto& u : uploads) {
    float* dst = wb.alloc<float>(u.host.size());
    std::copy(u.host.begin(), u.host.end(), staged.data() + off_elems);
    *u.target = dst;
    off_elems += u.host.size();
  }
  CUDA_CHECK(cudaMemcpyAsync(weights_arena_.at(0), staged.data(), off_elems * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  sf.advise_dontneed();
  loaded_ = true;
}

void AutoencoderOobleck::ensure_workspace(std::size_t max_ct_elems) {
  if (work_arena_.capacity() > 0 && max_ct_elems <= ws_ct_cap_) return;
  ws_ct_cap_ = std::max(max_ct_elems, std::size_t(cfg_.decoder_channels) * 32768);
  auto layout = [&](Bump& b) {
    b.alloc<float>(ws_ct_cap_);
    b.alloc<float>(ws_ct_cap_);
    b.alloc<float>(ws_ct_cap_);
    b.alloc<float>(k_col_floats);
    b.alloc<std::byte>(k_blas_ws_bytes);
  };
  Bump m = Bump::measure();
  layout(m);
  work_arena_.resize(m.bytes());

  Bump p = Bump::over(work_arena_.at(0), work_arena_.capacity());
  ct_a_ = p.alloc<float>(ws_ct_cap_);
  ct_b_ = p.alloc<float>(ws_ct_cap_);
  ct_res_ = p.alloc<float>(ws_ct_cap_);
  col_buf_ = p.alloc<float>(k_col_floats);
  blas_ws_ = p.alloc<std::byte>(k_blas_ws_bytes);
}

int AutoencoderOobleck::encode_chunk_gpu(const float* audio_ct, int samples, bool sample_posterior,
                                         std::uint64_t seed, float* out_latents_host_ct, cudaStream_t stream) {
  // Track max CT buffer size across encoder stages.
  std::size_t max_ct = std::size_t(cfg_.audio_channels) * samples;
  int t = ops::conv1d_out_len(samples, enc_conv1_);
  max_ct = std::max(max_ct, std::size_t(enc_conv1_.out_c) * t);
  for (const auto& blk : enc_blocks_) {
    max_ct = std::max(max_ct, std::size_t(blk.conv1.in_c) * t);
    t = ops::conv1d_out_len(t, blk.conv1);
    max_ct = std::max(max_ct, std::size_t(blk.conv1.out_c) * t);
  }
  const int t_lat = ops::conv1d_out_len(t, enc_conv2_);
  max_ct = std::max(max_ct, std::size_t(enc_conv2_.out_c) * t_lat);

  ensure_workspace(max_ct);
  float* cur = ct_a_;
  float* alt = ct_b_;

  CUDA_CHECK(cudaMemcpyAsync(alt, audio_ct, std::size_t(cfg_.audio_channels) * samples * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  ops::run_conv1d(alt, samples, enc_conv1_, cur, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
  int t_cur = ops::conv1d_out_len(samples, enc_conv1_);

  for (const auto& blk : enc_blocks_) {
    for (int r = 0; r < 3; ++r) {
      const auto& ru = blk.res[r];
      CUDA_CHECK(cudaMemcpyAsync(ct_res_, cur, std::size_t(ru.conv1.in_c) * t_cur * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
      ops::snake1d_inplace_f32(cur, ru.snake1, t_cur, stream);
      ops::run_conv1d(cur, t_cur, ru.conv1, alt, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
      const int t_mid = ops::conv1d_out_len(t_cur, ru.conv1);
      ops::snake1d_inplace_f32(alt, ru.snake2, t_mid, stream);
      ops::run_conv1d(alt, t_mid, ru.conv2, cur, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
      const int t_res_out = ops::conv1d_out_len(t_mid, ru.conv2);
      if (t_res_out != t_cur) {
        throw std::runtime_error("oobleck: unexpected residual unit length mismatch");
      }
      ops::f32_add_inplace(cur, ct_res_, std::size_t(ru.conv2.out_c) * t_cur, stream);
    }
    ops::snake1d_inplace_f32(cur, blk.snake1, t_cur, stream);
    ops::run_conv1d(cur, t_cur, blk.conv1, alt, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
    std::swap(cur, alt);
    t_cur = ops::conv1d_out_len(t_cur, blk.conv1);
  }

  ops::snake1d_inplace_f32(cur, enc_snake1_, t_cur, stream);
  ops::run_conv1d(cur, t_cur, enc_conv2_, alt, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
  const int t_final = ops::conv1d_out_len(t_cur, enc_conv2_);
  const int lat_ch = cfg_.latent_channels();

  if (sample_posterior) {
    ops::softplus_std_sample_f32(alt, alt + std::size_t(lat_ch) * t_final, ct_res_,
                                 lat_ch, t_final, 1e-4f, seed, stream);
    CUDA_CHECK(cudaMemcpyAsync(out_latents_host_ct, ct_res_, std::size_t(lat_ch) * t_final * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
  } else {
    // OobleckDiagonalGaussianDistribution::mode() == first half (mean)
    CUDA_CHECK(cudaMemcpyAsync(out_latents_host_ct, alt, std::size_t(lat_ch) * t_final * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
  }
  gpu::sync_download(stream);
  return t_final;
}

int AutoencoderOobleck::decode_chunk_gpu(const float* latents_ct, int frames, float* out_audio_host_ct,
                                         cudaStream_t stream) {
  std::size_t max_ct = std::size_t(cfg_.decoder_input_channels) * frames;
  int t = ops::conv1d_out_len(frames, dec_conv1_);
  max_ct = std::max(max_ct, std::size_t(dec_conv1_.out_c) * t);
  for (const auto& blk : dec_blocks_) {
    t = ops::transconv1d_out_len(t, blk.conv_t1);
    max_ct = std::max(max_ct, std::size_t(blk.conv_t1.out_c) * t);
  }
  const int t_audio = ops::conv1d_out_len(t, dec_conv2_);
  max_ct = std::max(max_ct, std::size_t(dec_conv2_.out_c) * t_audio);

  ensure_workspace(max_ct);
  float* cur = ct_a_;
  float* alt = ct_b_;

  CUDA_CHECK(cudaMemcpyAsync(alt, latents_ct, std::size_t(cfg_.decoder_input_channels) * frames * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  ops::run_conv1d(alt, frames, dec_conv1_, cur, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
  int t_cur = ops::conv1d_out_len(frames, dec_conv1_);

  for (const auto& blk : dec_blocks_) {
    ops::snake1d_inplace_f32(cur, blk.snake1, t_cur, stream);
    ops::run_transconv1d(cur, t_cur, blk.conv_t1, alt, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
    std::swap(cur, alt);
    t_cur = ops::transconv1d_out_len(t_cur, blk.conv_t1);

    for (int r = 0; r < 3; ++r) {
      const auto& ru = blk.res[r];
      CUDA_CHECK(cudaMemcpyAsync(ct_res_, cur, std::size_t(ru.conv1.in_c) * t_cur * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
      ops::snake1d_inplace_f32(cur, ru.snake1, t_cur, stream);
      ops::run_conv1d(cur, t_cur, ru.conv1, alt, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
      const int t_mid = ops::conv1d_out_len(t_cur, ru.conv1);
      ops::snake1d_inplace_f32(alt, ru.snake2, t_mid, stream);
      ops::run_conv1d(alt, t_mid, ru.conv2, cur, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
      const int t_res_out = ops::conv1d_out_len(t_mid, ru.conv2);
      if (t_res_out != t_cur) {
        throw std::runtime_error("oobleck: unexpected decoder residual unit length mismatch");
      }
      ops::f32_add_inplace(cur, ct_res_, std::size_t(ru.conv2.out_c) * t_cur, stream);
    }
  }

  ops::snake1d_inplace_f32(cur, dec_snake1_, t_cur, stream);
  ops::run_conv1d(cur, t_cur, dec_conv2_, alt, col_buf_, k_col_floats, blas_ws_, k_blas_ws_bytes, use_tf32_, stream);
  const int t_final = ops::conv1d_out_len(t_cur, dec_conv2_);
  CUDA_CHECK(cudaMemcpyAsync(out_audio_host_ct, alt, std::size_t(cfg_.audio_channels) * t_final * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return t_final;
}

std::vector<float> AutoencoderOobleck::encode(const float* audio_ct, int channels, int samples,
                                              bool sample_posterior, std::uint64_t seed,
                                              int* out_frames, cudaStream_t stream,
                                              int chunk_samples, int overlap_samples) {
  if (!loaded_) throw std::runtime_error("oobleck: encode called before load");
  if (!audio_ct || channels != cfg_.audio_channels || samples <= 0) {
    throw std::invalid_argument("oobleck: invalid encode input shape");
  }

  const int lat_c = cfg_.latent_channels();
  if (samples <= chunk_samples) {
    const int est_frames = samples / hop_length_ + 4;
    std::vector<float> tmp(std::size_t(lat_c) * est_frames);
    const int n_frames = encode_chunk_gpu(audio_ct, samples, sample_posterior, seed, tmp.data(), stream);
    tmp.resize(std::size_t(lat_c) * n_frames);
    if (out_frames) *out_frames = n_frames;
    return tmp;
  }

  const int stride = chunk_samples - 2 * overlap_samples;
  if (stride <= 0) throw std::invalid_argument("oobleck: chunk_samples must exceed 2 * overlap_samples");
  const int num_steps = (samples + stride - 1) / stride;
  std::vector<std::vector<float>> cores;
  std::vector<int> core_lengths;
  cores.reserve(num_steps);
  core_lengths.reserve(num_steps);
  int total_frames = 0;

  for (int i = 0; i < num_steps; ++i) {
    const int core_start = i * stride;
    const int core_end = std::min(core_start + stride, samples);
    const int win_start = std::max(0, core_start - overlap_samples);
    const int win_end = std::min(samples, core_end + overlap_samples);
    const int win_samples = win_end - win_start;

    std::vector<float> win_buf(std::size_t(channels) * win_samples);
    for (int c = 0; c < channels; ++c) {
      std::copy_n(audio_ct + std::size_t(c) * samples + win_start, win_samples,
                  win_buf.data() + std::size_t(c) * win_samples);
    }

    std::vector<float> chunk_lat(std::size_t(lat_c) * (win_samples / hop_length_ + 8));
    const int lat_len = encode_chunk_gpu(win_buf.data(), win_samples, sample_posterior,
                                         seed + std::uint64_t(i), chunk_lat.data(), stream);
    const double ds = double(win_samples) / double(lat_len);
    const int trim_start = static_cast<int>(std::llround(double(core_start - win_start) / ds));
    const int trim_end = static_cast<int>(std::llround(double(win_end - core_end) / ds));
    const int end_idx = (trim_end > 0) ? (lat_len - trim_end) : lat_len;
    const int core_len = std::max(0, end_idx - trim_start);

    std::vector<float> core(std::size_t(lat_c) * core_len);
    for (int c = 0; c < lat_c; ++c) {
      std::copy_n(chunk_lat.data() + std::size_t(c) * lat_len + trim_start, core_len,
                  core.data() + std::size_t(c) * core_len);
    }
    cores.push_back(std::move(core));
    core_lengths.push_back(core_len);
    total_frames += core_len;
  }

  std::vector<float> out(std::size_t(lat_c) * total_frames);
  int pos = 0;
  for (int i = 0; i < num_steps; ++i) {
    const int cl = core_lengths[i];
    for (int c = 0; c < lat_c; ++c) {
      std::copy_n(cores[i].data() + std::size_t(c) * cl, cl,
                  out.data() + std::size_t(c) * total_frames + pos);
    }
    pos += cl;
  }
  if (out_frames) *out_frames = total_frames;
  return out;
}

std::vector<float> AutoencoderOobleck::decode(const float* latents_ct, int latent_channels, int frames,
                                              int* out_samples, cudaStream_t stream,
                                              int chunk_frames, int overlap_frames) {
  if (!loaded_) throw std::runtime_error("oobleck: decode called before load");
  if (!latents_ct || latent_channels != cfg_.latent_channels() || frames <= 0) {
    throw std::invalid_argument("oobleck: invalid decode input shape");
  }

  const int audio_c = cfg_.audio_channels;
  if (frames <= chunk_frames) {
    std::vector<float> out(std::size_t(audio_c) * frames * hop_length_);
    const int n_samples = decode_chunk_gpu(latents_ct, frames, out.data(), stream);
    out.resize(std::size_t(audio_c) * n_samples);
    if (out_samples) *out_samples = n_samples;
    return out;
  }

  const int stride = chunk_frames - 2 * overlap_frames;
  if (stride <= 0) throw std::invalid_argument("oobleck: chunk_frames must exceed 2 * overlap_frames");
  const int num_steps = (frames + stride - 1) / stride;
  std::vector<std::vector<float>> cores;
  std::vector<int> core_lengths;
  cores.reserve(num_steps);
  core_lengths.reserve(num_steps);
  int total_samples = 0;

  for (int i = 0; i < num_steps; ++i) {
    const int core_start = i * stride;
    const int core_end = std::min(core_start + stride, frames);
    const int win_start = std::max(0, core_start - overlap_frames);
    const int win_end = std::min(frames, core_end + overlap_frames);
    const int win_frames = win_end - win_start;

    std::vector<float> win_buf(std::size_t(latent_channels) * win_frames);
    for (int c = 0; c < latent_channels; ++c) {
      std::copy_n(latents_ct + std::size_t(c) * frames + win_start, win_frames,
                  win_buf.data() + std::size_t(c) * win_frames);
    }

    std::vector<float> chunk_wav(std::size_t(audio_c) * win_frames * hop_length_);
    const int wav_len = decode_chunk_gpu(win_buf.data(), win_frames, chunk_wav.data(), stream);
    const double us = double(wav_len) / double(win_frames);
    const int trim_start = static_cast<int>(std::llround(double(core_start - win_start) * us));
    const int trim_end = static_cast<int>(std::llround(double(win_end - core_end) * us));
    const int end_idx = (trim_end > 0) ? (wav_len - trim_end) : wav_len;
    const int core_len = std::max(0, end_idx - trim_start);

    std::vector<float> core(std::size_t(audio_c) * core_len);
    for (int c = 0; c < audio_c; ++c) {
      std::copy_n(chunk_wav.data() + std::size_t(c) * wav_len + trim_start, core_len,
                  core.data() + std::size_t(c) * core_len);
    }
    cores.push_back(std::move(core));
    core_lengths.push_back(core_len);
    total_samples += core_len;
  }

  std::vector<float> out(std::size_t(audio_c) * total_samples);
  int pos = 0;
  for (int i = 0; i < num_steps; ++i) {
    const int cl = core_lengths[i];
    for (int c = 0; c < audio_c; ++c) {
      std::copy_n(cores[i].data() + std::size_t(c) * cl, cl,
                  out.data() + std::size_t(c) * total_samples + pos);
    }
    pos += cl;
  }
  if (out_samples) *out_samples = total_samples;
  return out;
}

}  // namespace h3::audio_codec
