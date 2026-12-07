#include "models/yue2/vae.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::yue2 {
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
    const TensorView& tv = sf.at(w_key);
    if (tv.shape.size() != 3 || tv.shape[0] != d0 || tv.shape[1] != d1 || tv.shape[2] != d2) {
      throw std::runtime_error("yue2_vae: unexpected weight shape on " + w_key);
    }
    return read_f32_vec(sf, w_key);
  }
  const TensorView& vg = sf.at(wg_key);
  const TensorView& vv = sf.at(wv_key);
  if (vv.shape.size() != 3 || vv.shape[0] != d0 || vv.shape[1] != d1 || vv.shape[2] != d2 ||
      vg.shape.empty() || vg.shape[0] != d0) {
    throw std::runtime_error("yue2_vae: unexpected weight_norm shape on " + prefix);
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

YuE2VaeDecoder::~YuE2VaeDecoder() { release(); }

void YuE2VaeDecoder::release() {
  loaded_ = false;
  dec_blocks_.clear();
  work_arena_.release();
  weights_arena_.release();
  ws_frames_cap_ = 0;
  ct_a_ = ct_b_ = ct_res_ = col_buf_ = nullptr;
  blas_ws_ = nullptr;
}

void YuE2VaeDecoder::release_workspace() {
  work_arena_.release();
  ws_frames_cap_ = 0;
  ct_a_ = ct_b_ = ct_res_ = col_buf_ = nullptr;
  blas_ws_ = nullptr;
}

void YuE2VaeDecoder::load(const std::filesystem::path& vae_dir, cudaStream_t stream) {
  release();
  cfg_ = load_yue2_vae_config(vae_dir / "config.json");
  const Safetensors sf(vae_dir / "model.safetensors");

  struct Upload {
    std::vector<float> host;
    const float** dst = nullptr;
  };
  std::vector<Upload> uploads;
  auto add_vec = [&](std::vector<float>&& data, const float*& dst) {
    uploads.push_back(Upload{std::move(data), &dst});
  };

  auto add_snake = [&](const std::string& prefix, int channels, audio_codec::ops::Snake1dF32& s) {
    s.channels = channels;
    std::vector<float> alpha = read_f32_vec(sf, prefix + ".alpha");
    std::vector<float> beta = read_f32_vec(sf, prefix + ".beta");
    if (int(alpha.size()) != channels || int(beta.size()) != channels) {
      throw std::runtime_error("yue2_vae: Snake1d size mismatch at " + prefix);
    }
    for (int i = 0; i < channels; ++i) {
      alpha[i] = std::exp(alpha[i]);
      beta[i] = 1.0f / (std::exp(beta[i]) + 1e-9f);
    }
    add_vec(std::move(alpha), s.alpha);
    add_vec(std::move(beta), s.inv_beta);
  };

  auto add_conv1d = [&](const std::string& prefix, int in_c, int out_c, int k, int s, int d, int pad,
                        audio_codec::ops::Conv1dF32& c) {
    c.in_c = in_c;
    c.out_c = out_c;
    c.kernel_size = k;
    c.stride = s;
    c.dilation = d;
    c.left_pad = pad;
    c.right_pad = pad;
    c.pad_mode = audio_codec::ops::PadMode::zero;
    add_vec(load_weight_norm_f32(sf, prefix, out_c, in_c, k), c.weight);
    if (sf.has(prefix + ".bias")) {
      add_vec(read_f32_vec(sf, prefix + ".bias"), c.bias);
    } else {
      c.bias = nullptr;
    }
  };

  auto add_transconv1d = [&](const std::string& prefix, int in_c, int out_c, int k, int s, int pad,
                             audio_codec::ops::TransConv1dF32& tc) {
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
    add_snake(prefix + ".layers.0", dim, ru.snake1);
    add_conv1d(prefix + ".layers.1", dim, dim, 7, 1, dil, 3 * dil, ru.conv1);
    add_snake(prefix + ".layers.2", dim, ru.snake2);
    add_conv1d(prefix + ".layers.3", dim, dim, 1, 1, 1, 0, ru.conv2);
  };

  // Note: OobleckDecoder prepends 1 to c_mults -> [1] + cfg_.c_mults
  std::vector<int> ch_mult{1};
  ch_mult.insert(ch_mult.end(), cfg_.c_mults.begin(), cfg_.c_mults.end());
  const int n_blocks = static_cast<int>(cfg_.strides.size());

  add_conv1d("decoder.layers.0", cfg_.latent_dim, cfg_.channels * ch_mult.back(), 7, 1, 1, 3, dec_conv1_);
  dec_blocks_.resize(n_blocks);
  constexpr int dilations[3] = {1, 3, 9};
  for (int i = 0; i < n_blocks; ++i) {
    const int in_d = cfg_.channels * ch_mult[n_blocks - i];
    const int out_d = cfg_.channels * ch_mult[n_blocks - 1 - i];
    const int stride = cfg_.strides[n_blocks - 1 - i];
    const int pad = (stride + 1) / 2;
    const std::string p = "decoder.layers." + std::to_string(i + 1);
    add_snake(p + ".layers.0", in_d, dec_blocks_[i].snake1);
    add_transconv1d(p + ".layers.1", in_d, out_d, 2 * stride, stride, pad, dec_blocks_[i].conv_t1);
    for (int r = 0; r < 3; ++r) {
      add_res_unit(p + ".layers." + std::to_string(r + 2), out_d, dilations[r], dec_blocks_[i].res[r]);
    }
  }
  add_snake("decoder.layers." + std::to_string(n_blocks + 1), cfg_.channels * ch_mult[0], dec_snake_out_);
  add_conv1d("decoder.layers." + std::to_string(n_blocks + 2), cfg_.channels * ch_mult[0],
             cfg_.out_channels, 7, 1, 1, 3, dec_conv_out_);

  Bump bm = Bump::measure();
  for (const auto& u : uploads) bm.alloc<float>(u.host.size());
  weights_arena_.resize(bm.bytes());

  std::vector<float> staged(bm.bytes() / sizeof(float));
  Bump wb = Bump::over(weights_arena_.at(0), weights_arena_.capacity());
  std::size_t off_elems = 0;
  for (const auto& u : uploads) {
    float* dst = wb.alloc<float>(u.host.size());
    std::copy(u.host.begin(), u.host.end(), staged.data() + off_elems);
    *u.dst = dst;
    off_elems += u.host.size();
  }
  CUDA_CHECK(cudaMemcpyAsync(weights_arena_.at(0), staged.data(), staged.size() * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  loaded_ = true;
}

int YuE2VaeDecoder::natural_output_length(int frames) const {
  if (!loaded_) throw std::runtime_error("yue2_vae: not loaded");
  if (frames < 1) throw std::invalid_argument("yue2_vae: frames must be positive");
  int len = audio_codec::ops::conv1d_out_len(frames, dec_conv1_);
  for (const auto& blk : dec_blocks_) {
    len = audio_codec::ops::transconv1d_out_len(len, blk.conv_t1);
    for (const auto& ru : blk.res) {
      len = audio_codec::ops::conv1d_out_len(len, ru.conv1);
      len = audio_codec::ops::conv1d_out_len(len, ru.conv2);
    }
  }
  return audio_codec::ops::conv1d_out_len(len, dec_conv_out_);
}

void YuE2VaeDecoder::ensure_scratch(int max_tile_frames) {
  if (max_tile_frames <= ws_frames_cap_) return;
  ws_frames_cap_ = max_tile_frames;

  // Compute exact peak intermediate elements for this tile length
  std::size_t peak = std::size_t(dec_conv1_.out_c) * ws_frames_cap_;
  int cur_len = audio_codec::ops::conv1d_out_len(ws_frames_cap_, dec_conv1_);
  for (const auto& blk : dec_blocks_) {
    cur_len = audio_codec::ops::transconv1d_out_len(cur_len, blk.conv_t1);
    peak = std::max(peak, std::size_t(blk.conv_t1.out_c) * cur_len);
  }
  peak = std::max(peak, std::size_t(cfg_.out_channels) * cur_len);

  col_cap_floats_ = std::size_t(32) << 20;  // 128 MB chunked im2col buffer
  blas_ws_bytes_ = 8ull << 20;

  auto lay = [&](Bump& b) {
    b.alloc<float>(peak);
    b.alloc<float>(peak);
    b.alloc<float>(peak);
    b.alloc<float>(col_cap_floats_);
    b.alloc<std::byte>(blas_ws_bytes_);
  };
  Bump bm = Bump::measure();
  lay(bm);
  work_arena_.resize(bm.bytes());
  Bump wb = Bump::over(work_arena_.at(0), work_arena_.capacity());
  ct_a_ = wb.alloc<float>(peak);
  ct_b_ = wb.alloc<float>(peak);
  ct_res_ = wb.alloc<float>(peak);
  col_buf_ = wb.alloc<float>(col_cap_floats_);
  blas_ws_ = wb.alloc<std::byte>(blas_ws_bytes_);
}

std::vector<float> YuE2VaeDecoder::decode_tile_1ct_planar(const float* latents_ct_host, int tile_frames,
                                                         cudaStream_t stream) {
  ensure_scratch(tile_frames);
  CUDA_CHECK(cudaMemcpyAsync(ct_a_, latents_ct_host,
                             std::size_t(cfg_.latent_dim) * tile_frames * sizeof(float),
                             cudaMemcpyHostToDevice, stream));

  audio_codec::ops::run_conv1d(ct_a_, tile_frames, dec_conv1_, ct_b_,
                               col_buf_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
  float* cur = ct_b_;
  float* nxt = ct_a_;
  int t = tile_frames;

  for (const auto& blk : dec_blocks_) {
    audio_codec::ops::snake1d_inplace_f32(cur, blk.snake1, t, stream);
    const int t_next = audio_codec::ops::transconv1d_out_len(t, blk.conv_t1);
    audio_codec::ops::run_transconv1d(cur, t, blk.conv_t1, nxt,
                                      col_buf_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
    t = t_next;
    std::swap(cur, nxt);

    for (const auto& ru : blk.res) {
      const std::size_t res_elems = std::size_t(ru.snake1.channels) * t;
      CUDA_CHECK(cudaMemcpyAsync(ct_res_, cur, res_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      audio_codec::ops::snake1d_inplace_f32(ct_res_, ru.snake1, t, stream);
      audio_codec::ops::run_conv1d(ct_res_, t, ru.conv1, nxt,
                                   col_buf_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
      audio_codec::ops::snake1d_inplace_f32(nxt, ru.snake2, t, stream);
      audio_codec::ops::run_conv1d(nxt, t, ru.conv2, ct_res_,
                                   col_buf_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
      audio_codec::ops::f32_add_inplace(cur, ct_res_, res_elems, stream);
    }
  }

  audio_codec::ops::snake1d_inplace_f32(cur, dec_snake_out_, t, stream);
  audio_codec::ops::run_conv1d(cur, t, dec_conv_out_, nxt,
                               col_buf_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);

  std::vector<float> out_planar(std::size_t(cfg_.out_channels) * t);
  CUDA_CHECK(cudaMemcpyAsync(out_planar.data(), nxt, out_planar.size() * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out_planar;
}

std::vector<float> YuE2VaeDecoder::decode_full_planar(std::span<const float> latents_td, int frames,
                                                      cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("yue2_vae: not loaded");
  if (frames < 1 || static_cast<int>(latents_td.size()) != frames * cfg_.latent_dim) {
    throw std::invalid_argument("yue2_vae: invalid latents_td shape");
  }
  std::vector<float> ct(latents_td.size());
  for (int t = 0; t < frames; ++t) {
    for (int d = 0; d < cfg_.latent_dim; ++d) {
      ct[std::size_t(d) * frames + t] = latents_td[std::size_t(t) * cfg_.latent_dim + d];
    }
  }
  return decode_tile_1ct_planar(ct.data(), frames, stream);
}

std::vector<float> YuE2VaeDecoder::decode_tiled_planar(std::span<const float> latents_td, int frames,
                                                       int core_frames, int halo_frames,
                                                       cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("yue2_vae: not loaded");
  if (frames < 1 || static_cast<int>(latents_td.size()) != frames * cfg_.latent_dim) {
    throw std::invalid_argument("yue2_vae: invalid latents_td shape");
  }
  const int core = (core_frames > 0) ? core_frames : cfg_.decode_core_frames;
  const int halo = (halo_frames >= 0) ? halo_frames : cfg_.decode_halo_frames;
  const int ratio = cfg_.downsampling_ratio;
  const int total_samples = natural_output_length(frames);

  std::vector<float> out_planar(std::size_t(cfg_.out_channels) * total_samples);
  for (int start = 0; start < frames; start += core) {
    const int end = std::min(frames, start + core);
    const int left = std::max(0, start - halo);
    const int right = std::min(frames, end + halo);
    const int tile_len = right - left;

    std::vector<float> tile_ct(std::size_t(cfg_.latent_dim) * tile_len);
    for (int t = 0; t < tile_len; ++t) {
      for (int d = 0; d < cfg_.latent_dim; ++d) {
        tile_ct[std::size_t(d) * tile_len + t] = latents_td[std::size_t(left + t) * cfg_.latent_dim + d];
      }
    }

    const std::vector<float> tile_wav = decode_tile_1ct_planar(tile_ct.data(), tile_len, stream);
    const int tile_samples = static_cast<int>(tile_wav.size() / cfg_.out_channels);
    const int out_start = start * ratio;
    const int out_end = std::min(end * ratio, total_samples);
    const int count = out_end - out_start;
    const int crop_start = (start - left) * ratio;
    if (crop_start + count > tile_samples) {
      throw std::runtime_error("yue2_vae: tile output too short for crop");
    }
    for (int ch = 0; ch < cfg_.out_channels; ++ch) {
      std::copy_n(tile_wav.data() + std::size_t(ch) * tile_samples + crop_start,
                  count,
                  out_planar.data() + std::size_t(ch) * total_samples + out_start);
    }
  }
  return out_planar;
}

}  // namespace h3::yue2
