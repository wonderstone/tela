#include "models/music3/dav.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/music3/ops.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::music3 {
namespace {

constexpr int kDavInCh = 64;
constexpr int kDavDecInCh = 1024;
constexpr int kDavHidden = 1536;
constexpr int kStrides[4] = {8, 8, 4, 2};
constexpr int kDilations[3] = {1, 3, 9};

// Fold PyTorch parametrizations.weight_norm (dim=0): w[d0, ...] = g[d0] * v[d0, ...] / ||v[d0, ...]||
std::vector<float> fold_weight_norm(const Safetensors& sf, const std::string& prefix) {
  const auto wg = read_as<float>(sf, prefix + ".weight_g");
  auto wv = read_as<float>(sf, prefix + ".weight_v");
  const auto& tv = sf.at(prefix + ".weight_v");
  if (tv.shape.empty() || wg.size() != static_cast<std::size_t>(tv.shape[0])) {
    throw std::runtime_error("music3 dav: weight_norm shape mismatch for " + prefix);
  }
  const std::size_t outer = static_cast<std::size_t>(tv.shape[0]);
  const std::size_t inner = wv.size() / outer;
  for (std::size_t o = 0; o < outer; ++o) {
    double ss = 0.0;
    float* row = wv.data() + o * inner;
    for (std::size_t i = 0; i < inner; ++i) ss += double(row[i]) * double(row[i]);
    const float scale = wg[o] / static_cast<float>(std::sqrt(std::max(ss, 1e-24)));
    for (std::size_t i = 0; i < inner; ++i) row[i] *= scale;
  }
  return wv;
}

}  // namespace

Music3DavModel::~Music3DavModel() { release(); }

void Music3DavModel::release() {
  loaded_ = false;
  scratch_lat_cap_ = 0;
  work_arena_.release();
  weights_arena_.release();
}

void Music3DavModel::load(const std::filesystem::path& checkpoint, cudaStream_t stream) {
  release();
  Safetensors sf(checkpoint);

  auto plan = [&](Bump& b) {
    b.alloc<float>(kDavDecInCh * kDavInCh);
    b.alloc<float>(kDavDecInCh);
    b.alloc<float>(std::size_t(kDavHidden) * kDavDecInCh * 7);
    b.alloc<float>(kDavHidden);

    int in_c = kDavHidden;
    for (int i = 0; i < 4; ++i) {
      const int out_c = in_c / 2;
      const int k_t = 2 * kStrides[i];
      b.alloc<float>(in_c);
      b.alloc<float>(in_c);
      b.alloc<float>(std::size_t(in_c) * out_c * k_t);
      b.alloc<float>(out_c);
      for (int r = 0; r < 3; ++r) {
        b.alloc<float>(out_c);
        b.alloc<float>(out_c);
        b.alloc<float>(std::size_t(out_c) * out_c * 7);
        b.alloc<float>(out_c);
        b.alloc<float>(out_c);
        b.alloc<float>(out_c);
        b.alloc<float>(std::size_t(out_c) * out_c);
        b.alloc<float>(out_c);
      }
      in_c = out_c;
    }
    b.alloc<float>(in_c);
    b.alloc<float>(in_c);
    b.alloc<float>(std::size_t(1) * in_c * 7);
    b.alloc<float>(1);
  };
  Bump bm = Bump::measure();
  plan(bm);
  weights_arena_.resize(bm.bytes());
  Bump wb = Bump::over(weights_arena_.at(0), weights_arena_.capacity());

  auto upload_vec = [&](const std::vector<float>& v) -> const float* {
    float* dev = wb.alloc<float>(v.size());
    CUDA_CHECK(cudaMemcpyAsync(dev, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    return dev;
  };
  auto load_snake = [&](const std::string& p, int channels) -> h3::audio_codec::ops::Snake1dF32 {
    const auto a = read_as<float>(sf, p + ".alpha");
    if (static_cast<int>(a.size()) != channels) throw std::runtime_error("music3 dav: snake channels mismatch at " + p);
    std::vector<float> inv(channels);
    for (int c = 0; c < channels; ++c) inv[c] = 1.0f / (a[c] + 1e-9f);
    return {.alpha = upload_vec(a), .inv_beta = upload_vec(inv), .channels = channels};
  };
  auto load_conv_wn = [&](const std::string& p, int in_c, int out_c, int k, int dil, int pad) {
    const auto w = fold_weight_norm(sf, p);
    const auto b = read_as<float>(sf, p + ".bias");
    return h3::audio_codec::ops::Conv1dF32{
        .weight = upload_vec(w), .bias = upload_vec(b),
        .in_c = in_c, .out_c = out_c, .kernel_size = k, .stride = 1, .dilation = dil,
        .left_pad = pad, .right_pad = pad, .pad_mode = h3::audio_codec::ops::PadMode::zero};
  };

  {
    const auto w = read_as<float>(sf, "dec_in_proj.weight");
    const auto b = read_as<float>(sf, "dec_in_proj.bias");
    dec_in_proj_ = h3::audio_codec::ops::Conv1dF32{
        .weight = upload_vec(w), .bias = upload_vec(b),
        .in_c = kDavInCh, .out_c = kDavDecInCh, .kernel_size = 1, .stride = 1, .dilation = 1,
        .left_pad = 0, .right_pad = 0, .pad_mode = h3::audio_codec::ops::PadMode::zero};
  }
  conv_in_ = load_conv_wn("decoder.model.0", kDavDecInCh, kDavHidden, 7, 1, 3);

  int in_c = kDavHidden;
  for (int i = 0; i < 4; ++i) {
    const std::string bp = "decoder.model." + std::to_string(i + 1) + ".block.";
    const int out_c = in_c / 2;
    const int stride = kStrides[i];
    const int k_t = 2 * stride;
    const int pad_t = (stride + 1) / 2;

    blocks_[i].snake1 = load_snake(bp + "0", in_c);
    {
      const auto w = fold_weight_norm(sf, bp + "1");
      const auto b = read_as<float>(sf, bp + "1.bias");
      blocks_[i].conv_t1 = h3::audio_codec::ops::TransConv1dF32{
          .weight = upload_vec(w), .bias = upload_vec(b),
          .in_c = in_c, .out_c = out_c, .kernel_size = k_t, .stride = stride,
          .left_pad = pad_t, .right_pad = pad_t, .out_pad = 0};
    }
    for (int r = 0; r < 3; ++r) {
      const std::string rp = bp + std::to_string(r + 2) + ".block.";
      const int dil = kDilations[r];
      blocks_[i].res[r].snake1 = load_snake(rp + "0", out_c);
      blocks_[i].res[r].conv1 = load_conv_wn(rp + "1", out_c, out_c, 7, dil, 3 * dil);
      blocks_[i].res[r].snake2 = load_snake(rp + "2", out_c);
      blocks_[i].res[r].conv2 = load_conv_wn(rp + "3", out_c, out_c, 1, 1, 0);
    }
    in_c = out_c;
  }

  snake_out_ = load_snake("decoder.model.5", in_c);
  conv_out_ = load_conv_wn("decoder.model.6", in_c, 1, 7, 1, 3);

  CUDA_CHECK(cudaStreamSynchronize(stream));
  sf.advise_dontneed();
  loaded_ = true;
}

void Music3DavModel::ensure_decode_scratch(int max_latent_len) {
  if (max_latent_len <= scratch_lat_cap_) return;
  scratch_lat_cap_ = std::max(max_latent_len, 704);
  const int max_wav_t = scratch_lat_cap_ * kLatentHop;
  // Peak buf size: stage0 out is [768, 8*L], stage1 is [384, 64*L], stage2 [192, 256*L], stage3 [96, 512*L].
  // Max elements over stages: max(1536 * L, 768 * 8 * L, 384 * 64 * L, 192 * 256 * L, 96 * 512 * L) = 49152 * L.
  const std::size_t buf_elems = std::size_t(49152) * scratch_lat_cap_;
  col_cap_floats_ = std::size_t(32) << 20;  // 128 MB chunked im2col buffer
  blas_ws_bytes_ = 8ull << 20;

  auto lay = [&](Bump& b) {
    b.alloc<float>(std::size_t(kDavInCh) * scratch_lat_cap_);
    b.alloc<float>(buf_elems);
    b.alloc<float>(buf_elems);
    b.alloc<float>(buf_elems);
    b.alloc<float>(col_cap_floats_);
    b.alloc<std::byte>(blas_ws_bytes_);
  };
  Bump bm = Bump::measure();
  lay(bm);
  work_arena_.resize(bm.bytes());
  Bump wb = Bump::over(work_arena_.at(0), work_arena_.capacity());
  buf_folded_ = wb.alloc<float>(std::size_t(kDavInCh) * scratch_lat_cap_);
  buf_a_ = wb.alloc<float>(buf_elems);
  buf_b_ = wb.alloc<float>(buf_elems);
  buf_res_ = wb.alloc<float>(buf_elems);
  buf_col_ = wb.alloc<float>(col_cap_floats_);
  blas_ws_ = wb.alloc<std::byte>(blas_ws_bytes_);
  (void)max_wav_t;
}

std::vector<float> Music3DavModel::decode_chunk_planar(const float* d_latent_128_by_l, int latent_len,
                                                       cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 dav: not loaded");
  if (latent_len <= 0) throw std::invalid_argument("music3 dav: latent_len must be positive");
  ensure_decode_scratch(latent_len);

  const int out_samples = latent_len * kLatentHop;
  std::vector<float> stereo_planar(std::size_t(2) * out_samples);

  for (int ch = 0; ch < 2; ++ch) {
    const float* d_ch = d_latent_128_by_l + std::size_t(ch) * kDavInCh * latent_len;
    h3::audio_codec::ops::run_conv1d(d_ch, latent_len, dec_in_proj_, buf_a_,
                                     buf_col_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
    h3::audio_codec::ops::run_conv1d(buf_a_, latent_len, conv_in_, buf_b_,
                                     buf_col_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
    float* cur = buf_b_;
    float* nxt = buf_a_;
    int t = latent_len;

    for (int i = 0; i < 4; ++i) {
      const auto& blk = blocks_[i];
      h3::audio_codec::ops::snake1d_inplace_f32(cur, blk.snake1, t, stream);
      const int t_next = h3::audio_codec::ops::transconv1d_out_len(t, blk.conv_t1);
      h3::audio_codec::ops::run_transconv1d(cur, t, blk.conv_t1, nxt,
                                            buf_col_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
      t = t_next;
      std::swap(cur, nxt);

      for (int r = 0; r < 3; ++r) {
        const auto& ru = blk.res[r];
        CUDA_CHECK(cudaMemcpyAsync(buf_res_, cur, std::size_t(ru.snake1.channels) * t * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
        h3::audio_codec::ops::snake1d_inplace_f32(buf_res_, ru.snake1, t, stream);
        h3::audio_codec::ops::run_conv1d(buf_res_, t, ru.conv1, nxt,
                                         buf_col_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
        h3::audio_codec::ops::snake1d_inplace_f32(nxt, ru.snake2, t, stream);
        h3::audio_codec::ops::run_conv1d(nxt, t, ru.conv2, buf_res_,
                                         buf_col_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
        h3::audio_codec::ops::f32_add_inplace(cur, buf_res_, std::size_t(ru.snake1.channels) * t, stream);
      }
    }

    h3::audio_codec::ops::snake1d_inplace_f32(cur, snake_out_, t, stream);
    h3::audio_codec::ops::run_conv1d(cur, t, conv_out_, nxt,
                                     buf_col_, col_cap_floats_, blas_ws_, blas_ws_bytes_, false, stream);
    ops::dav_tanh_inplace_f32(nxt, std::size_t(t), stream);

    CUDA_CHECK(cudaMemcpyAsync(stereo_planar.data() + std::size_t(ch) * out_samples, nxt,
                               std::size_t(out_samples) * sizeof(float), cudaMemcpyDeviceToHost, stream));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return stereo_planar;
}

h3::audio_codec::AudioBuffer Music3DavModel::decode_chunks(const std::vector<std::vector<float>>& chunks_planar,
                                                           const std::vector<int>& chunk_lens,
                                                           cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 dav: not loaded");
  if (chunks_planar.size() != chunk_lens.size() || chunks_planar.empty()) {
    throw std::invalid_argument("music3 dav: empty chunk list");
  }
  int max_l = 0;
  for (int l : chunk_lens) max_l = std::max(max_l, l);
  ensure_decode_scratch(max_l);

  Arena lat_in_arena;
  lat_in_arena.resize(std::size_t(2) * kDavInCh * max_l * sizeof(float));
  auto* d_lat = reinterpret_cast<float*>(lat_in_arena.at(0));

  std::vector<float> left_ch, right_ch;
  const int n_chunks = static_cast<int>(chunks_planar.size());
  for (int k = 0; k < n_chunks; ++k) {
    const int l = chunk_lens[k];
    CUDA_CHECK(cudaMemcpyAsync(d_lat, chunks_planar[k].data(),
                               std::size_t(kDitInChannels) * l * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    const auto chunk_wav = decode_chunk_planar(d_lat, l, stream);
    const int total_s = l * kLatentHop;
    const int crop_l = (k == 0) ? 0 : kCropLeftLatent * kLatentHop;
    const int crop_r = (k == n_chunks - 1) ? 0 : kCropRightLatent * kLatentHop;
    const int end_s = std::max(crop_l, total_s - crop_r);
    const float* l_src = chunk_wav.data();
    const float* r_src = chunk_wav.data() + total_s;
    for (int s = crop_l; s < end_s; ++s) {
      left_ch.push_back(std::clamp(l_src[s], -1.0f, 1.0f));
      right_ch.push_back(std::clamp(r_src[s], -1.0f, 1.0f));
    }
  }

  h3::audio_codec::AudioBuffer ab;
  ab.sample_rate = kSampleRate;
  ab.channels = 2;
  ab.frames = static_cast<int>(left_ch.size());
  ab.planar.resize(std::size_t(2) * ab.frames);
  std::copy(left_ch.begin(), left_ch.end(), ab.planar.begin());
  std::copy(right_ch.begin(), right_ch.end(), ab.planar.begin() + ab.frames);
  return ab;
}

}  // namespace h3::music3
