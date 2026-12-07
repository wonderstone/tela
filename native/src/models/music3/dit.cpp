#include "models/music3/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/acestep/ops.h"
#include "models/music3/ops.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::music3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kBlasWsBytes = 8ull << 20;
constexpr std::size_t kCondColFloats = 4ull << 20;  // 16 MB for k=3 Conv1d chunk <= 200 frames

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void verify_convrot256_dit(const Safetensors& sf, const std::string& stem) {
  const TensorView& tv = sf.at(stem + ".comfy_quant");
  if (tv.dtype != Dtype::u8 || tv.bytes == 0) {
    throw std::runtime_error("music3 dit: expected U8 comfy_quant for " + stem);
  }
  const std::string_view sv(reinterpret_cast<const char*>(tv.data), tv.bytes);
  const auto j = nlohmann::json::parse(sv, nullptr, false);
  if (!j.is_object() || j.value("format", std::string{}) != "int8_tensorwise" ||
      !j.value("convrot", false) || j.value("convrot_groupsize", 0) != 256) {
    throw std::runtime_error("music3 dit: unsupported quant config for " + stem);
  }
}

std::size_t tv_elems(const TensorView& v) {
  std::size_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::size_t>(d);
  return n;
}

void gemm_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, __nv_bfloat16* y,
               int m, int n, int k, void* ws, std::size_t ws_bytes, cudaStream_t stream) {
  if (m == 1) {
    h3::acestep::ops::bf16_gemv(w, x, nullptr, nullptr, y, n, k, stream);
    return;
  }
  h3::linear::dense_gemm(h3::linear::DenseGemm{
      .w = w, .x = x, .y = y, .bias = nullptr,
      .m = m, .n = n, .k = k,
      .ab_type = CUDA_R_16BF, .cd_type = CUDA_R_16BF, .compute = CUBLAS_COMPUTE_32F,
      .min_align = 16, .workspace = ws, .workspace_bytes = ws_bytes,
  }, stream);
}

}  // namespace

Music3DitModel::~Music3DitModel() { release(); }

void Music3DitModel::release() {
  loaded_ = false;
  blocks_.clear();
  work_arena_.release();
  cond_arena_.release();
  weights_arena_.release();
  cond_frames_cap_ = 0;
  cond_lat_cap_ = 0;
  dit_batch_cap_ = 0;
  dit_seq_cap_ = 0;
}

void Music3DitModel::load(const std::filesystem::path& checkpoint, cudaStream_t stream) {
  release();
  Safetensors sf(checkpoint);

  const auto logits_f = read_as<float>(sf, "cond_layer_logits");
  const auto scale_f = read_as<float>(sf, "cond_layer_scale");
  if (logits_f.size() != kNumCodebooks || scale_f.size() != 1) {
    throw std::runtime_error("music3 dit: cond_layer_* shape mismatch");
  }
  cond_layer_scale_ = scale_f[0];
  float max_l = logits_f[0];
  for (float v : logits_f) max_l = std::max(max_l, v);
  std::vector<float> softmax_w(kNumCodebooks);
  double sum_e = 0.0;
  for (int i = 0; i < kNumCodebooks; ++i) {
    softmax_w[i] = std::exp(logits_f[i] - max_l);
    sum_e += softmax_w[i];
  }
  for (int i = 0; i < kNumCodebooks; ++i) softmax_w[i] /= static_cast<float>(sum_e);

  auto plan_weights = [&](Bump& b) {
    b.alloc<float>(kNumCodebooks);
    b.alloc<float>(std::size_t(kCondOutDim) * kArHidden * 3);
    b.alloc<float>(kCondOutDim);

    b.alloc<__nv_bfloat16>(kDitFourierDim / 2);
    b.alloc<__nv_bfloat16>(std::size_t(kDitInnerDim) * kDitFourierDim);
    b.alloc<__nv_bfloat16>(kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(kDitInnerDim) * kDitInnerDim);
    b.alloc<__nv_bfloat16>(kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(kDitConcatChannels) * kDitConcatChannels);
    b.alloc<__nv_bfloat16>(std::size_t(kDitInChannels) * kDitInChannels);
    b.alloc<__nv_bfloat16>(std::size_t(kDitInnerDim) * kDitConcatChannels);
    b.alloc<__nv_bfloat16>(std::size_t(kDitInChannels) * kDitInnerDim);
    b.alloc<float>(kDitRotaryDim / 2);

    auto alloc_i8 = [&](int rows, int cols, bool with_bias) {
      b.alloc<std::int8_t>(round_up(std::size_t(rows) * cols, 256));
      b.alloc<float>(round_up(std::size_t(rows), 64));
      if (with_bias) b.alloc<__nv_bfloat16>(round_up(std::size_t(rows), 16));
    };

    for (int l = 0; l < kDitLayers; ++l) {
      b.alloc<__nv_bfloat16>(kDitInnerDim);
      b.alloc<__nv_bfloat16>(kDitInnerDim);
      alloc_i8(3 * kDitInnerDim, kDitInnerDim, false);
      alloc_i8(kDitInnerDim, kDitInnerDim, false);
      b.alloc<__nv_bfloat16>(kDitInnerDim);
      b.alloc<__nv_bfloat16>(kDitInnerDim);
      alloc_i8(2 * kDitInter, kDitInnerDim, true);
      alloc_i8(kDitInnerDim, kDitInter, true);
    }
  };
  Bump bm = Bump::measure();
  plan_weights(bm);
  weights_arena_.resize(bm.bytes());
  Bump wb = Bump::over(weights_arena_.at(0), weights_arena_.capacity());

  std::vector<std::byte> host_stage;
  auto upload_f32 = [&](const float* src, std::size_t count) -> const float* {
    float* dev = wb.alloc<float>(count);
    CUDA_CHECK(cudaMemcpyAsync(dev, src, count * sizeof(float), cudaMemcpyHostToDevice, stream));
    return dev;
  };
  auto upload_bf16 = [&](const std::string& name, std::size_t expected_elems) -> const __nv_bfloat16* {
    const TensorView& tv = sf.at(name);
    if (tv_elems(tv) != expected_elems) {
      throw std::runtime_error("music3 dit: unexpected shape on " + name);
    }
    __nv_bfloat16* dev = wb.alloc<__nv_bfloat16>(expected_elems);
    host_stage.resize(expected_elems * sizeof(__nv_bfloat16));
    read_into(sf, name, reinterpret_cast<__nv_bfloat16*>(host_stage.data()), expected_elems);
    CUDA_CHECK(cudaMemcpyAsync(dev, host_stage.data(), expected_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    return dev;
  };
  auto upload_i8_convrot = [&](const std::string& stem, h3::linear::Weight& out, int rows, int cols, bool with_bias) {
    verify_convrot256_dit(sf, stem);
    const TensorView& wt = sf.at(stem + ".weight");
    const TensorView& sc = sf.at(stem + ".weight_scale");
    if (wt.dtype != Dtype::i8 || wt.shape.size() != 2 || wt.shape[0] != rows || wt.shape[1] != cols) {
      throw std::runtime_error("music3 dit: weight shape/dtype mismatch for " + stem);
    }
    if (sc.dtype != Dtype::f32 || tv_elems(sc) != std::size_t(rows)) {
      throw std::runtime_error("music3 dit: weight_scale mismatch for " + stem);
    }
    std::int8_t* dev_codes = wb.alloc<std::int8_t>(round_up(std::size_t(rows) * cols, 256));
    float* dev_scale = wb.alloc<float>(round_up(std::size_t(rows), 64));
    CUDA_CHECK(cudaMemcpyAsync(dev_codes, wt.data, std::size_t(rows) * cols, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dev_scale, sc.data, std::size_t(rows) * sizeof(float), cudaMemcpyHostToDevice, stream));
    const __nv_bfloat16* dev_bias = nullptr;
    if (with_bias) {
      __nv_bfloat16* bptr = wb.alloc<__nv_bfloat16>(round_up(std::size_t(rows), 16));
      host_stage.resize(std::size_t(rows) * sizeof(__nv_bfloat16));
      read_into(sf, stem + ".bias", reinterpret_cast<__nv_bfloat16*>(host_stage.data()), rows);
      CUDA_CHECK(cudaMemcpyAsync(bptr, host_stage.data(), std::size_t(rows) * sizeof(__nv_bfloat16),
                                 cudaMemcpyHostToDevice, stream));
      dev_bias = bptr;
    }
    out = h3::linear::Weight{.codes = dev_codes, .scale = dev_scale, .bias = dev_bias, .rows = rows, .cols = cols};
  };

  d_cond_layer_weights_ = upload_f32(softmax_w.data(), kNumCodebooks);
  {
    const auto w = read_as<float>(sf, "latent_conditioners.0.weight");
    const auto b = read_as<float>(sf, "latent_conditioners.0.bias");
    cond_conv_ = h3::audio_codec::ops::Conv1dF32{
        .weight = upload_f32(w.data(), w.size()), .bias = upload_f32(b.data(), b.size()),
        .in_c = kArHidden, .out_c = kCondOutDim, .kernel_size = 3, .stride = 1, .dilation = 1,
        .left_pad = 1, .right_pad = 1, .pad_mode = h3::audio_codec::ops::PadMode::zero};
  }

  const std::string dt = "diffusion_transformer.";
  timestep_features_w_ = upload_bf16(dt + "timestep_features.weight", kDitFourierDim / 2);
  time_fc1_w_ = upload_bf16(dt + "to_timestep_embed.0.weight", std::size_t(kDitInnerDim) * kDitFourierDim);
  time_fc1_b_ = upload_bf16(dt + "to_timestep_embed.0.bias", kDitInnerDim);
  time_fc2_w_ = upload_bf16(dt + "to_timestep_embed.2.weight", std::size_t(kDitInnerDim) * kDitInnerDim);
  time_fc2_b_ = upload_bf16(dt + "to_timestep_embed.2.bias", kDitInnerDim);
  preprocess_conv_w_ = upload_bf16(dt + "preprocess_conv.weight", std::size_t(kDitConcatChannels) * kDitConcatChannels);
  postprocess_conv_w_ = upload_bf16(dt + "postprocess_conv.weight", std::size_t(kDitInChannels) * kDitInChannels);
  project_in_w_ = upload_bf16(dt + "transformer.project_in.weight", std::size_t(kDitInnerDim) * kDitConcatChannels);
  project_out_w_ = upload_bf16(dt + "transformer.project_out.weight", std::size_t(kDitInChannels) * kDitInnerDim);
  {
    const auto inv = read_as<float>(sf, dt + "transformer.rotary_pos_emb.inv_freq");
    if (inv.size() != kDitRotaryDim / 2) throw std::runtime_error("music3 dit: inv_freq size mismatch");
    inv_freq_ = upload_f32(inv.data(), inv.size());
  }

  blocks_.resize(kDitLayers);
  for (int l = 0; l < kDitLayers; ++l) {
    const std::string p = dt + "transformer.layers." + std::to_string(l) + ".";
    auto& blk = blocks_[l];
    blk.pre_gamma = upload_bf16(p + "pre_norm.gamma", kDitInnerDim);
    blk.pre_beta = upload_bf16(p + "pre_norm.beta", kDitInnerDim);
    upload_i8_convrot(p + "self_attn.to_qkv", blk.to_qkv, 3 * kDitInnerDim, kDitInnerDim, false);
    upload_i8_convrot(p + "self_attn.to_out", blk.to_out, kDitInnerDim, kDitInnerDim, false);
    blk.ff_gamma = upload_bf16(p + "ff_norm.gamma", kDitInnerDim);
    blk.ff_beta = upload_bf16(p + "ff_norm.beta", kDitInnerDim);
    upload_i8_convrot(p + "ff.ff.0.proj", blk.ff_proj, 2 * kDitInter, kDitInnerDim, true);
    upload_i8_convrot(p + "ff.ff.2", blk.ff_out, kDitInnerDim, kDitInter, true);
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  sf.advise_dontneed();
  loaded_ = true;
}

void Music3DitModel::ensure_cond_scratch(int max_frames, int max_latents) {
  if (max_frames <= cond_frames_cap_ && max_latents <= cond_lat_cap_) return;
  cond_frames_cap_ = std::max(max_frames, 256);
  cond_lat_cap_ = std::max(max_latents, 704);

  auto lay = [&](Bump& b) {
    b.alloc<float>(std::size_t(kArHidden) * cond_frames_cap_);
    b.alloc<float>(std::size_t(kCondOutDim) * cond_frames_cap_);
    b.alloc<float>(kCondColFloats);
    b.alloc<__nv_bfloat16>(std::size_t(cond_lat_cap_) * kCondOutDim);
    b.alloc<__nv_bfloat16>(std::size_t(cond_frames_cap_) * kNumCodebooks * kArHidden);
    b.alloc<std::byte>(kBlasWsBytes);
  };
  Bump bm = Bump::measure();
  lay(bm);
  cond_arena_.resize(bm.bytes());
  Bump bp = Bump::over(cond_arena_.at(0), cond_arena_.capacity());
  cond_mixed_f32_ = bp.alloc<float>(std::size_t(kArHidden) * cond_frames_cap_);
  cond_conv_f32_ = bp.alloc<float>(std::size_t(kCondOutDim) * cond_frames_cap_);
  cond_col_f32_ = bp.alloc<float>(kCondColFloats);
  cond_out_bf16_ = bp.alloc<__nv_bfloat16>(std::size_t(cond_lat_cap_) * kCondOutDim);
  cond_in_tmp_ = bp.alloc<__nv_bfloat16>(std::size_t(cond_frames_cap_) * kNumCodebooks * kArHidden);
  cond_blas_ws_ = bp.alloc<std::byte>(kBlasWsBytes);
}

void Music3DitModel::ensure_dit_scratch(int max_batch, int max_seq_latents) {
  if (max_batch <= dit_batch_cap_ && max_seq_latents <= dit_seq_cap_) return;
  dit_batch_cap_ = std::max(max_batch, 2);
  dit_seq_cap_ = std::max(max_seq_latents, 704);
  const int max_rows = dit_batch_cap_ * (dit_seq_cap_ + 1);
  const std::size_t coded_sz = std::max(
      h3::linear::coded_bytes(h3::linear::Format::int8, h3::linear::Input::plain, max_rows, kDitInnerDim),
      h3::linear::coded_bytes(h3::linear::Format::int8, h3::linear::Input::plain, max_rows, kDitInter));

  auto lay = [&](Bump& b) {
    b.alloc<float>(std::size_t(kDitInChannels) * dit_seq_cap_);
    b.alloc<float>(std::size_t(kDitInChannels) * kOverlapLatentLength);
    b.alloc<float>(std::size_t(kDitInChannels) * kOverlapLatentLength);
    b.alloc<__nv_bfloat16>(std::size_t(kOverlapLatentLength) * kCondOutDim);
    b.alloc<__nv_bfloat16>(std::size_t(dit_seq_cap_) * kCondOutDim);
    b.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitConcatChannels);
    b.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitConcatChannels);
    b.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitInnerDim);
    b.alloc<__nv_bfloat16>(kDitFourierDim);
    b.alloc<__nv_bfloat16>(kDitInnerDim);
    b.alloc<__nv_bfloat16>(kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(max_rows) * 3 * kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(max_rows) * 2 * kDitInter);
    b.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInter);
    b.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitInnerDim);
    b.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitInChannels);
    b.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitInChannels);
    b.alloc<std::byte>(coded_sz);
    b.alloc<float2>(std::size_t(max_rows) * (kDitRotaryDim / 2));
    b.alloc<std::int32_t>(3);
    b.alloc<std::byte>(kBlasWsBytes);
  };
  Bump bm = Bump::measure();
  lay(bm);
  work_arena_.resize(bm.bytes());
  Bump bp = Bump::over(work_arena_.at(0), work_arena_.capacity());
  d_lat_ = bp.alloc<float>(std::size_t(kDitInChannels) * dit_seq_cap_);
  d_noise_prompt_ = bp.alloc<float>(std::size_t(kDitInChannels) * kOverlapLatentLength);
  d_prev_lat_ = bp.alloc<float>(std::size_t(kDitInChannels) * kOverlapLatentLength);
  d_prev_cond_ = bp.alloc<__nv_bfloat16>(std::size_t(kOverlapLatentLength) * kCondOutDim);
  d_cond_cur_ = bp.alloc<__nv_bfloat16>(std::size_t(dit_seq_cap_) * kCondOutDim);
  d_packed_ = bp.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitConcatChannels);
  d_pre_out_ = bp.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitConcatChannels);
  d_proj_in_ = bp.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitInnerDim);
  d_temb_feat_ = bp.alloc<__nv_bfloat16>(kDitFourierDim);
  d_temb_mid_ = bp.alloc<__nv_bfloat16>(kDitInnerDim);
  d_temb_ = bp.alloc<__nv_bfloat16>(kDitInnerDim);
  d_h_ = bp.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInnerDim);
  d_normed_ = bp.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInnerDim);
  d_qkv_ = bp.alloc<__nv_bfloat16>(std::size_t(max_rows) * 3 * kDitInnerDim);
  d_attn_ = bp.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInnerDim);
  d_proj_ = bp.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInnerDim);
  d_ff_mid_ = bp.alloc<__nv_bfloat16>(std::size_t(max_rows) * 2 * kDitInter);
  d_ff_act_ = bp.alloc<__nv_bfloat16>(std::size_t(max_rows) * kDitInter);
  d_stripped_ = bp.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitInnerDim);
  d_out_128_ = bp.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitInChannels);
  d_v_out_ = bp.alloc<__nv_bfloat16>(std::size_t(dit_batch_cap_) * dit_seq_cap_ * kDitInChannels);
  d_coded_ = bp.alloc<std::byte>(coded_sz);
  d_rope_ = bp.alloc<float2>(std::size_t(max_rows) * (kDitRotaryDim / 2));
  d_segments_ = bp.alloc<std::int32_t>(3);
  d_blas_ws_ = bp.alloc<std::byte>(kBlasWsBytes);
}

__nv_bfloat16* Music3DitModel::align_condition_bf16(const __nv_bfloat16* d_frame_hiddens, int num_frames,
                                                    int& out_latents, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 dit: not loaded");
  out_latents = latent_length_for_frames(num_frames);
  ensure_cond_scratch(num_frames, out_latents);

  ops::cond_mix_layers_planar_f32(d_frame_hiddens, d_cond_layer_weights_, cond_layer_scale_,
                                  num_frames, kNumCodebooks, kArHidden, cond_mixed_f32_, stream);
  h3::audio_codec::ops::run_conv1d(cond_mixed_f32_, num_frames, cond_conv_, cond_conv_f32_,
                                   cond_col_f32_, kCondColFloats, cond_blas_ws_, kBlasWsBytes, false, stream);
  ops::cond_nearest_resample_to_row_bf16(cond_conv_f32_, kCondOutDim, num_frames, out_latents,
                                         cond_out_bf16_, stream);
  return cond_out_bf16_;
}

void Music3DitModel::forward_impl(const float* d_lat_ch_major, const __nv_bfloat16* d_cond_row_major,
                                  float t_scalar, int batch, int lat_len, cudaStream_t stream) {
  ensure_dit_scratch(batch, lat_len);
  const int S = lat_len + 1;
  const int rows = batch * S;

  // Build [batch, lat_len, 2304]
  ops::dit_concat_latent_cond(d_lat_ch_major, d_cond_row_major, kDitInChannels, lat_len, kCondOutDim,
                              d_cond_row_major == nullptr, d_packed_, stream);
  if (batch == 2) {
    ops::dit_concat_latent_cond(d_lat_ch_major, nullptr, kDitInChannels, lat_len, kCondOutDim, true,
                                d_packed_ + std::size_t(lat_len) * kDitConcatChannels, stream);
  }

  // preprocess_conv residual + project_in
  gemm_bf16(preprocess_conv_w_, d_packed_, d_pre_out_, batch * lat_len, kDitConcatChannels, kDitConcatChannels,
            d_blas_ws_, kBlasWsBytes, stream);
  h3::acestep::ops::bf16_add_inplace(d_pre_out_, d_packed_,
                                     std::size_t(batch) * lat_len * kDitConcatChannels, stream);
  gemm_bf16(project_in_w_, d_pre_out_, d_proj_in_, batch * lat_len, kDitInnerDim, kDitConcatChannels,
            d_blas_ws_, kBlasWsBytes, stream);

  // Timestep embedding: Fourier(t) -> fc1 + silu -> fc2
  ops::dit_fourier_features(t_scalar, timestep_features_w_, kDitFourierDim / 2, d_temb_feat_, stream);
  h3::acestep::ops::bf16_gemv(time_fc1_w_, d_temb_feat_, time_fc1_b_, nullptr, d_temb_mid_,
                              kDitInnerDim, kDitFourierDim, stream);
  ops::dit_silu_bias_inplace(d_temb_mid_, nullptr, 1, kDitInnerDim, true, stream);
  h3::acestep::ops::bf16_gemv(time_fc2_w_, d_temb_mid_, time_fc2_b_, nullptr, d_temb_,
                              kDitInnerDim, kDitInnerDim, stream);

  ops::dit_prepend_temb(d_temb_, d_proj_in_, batch, lat_len, kDitInnerDim, d_h_, stream);
  ops::dit_build_rope_table_partial(d_rope_, S, batch, inv_freq_, kDitRotaryDim / 2, stream);

  if (batch == 2) {
    const std::int32_t segs[3] = {0, S, 2 * S};
    CUDA_CHECK(cudaMemcpyAsync(d_segments_, segs, sizeof(segs), cudaMemcpyHostToDevice, stream));
  }

  for (int l = 0; l < kDitLayers; ++l) {
    const auto& blk = blocks_[l];
    ops::dit_layernorm_bf16(d_h_, blk.pre_gamma, blk.pre_beta, d_normed_, rows, kDitInnerDim, kDitLnEps, stream);
    auto cqkv = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                     h3::linear::Input::plain, d_normed_, rows, kDitInnerDim, d_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cqkv, blk.to_qkv, d_qkv_, stream);

    h3::flash::attend(h3::flash::Args{
                          .q = d_qkv_,
                          .k = d_qkv_ + kDitInnerDim,
                          .v = d_qkv_ + 2 * kDitInnerDim,
                          .row_stride = 3 * kDitInnerDim,
                          .head_stride = kDitHeadDim,
                          .rows = rows,
                          .q_heads = kDitHeads,
                          .kv_heads = kDitHeads,
                          .head_dim = kDitHeadDim,
                          .kv_rows = (batch == 1) ? S : 0,
                          .norm = h3::flash::Norm::none,
                          .rope = d_rope_,
                          .rope_pairs = kDitRotaryDim / 2,
                          .mask = h3::flash::Mask::full,
                          .segments = (batch == 2) ? d_segments_ : nullptr,
                          .segment_count = batch,
                          .out = d_attn_,
                      },
                      stream);

    auto co = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, d_attn_, rows, kDitInnerDim, d_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, co, blk.to_out, d_proj_, stream);
    ops::dit_add_residual_to_bf16(d_h_, d_proj_, rows, kDitInnerDim, stream);

    ops::dit_layernorm_bf16(d_h_, blk.ff_gamma, blk.ff_beta, d_normed_, rows, kDitInnerDim, kDitLnEps, stream);
    auto cf1 = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                    h3::linear::Input::plain, d_normed_, rows, kDitInnerDim, d_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cf1, blk.ff_proj, d_ff_mid_, stream);
    ops::dit_glu_silu_second(d_ff_mid_, d_ff_act_, rows, kDitInter, stream);

    auto cf2 = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                    h3::linear::Input::plain, d_ff_act_, rows, kDitInter, d_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cf2, blk.ff_out, d_proj_, stream);
    ops::dit_add_residual_to_bf16(d_h_, d_proj_, rows, kDitInnerDim, stream);
  }

  ops::dit_strip_first_token(d_h_, batch, lat_len, kDitInnerDim, d_stripped_, stream);
  gemm_bf16(project_out_w_, d_stripped_, d_out_128_, batch * lat_len, kDitInChannels, kDitInnerDim,
            d_blas_ws_, kBlasWsBytes, stream);
  gemm_bf16(postprocess_conv_w_, d_out_128_, d_v_out_, batch * lat_len, kDitInChannels, kDitInChannels,
            d_blas_ws_, kBlasWsBytes, stream);
  h3::acestep::ops::bf16_add_inplace(d_v_out_, d_out_128_,
                                     std::size_t(batch) * lat_len * kDitInChannels, stream);
}

Music3LatentResult Music3DitModel::generate_latents(const __nv_bfloat16* d_all_frame_hiddens, int num_frames,
                                                    int steps, float cfg_scale, std::uint64_t seed,
                                                    cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 dit: not loaded");
  if (num_frames <= 0 || steps <= 0) throw std::invalid_argument("music3 dit: invalid frames/steps");

  std::vector<int> chunk_starts;
  if (num_frames <= kDitChunkFrames) {
    chunk_starts.push_back(0);
  } else {
    for (int s = 0; s < num_frames - kDitChunkHop; s += kDitChunkHop) chunk_starts.push_back(s);
  }

  const int max_win_lat = latent_length_for_frames(kDitChunkFrames) + 4;
  const bool use_cfg = (std::fabs(cfg_scale - 1.0f) > 1e-4f);
  ensure_dit_scratch(use_cfg ? 2 : 1, max_win_lat);

  std::mt19937_64 rng(seed);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);

  Music3LatentResult res;
  bool has_prev = false;
  int overlap = 0;

  for (std::size_t k = 0; k < chunk_starts.size(); ++k) {
    const int cs = chunk_starts[k];
    const int ce = std::min(cs + kDitChunkFrames, num_frames);
    const int win_frames = ce - cs;

    const auto tc0 = Clock::now();
    int lat_len = 0;
    const __nv_bfloat16* aligned = align_condition_bf16(
        d_all_frame_hiddens + std::size_t(cs) * kNumCodebooks * kArHidden, win_frames, lat_len, stream);
    CUDA_CHECK(cudaMemcpyAsync(d_cond_cur_, aligned, std::size_t(lat_len) * kCondOutDim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    if (has_prev) {
      overlap = std::min(kOverlapLatentLength, lat_len);
      CUDA_CHECK(cudaMemcpyAsync(d_cond_cur_, d_prev_cond_,
                                 std::size_t(overlap) * kCondOutDim * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    } else {
      overlap = 0;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    res.cond_ms += ms_since(tc0);

    const auto td0 = Clock::now();
    std::vector<float> h_noise(std::size_t(kDitInChannels) * lat_len);
    for (float& x : h_noise) x = norm_dist(rng);
    CUDA_CHECK(cudaMemcpyAsync(d_lat_, h_noise.data(), h_noise.size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    if (overlap > 0) {
      for (int c = 0; c < kDitInChannels; ++c) {
        CUDA_CHECK(cudaMemcpyAsync(d_noise_prompt_ + std::size_t(c) * kOverlapLatentLength,
                                   d_lat_ + std::size_t(c) * lat_len,
                                   std::size_t(overlap) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }

    const float dt = 1.0f / static_cast<float>(steps);
    for (int step = 0; step < steps; ++step) {
      const float t_val = static_cast<float>(step) * dt;
      if (overlap > 0) {
        ops::dit_blend_overlap_ch_major(d_lat_, d_noise_prompt_, d_prev_lat_, t_val,
                                        kDitInChannels, lat_len, overlap, stream);
      }
      forward_impl(d_lat_, d_cond_cur_, t_val, use_cfg ? 2 : 1, lat_len, stream);
      const __nv_bfloat16* v_c = d_v_out_;
      const __nv_bfloat16* v_u = use_cfg ? (d_v_out_ + std::size_t(lat_len) * kDitInChannels) : nullptr;
      ops::dit_cfg_euler_step(d_lat_, v_c, v_u, cfg_scale, dt, kDitInChannels, lat_len, stream);
    }

    // Restore exact previous overlap latents after denoising, then carry [L - 344, L - 172)
    if (overlap > 0) {
      for (int c = 0; c < kDitInChannels; ++c) {
        CUDA_CHECK(cudaMemcpyAsync(d_lat_ + std::size_t(c) * lat_len,
                                   d_prev_lat_ + std::size_t(c) * kOverlapLatentLength,
                                   std::size_t(overlap) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }

    std::vector<float> chunk_out(std::size_t(kDitInChannels) * lat_len);
    CUDA_CHECK(cudaMemcpyAsync(chunk_out.data(), d_lat_, chunk_out.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    res.dit_ms += ms_since(td0);

    res.chunks_planar.push_back(std::move(chunk_out));
    res.chunk_lens.push_back(lat_len);

    if (k + 1 < chunk_starts.size()) {
      const int ov_start = std::max(0, lat_len - 2 * kOverlapLatentLength);
      const int ov_end = std::max(ov_start, lat_len - kOverlapLatentLength);
      const int carry_len = ov_end - ov_start;
      for (int c = 0; c < kDitInChannels; ++c) {
        CUDA_CHECK(cudaMemcpyAsync(d_prev_lat_ + std::size_t(c) * kOverlapLatentLength,
                                   d_lat_ + std::size_t(c) * lat_len + ov_start,
                                   std::size_t(carry_len) * sizeof(float),
                                   cudaMemcpyDeviceToDevice, stream));
      }
      CUDA_CHECK(cudaMemcpyAsync(d_prev_cond_,
                                 d_cond_cur_ + std::size_t(ov_start) * kCondOutDim,
                                 std::size_t(carry_len) * kCondOutDim * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
      has_prev = (carry_len > 0);
    }
  }
  return res;
}

std::vector<float> Music3DitModel::parity_align_condition(const float* host_frame_hiddens_f32, int num_frames,
                                                          int& out_latents, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 dit: not loaded");
  out_latents = latent_length_for_frames(num_frames);
  ensure_cond_scratch(num_frames, out_latents);

  const std::size_t n = std::size_t(num_frames) * kNumCodebooks * kArHidden;
  std::vector<__nv_bfloat16> bf(n);
  for (std::size_t i = 0; i < n; ++i) bf[i] = __float2bfloat16_rn(host_frame_hiddens_f32[i]);
  CUDA_CHECK(cudaMemcpyAsync(cond_in_tmp_, bf.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

  int got_l = 0;
  __nv_bfloat16* d_cond = align_condition_bf16(cond_in_tmp_, num_frames, got_l, stream);

  // Return [2048, out_latents] channel-major FP32 matching PyTorch cond_aligned shape [1, 2048, L]
  std::vector<__nv_bfloat16> host_row(std::size_t(got_l) * kCondOutDim);
  CUDA_CHECK(cudaMemcpyAsync(host_row.data(), d_cond, host_row.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  std::vector<float> ch_major(std::size_t(kCondOutDim) * got_l);
  for (int t = 0; t < got_l; ++t) {
    for (int c = 0; c < kCondOutDim; ++c) {
      ch_major[std::size_t(c) * got_l + t] = __bfloat162float(host_row[std::size_t(t) * kCondOutDim + c]);
    }
  }
  return ch_major;
}

std::vector<float> Music3DitModel::parity_forward_single(const float* host_x_128_by_l,
                                                         const float* host_cond_2048_by_l,
                                                         int seq_len, float t_scalar, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 dit: not loaded");
  ensure_dit_scratch(1, seq_len);

  CUDA_CHECK(cudaMemcpyAsync(d_lat_, host_x_128_by_l, std::size_t(kDitInChannels) * seq_len * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  std::vector<__nv_bfloat16> cond_row(std::size_t(seq_len) * kCondOutDim);
  for (int t = 0; t < seq_len; ++t) {
    for (int c = 0; c < kCondOutDim; ++c) {
      cond_row[std::size_t(t) * kCondOutDim + c] = __float2bfloat16_rn(host_cond_2048_by_l[std::size_t(c) * seq_len + t]);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_cond_cur_, cond_row.data(), cond_row.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));

  forward_impl(d_lat_, d_cond_cur_, t_scalar, 1, seq_len, stream);

  std::vector<__nv_bfloat16> v_row(std::size_t(seq_len) * kDitInChannels);
  CUDA_CHECK(cudaMemcpyAsync(v_row.data(), d_v_out_, v_row.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> out_ch(std::size_t(kDitInChannels) * seq_len);
  for (int t = 0; t < seq_len; ++t) {
    for (int c = 0; c < kDitInChannels; ++c) {
      out_ch[std::size_t(c) * seq_len + t] = __bfloat162float(v_row[std::size_t(t) * kDitInChannels + c]);
    }
  }
  return out_ch;
}

std::vector<float> Music3DitModel::parity_euler_4step(const float* host_x0_128_by_l,
                                                      const float* host_cond_2048_by_l,
                                                      int seq_len, int steps, float cfg_scale,
                                                      cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 dit: not loaded");
  ensure_dit_scratch(2, seq_len);

  CUDA_CHECK(cudaMemcpyAsync(d_lat_, host_x0_128_by_l, std::size_t(kDitInChannels) * seq_len * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  std::vector<__nv_bfloat16> cond_row(std::size_t(seq_len) * kCondOutDim);
  for (int t = 0; t < seq_len; ++t) {
    for (int c = 0; c < kCondOutDim; ++c) {
      cond_row[std::size_t(t) * kCondOutDim + c] = __float2bfloat16_rn(host_cond_2048_by_l[std::size_t(c) * seq_len + t]);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(d_cond_cur_, cond_row.data(), cond_row.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));

  const float dt = 1.0f / static_cast<float>(steps);
  for (int s = 0; s < steps; ++s) {
    const float ts = static_cast<float>(s) * dt;
    forward_impl(d_lat_, d_cond_cur_, ts, 2, seq_len, stream);
    ops::dit_cfg_euler_step(d_lat_, d_v_out_, d_v_out_ + std::size_t(seq_len) * kDitInChannels,
                            cfg_scale, dt, kDitInChannels, seq_len, stream);
  }
  std::vector<float> out(std::size_t(kDitInChannels) * seq_len);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), d_lat_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace h3::music3
