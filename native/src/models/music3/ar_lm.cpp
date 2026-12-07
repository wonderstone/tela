#include "models/music3/ar_lm.h"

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
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::music3 {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kBlasWsBytes = 8ull << 20;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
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

void verify_convrot256(const Safetensors& sf, const std::string& stem) {
  const std::string qk = stem + ".comfy_quant";
  const TensorView& tv = sf.at(qk);
  if (tv.dtype != Dtype::u8 || tv.bytes == 0) {
    throw std::runtime_error("music3 ar: expected U8 comfy_quant for " + stem);
  }
  const std::string_view sv(reinterpret_cast<const char*>(tv.data), tv.bytes);
  const auto j = nlohmann::json::parse(sv, nullptr, false);
  if (!j.is_object() || j.value("format", std::string{}) != "int8_tensorwise" ||
      !j.value("convrot", false) || j.value("convrot_groupsize", 0) != 256) {
    throw std::runtime_error("music3 ar: unsupported quant config for " + stem + ": " + std::string(sv));
  }
}

std::size_t tv_elems(const TensorView& v) {
  std::size_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::size_t>(d);
  return n;
}

int sample_top_k_host(std::vector<float>& logits, int top_k, std::mt19937_64& rng) {
  const int n = static_cast<int>(logits.size());
  const int k = std::clamp(top_k, 1, n);
  for (float& v : logits) {
    if (std::isnan(v)) v = -1e9f;
    else if (v == std::numeric_limits<float>::infinity()) v = 1e9f;
    else if (v == -std::numeric_limits<float>::infinity()) v = -1e9f;
  }
  std::vector<int> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::nth_element(idx.begin(), idx.begin() + k - 1, idx.end(),
                   [&](int a, int b) { return logits[a] > logits[b]; });
  float max_v = -std::numeric_limits<float>::infinity();
  for (int i = 0; i < k; ++i) max_v = std::max(max_v, logits[idx[i]]);
  double sum = 0.0;
  std::vector<double> weights(k, 0.0);
  for (int i = 0; i < k; ++i) {
    const double w = std::exp(static_cast<double>(logits[idx[i]] - max_v));
    weights[i] = std::isfinite(w) ? w : 0.0;
    sum += weights[i];
  }
  if (sum <= 1e-12) return idx[0];
  std::uniform_real_distribution<double> u(0.0, sum);
  const double target = u(rng);
  double acc = 0.0;
  for (int i = 0; i < k; ++i) {
    acc += weights[i];
    if (target <= acc) return idx[i];
  }
  return idx[k - 1];
}

int sample_c0_cfg(const std::vector<float>& cond, const std::vector<float>& uncond,
                  bool pruned_head, float cfg_scale, int top_k, std::mt19937_64& rng) {
  const int n = static_cast<int>(cond.size());
  const int k = std::clamp(top_k, 1, n);
  std::vector<int> valid_indices;
  if (pruned_head) {
    valid_indices.resize(n);
    std::iota(valid_indices.begin(), valid_indices.end(), 0);
  } else {
    valid_indices.reserve(kC0Vocab + 1);
    valid_indices.push_back(kAudioEnd);
    for (int i = 0; i < kC0Vocab; ++i) valid_indices.push_back(kAudioCodeOffset + i);
  }

  // Conditional threshold at top-k valid positions
  const int kv = std::min<int>(k, static_cast<int>(valid_indices.size()));
  std::nth_element(valid_indices.begin(), valid_indices.begin() + kv - 1, valid_indices.end(),
                   [&](int a, int b) { return cond[a] > cond[b]; });
  const float cond_thresh = cond[valid_indices[kv - 1]];

  std::vector<float> guided(n, -std::numeric_limits<float>::infinity());
  for (int idx : valid_indices) {
    if (cond[idx] >= cond_thresh) {
      guided[idx] = uncond[idx] + (cond[idx] - uncond[idx]) * cfg_scale;
    }
  }
  return sample_top_k_host(guided, kv, rng);
}

}  // namespace

Music3ArModel::~Music3ArModel() { release(); }

void Music3ArModel::release() {
  loaded_ = false;
  global_layers_.clear();
  depth_layers_.clear();
  depth_heads_.clear();
  k_cache_[0].clear();
  k_cache_[1].clear();
  v_cache_[0].clear();
  v_cache_[1].clear();
  frames_arena_.release();
  prefill_arena_.release();
  work_arena_.release();
  kv_arena_.release();
  weights_arena_.release();
  pf_cap_ = 0;
  kv_pos_ = 0;
}

void Music3ArModel::load(const std::filesystem::path& checkpoint, int max_seq, cudaStream_t stream) {
  release();
  max_seq_ = max_seq;

  Safetensors sf(checkpoint);
  if (!sf.has("tokenizer_json")) {
    throw std::runtime_error("music3 ar: missing tokenizer_json in " + checkpoint.string());
  }
  {
    const TensorView& tj = sf.at("tokenizer_json");
    tokenizer_ = h3::text_encoder::Tokenizer::from_json_str(
        std::string_view(reinterpret_cast<const char*>(tj.data), tj.bytes), false);
  }

  pruned_embedding_ = sf.has("model.embed_tokens_prefill.weight");
  pruned_lm_head_ = sf.has("model.lm_head_pruned.weight");

  const std::string prefill_emb_k = pruned_embedding_ ? "model.embed_tokens_prefill.weight" : "model.embed_tokens.weight";
  const std::string lm_head_k = pruned_lm_head_ ? "model.lm_head_pruned.weight" : "model.lm_head.weight";
  const std::size_t prefill_rows = sf.at(prefill_emb_k).shape.at(0);
  const std::size_t lm_rows = sf.at(lm_head_k).shape.at(0);
  vocab_full_ = static_cast<int>(lm_rows);

  auto plan_weights = [&](Bump& b) {
    b.alloc<__nv_bfloat16>(prefill_rows * kArHidden);
    if (pruned_embedding_) b.alloc<__nv_bfloat16>(std::size_t(kC0Vocab) * kArHidden);
    b.alloc<__nv_bfloat16>(lm_rows * kArHidden);
    b.alloc<__nv_bfloat16>(kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t((kNumCodebooks - 1) * kAudioVocab) * kArHidden);

    auto alloc_i8 = [&](int rows, int cols) {
      b.alloc<std::int8_t>(round_up(std::size_t(rows) * cols, 256));
      b.alloc<float>(round_up(std::size_t(rows), 64));
    };

    const int qkv_rows = (kArQHeads + 2 * kArKvHeads) * kArHeadDim;  // 6144
    for (int l = 0; l < kArLayers; ++l) {
      b.alloc<__nv_bfloat16>(kArHidden);
      alloc_i8(qkv_rows, kArHidden);
      b.alloc<__nv_bfloat16>(kArHeadDim);
      b.alloc<__nv_bfloat16>(kArHeadDim);
      alloc_i8(kArHidden, kArHidden);
      b.alloc<__nv_bfloat16>(kArHidden);
      alloc_i8(2 * kArInter, kArHidden);
      alloc_i8(kArHidden, kArInter);
    }

    b.alloc<__nv_bfloat16>(std::size_t(kArHidden) * kArHidden);  // depth projection
    b.alloc<__nv_bfloat16>(std::size_t(kDepthPosMax) * kArHidden);
    b.alloc<__nv_bfloat16>(kArHidden);
    for (int j = 0; j < kNumCodebooks - 1; ++j) b.alloc<__nv_bfloat16>(std::size_t(kAudioVocab) * kArHidden);

    for (int l = 0; l < kDepthLayers; ++l) {
      b.alloc<__nv_bfloat16>(kArHidden);
      alloc_i8(3 * kArHidden, kArHidden);
      alloc_i8(kArHidden, kArHidden);
      b.alloc<__nv_bfloat16>(kArHidden);
      alloc_i8(2 * kDepthInter, kArHidden);
      alloc_i8(kArHidden, kDepthInter);
    }
  };

  Bump meas = Bump::measure();
  plan_weights(meas);
  weights_arena_.resize(meas.bytes());
  Bump wb = Bump::over(weights_arena_.at(0), weights_arena_.capacity());

  // Staging host buffer <= ~256 MB (avoid 9GB double allocation)
  std::vector<std::byte> host_stage;
  auto upload_bf16 = [&](const std::string& name, const __nv_bfloat16*& ptr, std::size_t expected_elems) {
    const TensorView& tv = sf.at(name);
    if (tv_elems(tv) != expected_elems) {
      throw std::runtime_error("music3 ar: unexpected shape on " + name);
    }
    __nv_bfloat16* dev = wb.alloc<__nv_bfloat16>(expected_elems);
    host_stage.resize(expected_elems * sizeof(__nv_bfloat16));
    read_into(sf, name, reinterpret_cast<__nv_bfloat16*>(host_stage.data()), expected_elems);
    CUDA_CHECK(cudaMemcpyAsync(dev, host_stage.data(), expected_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    ptr = dev;
  };
  auto upload_i8_convrot = [&](const std::string& stem, h3::linear::Weight& out, int rows, int cols) {
    verify_convrot256(sf, stem);
    const std::size_t code_count = std::size_t(rows) * cols;
    const TensorView& wt = sf.at(stem + ".weight");
    const TensorView& sc = sf.at(stem + ".weight_scale");
    if (wt.dtype != Dtype::i8 || wt.shape.size() != 2 || wt.shape[0] != rows || wt.shape[1] != cols) {
      throw std::runtime_error("music3 ar: weight shape/dtype mismatch for " + stem);
    }
    if (sc.dtype != Dtype::f32 || tv_elems(sc) != std::size_t(rows)) {
      throw std::runtime_error("music3 ar: weight_scale mismatch for " + stem);
    }
    std::int8_t* dev_codes = wb.alloc<std::int8_t>(round_up(code_count, 256));
    float* dev_scale = wb.alloc<float>(round_up(std::size_t(rows), 64));
    CUDA_CHECK(cudaMemcpyAsync(dev_codes, wt.data, code_count, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dev_scale, sc.data, std::size_t(rows) * sizeof(float), cudaMemcpyHostToDevice, stream));
    out = h3::linear::Weight{.codes = dev_codes, .scale = dev_scale, .bias = nullptr, .rows = rows, .cols = cols};
  };

  upload_bf16(prefill_emb_k, embed_prefill_, prefill_rows * kArHidden);
  if (pruned_embedding_) upload_bf16("model.embed_tokens_audio.weight", embed_audio_, std::size_t(kC0Vocab) * kArHidden);
  upload_bf16(lm_head_k, lm_head_, lm_rows * kArHidden);
  upload_bf16("model.norm.weight", final_norm_, kArHidden);
  upload_bf16("model.audio_extra_embedding.weight", audio_extra_emb_,
              std::size_t((kNumCodebooks - 1) * kAudioVocab) * kArHidden);

  const int qkv_rows = (kArQHeads + 2 * kArKvHeads) * kArHeadDim;
  global_layers_.resize(kArLayers);
  for (int l = 0; l < kArLayers; ++l) {
    const std::string p = "model.layers." + std::to_string(l) + ".";
    auto& lw = global_layers_[l];
    upload_bf16(p + "input_layernorm.weight", lw.input_norm, kArHidden);
    upload_i8_convrot(p + "self_attn.qkv_proj", lw.qkv, qkv_rows, kArHidden);
    upload_bf16(p + "self_attn.q_norm.weight", lw.q_norm, kArHeadDim);
    upload_bf16(p + "self_attn.k_norm.weight", lw.k_norm, kArHeadDim);
    upload_i8_convrot(p + "self_attn.o_proj", lw.o_proj, kArHidden, kArHidden);
    upload_bf16(p + "post_attention_layernorm.weight", lw.post_norm, kArHidden);
    upload_i8_convrot(p + "mlp.gate_up_proj", lw.gate_up, 2 * kArInter, kArHidden);
    upload_i8_convrot(p + "mlp.down_proj", lw.down, kArHidden, kArInter);
  }

  upload_bf16("model.audio_decoder.projection.weight", depth_proj_, std::size_t(kArHidden) * kArHidden);
  upload_bf16("model.audio_decoder.pos_embedding.weight", depth_pos_emb_, std::size_t(kDepthPosMax) * kArHidden);
  upload_bf16("model.audio_decoder.norm.weight", depth_norm_, kArHidden);
  depth_heads_.resize(kNumCodebooks - 1);
  for (int j = 0; j < kNumCodebooks - 1; ++j) {
    upload_bf16("model.audio_decoder.audio_heads." + std::to_string(j) + ".weight",
                depth_heads_[j], std::size_t(kAudioVocab) * kArHidden);
  }

  depth_layers_.resize(kDepthLayers);
  for (int l = 0; l < kDepthLayers; ++l) {
    const std::string p = "model.audio_decoder.layers." + std::to_string(l) + ".";
    auto& dl = depth_layers_[l];
    upload_bf16(p + "input_layernorm.weight", dl.input_norm, kArHidden);
    upload_i8_convrot(p + "self_attn.qkv_proj", dl.qkv, 3 * kArHidden, kArHidden);
    upload_i8_convrot(p + "self_attn.o_proj", dl.o_proj, kArHidden, kArHidden);
    upload_bf16(p + "post_attention_layernorm.weight", dl.post_norm, kArHidden);
    upload_i8_convrot(p + "mlp.gate_up_proj", dl.gate_up, 2 * kDepthInter, kArHidden);
    upload_i8_convrot(p + "mlp.down_proj", dl.down, kArHidden, kDepthInter);
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  sf.advise_dontneed();

  allocate_runtime_buffers(stream);
  loaded_ = true;
}

void Music3ArModel::allocate_runtime_buffers(cudaStream_t stream) {
  const std::size_t kv_layer_elems = std::size_t(kArKvHeads) * max_seq_ * kArHeadDim;
  Bump kb = Bump::measure();
  for (int s = 0; s < 2; ++s) {
    for (int l = 0; l < kArLayers; ++l) {
      kb.alloc<__nv_bfloat16>(kv_layer_elems);
      kb.alloc<__nv_bfloat16>(kv_layer_elems);
    }
  }
  kb.alloc<float2>(std::size_t(max_seq_) * (kArHeadDim / 2));
  kv_arena_.resize(kb.bytes());
  Bump kwb = Bump::over(kv_arena_.at(0), kv_arena_.capacity());
  for (int s = 0; s < 2; ++s) {
    k_cache_[s].resize(kArLayers);
    v_cache_[s].resize(kArLayers);
    for (int l = 0; l < kArLayers; ++l) {
      k_cache_[s][l] = kwb.alloc<__nv_bfloat16>(kv_layer_elems);
      v_cache_[s][l] = kwb.alloc<__nv_bfloat16>(kv_layer_elems);
    }
  }
  rope_table_ = kwb.alloc<float2>(std::size_t(max_seq_) * (kArHeadDim / 2));
  h3::acestep::ops::bf16_build_rope_table(rope_table_, max_seq_, kArHeadDim / 2, kArRopeTheta, stream);

  const std::size_t dec_coded_sz = std::max(
      h3::linear::coded_bytes(h3::linear::Format::int8, h3::linear::Input::plain, 2, kArHidden),
      h3::linear::coded_bytes(h3::linear::Format::int8, h3::linear::Input::plain, 2, kArInter));
  const std::size_t dep_coded_sz =
      h3::linear::coded_bytes(h3::linear::Format::int8, h3::linear::Input::plain, 32, kDepthInter);

  auto lay_work = [&](Bump& b) {
    b.alloc<__nv_bfloat16>(2 * kArHidden);
    b.alloc<__nv_bfloat16>(2 * kArHidden);
    b.alloc<__nv_bfloat16>(2 * ((kArQHeads + 2 * kArKvHeads) * kArHeadDim));
    b.alloc<__nv_bfloat16>(2 * kArHidden);
    b.alloc<__nv_bfloat16>(2 * kArHidden);
    b.alloc<__nv_bfloat16>(2 * kArHidden);
    b.alloc<__nv_bfloat16>(2 * kArInter);
    b.alloc<std::byte>(dec_coded_sz);
    b.alloc<float>(std::size_t(kArQHeads) * h3::acestep::ops::k_gqa_splits * 2);
    b.alloc<float>(std::size_t(kArQHeads) * h3::acestep::ops::k_gqa_splits * kArHeadDim);
    b.alloc<float>(vocab_full_);
    b.alloc<float>(vocab_full_);
    b.alloc<std::int32_t>(7);

    b.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(32) * 3 * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(32) * kDepthInter);
    b.alloc<std::byte>(dep_coded_sz);
    b.alloc<float>(kAudioVocab);
    b.alloc<float>(kAudioVocab);
    b.alloc<__nv_bfloat16>(std::size_t(kNumCodebooks) * kArHidden);
    b.alloc<std::byte>(kBlasWsBytes);
  };
  Bump wm = Bump::measure();
  lay_work(wm);
  work_arena_.resize(wm.bytes());
  Bump wb = Bump::over(work_arena_.at(0), work_arena_.capacity());
  dec_h_ = wb.alloc<__nv_bfloat16>(2 * kArHidden);
  dec_normed_ = wb.alloc<__nv_bfloat16>(2 * kArHidden);
  dec_qkv_ = wb.alloc<__nv_bfloat16>(2 * ((kArQHeads + 2 * kArKvHeads) * kArHeadDim));
  dec_q_ = wb.alloc<__nv_bfloat16>(2 * kArHidden);
  dec_attn_ = wb.alloc<__nv_bfloat16>(2 * kArHidden);
  dec_proj_ = wb.alloc<__nv_bfloat16>(2 * kArHidden);
  dec_mlp_ = wb.alloc<__nv_bfloat16>(2 * kArInter);
  dec_coded_ = wb.alloc<std::byte>(dec_coded_sz);
  dec_partial_ml_ = wb.alloc<float>(std::size_t(kArQHeads) * h3::acestep::ops::k_gqa_splits * 2);
  dec_partial_o_ = wb.alloc<float>(std::size_t(kArQHeads) * h3::acestep::ops::k_gqa_splits * kArHeadDim);
  dec_logits0_ = wb.alloc<float>(vocab_full_);
  dec_logits1_ = wb.alloc<float>(vocab_full_);
  dec_codes_7_ = wb.alloc<std::int32_t>(7);

  dep_seq_ = wb.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
  dep_h_ = wb.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
  dep_normed_ = wb.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
  dep_qkv_ = wb.alloc<__nv_bfloat16>(std::size_t(32) * 3 * kArHidden);
  dep_attn_ = wb.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
  dep_proj_ = wb.alloc<__nv_bfloat16>(std::size_t(32) * kArHidden);
  dep_mlp_ = wb.alloc<__nv_bfloat16>(std::size_t(32) * kDepthInter);
  dep_coded_ = wb.alloc<std::byte>(dep_coded_sz);
  dep_logits0_ = wb.alloc<float>(kAudioVocab);
  dep_logits1_ = wb.alloc<float>(kAudioVocab);
  frame_acc_ = wb.alloc<__nv_bfloat16>(std::size_t(kNumCodebooks) * kArHidden);
  blas_ws_ = wb.alloc<std::byte>(kBlasWsBytes);

  host_c0_logits_c_.resize(vocab_full_);
  host_c0_logits_u_.resize(vocab_full_);
}

void Music3ArModel::ensure_prefill_scratch(int seq_len) {
  if (seq_len <= pf_cap_) return;
  pf_cap_ = std::max(seq_len, 256);
  const int rows = 2 * pf_cap_;
  const int qkv_dim = (kArQHeads + 2 * kArKvHeads) * kArHeadDim;
  const std::size_t coded_sz = std::max(
      h3::linear::coded_bytes(h3::linear::Format::int8, h3::linear::Input::plain, rows, kArHidden),
      h3::linear::coded_bytes(h3::linear::Format::int8, h3::linear::Input::plain, rows, kArInter));

  auto lay = [&](Bump& b) {
    b.alloc<std::int32_t>(rows);
    b.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(rows) * qkv_dim);
    b.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
    b.alloc<__nv_bfloat16>(std::size_t(rows) * kArInter);
    b.alloc<std::byte>(coded_sz);
    b.alloc<std::byte>(kBlasWsBytes);
  };
  Bump bm = Bump::measure();
  lay(bm);
  prefill_arena_.resize(bm.bytes());
  Bump bp = Bump::over(prefill_arena_.at(0), prefill_arena_.capacity());
  pf_ids_ = bp.alloc<std::int32_t>(rows);
  pf_h_ = bp.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
  pf_normed_ = bp.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
  pf_qkv_ = bp.alloc<__nv_bfloat16>(std::size_t(rows) * qkv_dim);
  pf_q_ = bp.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
  pf_attn_ = bp.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
  pf_proj_ = bp.alloc<__nv_bfloat16>(std::size_t(rows) * kArHidden);
  pf_mlp_ = bp.alloc<__nv_bfloat16>(std::size_t(rows) * kArInter);
  pf_coded_ = bp.alloc<std::byte>(coded_sz);
  pf_blas_ws_ = bp.alloc<std::byte>(kBlasWsBytes);
}

std::vector<std::int32_t> Music3ArModel::tokenize_prompt(std::string_view caption, std::string_view lyrics) const {
  if (!loaded_) throw std::runtime_error("music3 ar: not loaded");
  const std::string text = build_prompt(caption, lyrics);
  auto ids = tokenizer_.encode(text);
  if (static_cast<int>(ids.size()) > kMaxPromptTokens) {
    throw std::runtime_error("music3 ar: prompt exceeded 5000 tokens");
  }
  return ids;
}

void Music3ArModel::run_global_prefill(std::span<const std::int32_t> cond_ids,
                                       std::span<const std::int32_t> uncond_ids, cudaStream_t stream) {
  const int s = static_cast<int>(cond_ids.size());
  if (s <= 0 || static_cast<int>(uncond_ids.size()) != s || s >= max_seq_) {
    throw std::invalid_argument("music3 ar: invalid prefill lengths");
  }
  ensure_prefill_scratch(s);

  const int rows = 2 * s;
  const int qkv_dim = (kArQHeads + 2 * kArKvHeads) * kArHeadDim;
  std::vector<std::int32_t> pair_ids(rows);
  std::copy_n(cond_ids.data(), s, pair_ids.data());
  std::copy_n(uncond_ids.data(), s, pair_ids.data() + s);

  CUDA_CHECK(cudaMemcpyAsync(pf_ids_, pair_ids.data(), std::size_t(rows) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  h3::acestep::ops::bf16_embed_lookup(embed_prefill_, pf_ids_, rows, kArHidden, pf_h_, stream);
  h3::acestep::ops::bf16_rms_norm(pf_h_, global_layers_[0].input_norm, pf_normed_, rows, kArHidden, kArRmsEps, stream);

  for (int l = 0; l < kArLayers; ++l) {
    const auto& lw = global_layers_[l];
    auto cqkv = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                     h3::linear::Input::plain, pf_normed_, rows, kArHidden, pf_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cqkv, lw.qkv, pf_qkv_, stream);

    for (int b = 0; b < 2; ++b) {
      const __nv_bfloat16* b_qkv = pf_qkv_ + std::size_t(b * s) * qkv_dim;
      __nv_bfloat16* b_q = pf_q_ + std::size_t(b * s) * kArHidden;
      __nv_bfloat16* b_attn = pf_attn_ + std::size_t(b * s) * kArHidden;
      h3::acestep::ops::qk_norm_rope_kv_write(b_qkv, lw.q_norm, lw.k_norm, rope_table_, 0, s,
                                              kArQHeads, kArKvHeads, kArHeadDim, kArRmsEps,
                                              b_q, k_cache_[b][l], v_cache_[b][l], max_seq_, stream);
      h3::flash::attend(h3::flash::Args{
                            .q = b_q,
                            .k = k_cache_[b][l],
                            .v = v_cache_[b][l],
                            .row_stride = kArHidden,
                            .head_stride = kArHeadDim,
                            .rows = s,
                            .q_heads = kArQHeads,
                            .kv_heads = kArKvHeads,
                            .head_dim = kArHeadDim,
                            .kv_rows = s,
                            .kv_row_stride = kArHeadDim,
                            .kv_head_stride = static_cast<long long>(max_seq_) * kArHeadDim,
                            .norm = h3::flash::Norm::none,
                            .mask = h3::flash::Mask::causal,
                            .out = b_attn,
                        },
                        stream);
    }

    auto co = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, pf_attn_, rows, kArHidden, pf_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, co, lw.o_proj, pf_proj_, stream);
    h3::acestep::ops::bf16_add_rms_norm(pf_h_, pf_proj_, lw.post_norm, pf_normed_, rows, kArHidden, kArRmsEps, stream);

    auto cg = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, pf_normed_, rows, kArHidden, pf_coded_, stream);
    h3::linear::multiply_swiglu(h3::linear::Format::int8, h3::linear::Path::base, cg, lw.gate_up, pf_mlp_, stream);

    auto cd = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, pf_mlp_, rows, kArInter, pf_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cd, lw.down, pf_proj_, stream);

    const __nv_bfloat16* next_nw = (l + 1 < kArLayers) ? global_layers_[l + 1].input_norm : final_norm_;
    h3::acestep::ops::bf16_add_rms_norm(pf_h_, pf_proj_, next_nw, pf_normed_, rows, kArHidden, kArRmsEps, stream);
  }

  // Copy final prefill token normalized hidden states for slot 0 and slot 1 into dec_normed_[0..1]
  CUDA_CHECK(cudaMemcpyAsync(dec_normed_, pf_normed_ + std::size_t(s - 1) * kArHidden,
                             std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(dec_normed_ + kArHidden, pf_normed_ + std::size_t(2 * s - 1) * kArHidden,
                             std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  kv_pos_ = s;
}

void Music3ArModel::run_global_step(const __nv_bfloat16* d_input_b2_h, cudaStream_t stream) {
  if (kv_pos_ >= max_seq_) throw std::runtime_error("music3 ar: exceeded max_seq KV length");
  const int qkv_dim = (kArQHeads + 2 * kArKvHeads) * kArHeadDim;

  if (d_input_b2_h != dec_h_) {
    CUDA_CHECK(cudaMemcpyAsync(dec_h_, d_input_b2_h, std::size_t(2) * kArHidden * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  }
  h3::acestep::ops::bf16_rms_norm(dec_h_, global_layers_[0].input_norm, dec_normed_, 2, kArHidden, kArRmsEps, stream);

  for (int l = 0; l < kArLayers; ++l) {
    const auto& lw = global_layers_[l];
    auto cqkv = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                     h3::linear::Input::plain, dec_normed_, 2, kArHidden, dec_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cqkv, lw.qkv, dec_qkv_, stream);

    for (int b = 0; b < 2; ++b) {
      h3::acestep::ops::qk_norm_rope_kv_write(dec_qkv_ + std::size_t(b) * qkv_dim, lw.q_norm, lw.k_norm,
                                              rope_table_, kv_pos_, 1, kArQHeads, kArKvHeads, kArHeadDim, kArRmsEps,
                                              dec_q_ + std::size_t(b) * kArHidden,
                                              k_cache_[b][l], v_cache_[b][l], max_seq_, stream);
      h3::acestep::ops::gqa_decode_attn(dec_q_ + std::size_t(b) * kArHidden,
                                        k_cache_[b][l], v_cache_[b][l], kv_pos_, max_seq_,
                                        kArQHeads, kArKvHeads, kArHeadDim,
                                        dec_partial_ml_, dec_partial_o_,
                                        dec_attn_ + std::size_t(b) * kArHidden, stream);
    }

    auto co = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, dec_attn_, 2, kArHidden, dec_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, co, lw.o_proj, dec_proj_, stream);
    h3::acestep::ops::bf16_add_rms_norm(dec_h_, dec_proj_, lw.post_norm, dec_normed_, 2, kArHidden, kArRmsEps, stream);

    auto cg = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, dec_normed_, 2, kArHidden, dec_coded_, stream);
    h3::linear::multiply_swiglu(h3::linear::Format::int8, h3::linear::Path::base, cg, lw.gate_up, dec_mlp_, stream);

    auto cd = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, dec_mlp_, 2, kArInter, dec_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cd, lw.down, dec_proj_, stream);

    const __nv_bfloat16* next_nw = (l + 1 < kArLayers) ? global_layers_[l + 1].input_norm : final_norm_;
    h3::acestep::ops::bf16_add_rms_norm(dec_h_, dec_proj_, next_nw, dec_normed_, 2, kArHidden, kArRmsEps, stream);
  }
  ++kv_pos_;
}

void Music3ArModel::run_depth_step(int seq_len, const __nv_bfloat16* d_seq_b2_t_h, __nv_bfloat16* d_out_b2_h,
                                   cudaStream_t stream) {
  const int rows = 2 * seq_len;
  // Project all tokens [2, seq_len, 4096] -> dep_h_, then add pos_embedding[0..seq_len)
  gemm_bf16(depth_proj_, d_seq_b2_t_h, dep_h_, rows, kArHidden, kArHidden, blas_ws_, kBlasWsBytes, stream);
  ops::depth_add_pos(depth_pos_emb_, seq_len, 2, kArHidden, dep_h_, stream);
  h3::acestep::ops::bf16_rms_norm(dep_h_, depth_layers_[0].input_norm, dep_normed_, rows, kArHidden, kArRmsEps, stream);

  for (int l = 0; l < kDepthLayers; ++l) {
    const auto& dl = depth_layers_[l];
    auto cqkv = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                     h3::linear::Input::plain, dep_normed_, rows, kArHidden, dep_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cqkv, dl.qkv, dep_qkv_, stream);

    ops::depth_causal_mha_d256(dep_qkv_, 2, seq_len, kDepthHeads, kDepthHeadDim, dep_attn_, stream);

    auto co = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, dep_attn_, rows, kArHidden, dep_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, co, dl.o_proj, dep_proj_, stream);
    h3::acestep::ops::bf16_add_rms_norm(dep_h_, dep_proj_, dl.post_norm, dep_normed_, rows, kArHidden, kArRmsEps, stream);

    auto cg = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, dep_normed_, rows, kArHidden, dep_coded_, stream);
    h3::linear::multiply_swiglu(h3::linear::Format::int8, h3::linear::Path::base, cg, dl.gate_up, dep_mlp_, stream);

    auto cd = h3::linear::quantize(h3::linear::Format::int8, h3::linear::Path::base,
                                   h3::linear::Input::plain, dep_mlp_, rows, kDepthInter, dep_coded_, stream);
    h3::linear::multiply(h3::linear::Format::int8, h3::linear::Path::base, cd, dl.down, dep_proj_, stream);

    const __nv_bfloat16* next_nw = (l + 1 < kDepthLayers) ? depth_layers_[l + 1].input_norm : depth_norm_;
    h3::acestep::ops::bf16_add_rms_norm(dep_h_, dep_proj_, next_nw, dep_normed_, rows, kArHidden, kArRmsEps, stream);
  }

  // Last token hidden for b=0 and b=1
  CUDA_CHECK(cudaMemcpyAsync(d_out_b2_h, dep_normed_ + std::size_t(seq_len - 1) * kArHidden,
                             std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_out_b2_h + kArHidden, dep_normed_ + std::size_t(2 * seq_len - 1) * kArHidden,
                             std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
}

void Music3ArModel::compute_c0_logits_host(cudaStream_t stream) {
  h3::acestep::ops::bf16_gemv2_f32(lm_head_, dec_normed_, dec_normed_ + kArHidden,
                                   dec_logits0_, dec_logits1_, vocab_full_, kArHidden, stream);
  CUDA_CHECK(cudaMemcpyAsync(host_c0_logits_c_.data(), dec_logits0_, std::size_t(vocab_full_) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(host_c0_logits_u_.data(), dec_logits1_, std::size_t(vocab_full_) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

Music3ArResult Music3ArModel::generate(std::string_view caption, std::string_view lyrics,
                                       double max_duration_seconds, std::uint64_t seed,
                                       float cfg_scale, int top_k, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 ar: not loaded");
  if (max_duration_seconds <= 0.0) throw std::invalid_argument("music3 ar: duration must be positive");

  const int decode_limit = std::min(static_cast<int>(max_duration_seconds * kArFrameRate), kMaxAudioFrames);
  if (decode_limit <= 0) throw std::invalid_argument("music3 ar: duration shorter than one audio frame");

  const auto t0 = Clock::now();
  const auto cond_ids = tokenize_prompt(caption, lyrics);
  std::vector<std::int32_t> uncond_ids = cond_ids;
  for (std::size_t i = 1; i + 2 < uncond_ids.size(); ++i) uncond_ids[i] = kAudioCfg;
  const double tokenize_ms = ms_since(t0);

  if (static_cast<int>(cond_ids.size()) + decode_limit + 2 > max_seq_) {
    throw std::runtime_error("music3 ar: requested sequence exceeds max_ar_seq KV capacity");
  }

  // Reserve GPU buffer for up to decode_limit frames of [8 * 4096] BF16
  frames_arena_.resize(std::size_t(decode_limit) * kNumCodebooks * kArHidden * sizeof(__nv_bfloat16));
  auto* d_frames_out = reinterpret_cast<__nv_bfloat16*>(frames_arena_.at(0));

  const auto t1 = Clock::now();
  run_global_prefill(cond_ids, uncond_ids, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const double prefill_ms = ms_since(t1);

  const auto t2 = Clock::now();
  std::mt19937_64 rng(derive_music3_seed(seed, "ar"));

  std::vector<float> dh_c(kAudioVocab), dh_u(kAudioVocab), guided_d(kAudioVocab);
  const float emb_scale = 1.f / std::sqrt(static_cast<float>(kNumCodebooks));
  const __nv_bfloat16* c0_table = pruned_embedding_ ? embed_audio_ : embed_prefill_;
  const int c0_emb_offset = pruned_embedding_ ? 0 : kAudioCodeOffset;

  Music3ArResult res;
  int emitted = 0;

  // Frame loop matches ar.py / encoders.py exact frame indexing (step 0 consumes <|audio_start|>, steps 1.. emit)
  for (int frame_idx = 0; frame_idx <= decode_limit; ++frame_idx) {
    compute_c0_logits_host(stream);
    const int sampled_c0_raw = sample_c0_cfg(host_c0_logits_c_, host_c0_logits_u_,
                                             pruned_lm_head_, cfg_scale, top_k, rng);
    const int stop_tok = pruned_lm_head_ ? 0 : kAudioEnd;
    if (sampled_c0_raw == stop_tok) {
      break;
    }
    const int c0_code = pruned_lm_head_ ? (sampled_c0_raw - 1) : (sampled_c0_raw - kAudioCodeOffset);

    // Save global last_hidden[:1] to frame_acc_[0] before depth overwrites scratch
    if (frame_idx > 0) {
      CUDA_CHECK(cudaMemcpyAsync(frame_acc_, dec_normed_, std::size_t(kArHidden) * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    }

    // Seed dep_seq_: step 0 = last_hidden, step 1 = embed(c0) for b=0 and b=1
    for (int b = 0; b < 2; ++b) {
      CUDA_CHECK(cudaMemcpyAsync(dep_seq_ + (std::size_t(b) * kDepthPosMax + 0) * kArHidden,
                                 dec_normed_ + std::size_t(b) * kArHidden,
                                 std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(dep_seq_ + (std::size_t(b) * kDepthPosMax + 1) * kArHidden,
                                 c0_table + std::size_t(c0_emb_offset + c0_code) * kArHidden,
                                 std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }

    std::int32_t codes_8[8] = {c0_code, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 1; j < kNumCodebooks; ++j) {
      // Pack contiguous [2, j+1, 4096] into dep_proj_? Use dec_q_ scratch? Copy batch rows cleanly
      // dep_seq_ has stride kDepthPosMax*H; pack tightly into dep_normed_ (or dec_qkv_ temporary) -> wait use dec_qkv_? No, copy rows into dec_proj_? Use pf_h_ or alloc dep_pack!
      // Pack into first 2*(j+1)*H of work_arena_? Better: pack row-by-row into dec_mlp_ (2*12288 >= 3*4096? No, 16*2=32 rows).
      // Wait: depth_pos max step <= 8, so 2*8=16 rows! Copy tightly inside prefill_arena_/dep_seq_ packed layout per call!
      const int cur_len = j + 1;
      for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMemcpyAsync(dep_h_ + std::size_t(b * cur_len) * kArHidden,
                                   dep_seq_ + std::size_t(b * kDepthPosMax) * kArHidden,
                                   std::size_t(cur_len) * kArHidden * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      }
      // Swap/use dec_normed_? wait dec_normed_ holds global last_hidden until frame step finishes! Wait we copied dec_normed_[0] into frame_acc_[0]!
      // Output depth last hidden into dec_q_ [2, 4096] (not used until next run_global_step!)
      // NOTE: run_depth_step overwrites dep_h_ after projecting d_seq_b2_t_h, so pass dep_h_ -> dep_h_ ONLY via dec_proj_/etc? Wait gemm_bf16 cannot alias x and y!
      // Wait: dec_qkv_ holds 2*6144 = 12288 rows? 12288 * H? Wait dec_qkv_ is 2*6144 floats/bf16! No, 2*6144 elements!
      // Use pf_h_ (already guaranteed >= 2*16*H = 32*H elements!) or pack into pre-allocated dep_seq_?
      // Even simpler: compute in-place ONLY from dep_normed_? Remember run_depth_step reads d_seq_b2_t_h -> writes dep_h_, so pass dep_qkv_ as packed seq? Wait dep_qkv_ is 32*3*H = 96*H! YES! dep_qkv_ is ONLY overwritten AFTER gemm reads? NO, dep_qkv_ is overwritten inside depth_layers loop AFTER initial projection dep_h_ = depth_proj * input!!
      // Double check: at start of run_depth_step, gemm_bf16(depth_proj_, input, dep_h_) runs FIRST, before dep_qkv_ is touched! So packing into dep_qkv_ is 100% non-aliasing and safe!
      for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMemcpyAsync(dep_qkv_ + std::size_t(b * cur_len) * kArHidden,
                                   dep_seq_ + std::size_t(b * kDepthPosMax) * kArHidden,
                                   std::size_t(cur_len) * kArHidden * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      }
      run_depth_step(cur_len, dep_qkv_, dec_q_, stream);
      if (frame_idx > 0) {
        CUDA_CHECK(cudaMemcpyAsync(frame_acc_ + std::size_t(j) * kArHidden, dec_q_,
                                   std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
      }

      h3::acestep::ops::bf16_gemv2_f32(depth_heads_[j - 1], dec_q_, dec_q_ + kArHidden,
                                       dep_logits0_, dep_logits1_, kAudioVocab, kArHidden, stream);
      CUDA_CHECK(cudaMemcpyAsync(dh_c.data(), dep_logits0_, std::size_t(kAudioVocab) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(dh_u.data(), dep_logits1_, std::size_t(kAudioVocab) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));

      for (int a = 0; a < kAudioVocab; ++a) guided_d[a] = dh_u[a] + (dh_c[a] - dh_u[a]) * cfg_scale;
      const int cj = sample_top_k_host(guided_d, top_k, rng);
      codes_8[j] = cj;

      if (j < kNumCodebooks - 1) {
        const __nv_bfloat16* emb_row = audio_extra_emb_ + std::size_t((j - 1) * kAudioVocab + cj) * kArHidden;
        for (int b = 0; b < 2; ++b) {
          CUDA_CHECK(cudaMemcpyAsync(dep_seq_ + (std::size_t(b) * kDepthPosMax + (j + 1)) * kArHidden,
                                     emb_row, std::size_t(kArHidden) * sizeof(__nv_bfloat16),
                                     cudaMemcpyDeviceToDevice, stream));
        }
      }
    }

    if (frame_idx > 0) {
      CUDA_CHECK(cudaMemcpyAsync(d_frames_out + std::size_t(emitted) * kNumCodebooks * kArHidden,
                                 frame_acc_, std::size_t(kNumCodebooks) * kArHidden * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
      res.codes_flat.insert(res.codes_flat.end(), codes_8, codes_8 + 8);
      ++emitted;
      if (emitted >= decode_limit) break;
    }

    CUDA_CHECK(cudaMemcpyAsync(dec_codes_7_, codes_8 + 1, 7 * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    ops::ar_embed_frame_sum(c0_table, c0_emb_offset, audio_extra_emb_, c0_code, dec_codes_7_,
                            kAudioVocab, emb_scale, kArHidden, dec_h_, stream);
    run_global_step(dec_h_, stream);
  }

  if (emitted <= 0) {
    throw std::runtime_error("music3 ar: generated zero audio frames");
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  res.num_frames = emitted;
  res.d_frame_hiddens = d_frames_out;
  res.tokenize_ms = tokenize_ms;
  res.prefill_ms = prefill_ms;
  res.decode_ms = ms_since(t2);
  return res;
}

void Music3ArModel::parity_prefill(std::span<const std::int32_t> cond_ids,
                                   std::span<const std::int32_t> uncond_ids,
                                   std::vector<float>& out_last_hidden_f32,
                                   std::vector<float>& out_c0_logits_f32, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("music3 ar: not loaded");
  run_global_prefill(cond_ids, uncond_ids, stream);
  compute_c0_logits_host(stream);

  out_last_hidden_f32.resize(std::size_t(2) * kArHidden);
  h3::acestep::ops::bf16_to_f32(dec_normed_, reinterpret_cast<float*>(pf_proj_), std::size_t(2) * kArHidden, stream);
  // Wait: reuse dec_partial_o_ >= 2*4096? Note dec_partial_o_ is Q*8*128 = 32*1024 = 32768 floats >= 8192 floats!
  h3::acestep::ops::bf16_to_f32(dec_normed_, dec_partial_o_, std::size_t(2) * kArHidden, stream);
  CUDA_CHECK(cudaMemcpyAsync(out_last_hidden_f32.data(), dec_partial_o_,
                             out_last_hidden_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  out_c0_logits_f32.resize(std::size_t(2) * vocab_full_);
  std::copy_n(host_c0_logits_c_.data(), vocab_full_, out_c0_logits_f32.data());
  std::copy_n(host_c0_logits_u_.data(), vocab_full_, out_c0_logits_f32.data() + vocab_full_);
}

void Music3ArModel::parity_depth_fixed(std::span<const std::int32_t> fixed_codes_8,
                                       std::vector<float>& out_step1_logits_f32,
                                       std::vector<float>& out_depth_parts_f32, cudaStream_t stream) {
  if (!loaded_ || fixed_codes_8.size() != 8) throw std::invalid_argument("music3 ar: expected 8 codes");
  const __nv_bfloat16* c0_table = pruned_embedding_ ? embed_audio_ : embed_prefill_;
  const int c0_off = pruned_embedding_ ? 0 : kAudioCodeOffset;

  for (int b = 0; b < 2; ++b) {
    CUDA_CHECK(cudaMemcpyAsync(dep_seq_ + (std::size_t(b) * kDepthPosMax + 0) * kArHidden,
                               dec_normed_ + std::size_t(b) * kArHidden,
                               std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dep_seq_ + (std::size_t(b) * kDepthPosMax + 1) * kArHidden,
                               c0_table + std::size_t(c0_off + fixed_codes_8[0]) * kArHidden,
                               std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  }

  out_depth_parts_f32.resize(std::size_t(kNumCodebooks - 1) * kArHidden);
  for (int j = 1; j < kNumCodebooks; ++j) {
    const int cur_len = j + 1;
    for (int b = 0; b < 2; ++b) {
      CUDA_CHECK(cudaMemcpyAsync(dep_qkv_ + std::size_t(b * cur_len) * kArHidden,
                                 dep_seq_ + std::size_t(b * kDepthPosMax) * kArHidden,
                                 std::size_t(cur_len) * kArHidden * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    }
    run_depth_step(cur_len, dep_qkv_, dec_q_, stream);
    CUDA_CHECK(cudaMemcpyAsync(frame_acc_ + std::size_t(j - 1) * kArHidden, dec_q_,
                               std::size_t(kArHidden) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    if (j == 1) {
      h3::acestep::ops::bf16_gemv2_f32(depth_heads_[0], dec_q_, dec_q_ + kArHidden,
                                       dep_logits0_, dep_logits1_, kAudioVocab, kArHidden, stream);
      out_step1_logits_f32.resize(std::size_t(2) * kAudioVocab);
      CUDA_CHECK(cudaMemcpyAsync(out_step1_logits_f32.data(), dep_logits0_,
                                 std::size_t(kAudioVocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(out_step1_logits_f32.data() + kAudioVocab, dep_logits1_,
                                 std::size_t(kAudioVocab) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    if (j < kNumCodebooks - 1) {
      const __nv_bfloat16* emb_row = audio_extra_emb_ + std::size_t((j - 1) * kAudioVocab + fixed_codes_8[j]) * kArHidden;
      for (int b = 0; b < 2; ++b) {
        CUDA_CHECK(cudaMemcpyAsync(dep_seq_ + (std::size_t(b) * kDepthPosMax + (j + 1)) * kArHidden,
                                   emb_row, std::size_t(kArHidden) * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
      }
    }
  }
  h3::acestep::ops::bf16_to_f32(frame_acc_, dec_partial_o_, std::size_t(7) * kArHidden, stream);
  CUDA_CHECK(cudaMemcpyAsync(out_depth_parts_f32.data(), dec_partial_o_,
                             out_depth_parts_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Music3ArModel::parity_step_fixed(std::span<const std::int32_t> fixed_codes_8,
                                      std::vector<float>& out_hidden_f32,
                                      std::vector<float>& out_c0_logits_f32, cudaStream_t stream) {
  if (!loaded_ || fixed_codes_8.size() != 8) throw std::invalid_argument("music3 ar: expected 8 codes");
  const float emb_scale = 1.f / std::sqrt(static_cast<float>(kNumCodebooks));
  const __nv_bfloat16* c0_table = pruned_embedding_ ? embed_audio_ : embed_prefill_;
  const int c0_off = pruned_embedding_ ? 0 : kAudioCodeOffset;

  CUDA_CHECK(cudaMemcpyAsync(dec_codes_7_, fixed_codes_8.data() + 1, 7 * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  ops::ar_embed_frame_sum(c0_table, c0_off, audio_extra_emb_, fixed_codes_8[0], dec_codes_7_,
                          kAudioVocab, emb_scale, kArHidden, dec_h_, stream);
  run_global_step(dec_h_, stream);
  compute_c0_logits_host(stream);

  out_hidden_f32.resize(std::size_t(2) * kArHidden);
  h3::acestep::ops::bf16_to_f32(dec_normed_, dec_partial_o_, std::size_t(2) * kArHidden, stream);
  CUDA_CHECK(cudaMemcpyAsync(out_hidden_f32.data(), dec_partial_o_,
                             out_hidden_f32.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));

  out_c0_logits_f32.resize(std::size_t(2) * vocab_full_);
  std::copy_n(host_c0_logits_c_.data(), vocab_full_, out_c0_logits_f32.data());
  std::copy_n(host_c0_logits_u_.data(), vocab_full_, out_c0_logits_f32.data() + vocab_full_);
}

}  // namespace h3::music3
