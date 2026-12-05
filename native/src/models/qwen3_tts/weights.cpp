#include "models/qwen3_tts/weights.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace h3::qwen3_tts {
namespace {

std::size_t numel(const TensorView& v) {
  std::size_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::size_t>(d);
  return n;
}

__nv_bfloat16* upload_bf16(Heap& heap, const Safetensors& sf, const std::string& name, cudaStream_t stream) {
  const TensorView& v = sf.at(name);
  const std::size_t n = numel(v);
  auto* dev = static_cast<__nv_bfloat16*>(heap.alloc(n * sizeof(__nv_bfloat16), 256));
  if (v.dtype == Dtype::bf16) {
    CUDA_CHECK(cudaMemcpyAsync(dev, v.data, n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  } else {
    const auto host = read_as<__nv_bfloat16>(sf, name);
    CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
  }
  return dev;
}

__nv_bfloat16* upload_concat2_bf16(Heap& heap, const Safetensors& sf, const std::string& n0,
                                   const std::string& n1, cudaStream_t stream) {
  const TensorView& v0 = sf.at(n0);
  const TensorView& v1 = sf.at(n1);
  const std::size_t b0 = numel(v0) * sizeof(__nv_bfloat16);
  const std::size_t b1 = numel(v1) * sizeof(__nv_bfloat16);
  auto* dev = static_cast<__nv_bfloat16*>(heap.alloc(b0 + b1, 256));
  auto copy_part = [&](const std::string& nm, const TensorView& tv, std::byte* dst) {
    const std::size_t cnt = numel(tv);
    if (tv.dtype == Dtype::bf16) {
      CUDA_CHECK(cudaMemcpyAsync(dst, tv.data, cnt * 2, cudaMemcpyHostToDevice, stream));
    } else {
      const auto host = read_as<__nv_bfloat16>(sf, nm);
      CUDA_CHECK(cudaMemcpyAsync(dst, host.data(), cnt * 2, cudaMemcpyHostToDevice, stream));
    }
  };
  copy_part(n0, v0, reinterpret_cast<std::byte*>(dev));
  copy_part(n1, v1, reinterpret_cast<std::byte*>(dev) + b0);
  return dev;
}

__nv_bfloat16* upload_concat3_bf16(Heap& heap, const Safetensors& sf, const std::string& n0,
                                   const std::string& n1, const std::string& n2, cudaStream_t stream) {
  const TensorView& v0 = sf.at(n0);
  const TensorView& v1 = sf.at(n1);
  const TensorView& v2 = sf.at(n2);
  const std::size_t b0 = numel(v0) * 2;
  const std::size_t b1 = numel(v1) * 2;
  const std::size_t b2 = numel(v2) * 2;
  auto* dev = static_cast<__nv_bfloat16*>(heap.alloc(b0 + b1 + b2, 256));
  auto copy_part = [&](const std::string& nm, const TensorView& tv, std::byte* dst) {
    const std::size_t cnt = numel(tv);
    if (tv.dtype == Dtype::bf16) {
      CUDA_CHECK(cudaMemcpyAsync(dst, tv.data, cnt * 2, cudaMemcpyHostToDevice, stream));
    } else {
      const auto host = read_as<__nv_bfloat16>(sf, nm);
      CUDA_CHECK(cudaMemcpyAsync(dst, host.data(), cnt * 2, cudaMemcpyHostToDevice, stream));
    }
  };
  auto* base = reinterpret_cast<std::byte*>(dev);
  copy_part(n0, v0, base);
  copy_part(n1, v1, base + b0);
  copy_part(n2, v2, base + b0 + b1);
  return dev;
}

float* upload_f32(Heap& heap, const Safetensors& sf, const std::string& name, cudaStream_t stream) {
  const TensorView& v = sf.at(name);
  const std::size_t n = numel(v);
  auto* dev = static_cast<float*>(heap.alloc(n * sizeof(float), 256));
  if (v.dtype == Dtype::f32) {
    CUDA_CHECK(cudaMemcpyAsync(dev, v.data, n * sizeof(float), cudaMemcpyHostToDevice, stream));
  } else {
    const auto host = read_as<float>(sf, name);
    CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
  return dev;
}

float* upload_concat2_f32(Heap& heap, const Safetensors& sf, const std::string& n0,
                          const std::string& n1, cudaStream_t stream) {
  const auto h0 = read_as<float>(sf, n0);
  const auto h1 = read_as<float>(sf, n1);
  const std::size_t b0 = h0.size() * sizeof(float);
  const std::size_t b1 = h1.size() * sizeof(float);
  auto* dev = static_cast<float*>(heap.alloc(b0 + b1, 256));
  CUDA_CHECK(cudaMemcpyAsync(dev, h0.data(), b0, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<std::byte*>(dev) + b0, h1.data(), b1, cudaMemcpyHostToDevice, stream));
  return dev;
}

float* upload_concat3_f32(Heap& heap, const Safetensors& sf, const std::string& n0,
                          const std::string& n1, const std::string& n2, cudaStream_t stream) {
  const auto h0 = read_as<float>(sf, n0);
  const auto h1 = read_as<float>(sf, n1);
  const auto h2 = read_as<float>(sf, n2);
  const std::size_t b0 = h0.size() * sizeof(float);
  const std::size_t b1 = h1.size() * sizeof(float);
  const std::size_t b2 = h2.size() * sizeof(float);
  auto* dev = static_cast<float*>(heap.alloc(b0 + b1 + b2, 256));
  auto* base = reinterpret_cast<std::byte*>(dev);
  CUDA_CHECK(cudaMemcpyAsync(base, h0.data(), b0, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(base + b0, h1.data(), b1, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(base + b0 + b1, h2.data(), b2, cudaMemcpyHostToDevice, stream));
  return dev;
}

Conv1dF32 load_conv1d(Heap& heap, const Safetensors& sf, const std::string& prefix, int dilation, cudaStream_t stream) {
  const TensorView& wv = sf.at(prefix + ".weight");
  if (wv.shape.size() != 3) throw std::runtime_error("qwen3_tts: expected 3D conv weight " + prefix);
  Conv1dF32 c;
  c.out_c = static_cast<int>(wv.shape[0]);
  c.in_c = static_cast<int>(wv.shape[1]);
  c.kernel_size = static_cast<int>(wv.shape[2]);
  c.dilation = dilation;
  c.weight = upload_f32(heap, sf, prefix + ".weight", stream);
  c.bias = sf.has(prefix + ".bias") ? upload_f32(heap, sf, prefix + ".bias", stream) : nullptr;
  return c;
}

TransConv1dF32 load_transconv1d(Heap& heap, const Safetensors& sf, const std::string& prefix,
                                int stride, int left_pad, cudaStream_t stream) {
  const TensorView& wv = sf.at(prefix + ".weight");
  if (wv.shape.size() != 3) throw std::runtime_error("qwen3_tts: expected 3D transconv weight " + prefix);
  TransConv1dF32 c;
  c.in_c = static_cast<int>(wv.shape[0]);
  c.out_c = static_cast<int>(wv.shape[1]);
  c.kernel_size = static_cast<int>(wv.shape[2]);
  c.stride = stride;
  c.left_pad = left_pad;
  c.weight = upload_f32(heap, sf, prefix + ".weight", stream);
  c.bias = sf.has(prefix + ".bias") ? upload_f32(heap, sf, prefix + ".bias", stream) : nullptr;
  return c;
}

SnakeBetaF32 load_snake(Heap& heap, const Safetensors& sf, const std::string& prefix, cudaStream_t stream) {
  auto alpha = read_as<float>(sf, prefix + ".alpha");
  auto beta = read_as<float>(sf, prefix + ".beta");
  const int n = static_cast<int>(alpha.size());
  for (int i = 0; i < n; ++i) {
    alpha[i] = std::exp(alpha[i]);
    beta[i] = 1.0f / (std::exp(beta[i]) + 1e-9f);
  }
  SnakeBetaF32 s;
  s.channels = n;
  s.exp_alpha = static_cast<float*>(heap.alloc(std::size_t(n) * sizeof(float), 256));
  s.inv_exp_beta = static_cast<float*>(heap.alloc(std::size_t(n) * sizeof(float), 256));
  CUDA_CHECK(cudaMemcpyAsync(s.exp_alpha, alpha.data(), std::size_t(n) * 4, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(s.inv_exp_beta, beta.data(), std::size_t(n) * 4, cudaMemcpyHostToDevice, stream));
  return s;
}

std::vector<float> compute_codebook(const Safetensors& sf, const std::string& prefix,
                                    const std::string& embed_suffix = "embedding_sum") {
  auto sum = read_as<float>(sf, prefix + "." + embed_suffix);
  const auto usage = read_as<float>(sf, prefix + ".cluster_usage");
  const std::size_t bins = usage.size();
  const std::size_t dim = sum.size() / bins;
  for (std::size_t b = 0; b < bins; ++b) {
    const float inv = 1.0f / std::max(usage[b], 1e-5f);
    for (std::size_t d = 0; d < dim; ++d) sum[b * dim + d] *= inv;
  }
  return sum;
}

void upload_codebook_and_norm2(Heap& heap, const Safetensors& sf, const std::string& prefix,
                               float*& out_cb, float*& out_norm2, cudaStream_t stream) {
  const auto cb = compute_codebook(sf, prefix, "embed_sum");
  const std::size_t bins = sf.at(prefix + ".cluster_usage").shape[0];
  const std::size_t dim = cb.size() / bins;
  std::vector<float> norm2(bins, 0.0f);
  for (std::size_t b = 0; b < bins; ++b) {
    double acc = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      const float v = cb[b * dim + d];
      acc += double(v) * double(v);
    }
    norm2[b] = static_cast<float>(acc);
  }
  out_cb = static_cast<float*>(heap.alloc(cb.size() * sizeof(float), 256));
  out_norm2 = static_cast<float*>(heap.alloc(norm2.size() * sizeof(float), 256));
  CUDA_CHECK(cudaMemcpyAsync(out_cb, cb.data(), cb.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(out_norm2, norm2.data(), norm2.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
}

}  // namespace

void Weights::load(const std::filesystem::path& model_dir, cudaStream_t stream, bool load_encoders) {
  unload();
  cfg = load_config(model_dir);
  model_sf = std::make_unique<Safetensors>(model_dir / "model.safetensors");
  const Safetensors st_sf(model_dir / "speech_tokenizer" / "model.safetensors");

  // Keep text_embedding host-mapped (saves 622 MB VRAM; only ~50 prompt rows are copied per request).
  const TensorView& te_v = model_sf->at("talker.model.text_embedding.weight");
  if (te_v.dtype != Dtype::bf16) throw std::runtime_error("qwen3_tts: expected BF16 text_embedding");
  text_emb_host = reinterpret_cast<const __nv_bfloat16*>(te_v.data);

  text_proj_fc1_w = upload_bf16(heap, *model_sf, "talker.text_projection.linear_fc1.weight", stream);
  text_proj_fc1_b = upload_bf16(heap, *model_sf, "talker.text_projection.linear_fc1.bias", stream);
  text_proj_fc2_w = upload_bf16(heap, *model_sf, "talker.text_projection.linear_fc2.weight", stream);
  text_proj_fc2_b = upload_bf16(heap, *model_sf, "talker.text_projection.linear_fc2.bias", stream);

  talker_codec_emb = upload_bf16(heap, *model_sf, "talker.model.codec_embedding.weight", stream);
  talker_norm = upload_bf16(heap, *model_sf, "talker.model.norm.weight", stream);
  talker_codec_head = upload_bf16(heap, *model_sf, "talker.codec_head.weight", stream);

  talker_layers.resize(cfg.talker.num_hidden_layers);
  for (int i = 0; i < cfg.talker.num_hidden_layers; ++i) {
    const std::string p = "talker.model.layers." + std::to_string(i);
    auto& lw = talker_layers[i];
    lw.input_norm = upload_bf16(heap, *model_sf, p + ".input_layernorm.weight", stream);
    lw.post_attn_norm = upload_bf16(heap, *model_sf, p + ".post_attention_layernorm.weight", stream);
    lw.qkv = upload_concat3_bf16(heap, *model_sf, p + ".self_attn.q_proj.weight",
                                 p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight", stream);
    lw.q_norm = upload_bf16(heap, *model_sf, p + ".self_attn.q_norm.weight", stream);
    lw.k_norm = upload_bf16(heap, *model_sf, p + ".self_attn.k_norm.weight", stream);
    lw.o_proj = upload_bf16(heap, *model_sf, p + ".self_attn.o_proj.weight", stream);
    lw.gate_up = upload_concat2_bf16(heap, *model_sf, p + ".mlp.gate_proj.weight", p + ".mlp.up_proj.weight", stream);
    lw.down_proj = upload_bf16(heap, *model_sf, p + ".mlp.down_proj.weight", stream);
  }

  has_mtp_proj = model_sf->has("talker.code_predictor.small_to_mtp_projection.weight");
  if (has_mtp_proj) {
    mtp_w = upload_bf16(heap, *model_sf, "talker.code_predictor.small_to_mtp_projection.weight", stream);
    mtp_b = upload_bf16(heap, *model_sf, "talker.code_predictor.small_to_mtp_projection.bias", stream);
  }

  const int n_cp_groups = cfg.talker.code_predictor.num_code_groups - 1;
  cp_codec_embs.resize(n_cp_groups);
  cp_lm_heads.resize(n_cp_groups);
  for (int g = 0; g < n_cp_groups; ++g) {
    const std::string gs = std::to_string(g);
    cp_codec_embs[g] = upload_bf16(heap, *model_sf, "talker.code_predictor.model.codec_embedding." + gs + ".weight", stream);
    cp_lm_heads[g] = upload_bf16(heap, *model_sf, "talker.code_predictor.lm_head." + gs + ".weight", stream);
  }
  auto* ptrs_dev = static_cast<const __nv_bfloat16**>(
      heap.alloc(std::size_t(n_cp_groups) * sizeof(__nv_bfloat16*), 256));
  CUDA_CHECK(cudaMemcpyAsync(ptrs_dev, cp_codec_embs.data(),
                             std::size_t(n_cp_groups) * sizeof(__nv_bfloat16*),
                             cudaMemcpyHostToDevice, stream));
  cp_codec_embs_dev = ptrs_dev;

  cp_layers.resize(cfg.talker.code_predictor.num_hidden_layers);
  for (int i = 0; i < cfg.talker.code_predictor.num_hidden_layers; ++i) {
    const std::string p = "talker.code_predictor.model.layers." + std::to_string(i);
    auto& lw = cp_layers[i];
    lw.input_norm = upload_bf16(heap, *model_sf, p + ".input_layernorm.weight", stream);
    lw.post_attn_norm = upload_bf16(heap, *model_sf, p + ".post_attention_layernorm.weight", stream);
    lw.qkv = upload_concat3_bf16(heap, *model_sf, p + ".self_attn.q_proj.weight",
                                 p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight", stream);
    lw.q_norm = upload_bf16(heap, *model_sf, p + ".self_attn.q_norm.weight", stream);
    lw.k_norm = upload_bf16(heap, *model_sf, p + ".self_attn.k_norm.weight", stream);
    lw.o_proj = upload_bf16(heap, *model_sf, p + ".self_attn.o_proj.weight", stream);
    lw.gate_up = upload_concat2_bf16(heap, *model_sf, p + ".mlp.gate_proj.weight", p + ".mlp.up_proj.weight", stream);
    lw.down_proj = upload_bf16(heap, *model_sf, p + ".mlp.down_proj.weight", stream);
  }
  cp_norm = upload_bf16(heap, *model_sf, "talker.code_predictor.model.norm.weight", stream);

  // ---- Vocoder (SpeechTokenizerV2 Decoder) ----
  const auto cb0 = compute_codebook(st_sf, "decoder.quantizer.rvq_first.vq.layers.0._codebook");
  vocoder.rvq_first_cb = static_cast<float*>(heap.alloc(cb0.size() * sizeof(float), 256));
  CUDA_CHECK(cudaMemcpyAsync(vocoder.rvq_first_cb, cb0.data(), cb0.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  vocoder.rvq_first_proj = upload_f32(heap, st_sf, "decoder.quantizer.rvq_first.output_proj.weight", stream);

  const int rest_q = cfg.vocoder.num_quantizers - 1;
  const std::size_t one_cb_elems = cb0.size();
  vocoder.rvq_rest_cb = static_cast<float*>(heap.alloc(std::size_t(rest_q) * one_cb_elems * sizeof(float), 256));
  for (int g = 0; g < rest_q; ++g) {
    const auto cbg = compute_codebook(st_sf, "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook");
    CUDA_CHECK(cudaMemcpyAsync(vocoder.rvq_rest_cb + std::size_t(g) * one_cb_elems,
                               cbg.data(), one_cb_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  }
  vocoder.rvq_rest_proj = upload_f32(heap, st_sf, "decoder.quantizer.rvq_rest.output_proj.weight", stream);

  vocoder.pre_conv = load_conv1d(heap, st_sf, "decoder.pre_conv.conv", 1, stream);
  vocoder.pre_tf_in_w = upload_f32(heap, st_sf, "decoder.pre_transformer.input_proj.weight", stream);
  vocoder.pre_tf_in_b = upload_f32(heap, st_sf, "decoder.pre_transformer.input_proj.bias", stream);
  vocoder.pre_tf_layers.resize(cfg.vocoder.num_hidden_layers);
  for (int i = 0; i < cfg.vocoder.num_hidden_layers; ++i) {
    const std::string p = "decoder.pre_transformer.layers." + std::to_string(i);
    auto& pl = vocoder.pre_tf_layers[i];
    pl.input_norm = upload_f32(heap, st_sf, p + ".input_layernorm.weight", stream);
    pl.post_norm = upload_f32(heap, st_sf, p + ".post_attention_layernorm.weight", stream);
    pl.qkv = upload_concat3_f32(heap, st_sf, p + ".self_attn.q_proj.weight",
                                p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight", stream);
    pl.o_proj = upload_f32(heap, st_sf, p + ".self_attn.o_proj.weight", stream);
    pl.attn_scale = upload_f32(heap, st_sf, p + ".self_attn_layer_scale.scale", stream);
    pl.gate_up = upload_concat2_f32(heap, st_sf, p + ".mlp.gate_proj.weight", p + ".mlp.up_proj.weight", stream);
    pl.down_proj = upload_f32(heap, st_sf, p + ".mlp.down_proj.weight", stream);
    pl.mlp_scale = upload_f32(heap, st_sf, p + ".mlp_layer_scale.scale", stream);
  }
  vocoder.pre_tf_norm = upload_f32(heap, st_sf, "decoder.pre_transformer.norm.weight", stream);
  vocoder.pre_tf_out_w = upload_f32(heap, st_sf, "decoder.pre_transformer.output_proj.weight", stream);
  vocoder.pre_tf_out_b = upload_f32(heap, st_sf, "decoder.pre_transformer.output_proj.bias", stream);

  const int n_up = static_cast<int>(cfg.vocoder.upsampling_ratios.size());
  vocoder.up_trans.resize(n_up);
  vocoder.up_convnext.resize(n_up);
  for (int i = 0; i < n_up; ++i) {
    const std::string p = "decoder.upsample." + std::to_string(i);
    const int ratio = cfg.vocoder.upsampling_ratios[i];
    vocoder.up_trans[i] = load_transconv1d(heap, st_sf, p + ".0.conv", ratio, 0, stream);
    auto& cn = vocoder.up_convnext[i];
    cn.dwconv = load_conv1d(heap, st_sf, p + ".1.dwconv.conv", 1, stream);
    cn.norm_w = upload_f32(heap, st_sf, p + ".1.norm.weight", stream);
    cn.norm_b = upload_f32(heap, st_sf, p + ".1.norm.bias", stream);
    cn.pw1_w = upload_f32(heap, st_sf, p + ".1.pwconv1.weight", stream);
    cn.pw1_b = upload_f32(heap, st_sf, p + ".1.pwconv1.bias", stream);
    cn.pw2_w = upload_f32(heap, st_sf, p + ".1.pwconv2.weight", stream);
    cn.pw2_b = upload_f32(heap, st_sf, p + ".1.pwconv2.bias", stream);
    cn.gamma = upload_f32(heap, st_sf, p + ".1.gamma", stream);
  }

  vocoder.dec_in = load_conv1d(heap, st_sf, "decoder.decoder.0.conv", 1, stream);
  const int n_dec = static_cast<int>(cfg.vocoder.upsample_rates.size());
  vocoder.dec_blocks.resize(n_dec);
  constexpr int k_dilations[3] = {1, 3, 9};
  for (int i = 0; i < n_dec; ++i) {
    const std::string p = "decoder.decoder." + std::to_string(i + 1) + ".block";
    auto& db = vocoder.dec_blocks[i];
    const int rate = cfg.vocoder.upsample_rates[i];
    db.act = load_snake(heap, st_sf, p + ".0", stream);
    db.transconv = load_transconv1d(heap, st_sf, p + ".1.conv", rate, rate, stream);
    db.units.resize(3);
    for (int u = 0; u < 3; ++u) {
      const std::string up = p + "." + std::to_string(u + 2);
      db.units[u].act1 = load_snake(heap, st_sf, up + ".act1", stream);
      db.units[u].conv1 = load_conv1d(heap, st_sf, up + ".conv1.conv", k_dilations[u], stream);
      db.units[u].act2 = load_snake(heap, st_sf, up + ".act2", stream);
      db.units[u].conv2 = load_conv1d(heap, st_sf, up + ".conv2.conv", 1, stream);
    }
  }
  vocoder.dec_out_act = load_snake(heap, st_sf, "decoder.decoder.5", stream);
  vocoder.dec_out_conv = load_conv1d(heap, st_sf, "decoder.decoder.6.conv", 1, stream);

  // ---- Optional Base-model VoiceClone encoders ----
  if (load_encoders && cfg.type == ModelType::base && model_sf->has("speaker_encoder.blocks.0.conv.weight")) {
    has_speaker_encoder = true;
    speaker_encoder.block0 = load_conv1d(heap, *model_sf, "speaker_encoder.blocks.0.conv", 1, stream);
    speaker_encoder.se_res2.resize(3);
    for (int i = 0; i < 3; ++i) {
      const std::string p = "speaker_encoder.blocks." + std::to_string(i + 1);
      auto& blk = speaker_encoder.se_res2[i];
      const int dil = (i + 1 < static_cast<int>(cfg.speaker_encoder.dilations.size()))
                          ? cfg.speaker_encoder.dilations[i + 1]
                          : (i + 2);
      blk.tdnn1 = load_conv1d(heap, *model_sf, p + ".tdnn1.conv", 1, stream);
      blk.res2net.convs.resize(cfg.speaker_encoder.res2net_scale - 1);
      for (int j = 0; j < cfg.speaker_encoder.res2net_scale - 1; ++j) {
        blk.res2net.convs[j] = load_conv1d(
            heap, *model_sf, p + ".res2net_block.blocks." + std::to_string(j) + ".conv", dil, stream);
      }
      blk.tdnn2 = load_conv1d(heap, *model_sf, p + ".tdnn2.conv", 1, stream);
      blk.se_conv1 = load_conv1d(heap, *model_sf, p + ".se_block.conv1", 1, stream);
      blk.se_conv2 = load_conv1d(heap, *model_sf, p + ".se_block.conv2", 1, stream);
    }
    speaker_encoder.mfa = load_conv1d(heap, *model_sf, "speaker_encoder.mfa.conv", 1, stream);
    speaker_encoder.asp_tdnn = load_conv1d(heap, *model_sf, "speaker_encoder.asp.tdnn.conv", 1, stream);
    speaker_encoder.asp_conv = load_conv1d(heap, *model_sf, "speaker_encoder.asp.conv", 1, stream);
    speaker_encoder.fc = load_conv1d(heap, *model_sf, "speaker_encoder.fc", 1, stream);
  }

  if (load_encoders && cfg.type == ModelType::base && st_sf.has("encoder.encoder.layers.0.conv.weight")) {
    has_speech_encoder = true;
    speech_encoder.stem = load_conv1d(heap, st_sf, "encoder.encoder.layers.0.conv", 1, stream);
    constexpr int k_strides[4] = {4, 5, 6, 8};
    constexpr int k_res_idx[4] = {1, 4, 7, 10};
    constexpr int k_down_idx[4] = {3, 6, 9, 12};
    speech_encoder.stages.resize(4);
    for (int i = 0; i < 4; ++i) {
      auto& stg = speech_encoder.stages[i];
      stg.stride = k_strides[i];
      const std::string rp = "encoder.encoder.layers." + std::to_string(k_res_idx[i]);
      stg.res_conv1 = load_conv1d(heap, st_sf, rp + ".block.1.conv", 1, stream);
      stg.res_conv2 = load_conv1d(heap, st_sf, rp + ".block.3.conv", 1, stream);
      stg.down_conv = load_conv1d(heap, st_sf, "encoder.encoder.layers." + std::to_string(k_down_idx[i]) + ".conv", 1, stream);
    }
    speech_encoder.final_conv = load_conv1d(heap, st_sf, "encoder.encoder.layers.14.conv", 1, stream);

    speech_encoder.tf_layers.resize(8);
    for (int i = 0; i < 8; ++i) {
      const std::string p = "encoder.encoder_transformer.layers." + std::to_string(i);
      auto& tl = speech_encoder.tf_layers[i];
      tl.input_norm_w = upload_f32(heap, st_sf, p + ".input_layernorm.weight", stream);
      tl.input_norm_b = upload_f32(heap, st_sf, p + ".input_layernorm.bias", stream);
      tl.post_norm_w = upload_f32(heap, st_sf, p + ".post_attention_layernorm.weight", stream);
      tl.post_norm_b = upload_f32(heap, st_sf, p + ".post_attention_layernorm.bias", stream);
      tl.qkv = upload_concat3_f32(heap, st_sf, p + ".self_attn.q_proj.weight",
                                  p + ".self_attn.k_proj.weight", p + ".self_attn.v_proj.weight", stream);
      tl.o_proj = upload_f32(heap, st_sf, p + ".self_attn.o_proj.weight", stream);
      tl.attn_scale = upload_f32(heap, st_sf, p + ".self_attn_layer_scale.scale", stream);
      tl.fc1 = upload_f32(heap, st_sf, p + ".mlp.fc1.weight", stream);
      tl.fc2 = upload_f32(heap, st_sf, p + ".mlp.fc2.weight", stream);
      tl.mlp_scale = upload_f32(heap, st_sf, p + ".mlp_layer_scale.scale", stream);
    }
    speech_encoder.downsample = load_conv1d(heap, st_sf, "encoder.downsample.conv", 1, stream);

    speech_encoder.sem_in_proj = upload_f32(heap, st_sf, "encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight", stream);
    upload_codebook_and_norm2(heap, st_sf, "encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook",
                              speech_encoder.sem_cb, speech_encoder.sem_norm2, stream);

    speech_encoder.ac_in_proj = upload_f32(heap, st_sf, "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight", stream);
    const int n_ac = cfg.talker.num_code_groups - 1;  // 15 valid acoustic quantizers
    speech_encoder.ac_cbs.resize(n_ac);
    speech_encoder.ac_norm2s.resize(n_ac);
    for (int g = 0; g < n_ac; ++g) {
      upload_codebook_and_norm2(heap, st_sf,
                                "encoder.quantizer.acoustic_residual_vector_quantizer.layers." + std::to_string(g) + ".codebook",
                                speech_encoder.ac_cbs[g], speech_encoder.ac_norm2s[g], stream);
    }
  }

  gpu::sync_setup(stream);
  loaded = true;
}

void Weights::unload() {
  loaded = false;
  has_speaker_encoder = false;
  has_speech_encoder = false;
  speaker_encoder = SpeakerEncoderWeights{};
  speech_encoder = SpeechEncoderWeights{};
  talker_layers.clear();
  cp_layers.clear();
  cp_codec_embs.clear();
  cp_lm_heads.clear();
  cp_codec_embs_dev = nullptr;
  vocoder = VocoderWeights{};
  text_emb_host = nullptr;
  model_sf.reset();
  heap.reset();
}

}  // namespace h3::qwen3_tts
