#include "models/acestep/dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/acestep/ops.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::acestep {
namespace {

constexpr std::size_t k_blas_ws_bytes = 32ull * 1024 * 1024;
constexpr int k_silence_frames = 15000;
constexpr int k_acoustic_dim = 64;

std::size_t tv_elems(const TensorView& v) {
  std::size_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::size_t>(d);
  return n;
}

template <class T>
T read_le(const std::byte* p) {
  T val{};
  std::memcpy(&val, p, sizeof(T));
  return val;
}

std::vector<__nv_bfloat16> load_silence_latent_zip_bf16(const std::filesystem::path& pt_path) {
  std::ifstream in(pt_path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("acestep_dit: cannot open silence_latent.pt at " + pt_path.string());
  const std::size_t file_bytes = static_cast<std::size_t>(in.tellg());
  in.seekg(0);
  std::vector<std::byte> buf(file_bytes);
  if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_bytes))) {
    throw std::runtime_error("acestep_dit: failed reading " + pt_path.string());
  }

  // Locate ZIP End of Central Directory (PK\x05\x06)
  std::size_t eocd = std::string::npos;
  const std::size_t min_off = (file_bytes > 65557) ? (file_bytes - 65557) : 0;
  for (std::size_t i = file_bytes - 22; ; --i) {
    if (read_le<std::uint32_t>(buf.data() + i) == 0x06054b50u) {
      eocd = i;
      break;
    }
    if (i == min_off) break;
  }
  if (eocd == std::string::npos) throw std::runtime_error("acestep_dit: invalid ZIP EOCD in silence_latent.pt");

  const std::uint16_t entries = read_le<std::uint16_t>(buf.data() + eocd + 10);
  const std::uint32_t cd_offset = read_le<std::uint32_t>(buf.data() + eocd + 16);
  std::size_t cur = cd_offset;
  for (std::uint16_t e = 0; e < entries; ++e) {
    if (cur + 46 > file_bytes || read_le<std::uint32_t>(buf.data() + cur) != 0x02014b50u) {
      throw std::runtime_error("acestep_dit: invalid ZIP central directory in silence_latent.pt");
    }
    const std::uint16_t method = read_le<std::uint16_t>(buf.data() + cur + 10);
    const std::uint32_t uncomp_size = read_le<std::uint32_t>(buf.data() + cur + 24);
    const std::uint16_t fname_len = read_le<std::uint16_t>(buf.data() + cur + 28);
    const std::uint16_t extra_len = read_le<std::uint16_t>(buf.data() + cur + 30);
    const std::uint16_t comment_len = read_le<std::uint16_t>(buf.data() + cur + 32);
    const std::uint32_t lfh_off = read_le<std::uint32_t>(buf.data() + cur + 42);
    const std::string fname(reinterpret_cast<const char*>(buf.data() + cur + 46), fname_len);
    cur += 46 + fname_len + extra_len + comment_len;

    if (fname.size() >= 6 && fname.compare(fname.size() - 6, 6, "data/0") == 0) {
      if (method != 0) throw std::runtime_error("acestep_dit: compressed silence_latent/data/0 is unsupported");
      constexpr std::size_t expected = std::size_t(k_silence_frames) * k_acoustic_dim * sizeof(float);
      if (uncomp_size != expected) {
        throw std::runtime_error("acestep_dit: unexpected silence_latent data/0 size " + std::to_string(uncomp_size));
      }
      if (lfh_off + 30 > file_bytes || read_le<std::uint32_t>(buf.data() + lfh_off) != 0x04034b50u) {
        throw std::runtime_error("acestep_dit: invalid ZIP local header in silence_latent.pt");
      }
      const std::uint16_t lf_name_len = read_le<std::uint16_t>(buf.data() + lfh_off + 26);
      const std::uint16_t lf_extra_len = read_le<std::uint16_t>(buf.data() + lfh_off + 28);
      const std::size_t data_off = std::size_t(lfh_off) + 30 + lf_name_len + lf_extra_len;
      if (data_off + expected > file_bytes) throw std::runtime_error("acestep_dit: truncated silence_latent data/0");

      // Stored on disk as [1, 64, 15000] float32; transpose -> [15000, 64] bf16.
      const auto* raw = reinterpret_cast<const float*>(buf.data() + data_off);
      std::vector<__nv_bfloat16> out(std::size_t(k_silence_frames) * k_acoustic_dim);
      for (int t = 0; t < k_silence_frames; ++t) {
        for (int c = 0; c < k_acoustic_dim; ++c) {
          out[std::size_t(t) * k_acoustic_dim + c] =
              __float2bfloat16_rn(raw[std::size_t(c) * k_silence_frames + t]);
        }
      }
      return out;
    }
  }
  throw std::runtime_error("acestep_dit: silence_latent/data/0 not found in " + pt_path.string());
}

}  // namespace

AceStepDiTModel::~AceStepDiTModel() { release(); }

void AceStepDiTModel::release() {
  loaded_ = false;
  lyric_layers_.clear();
  timbre_layers_.clear();
  pooler_layers_.clear();
  detok_layers_.clear();
  dec_layers_.clear();
  for (auto& slot : cross_slots_) {
    slot.len = 0;
    slot.k.clear();
    slot.v.clear();
    slot.arena.release();
  }
  gen_work_arena_.release();
  dec_work_arena_.release();
  enc_work_arena_.release();
  rope_arena_.release();
  weights_arena_.release();
  enc_work_cap_ = 0;
  dec_work_cap_ = 0;
  silence_latent_ = nullptr;
  null_condition_emb_ = nullptr;
  rope_table_ = nullptr;
}

void AceStepDiTModel::reserve_work(std::size_t bytes) {
  if (gen_work_arena_.capacity() < bytes) gen_work_arena_.resize(bytes);
}

void AceStepDiTModel::load(const std::filesystem::path& checkpoint_dir, cudaStream_t stream) {
  release();
  cfg_ = load_acestep_dit_config(checkpoint_dir / "config.json");

  const std::filesystem::path index_json = checkpoint_dir / "model.safetensors.index.json";
  const std::filesystem::path single_sf = checkpoint_dir / "model.safetensors";
  const ShardedSafetensors sf(std::filesystem::exists(index_json) ? index_json : single_sf);

  const int D = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int Dh = cfg_.head_dim;
  const int q_dim = Q * Dh;
  const int kv_dim = KV * Dh;
  const int L = cfg_.num_hidden_layers;

  const int EH = cfg_.encoder_hidden_size;
  const int EI = cfg_.encoder_intermediate_size;
  const int EQ = cfg_.encoder_num_attention_heads;
  const int EKV = cfg_.encoder_num_key_value_heads;
  const int eq_dim = EQ * Dh;
  const int ekv_dim = EKV * Dh;

  auto measure_enc_stack = [&](Bump& b, int n_layers) {
    for (int l = 0; l < n_layers; ++l) {
      b.alloc<__nv_bfloat16>(EH);
      b.alloc<__nv_bfloat16>(std::size_t(eq_dim) * EH);
      b.alloc<__nv_bfloat16>(std::size_t(ekv_dim) * EH);
      b.alloc<__nv_bfloat16>(std::size_t(ekv_dim) * EH);
      b.alloc<__nv_bfloat16>(Dh);
      b.alloc<__nv_bfloat16>(Dh);
      b.alloc<__nv_bfloat16>(std::size_t(EH) * eq_dim);
      b.alloc<__nv_bfloat16>(EH);
      b.alloc<__nv_bfloat16>(std::size_t(2 * EI) * EH);
      b.alloc<__nv_bfloat16>(std::size_t(EH) * EI);
    }
  };

  auto measure_w = [&](Bump& b) {
    b.alloc<__nv_bfloat16>(std::size_t(k_silence_frames) * k_acoustic_dim);
    b.alloc<__nv_bfloat16>(EH);  // null_condition_emb
    // text projector
    b.alloc<__nv_bfloat16>(std::size_t(EH) * cfg_.text_hidden_dim);
    // lyric encoder
    b.alloc<__nv_bfloat16>(std::size_t(EH) * cfg_.text_hidden_dim);
    b.alloc<__nv_bfloat16>(EH);
    measure_enc_stack(b, cfg_.num_lyric_encoder_hidden_layers);
    b.alloc<__nv_bfloat16>(EH);
    // timbre encoder
    b.alloc<__nv_bfloat16>(EH);
    b.alloc<__nv_bfloat16>(std::size_t(EH) * cfg_.timbre_hidden_dim);
    b.alloc<__nv_bfloat16>(EH);
    measure_enc_stack(b, cfg_.num_timbre_encoder_hidden_layers);
    b.alloc<__nv_bfloat16>(EH);
    // tokenizer + pooler + quantizer
    b.alloc<__nv_bfloat16>(std::size_t(EH) * cfg_.audio_acoustic_hidden_dim);
    b.alloc<__nv_bfloat16>(EH);
    b.alloc<__nv_bfloat16>(EH);
    b.alloc<__nv_bfloat16>(std::size_t(EH) * EH);
    b.alloc<__nv_bfloat16>(EH);
    measure_enc_stack(b, cfg_.num_attention_pooler_hidden_layers);
    b.alloc<__nv_bfloat16>(EH);
    b.alloc<__nv_bfloat16>(std::size_t(6) * cfg_.fsq_dim);
    b.alloc<__nv_bfloat16>(6);
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.fsq_dim) * 6);
    b.alloc<__nv_bfloat16>(cfg_.fsq_dim);
    // detokenizer
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.pool_window_size) * EH);
    b.alloc<__nv_bfloat16>(std::size_t(EH) * EH);
    b.alloc<__nv_bfloat16>(EH);
    measure_enc_stack(b, cfg_.num_attention_pooler_hidden_layers);
    b.alloc<__nv_bfloat16>(EH);
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.audio_acoustic_hidden_dim) * EH);
    b.alloc<__nv_bfloat16>(cfg_.audio_acoustic_hidden_dim);
    // decoder globals
    b.alloc<__nv_bfloat16>(std::size_t(D) * cfg_.in_channels * cfg_.patch_size);
    b.alloc<__nv_bfloat16>(D);
    b.alloc<__nv_bfloat16>(std::size_t(D) * EH);
    b.alloc<__nv_bfloat16>(D);
    for (int t = 0; t < 2; ++t) {
      b.alloc<__nv_bfloat16>(std::size_t(D) * 256);
      b.alloc<__nv_bfloat16>(D);
      b.alloc<__nv_bfloat16>(std::size_t(D) * D);
      b.alloc<__nv_bfloat16>(D);
      b.alloc<__nv_bfloat16>(std::size_t(6 * D) * D);
      b.alloc<__nv_bfloat16>(6 * D);
    }
    b.alloc<__nv_bfloat16>(2 * D);
    b.alloc<__nv_bfloat16>(D);
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.patch_size * cfg_.audio_acoustic_hidden_dim) * D);
    b.alloc<__nv_bfloat16>(cfg_.patch_size * cfg_.audio_acoustic_hidden_dim);
    // decoder layers
    for (int l = 0; l < L; ++l) {
      b.alloc<__nv_bfloat16>(6 * D);
      b.alloc<__nv_bfloat16>(D);
      b.alloc<__nv_bfloat16>(std::size_t(q_dim) * D);
      b.alloc<__nv_bfloat16>(std::size_t(kv_dim) * D);
      b.alloc<__nv_bfloat16>(std::size_t(kv_dim) * D);
      b.alloc<__nv_bfloat16>(Dh);
      b.alloc<__nv_bfloat16>(Dh);
      b.alloc<__nv_bfloat16>(std::size_t(D) * q_dim);
      b.alloc<__nv_bfloat16>(D);
      b.alloc<__nv_bfloat16>(std::size_t(q_dim) * D);
      b.alloc<__nv_bfloat16>(std::size_t(kv_dim) * D);
      b.alloc<__nv_bfloat16>(std::size_t(kv_dim) * D);
      b.alloc<__nv_bfloat16>(Dh);
      b.alloc<__nv_bfloat16>(Dh);
      b.alloc<__nv_bfloat16>(std::size_t(D) * q_dim);
      b.alloc<__nv_bfloat16>(D);
      b.alloc<__nv_bfloat16>(std::size_t(2 * I) * D);
      b.alloc<__nv_bfloat16>(std::size_t(D) * I);
    }
  };

  Bump wm = Bump::measure();
  measure_w(wm);
  weights_arena_.resize(wm.bytes());
  Bump wb = Bump::over(weights_arena_.at(0), weights_arena_.capacity());

  // Use a compact reusable host scratch buffer so multi-shard FP32->BF16 loads avoid 10+ GB host allocations.
  std::vector<__nv_bfloat16> hbuf;
  auto upload = [&](const std::string& name, const __nv_bfloat16*& dst) {
    const TensorView& tv = sf.at(name);
    const std::size_t n = tv_elems(tv);
    hbuf.resize(n);
    read_into(sf, name, hbuf.data(), n);
    __nv_bfloat16* dev = wb.alloc<__nv_bfloat16>(n);
    CUDA_CHECK(cudaMemcpy(dev, hbuf.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    dst = dev;
  };
  auto upload_fused2 = [&](const std::string& n0, const std::string& n1, const __nv_bfloat16*& dst) {
    const std::size_t e0 = tv_elems(sf.at(n0));
    const std::size_t e1 = tv_elems(sf.at(n1));
    hbuf.resize(e0 + e1);
    read_into(sf, n0, hbuf.data(), e0);
    read_into(sf, n1, hbuf.data() + e0, e1);
    __nv_bfloat16* dev = wb.alloc<__nv_bfloat16>(e0 + e1);
    CUDA_CHECK(cudaMemcpy(dev, hbuf.data(), (e0 + e1) * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    dst = dev;
  };

  // Upload silence latent
  {
    const auto sl_host = load_silence_latent_zip_bf16(checkpoint_dir / "silence_latent.pt");
    __nv_bfloat16* dev = wb.alloc<__nv_bfloat16>(sl_host.size());
    CUDA_CHECK(cudaMemcpy(dev, sl_host.data(), sl_host.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    silence_latent_ = dev;
  }

  upload("null_condition_emb", null_condition_emb_);

  auto load_enc_stack = [&](const std::string& pfx, int n_layers, std::vector<EncoderLayerWeights>& layers) {
    layers.resize(n_layers);
    for (int l = 0; l < n_layers; ++l) {
      const std::string lp = pfx + ".layers." + std::to_string(l) + ".";
      auto& ew = layers[l];
      upload(lp + "input_layernorm.weight", ew.input_norm);
      upload(lp + "self_attn.q_proj.weight", ew.q_proj);
      upload(lp + "self_attn.k_proj.weight", ew.k_proj);
      upload(lp + "self_attn.v_proj.weight", ew.v_proj);
      upload(lp + "self_attn.q_norm.weight", ew.q_norm);
      upload(lp + "self_attn.k_norm.weight", ew.k_norm);
      upload(lp + "self_attn.o_proj.weight", ew.o_proj);
      upload(lp + "post_attention_layernorm.weight", ew.post_norm);
      upload_fused2(lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight", ew.gate_up);
      upload(lp + "mlp.down_proj.weight", ew.down_proj);
    }
  };

  upload("encoder.text_projector.weight", text_proj_w_);
  upload("encoder.lyric_encoder.embed_tokens.weight", lyric_embed_w_);
  upload("encoder.lyric_encoder.embed_tokens.bias", lyric_embed_b_);
  load_enc_stack("encoder.lyric_encoder", cfg_.num_lyric_encoder_hidden_layers, lyric_layers_);
  upload("encoder.lyric_encoder.norm.weight", lyric_norm_);

  upload("encoder.timbre_encoder.special_token", timbre_special_);
  upload("encoder.timbre_encoder.embed_tokens.weight", timbre_embed_w_);
  upload("encoder.timbre_encoder.embed_tokens.bias", timbre_embed_b_);
  load_enc_stack("encoder.timbre_encoder", cfg_.num_timbre_encoder_hidden_layers, timbre_layers_);
  upload("encoder.timbre_encoder.norm.weight", timbre_norm_);

  upload("tokenizer.audio_acoustic_proj.weight", acoustic_proj_w_);
  upload("tokenizer.audio_acoustic_proj.bias", acoustic_proj_b_);
  upload("tokenizer.attention_pooler.special_token", pooler_special_);
  upload("tokenizer.attention_pooler.embed_tokens.weight", pooler_embed_w_);
  upload("tokenizer.attention_pooler.embed_tokens.bias", pooler_embed_b_);
  load_enc_stack("tokenizer.attention_pooler", cfg_.num_attention_pooler_hidden_layers, pooler_layers_);
  upload("tokenizer.attention_pooler.norm.weight", pooler_norm_);
  upload("tokenizer.quantizer.project_in.weight", quant_in_w_);
  upload("tokenizer.quantizer.project_in.bias", quant_in_b_);
  upload("tokenizer.quantizer.project_out.weight", quant_out_w_);
  upload("tokenizer.quantizer.project_out.bias", quant_out_b_);

  upload("detokenizer.special_tokens", detok_special_);
  upload("detokenizer.embed_tokens.weight", detok_embed_w_);
  upload("detokenizer.embed_tokens.bias", detok_embed_b_);
  load_enc_stack("detokenizer", cfg_.num_attention_pooler_hidden_layers, detok_layers_);
  upload("detokenizer.norm.weight", detok_norm_);
  upload("detokenizer.proj_out.weight", detok_proj_out_w_);
  upload("detokenizer.proj_out.bias", detok_proj_out_b_);

  // Decoder proj_in.1.weight [D, 192, 2] -> rearrange to [D, 384] matching [patch_k0_c192, patch_k1_c192]
  {
    const TensorView& tv = sf.at("decoder.proj_in.1.weight");
    const std::size_t n = tv_elems(tv);
    std::vector<__nv_bfloat16> raw(n);
    read_into(sf, "decoder.proj_in.1.weight", raw.data(), n);
    hbuf.resize(n);
    const int C = cfg_.in_channels;
    const int K = cfg_.patch_size;
    for (int d = 0; d < D; ++d) {
      for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) {
          hbuf[std::size_t(d) * (K * C) + std::size_t(k) * C + c] = raw[(std::size_t(d) * C + c) * K + k];
        }
      }
    }
    __nv_bfloat16* dev = wb.alloc<__nv_bfloat16>(n);
    CUDA_CHECK(cudaMemcpy(dev, hbuf.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    dec_proj_in_w_ = dev;
  }
  upload("decoder.proj_in.1.bias", dec_proj_in_b_);
  upload("decoder.condition_embedder.weight", dec_cond_embed_w_);
  upload("decoder.condition_embedder.bias", dec_cond_embed_b_);

  auto load_time_embed = [&](const std::string& pfx, TimeEmbedWeights& te) {
    upload(pfx + ".linear_1.weight", te.l1_w);
    upload(pfx + ".linear_1.bias", te.l1_b);
    upload(pfx + ".linear_2.weight", te.l2_w);
    upload(pfx + ".linear_2.bias", te.l2_b);
    upload(pfx + ".time_proj.weight", te.proj_w);
    upload(pfx + ".time_proj.bias", te.proj_b);
  };
  load_time_embed("decoder.time_embed", dec_time_embed_);
  load_time_embed("decoder.time_embed_r", dec_time_embed_r_);

  upload("decoder.scale_shift_table", dec_scale_shift_table_);
  upload("decoder.norm_out.weight", dec_norm_out_);

  // Decoder proj_out.1.weight [D, 64, 2] -> rearrange to [128, D] where row (k*64+c) computes output frame (2*p+k)[c]
  {
    const TensorView& tv = sf.at("decoder.proj_out.1.weight");
    const std::size_t n = tv_elems(tv);
    std::vector<__nv_bfloat16> raw(n);
    read_into(sf, "decoder.proj_out.1.weight", raw.data(), n);
    hbuf.resize(n);
    const int C = cfg_.audio_acoustic_hidden_dim;
    const int K = cfg_.patch_size;
    for (int d = 0; d < D; ++d) {
      for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) {
          hbuf[(std::size_t(k) * C + c) * D + d] = raw[(std::size_t(d) * C + c) * K + k];
        }
      }
    }
    __nv_bfloat16* dev = wb.alloc<__nv_bfloat16>(n);
    CUDA_CHECK(cudaMemcpy(dev, hbuf.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    dec_proj_out_w_ = dev;
  }
  {
    const int C = cfg_.audio_acoustic_hidden_dim;
    const int K = cfg_.patch_size;
    std::vector<__nv_bfloat16> b_raw(C);
    read_into(sf, "decoder.proj_out.1.bias", b_raw.data(), C);
    hbuf.resize(std::size_t(K) * C);
    for (int k = 0; k < K; ++k) {
      for (int c = 0; c < C; ++c) hbuf[std::size_t(k) * C + c] = b_raw[c];
    }
    __nv_bfloat16* dev = wb.alloc<__nv_bfloat16>(hbuf.size());
    CUDA_CHECK(cudaMemcpy(dev, hbuf.data(), hbuf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    dec_proj_out_b_ = dev;
  }

  dec_layers_.resize(L);
  for (int l = 0; l < L; ++l) {
    const std::string lp = "decoder.layers." + std::to_string(l) + ".";
    auto& dl = dec_layers_[l];
    upload(lp + "scale_shift_table", dl.scale_shift_table);
    upload(lp + "self_attn_norm.weight", dl.self_norm);
    upload(lp + "self_attn.q_proj.weight", dl.self_q);
    upload(lp + "self_attn.k_proj.weight", dl.self_k);
    upload(lp + "self_attn.v_proj.weight", dl.self_v);
    upload(lp + "self_attn.q_norm.weight", dl.self_q_norm);
    upload(lp + "self_attn.k_norm.weight", dl.self_k_norm);
    upload(lp + "self_attn.o_proj.weight", dl.self_o);
    upload(lp + "cross_attn_norm.weight", dl.cross_norm);
    upload(lp + "cross_attn.q_proj.weight", dl.cross_q);
    upload(lp + "cross_attn.k_proj.weight", dl.cross_k);
    upload(lp + "cross_attn.v_proj.weight", dl.cross_v);
    upload(lp + "cross_attn.q_norm.weight", dl.cross_q_norm);
    upload(lp + "cross_attn.k_norm.weight", dl.cross_k_norm);
    upload(lp + "cross_attn.o_proj.weight", dl.cross_o);
    upload(lp + "mlp_norm.weight", dl.mlp_norm);
    upload_fused2(lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight", dl.mlp_gate_up);
    upload(lp + "mlp.down_proj.weight", dl.mlp_down);
  }

  sf.advise_dontneed();

  rope_arena_.resize(std::size_t(max_rope_seq_) * (Dh / 2) * sizeof(float2));
  rope_table_ = reinterpret_cast<float2*>(rope_arena_.at(0));
  ops::bf16_build_rope_table(rope_table_, max_rope_seq_, Dh / 2, cfg_.rope_theta, stream);

  loaded_ = true;
}

void AceStepDiTModel::linear(const __nv_bfloat16* w, const __nv_bfloat16* bias, const __nv_bfloat16* x,
                             __nv_bfloat16* y, int m, int n, int k, void* ws, std::size_t ws_bytes,
                             cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  if (m == 1) {
    ops::bf16_gemv(w, x, bias, nullptr, y, n, k, stream);
    return;
  }
  const linear::DenseGemm g{
      .w = w,
      .x = x,
      .y = y,
      .bias = bias,
      .m = m,
      .n = n,
      .k = k,
      .ab_type = CUDA_R_16BF,
      .cd_type = CUDA_R_16BF,
      .compute = CUBLAS_COMPUTE_32F,
      .min_align = 16,
      .workspace = ws,
      .workspace_bytes = ws_bytes,
  };
  if (linear::try_dense_gemm(g, stream)) return;

  // Fallback without alignment hint / bias epilogue if small M rejects epilogue.
  auto g_nb = g;
  g_nb.bias = nullptr;
  g_nb.min_align = 0;
  if (linear::try_dense_gemm(g_nb, stream)) {
    if (bias) ops::bf16_add_bias_inplace(y, bias, m, n, stream);
    return;
  }
  for (int row = 0; row < m; ++row) {
    ops::bf16_gemv(w, x + std::size_t(row) * k, bias, nullptr, y + std::size_t(row) * n, n, k, stream);
  }
}

void AceStepDiTModel::ensure_enc_work(int total_rows) {
  const int EH = cfg_.encoder_hidden_size;
  const int EI = cfg_.encoder_intermediate_size;
  const int Dh = cfg_.head_dim;
  const int eq_dim = cfg_.encoder_num_attention_heads * Dh;
  const int ekv_dim = cfg_.encoder_num_key_value_heads * Dh;

  Bump b = Bump::measure();
  b.alloc<__nv_bfloat16>(std::size_t(total_rows) * EH);
  b.alloc<__nv_bfloat16>(std::size_t(total_rows) * eq_dim);
  b.alloc<__nv_bfloat16>(std::size_t(total_rows) * ekv_dim);
  b.alloc<__nv_bfloat16>(std::size_t(total_rows) * ekv_dim);
  b.alloc<__nv_bfloat16>(std::size_t(total_rows) * eq_dim);
  b.alloc<__nv_bfloat16>(std::size_t(total_rows) * EH);
  b.alloc<__nv_bfloat16>(std::size_t(total_rows) * 2 * EI);
  b.alloc<__nv_bfloat16>(std::size_t(total_rows) * EI);
  b.alloc<std::int32_t>(4096);  // segments
  b.alloc<std::byte>(k_blas_ws_bytes);
  if (b.bytes() > enc_work_cap_) {
    enc_work_arena_.resize(b.bytes());
    enc_work_cap_ = b.bytes();
  }
}

void AceStepDiTModel::run_encoder_stack(const std::vector<EncoderLayerWeights>& layers,
                                        const __nv_bfloat16* final_norm, __nv_bfloat16* h, int batch, int seq_len,
                                        bool short_batched, cudaStream_t stream) {
  const int total_rows = batch * seq_len;
  ensure_enc_work(total_rows);
  Bump b = Bump::over(enc_work_arena_.at(0), enc_work_arena_.capacity());

  const int EH = cfg_.encoder_hidden_size;
  const int EI = cfg_.encoder_intermediate_size;
  const int EQ = cfg_.encoder_num_attention_heads;
  const int EKV = cfg_.encoder_num_key_value_heads;
  const int Dh = cfg_.head_dim;
  const int eq_dim = EQ * Dh;
  const int ekv_dim = EKV * Dh;

  auto* norm_buf = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * EH);
  auto* q_buf = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * eq_dim);
  auto* k_buf = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * ekv_dim);
  auto* v_buf = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * ekv_dim);
  auto* attn_out = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * eq_dim);
  auto* proj_buf = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * EH);
  auto* gate_up = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * 2 * EI);
  auto* mlp_act = b.alloc<__nv_bfloat16>(std::size_t(total_rows) * EI);
  auto* dev_segs = b.alloc<std::int32_t>(4096);
  void* ws = b.alloc<std::byte>(k_blas_ws_bytes);

  if (batch > 1 && !short_batched) {
    if (batch + 1 > 4096) throw std::runtime_error("acestep_dit: batch exceeds segment limit");
    std::vector<std::int32_t> h_segs(batch + 1);
    for (int i = 0; i <= batch; ++i) h_segs[i] = i * seq_len;
    CUDA_CHECK(cudaMemcpyAsync(dev_segs, h_segs.data(), h_segs.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
  }

  for (std::size_t l = 0; l < layers.size(); ++l) {
    const auto& ew = layers[l];
    ops::bf16_rms_norm(h, ew.input_norm, norm_buf, total_rows, EH, cfg_.rms_norm_eps, stream);
    linear(ew.q_proj, nullptr, norm_buf, q_buf, total_rows, eq_dim, EH, ws, k_blas_ws_bytes, stream);
    linear(ew.k_proj, nullptr, norm_buf, k_buf, total_rows, ekv_dim, EH, ws, k_blas_ws_bytes, stream);
    linear(ew.v_proj, nullptr, norm_buf, v_buf, total_rows, ekv_dim, EH, ws, k_blas_ws_bytes, stream);
    ops::bf16_qk_norm_rope(q_buf, k_buf, ew.q_norm, ew.k_norm, rope_table_, seq_len, batch, EQ, EKV, Dh,
                           cfg_.rms_norm_eps, true, stream);

    const bool is_sliding = (l < cfg_.layer_is_sliding.size()) ? cfg_.layer_is_sliding[l] : ((l % 2) == 0);
    if (short_batched && seq_len <= 16) {
      ops::bf16_batched_bidir_attn(q_buf, k_buf, v_buf, attn_out, batch, seq_len, EQ, EKV, Dh, stream);
    } else if (is_sliding && cfg_.use_sliding_window && cfg_.sliding_window < seq_len) {
      ops::bf16_sliding_window_attn(q_buf, k_buf, v_buf, attn_out, batch, seq_len, EQ, EKV, Dh,
                                    cfg_.sliding_window, stream);
    } else {
      flash::attend(flash::Args{
          .q = q_buf,
          .k = k_buf,
          .v = v_buf,
          .row_stride = eq_dim,
          .head_stride = Dh,
          .rows = total_rows,
          .q_heads = EQ,
          .kv_heads = EKV,
          .head_dim = Dh,
          .kv_row_stride = ekv_dim,
          .kv_head_stride = Dh,
          .norm = flash::Norm::none,
          .rope = nullptr,
          .mask = flash::Mask::full,
          .segments = (batch > 1) ? dev_segs : nullptr,
          .segment_count = batch,
          .out = attn_out,
      }, stream);
    }

    linear(ew.o_proj, nullptr, attn_out, proj_buf, total_rows, EH, eq_dim, ws, k_blas_ws_bytes, stream);
    ops::bf16_add_rms_norm(h, proj_buf, ew.post_norm, norm_buf, total_rows, EH, cfg_.rms_norm_eps, stream);
    linear(ew.gate_up, nullptr, norm_buf, gate_up, total_rows, 2 * EI, EH, ws, k_blas_ws_bytes, stream);
    ops::bf16_swiglu(gate_up, mlp_act, total_rows, EI, stream);
    linear(ew.down_proj, nullptr, mlp_act, proj_buf, total_rows, EH, EI, ws, k_blas_ws_bytes, stream);
    ops::bf16_add_inplace(h, proj_buf, std::size_t(total_rows) * EH, stream);
  }
  ops::bf16_rms_norm(h, final_norm, norm_buf, total_rows, EH, cfg_.rms_norm_eps, stream);
  CUDA_CHECK(cudaMemcpyAsync(h, norm_buf, std::size_t(total_rows) * EH * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
}

void AceStepDiTModel::detokenize_codes(std::span<const std::int32_t> audio_codes, int target_frames,
                                       __nv_bfloat16* d_out_25hz_64, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("acestep_dit: model not loaded");
  const int n_codes = static_cast<int>(audio_codes.size());
  const int EH = cfg_.encoder_hidden_size;
  const int P = cfg_.pool_window_size;

  if (n_codes <= 0) {
    if (target_frames > 0) {
      const int copy_t = std::min(target_frames, k_silence_frames);
      CUDA_CHECK(cudaMemcpyAsync(d_out_25hz_64, silence_latent_,
                                 std::size_t(copy_t) * k_acoustic_dim * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    }
    return;
  }

  const int total_detok_rows = n_codes * P;
  Bump sb = Bump::measure();
  sb.alloc<std::int32_t>(n_codes);
  sb.alloc<__nv_bfloat16>(std::size_t(n_codes) * EH);
  sb.alloc<__nv_bfloat16>(std::size_t(n_codes) * EH);
  sb.alloc<__nv_bfloat16>(std::size_t(total_detok_rows) * EH);
  sb.alloc<__nv_bfloat16>(std::size_t(total_detok_rows) * cfg_.audio_acoustic_hidden_dim);
  sb.alloc<std::byte>(k_blas_ws_bytes);
  reserve_work(sb.bytes());

  Bump sp = Bump::over(gen_work_arena_.at(0), gen_work_arena_.capacity());
  auto* d_codes = sp.alloc<std::int32_t>(n_codes);
  auto* d_q = sp.alloc<__nv_bfloat16>(std::size_t(n_codes) * EH);
  auto* d_emb = sp.alloc<__nv_bfloat16>(std::size_t(n_codes) * EH);
  auto* d_h = sp.alloc<__nv_bfloat16>(std::size_t(total_detok_rows) * EH);
  auto* d_proj = sp.alloc<__nv_bfloat16>(std::size_t(total_detok_rows) * cfg_.audio_acoustic_hidden_dim);
  void* ws = sp.alloc<std::byte>(k_blas_ws_bytes);

  CUDA_CHECK(cudaMemcpyAsync(d_codes, audio_codes.data(), std::size_t(n_codes) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  ops::dit_fsq_project_out(d_codes, quant_out_w_, quant_out_b_, d_q, n_codes, EH, stream);
  linear(detok_embed_w_, detok_embed_b_, d_q, d_emb, n_codes, EH, EH, ws, k_blas_ws_bytes, stream);
  ops::dit_repeat_add_special(d_emb, detok_special_, d_h, n_codes, P, EH, stream);
  run_encoder_stack(detok_layers_, detok_norm_, d_h, n_codes, P, true, stream);
  linear(detok_proj_out_w_, detok_proj_out_b_, d_h, d_proj, total_detok_rows,
         cfg_.audio_acoustic_hidden_dim, EH, ws, k_blas_ws_bytes, stream);

  const int out_t = (target_frames > 0) ? target_frames : total_detok_rows;
  const int copy_t = std::min(total_detok_rows, out_t);
  CUDA_CHECK(cudaMemcpyAsync(d_out_25hz_64, d_proj,
                             std::size_t(copy_t) * k_acoustic_dim * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  if (copy_t < out_t) {
    const int rem = out_t - copy_t;
    const int sil = std::min(rem, k_silence_frames);
    CUDA_CHECK(cudaMemcpyAsync(d_out_25hz_64 + std::size_t(copy_t) * k_acoustic_dim, silence_latent_,
                               std::size_t(sil) * k_acoustic_dim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  }
}

void AceStepDiTModel::tokenize_audio(const __nv_bfloat16* d_latents_25hz_64, int T_frames,
                                     std::vector<std::int32_t>* out_codes, __nv_bfloat16* d_quantized_5hz_out,
                                     cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("acestep_dit: model not loaded");
  if (T_frames <= 0) {
    if (out_codes) out_codes->clear();
    return;
  }
  const int P = cfg_.pool_window_size;
  const int EH = cfg_.encoder_hidden_size;
  const int T_pad = ((T_frames + P - 1) / P) * P;
  const int T_5hz = T_pad / P;

  Bump sb = Bump::measure();
  sb.alloc<__nv_bfloat16>(std::size_t(T_pad) * k_acoustic_dim);
  sb.alloc<__nv_bfloat16>(std::size_t(T_pad) * EH);
  sb.alloc<__nv_bfloat16>(std::size_t(T_pad) * EH);
  sb.alloc<__nv_bfloat16>(std::size_t(T_5hz) * (P + 1) * EH);
  sb.alloc<__nv_bfloat16>(std::size_t(T_5hz) * EH);
  sb.alloc<std::int32_t>(T_5hz);
  sb.alloc<std::byte>(k_blas_ws_bytes);
  reserve_work(sb.bytes());

  Bump sp = Bump::over(gen_work_arena_.at(0), gen_work_arena_.capacity());
  auto* d_pad = sp.alloc<__nv_bfloat16>(std::size_t(T_pad) * k_acoustic_dim);
  auto* d_ac = sp.alloc<__nv_bfloat16>(std::size_t(T_pad) * EH);
  auto* d_emb = sp.alloc<__nv_bfloat16>(std::size_t(T_pad) * EH);
  auto* d_seq = sp.alloc<__nv_bfloat16>(std::size_t(T_5hz) * (P + 1) * EH);
  auto* d_cls = sp.alloc<__nv_bfloat16>(std::size_t(T_5hz) * EH);
  auto* d_codes = sp.alloc<std::int32_t>(T_5hz);
  void* ws = sp.alloc<std::byte>(k_blas_ws_bytes);

  CUDA_CHECK(cudaMemcpyAsync(d_pad, d_latents_25hz_64,
                             std::size_t(T_frames) * k_acoustic_dim * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  if (T_pad > T_frames) {
    const int rem = T_pad - T_frames;
    CUDA_CHECK(cudaMemcpyAsync(d_pad + std::size_t(T_frames) * k_acoustic_dim, silence_latent_,
                               std::size_t(rem) * k_acoustic_dim * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  }

  linear(acoustic_proj_w_, acoustic_proj_b_, d_pad, d_ac, T_pad, EH, k_acoustic_dim, ws, k_blas_ws_bytes, stream);
  linear(pooler_embed_w_, pooler_embed_b_, d_ac, d_emb, T_pad, EH, EH, ws, k_blas_ws_bytes, stream);
  ops::dit_prepend_special(pooler_special_, d_emb, d_seq, T_5hz, P, EH, stream);
  run_encoder_stack(pooler_layers_, pooler_norm_, d_seq, T_5hz, P + 1, true, stream);
  CUDA_CHECK(cudaMemcpy2DAsync(d_cls, std::size_t(EH) * sizeof(__nv_bfloat16), d_seq,
                               std::size_t(P + 1) * EH * sizeof(__nv_bfloat16),
                               std::size_t(EH) * sizeof(__nv_bfloat16), T_5hz,
                               cudaMemcpyDeviceToDevice, stream));
  ops::dit_fsq_quantize_encode(d_cls, quant_in_w_, quant_in_b_, quant_out_w_, quant_out_b_,
                               out_codes ? d_codes : nullptr, d_quantized_5hz_out, T_5hz, EH, stream);
  if (out_codes) {
    out_codes->resize(T_5hz);
    CUDA_CHECK(cudaMemcpyAsync(out_codes->data(), d_codes, std::size_t(T_5hz) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void AceStepDiTModel::encode_condition(const __nv_bfloat16* d_text_hidden_1024, int L_text,
                                       const __nv_bfloat16* d_lyric_embed_1024, int L_lyric,
                                       const __nv_bfloat16* d_refer_packed_64, int N_ref, int refer_frames,
                                       __nv_bfloat16* d_enc_out_2048, int* out_L_enc, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("acestep_dit: model not loaded");
  const int EH = cfg_.encoder_hidden_size;
  const bool use_sil_ref = (d_refer_packed_64 == nullptr || N_ref <= 0);
  const int eff_nref = use_sil_ref ? 1 : N_ref;
  const int eff_rframes = use_sil_ref ? cfg_.timbre_fix_frame : refer_frames;
  const int rseq = cfg_.prepend_timbre_special_token ? (eff_rframes + 1) : eff_rframes;

  Bump sb = Bump::measure();
  sb.alloc<__nv_bfloat16>(std::size_t(std::max(1, L_lyric)) * EH);
  sb.alloc<__nv_bfloat16>(std::size_t(eff_nref) * eff_rframes * EH);
  sb.alloc<__nv_bfloat16>(std::size_t(eff_nref) * rseq * EH);
  sb.alloc<std::byte>(k_blas_ws_bytes);
  reserve_work(sb.bytes());

  Bump sp = Bump::over(gen_work_arena_.at(0), gen_work_arena_.capacity());
  auto* d_lyric = sp.alloc<__nv_bfloat16>(std::size_t(std::max(1, L_lyric)) * EH);
  auto* d_timb_in = sp.alloc<__nv_bfloat16>(std::size_t(eff_nref) * eff_rframes * EH);
  auto* d_timb_seq = sp.alloc<__nv_bfloat16>(std::size_t(eff_nref) * rseq * EH);
  void* ws = sp.alloc<std::byte>(k_blas_ws_bytes);

  int offset = 0;

  // 1. Lyric encoder -> packed first
  if (L_lyric > 0) {
    linear(lyric_embed_w_, lyric_embed_b_, d_lyric_embed_1024, d_lyric, L_lyric, EH, cfg_.text_hidden_dim,
           ws, k_blas_ws_bytes, stream);
    run_encoder_stack(lyric_layers_, lyric_norm_, d_lyric, 1, L_lyric, false, stream);
    CUDA_CHECK(cudaMemcpyAsync(d_enc_out_2048 + std::size_t(offset) * EH, d_lyric,
                               std::size_t(L_lyric) * EH * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    offset += L_lyric;
  }

  // 2. Timbre encoder -> pos 0 CLS token per ref unpacked next
  const __nv_bfloat16* ref_src = use_sil_ref ? silence_latent_ : d_refer_packed_64;
  if (cfg_.prepend_timbre_special_token) {
    linear(timbre_embed_w_, timbre_embed_b_, ref_src, d_timb_in, eff_nref * eff_rframes, EH, cfg_.timbre_hidden_dim,
           ws, k_blas_ws_bytes, stream);
    ops::dit_prepend_special(timbre_special_, d_timb_in, d_timb_seq, eff_nref, eff_rframes, EH, stream);
  } else {
    linear(timbre_embed_w_, timbre_embed_b_, ref_src, d_timb_seq, eff_nref * eff_rframes, EH, cfg_.timbre_hidden_dim,
           ws, k_blas_ws_bytes, stream);
  }
  run_encoder_stack(timbre_layers_, timbre_norm_, d_timb_seq, eff_nref, rseq, false, stream);
  CUDA_CHECK(cudaMemcpy2DAsync(d_enc_out_2048 + std::size_t(offset) * EH,
                               std::size_t(EH) * sizeof(__nv_bfloat16), d_timb_seq,
                               std::size_t(rseq) * EH * sizeof(__nv_bfloat16),
                               std::size_t(EH) * sizeof(__nv_bfloat16), eff_nref,
                               cudaMemcpyDeviceToDevice, stream));
  offset += eff_nref;

  // 3. Text projector -> packed last
  if (L_text > 0) {
    linear(text_proj_w_, nullptr, d_text_hidden_1024, d_enc_out_2048 + std::size_t(offset) * EH,
           L_text, EH, cfg_.text_hidden_dim, ws, k_blas_ws_bytes, stream);
    offset += L_text;
  }

  if (out_L_enc) *out_L_enc = offset;
}

void AceStepDiTModel::prepare_cross_kv(int slot, const __nv_bfloat16* d_enc_hidden_2048, int L_enc,
                                       cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("acestep_dit: model not loaded");
  if (slot < 0 || slot >= 4 || L_enc <= 0) throw std::invalid_argument("acestep_dit: invalid cross slot/len");
  const int D = cfg_.hidden_size;
  const int EH = cfg_.encoder_hidden_size;
  const int L = cfg_.num_hidden_layers;
  const int KV = cfg_.num_key_value_heads;
  const int Dh = cfg_.head_dim;
  const int kv_dim = KV * Dh;

  auto& cs = cross_slots_[slot];
  cs.len = L_enc;
  cs.k.assign(L, nullptr);
  cs.v.assign(L, nullptr);

  Bump cb = Bump::measure();
  for (int l = 0; l < L; ++l) {
    cb.alloc<__nv_bfloat16>(std::size_t(L_enc) * kv_dim);
    cb.alloc<__nv_bfloat16>(std::size_t(L_enc) * kv_dim);
  }
  cs.arena.resize(cb.bytes());
  Bump cp = Bump::over(cs.arena.at(0), cs.arena.capacity());
  for (int l = 0; l < L; ++l) {
    cs.k[l] = cp.alloc<__nv_bfloat16>(std::size_t(L_enc) * kv_dim);
    cs.v[l] = cp.alloc<__nv_bfloat16>(std::size_t(L_enc) * kv_dim);
  }

  Bump wb = Bump::measure();
  wb.alloc<__nv_bfloat16>(std::size_t(L_enc) * D);
  wb.alloc<std::byte>(k_blas_ws_bytes);
  reserve_work(wb.bytes());
  Bump wp = Bump::over(gen_work_arena_.at(0), gen_work_arena_.capacity());
  auto* enc_proj = wp.alloc<__nv_bfloat16>(std::size_t(L_enc) * D);
  void* ws = wp.alloc<std::byte>(k_blas_ws_bytes);

  linear(dec_cond_embed_w_, dec_cond_embed_b_, d_enc_hidden_2048, enc_proj, L_enc, D, EH, ws, k_blas_ws_bytes, stream);

  for (int l = 0; l < L; ++l) {
    const auto& dl = dec_layers_[l];
    linear(dl.cross_k, nullptr, enc_proj, cs.k[l], L_enc, kv_dim, D, ws, k_blas_ws_bytes, stream);
    linear(dl.cross_v, nullptr, enc_proj, cs.v[l], L_enc, kv_dim, D, ws, k_blas_ws_bytes, stream);
    ops::bf16_qk_norm_rope(nullptr, cs.k[l], nullptr, dl.cross_k_norm, nullptr, L_enc, 1, 0, KV, Dh,
                           cfg_.rms_norm_eps, false, stream);
  }
}

void AceStepDiTModel::prepare_null_cross_kv(int slot, cudaStream_t stream) {
  prepare_cross_kv(slot, null_condition_emb_, 1, stream);
}

void AceStepDiTModel::compute_time_embed(const TimeEmbedWeights& te, float t_scalar, __nv_bfloat16* temb_out,
                                         __nv_bfloat16* proj_out, __nv_bfloat16* scratch_256_plus_2d, void* ws,
                                         std::size_t ws_bytes, cudaStream_t stream) {
  const int D = cfg_.hidden_size;
  auto* sinu = scratch_256_plus_2d;
  auto* h1 = sinu + 256;
  auto* h2 = h1 + D;

  ops::dit_timestep_embed(t_scalar, 1000.0f, 1, sinu, 256, stream);
  linear(te.l1_w, te.l1_b, sinu, h1, 1, D, 256, ws, ws_bytes, stream);
  ops::bf16_silu_inplace(h1, D, stream);
  linear(te.l2_w, te.l2_b, h1, temb_out, 1, D, D, ws, ws_bytes, stream);
  CUDA_CHECK(cudaMemcpyAsync(h2, temb_out, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  ops::bf16_silu_inplace(h2, D, stream);
  linear(te.proj_w, te.proj_b, h2, proj_out, 1, 6 * D, D, ws, ws_bytes, stream);
}

void AceStepDiTModel::ensure_dec_work(int batch, int T_pad) {
  const int D = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int Dh = cfg_.head_dim;
  const int q_dim = Q * Dh;
  const int kv_dim = KV * Dh;
  const int patches = T_pad / cfg_.patch_size;
  const int total_patches = batch * patches;

  Bump b = Bump::measure();
  b.alloc<__nv_bfloat16>(256 + 2 * D);                      // time_embed scratch
  b.alloc<__nv_bfloat16>(std::size_t(batch) * D);          // temb
  b.alloc<__nv_bfloat16>(std::size_t(batch) * 6 * D);      // timestep_proj
  b.alloc<__nv_bfloat16>(D);                               // temb_r
  b.alloc<__nv_bfloat16>(6 * D);                           // proj_r
  b.alloc<__nv_bfloat16>(std::size_t(batch) * 6 * D);      // layer_mods [6, batch, D]
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * 384);
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * D);  // h
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * D);  // norm
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * q_dim);
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * kv_dim);
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * kv_dim);
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * q_dim);
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * D);
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * 2 * I);
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * I);
  b.alloc<__nv_bfloat16>(std::size_t(total_patches) * cfg_.patch_size * cfg_.audio_acoustic_hidden_dim);
  b.alloc<std::int32_t>(16);  // segments
  b.alloc<std::byte>(k_blas_ws_bytes);
  if (b.bytes() > dec_work_cap_) {
    dec_work_arena_.resize(b.bytes());
    dec_work_cap_ = b.bytes();
  }
}

void AceStepDiTModel::forward_decoder_step(const __nv_bfloat16* d_xt_64, const __nv_bfloat16* d_ctx_128, int T,
                                           int batch, int cross_slot_0, int cross_slot_1, float t_curr,
                                           float t_r, __nv_bfloat16* d_vt_out_64, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("acestep_dit: model not loaded");
  if (batch < 1 || batch > 2 || T <= 0) throw std::invalid_argument("acestep_dit: invalid batch/T");
  const int P = cfg_.patch_size;
  const int T_pad = ((T + P - 1) / P) * P;
  const int patches = T_pad / P;
  if (patches > max_rope_seq_) throw std::invalid_argument("acestep_dit: sequence exceeds rope table");

  const int D = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int Dh = cfg_.head_dim;
  const int q_dim = Q * Dh;
  const int kv_dim = KV * Dh;
  const int total_patches = batch * patches;

  ensure_dec_work(batch, T_pad);
  Bump b = Bump::over(dec_work_arena_.at(0), dec_work_arena_.capacity());

  auto* te_scratch = b.alloc<__nv_bfloat16>(256 + 2 * D);
  auto* temb = b.alloc<__nv_bfloat16>(std::size_t(batch) * D);
  auto* tproj = b.alloc<__nv_bfloat16>(std::size_t(batch) * 6 * D);
  auto* temb_r = b.alloc<__nv_bfloat16>(D);
  auto* proj_r = b.alloc<__nv_bfloat16>(6 * D);
  auto* mods = b.alloc<__nv_bfloat16>(std::size_t(batch) * 6 * D);
  auto* packed_in = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * 384);
  auto* h = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * D);
  auto* norm_buf = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * D);
  auto* q_buf = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * q_dim);
  auto* k_buf = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * kv_dim);
  auto* v_buf = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * kv_dim);
  auto* attn_out = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * q_dim);
  auto* proj_buf = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * D);
  auto* gate_up = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * 2 * I);
  auto* mlp_act = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * I);
  auto* out_pad = b.alloc<__nv_bfloat16>(std::size_t(total_patches) * P * cfg_.audio_acoustic_hidden_dim);
  auto* dev_segs = b.alloc<std::int32_t>(16);
  void* ws = b.alloc<std::byte>(k_blas_ws_bytes);

  if (batch == 2) {
    const std::array<std::int32_t, 3> h_segs{0, patches, 2 * patches};
    CUDA_CHECK(cudaMemcpyAsync(dev_segs, h_segs.data(), sizeof(h_segs), cudaMemcpyHostToDevice, stream));
  }

  compute_time_embed(dec_time_embed_, t_curr, temb, tproj, te_scratch, ws, k_blas_ws_bytes, stream);
  compute_time_embed(dec_time_embed_r_, t_curr - t_r, temb_r, proj_r, te_scratch, ws, k_blas_ws_bytes, stream);
  ops::bf16_add_inplace(temb, temb_r, D, stream);
  ops::bf16_add_inplace(tproj, proj_r, std::size_t(6) * D, stream);
  if (batch == 2) {
    CUDA_CHECK(cudaMemcpyAsync(temb + D, temb, D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(tproj + std::size_t(6) * D, tproj, std::size_t(6) * D * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  }

  ops::dit_concat_pad_pack(d_ctx_128, d_xt_64, packed_in, batch, T, T_pad, stream);
  linear(dec_proj_in_w_, dec_proj_in_b_, packed_in, h, total_patches, D, 384, ws, k_blas_ws_bytes, stream);

  const int slots[2] = {cross_slot_0, cross_slot_1};

  for (int l = 0; l < cfg_.num_hidden_layers; ++l) {
    const auto& dl = dec_layers_[l];
    ops::dit_scale_shift_table_add(dl.scale_shift_table, tproj, mods, batch, 6, D, 6, stream);
    const std::size_t chunk_stride = std::size_t(batch) * D;
    const __nv_bfloat16* shift_msa = mods + 0 * chunk_stride;
    const __nv_bfloat16* scale_msa = mods + 1 * chunk_stride;
    const __nv_bfloat16* gate_msa = mods + 2 * chunk_stride;
    const __nv_bfloat16* c_shift = mods + 3 * chunk_stride;
    const __nv_bfloat16* c_scale = mods + 4 * chunk_stride;
    const __nv_bfloat16* c_gate = mods + 5 * chunk_stride;

    // 1. Self-attention with AdaLN + Gated residual
    ops::dit_adaln_norm(h, dl.self_norm, shift_msa, scale_msa, norm_buf, batch, patches, D, cfg_.rms_norm_eps, stream);
    linear(dl.self_q, nullptr, norm_buf, q_buf, total_patches, q_dim, D, ws, k_blas_ws_bytes, stream);
    linear(dl.self_k, nullptr, norm_buf, k_buf, total_patches, kv_dim, D, ws, k_blas_ws_bytes, stream);
    linear(dl.self_v, nullptr, norm_buf, v_buf, total_patches, kv_dim, D, ws, k_blas_ws_bytes, stream);
    ops::bf16_qk_norm_rope(q_buf, k_buf, dl.self_q_norm, dl.self_k_norm, rope_table_, patches, batch, Q, KV, Dh,
                           cfg_.rms_norm_eps, true, stream);

    const bool is_sliding = (l < static_cast<int>(cfg_.layer_is_sliding.size())) ? cfg_.layer_is_sliding[l] : ((l % 2) == 0);
    if (is_sliding && cfg_.use_sliding_window) {
      ops::bf16_sliding_window_attn(q_buf, k_buf, v_buf, attn_out, batch, patches, Q, KV, Dh,
                                    cfg_.sliding_window, stream);
    } else {
      flash::attend(flash::Args{
          .q = q_buf,
          .k = k_buf,
          .v = v_buf,
          .row_stride = q_dim,
          .head_stride = Dh,
          .rows = total_patches,
          .q_heads = Q,
          .kv_heads = KV,
          .head_dim = Dh,
          .kv_row_stride = kv_dim,
          .kv_head_stride = Dh,
          .norm = flash::Norm::none,
          .rope = nullptr,
          .mask = flash::Mask::full,
          .segments = (batch > 1) ? dev_segs : nullptr,
          .segment_count = batch,
          .out = attn_out,
      }, stream);
    }
    linear(dl.self_o, nullptr, attn_out, proj_buf, total_patches, D, q_dim, ws, k_blas_ws_bytes, stream);
    ops::dit_gated_res_add(h, proj_buf, gate_msa, batch, patches, D, stream);

    // 2. Cross-attention to pre-cached encoder K/V (per batch item cleanly)
    ops::bf16_rms_norm(h, dl.cross_norm, norm_buf, total_patches, D, cfg_.rms_norm_eps, stream);
    linear(dl.cross_q, nullptr, norm_buf, q_buf, total_patches, q_dim, D, ws, k_blas_ws_bytes, stream);
    ops::bf16_qk_norm_rope(q_buf, nullptr, dl.cross_q_norm, nullptr, nullptr, patches, batch, Q, 0, Dh,
                           cfg_.rms_norm_eps, false, stream);
    for (int bi = 0; bi < batch; ++bi) {
      const auto& cs = cross_slots_[slots[bi]];
      flash::attend(flash::Args{
          .q = q_buf + std::size_t(bi) * patches * q_dim,
          .k = cs.k[l],
          .v = cs.v[l],
          .row_stride = q_dim,
          .head_stride = Dh,
          .rows = patches,
          .q_heads = Q,
          .kv_heads = KV,
          .head_dim = Dh,
          .kv_rows = cs.len,
          .kv_row_stride = kv_dim,
          .kv_head_stride = Dh,
          .norm = flash::Norm::none,
          .rope = nullptr,
          .mask = flash::Mask::full,
          .segments = nullptr,
          .segment_count = 1,
          .out = attn_out + std::size_t(bi) * patches * q_dim,
      }, stream);
    }
    linear(dl.cross_o, nullptr, attn_out, proj_buf, total_patches, D, q_dim, ws, k_blas_ws_bytes, stream);
    ops::dit_gated_res_add(h, proj_buf, nullptr, batch, patches, D, stream);

    // 3. MLP with AdaLN + Gated residual
    ops::dit_adaln_norm(h, dl.mlp_norm, c_shift, c_scale, norm_buf, batch, patches, D, cfg_.rms_norm_eps, stream);
    linear(dl.mlp_gate_up, nullptr, norm_buf, gate_up, total_patches, 2 * I, D, ws, k_blas_ws_bytes, stream);
    ops::bf16_swiglu(gate_up, mlp_act, total_patches, I, stream);
    linear(dl.mlp_down, nullptr, mlp_act, proj_buf, total_patches, D, I, ws, k_blas_ws_bytes, stream);
    ops::dit_gated_res_add(h, proj_buf, c_gate, batch, patches, D, stream);
  }

  // Output AdaLN + proj_out + crop back to T frames per batch item
  ops::dit_scale_shift_table_add(dec_scale_shift_table_, temb, mods, batch, 2, D, 0, stream);
  const __nv_bfloat16* out_shift = mods + 0 * std::size_t(batch) * D;
  const __nv_bfloat16* out_scale = mods + 1 * std::size_t(batch) * D;
  ops::dit_adaln_norm(h, dec_norm_out_, out_shift, out_scale, norm_buf, batch, patches, D, cfg_.rms_norm_eps, stream);
  __nv_bfloat16* dst = (T_pad == T) ? d_vt_out_64 : out_pad;
  linear(dec_proj_out_w_, dec_proj_out_b_, norm_buf, dst, total_patches, P * cfg_.audio_acoustic_hidden_dim,
         D, ws, k_blas_ws_bytes, stream);
  if (T_pad != T) {
    for (int bi = 0; bi < batch; ++bi) {
      CUDA_CHECK(cudaMemcpyAsync(
          d_vt_out_64 + std::size_t(bi) * T * k_acoustic_dim,
          out_pad + std::size_t(bi) * T_pad * k_acoustic_dim,
          std::size_t(T) * k_acoustic_dim * sizeof(__nv_bfloat16),
          cudaMemcpyDeviceToDevice, stream));
    }
  }
}

namespace {

std::vector<float> build_schedule(const AceStepDiTConfig& cfg, const DiTGenerateParams& p) {
  if (cfg.is_turbo) {
    static constexpr float k_valid_shifts[3] = {1.0f, 2.0f, 3.0f};
    static constexpr std::array<std::array<float, 8>, 3> k_shift_ts = {{
        {1.0f, 0.875f, 0.75f, 0.625f, 0.5f, 0.375f, 0.25f, 0.125f},
        {1.0f, 0.9333333333333333f, 0.8571428571428571f, 0.7692307692307693f,
         0.6666666666666666f, 0.5454545454545454f, 0.4f, 0.2222222222222222f},
        {1.0f, 0.9545454545454546f, 0.9f, 0.8333333333333334f,
         0.75f, 0.6428571428571429f, 0.5f, 0.3f},
    }};
    static constexpr float k_valid_ts[20] = {
        1.0f, 0.9545454545454546f, 0.9333333333333333f, 0.9f, 0.875f,
        0.8571428571428571f, 0.8333333333333334f, 0.7692307692307693f, 0.75f,
        0.6666666666666666f, 0.6428571428571429f, 0.625f, 0.5454545454545454f,
        0.5f, 0.4f, 0.375f, 0.3f, 0.25f, 0.2222222222222222f, 0.125f};

    std::vector<float> custom = p.custom_timesteps;
    while (!custom.empty() && custom.back() == 0.0f) custom.pop_back();
    if (!custom.empty()) {
      if (custom.size() > 20) custom.resize(20);
      for (float& tv : custom) {
        float best = k_valid_ts[0];
        float bd = std::fabs(best - tv);
        for (float cand : k_valid_ts) {
          const float d = std::fabs(cand - tv);
          if (d < bd) { bd = d; best = cand; }
        }
        tv = best;
      }
      return custom;
    }
    int best_i = 2;
    float best_d = 1e9f;
    for (int i = 0; i < 3; ++i) {
      const float d = std::fabs(k_valid_shifts[i] - p.shift);
      if (d < best_d) { best_d = d; best_i = i; }
    }
    return std::vector<float>(k_shift_ts[best_i].begin(), k_shift_ts[best_i].end());
  }

  const int steps = std::max(1, p.infer_steps);
  std::vector<float> ts(steps);
  for (int i = 0; i < steps; ++i) {
    const float raw = 1.0f - float(i) / float(steps);
    ts[i] = (p.shift != 1.0f) ? (p.shift * raw / (1.0f + (p.shift - 1.0f) * raw)) : raw;
  }
  return ts;
}

}  // namespace

void AceStepDiTModel::generate_latents(const __nv_bfloat16* d_enc_cond_2048, int L_enc_cond,
                                       const __nv_bfloat16* d_ctx_cond_128,
                                       const __nv_bfloat16* d_enc_noncover_2048, int L_enc_noncover,
                                       const __nv_bfloat16* d_ctx_noncover_128,
                                       const __nv_bfloat16* d_clean_src_64,
                                       const std::uint8_t* d_repaint_mask,
                                       const float* d_init_noise_f32,
                                       const DiTGenerateParams& params,
                                       __nv_bfloat16* d_out_latents_64,
                                       cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("acestep_dit: model not loaded");
  const int T = params.duration_frames;
  if (T <= 0) throw std::invalid_argument("acestep_dit: invalid duration_frames");

  const bool do_cfg = (!cfg_.is_turbo && params.guidance_scale > 1.0f);
  const int batch = do_cfg ? 2 : 1;
  const std::size_t n_lat = std::size_t(T) * k_acoustic_dim;

  std::vector<float> sched = build_schedule(cfg_, params);

  prepare_cross_kv(0, d_enc_cond_2048, L_enc_cond, stream);
  if (do_cfg) prepare_null_cross_kv(1, stream);

  const bool has_noncover = (params.audio_cover_strength < 1.0f && d_enc_noncover_2048 && L_enc_noncover > 0 && d_ctx_noncover_128);
  if (has_noncover) {
    prepare_cross_kv(2, d_enc_noncover_2048, L_enc_noncover, stream);
  }

  Bump gb = Bump::measure();
  gb.alloc<float>(n_lat);                   // xt_f32
  gb.alloc<float>(n_lat);                   // noise_f32
  gb.alloc<float>(n_lat);                   // apg momentum / renoise scratch
  gb.alloc<float>(n_lat);                   // soft_mask/extra scratch
  gb.alloc<__nv_bfloat16>(batch * n_lat);   // x_in_bf16
  gb.alloc<__nv_bfloat16>(batch * n_lat);   // vt_bf16
  gb.alloc<__nv_bfloat16>(n_lat);           // vt_guided_bf16
  gb.alloc<__nv_bfloat16>(batch * std::size_t(T) * 128);  // ctx_batched
  gb.alloc<float>(T);                       // repaint soft mask
  reserve_work(gb.bytes());
  Bump gp = Bump::over(gen_work_arena_.at(0), gen_work_arena_.capacity());

  auto* xt_f32 = gp.alloc<float>(n_lat);
  auto* noise_f32 = gp.alloc<float>(n_lat);
  auto* mom_buf = gp.alloc<float>(n_lat);
  auto* heun_buf = gp.alloc<float>(n_lat);
  auto* x_in_bf16 = gp.alloc<__nv_bfloat16>(batch * n_lat);
  auto* vt_bf16 = gp.alloc<__nv_bfloat16>(batch * n_lat);
  auto* vt_guided = gp.alloc<__nv_bfloat16>(n_lat);
  auto* ctx_batched = gp.alloc<__nv_bfloat16>(batch * std::size_t(T) * 128);
  auto* d_soft_mask = gp.alloc<float>(T);

  CUDA_CHECK(cudaMemsetAsync(mom_buf, 0, n_lat * sizeof(float), stream));

  std::mt19937_64 rng(params.seed);
  std::normal_distribution<float> norm_dist(0.0f, 1.0f);
  std::vector<float> h_noise;
  if (d_init_noise_f32 != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(noise_f32, d_init_noise_f32, n_lat * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  } else {
    h_noise.resize(n_lat);
    for (float& v : h_noise) v = norm_dist(rng);
    CUDA_CHECK(cudaMemcpyAsync(noise_f32, h_noise.data(), n_lat * sizeof(float), cudaMemcpyHostToDevice, stream));
  }

  // Handle cover_noise_strength initialization
  if (params.cover_noise_strength > 0.0f && d_ctx_cond_128 != nullptr) {
    const float eff_noise = 1.0f - params.cover_noise_strength;
    int start_idx = 0;
    float best_d = 1e9f;
    for (int i = 0; i < static_cast<int>(sched.size()); ++i) {
      const float d = std::fabs(sched[i] - eff_noise);
      if (d < best_d) { best_d = d; start_idx = i; }
    }
    const float nearest_t = sched[start_idx];
    std::vector<__nv_bfloat16> h_src_bf16(n_lat);
    if (d_clean_src_64 != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(h_src_bf16.data(), d_clean_src_64, n_lat * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToHost, stream));
    } else {
      CUDA_CHECK(cudaMemcpy2DAsync(h_src_bf16.data(), k_acoustic_dim * sizeof(__nv_bfloat16), d_ctx_cond_128,
                                   128 * sizeof(__nv_bfloat16), k_acoustic_dim * sizeof(__nv_bfloat16), T,
                                   cudaMemcpyDeviceToHost, stream));
    }
    if (h_noise.empty()) {
      h_noise.resize(n_lat);
      CUDA_CHECK(cudaMemcpyAsync(h_noise.data(), noise_f32, n_lat * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<float> h_xt(n_lat);
    for (std::size_t i = 0; i < n_lat; ++i) {
      h_xt[i] = nearest_t * h_noise[i] + (1.0f - nearest_t) * __bfloat162float(h_src_bf16[i]);
    }
    CUDA_CHECK(cudaMemcpyAsync(xt_f32, h_xt.data(), n_lat * sizeof(float), cudaMemcpyHostToDevice, stream));
    sched.erase(sched.begin(), sched.begin() + start_idx);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(xt_f32, noise_f32, n_lat * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }

  auto set_ctx = [&](const __nv_bfloat16* ctx) {
    CUDA_CHECK(cudaMemcpyAsync(ctx_batched, ctx, std::size_t(T) * 128 * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    if (batch == 2) {
      CUDA_CHECK(cudaMemcpyAsync(ctx_batched + std::size_t(T) * 128, ctx,
                                 std::size_t(T) * 128 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
  };
  set_ctx(d_ctx_cond_128);

  int active_slot = 0;
  bool switched_noncover = false;
  const int num_steps = static_cast<int>(sched.size());
  const int cover_steps = static_cast<int>(float(num_steps) * params.audio_cover_strength);
  const int injection_cutoff = static_cast<int>(std::lround(params.repaint_injection_ratio * num_steps));

  auto run_model_vt = [&](const float* xt_ptr, float t_val, __nv_bfloat16* out_vt) {
    ops::f32_to_bf16(xt_ptr, x_in_bf16, n_lat, stream);
    if (batch == 2) {
      CUDA_CHECK(cudaMemcpyAsync(x_in_bf16 + n_lat, x_in_bf16, n_lat * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
    }
    forward_decoder_step(x_in_bf16, ctx_batched, T, batch, active_slot, 1, t_val, t_val, vt_bf16, stream);
    if (!do_cfg) {
      CUDA_CHECK(cudaMemcpyAsync(out_vt, vt_bf16, n_lat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
      return;
    }
    const bool apply_cfg = (t_val >= params.cfg_interval_start && t_val <= params.cfg_interval_end);
    if (apply_cfg) {
      ops::dit_apg_step(vt_bf16, vt_bf16 + n_lat, params.guidance_scale, params.apg_eta,
                        params.apg_norm_threshold, params.apg_momentum, mom_buf, out_vt, T, k_acoustic_dim, stream);
    } else {
      CUDA_CHECK(cudaMemcpyAsync(out_vt, vt_bf16, n_lat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
  };

  for (int step = 0; step < num_steps; ++step) {
    if (has_noncover && step >= cover_steps && !switched_noncover) {
      switched_noncover = true;
      active_slot = 2;
      set_ctx(d_ctx_noncover_128);
    }

    const float t_curr = sched[step];
    run_model_vt(xt_f32, t_curr, vt_guided);

    if (step == num_steps - 1) {
      ops::dit_euler_step(xt_f32, vt_guided, t_curr, n_lat, stream);
      break;
    }

    const float t_next = sched[step + 1];
    float t_after = t_next;
    if (params.sampler == DiffusionSampler::sde) {
      ops::dit_euler_step(xt_f32, vt_guided, t_curr, n_lat, stream);  // pred_clean
      // renoise xt_f32 with fresh Gaussian noise at next_timestep = 1 - (step + 1) / num_steps
      const float sde_t = 1.0f - float(step + 1) / float(num_steps);
      std::vector<float> sde_noise(n_lat);
      for (float& v : sde_noise) v = norm_dist(rng);
      std::vector<float> h_clean(n_lat);
      CUDA_CHECK(cudaMemcpyAsync(h_clean.data(), xt_f32, n_lat * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (std::size_t i = 0; i < n_lat; ++i) h_clean[i] = sde_t * sde_noise[i] + (1.0f - sde_t) * h_clean[i];
      CUDA_CHECK(cudaMemcpyAsync(xt_f32, h_clean.data(), n_lat * sizeof(float), cudaMemcpyHostToDevice, stream));
      t_after = sde_t;
    } else if (params.sampler == DiffusionSampler::ode_heun) {
      const float dt = t_curr - t_next;
      CUDA_CHECK(cudaMemcpyAsync(heun_buf, xt_f32, n_lat * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      ops::dit_euler_step(heun_buf, vt_guided, dt, n_lat, stream);
      run_model_vt(heun_buf, t_next, vt_bf16);  // second eval into vt_bf16
      // Average (vt_guided + vt_bf16) * 0.5 -> write back to xt_f32 cleanly
      std::vector<__nv_bfloat16> h_v1(n_lat), h_v2(n_lat);
      std::vector<float> h_xt(n_lat);
      CUDA_CHECK(cudaMemcpyAsync(h_v1.data(), vt_guided, n_lat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_v2.data(), vt_bf16, n_lat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(h_xt.data(), xt_f32, n_lat * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      for (std::size_t i = 0; i < n_lat; ++i) {
        const float vavg = 0.5f * (__bfloat162float(h_v1[i]) + __bfloat162float(h_v2[i]));
        h_xt[i] -= vavg * dt;
      }
      CUDA_CHECK(cudaMemcpyAsync(xt_f32, h_xt.data(), n_lat * sizeof(float), cudaMemcpyHostToDevice, stream));
    } else {
      ops::dit_euler_step(xt_f32, vt_guided, t_curr - t_next, n_lat, stream);
    }

    if (d_repaint_mask != nullptr && d_clean_src_64 != nullptr && step < injection_cutoff) {
      ops::dit_repaint_inject(xt_f32, d_clean_src_64, noise_f32, d_repaint_mask, t_after, T, k_acoustic_dim, stream);
    }
  }

  ops::f32_to_bf16(xt_f32, d_out_latents_64, n_lat, stream);

  if (d_repaint_mask != nullptr && d_clean_src_64 != nullptr && params.repaint_crossfade_frames > 0) {
    std::vector<std::uint8_t> h_mask(T);
    CUDA_CHECK(cudaMemcpyAsync(h_mask.data(), d_repaint_mask, T, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int left = -1, right = -1;
    for (int t = 0; t < T; ++t) {
      if (h_mask[t]) {
        if (left < 0) left = t;
        right = t + 1;
      }
    }
    if (left >= 0 && !(left == 0 && right == T)) {
      std::vector<float> h_soft(T);
      for (int t = 0; t < T; ++t) h_soft[t] = h_mask[t] ? 1.0f : 0.0f;
      const int cf = params.repaint_crossfade_frames;
      const int fs = std::max(left - cf, 0);
      if (left - fs > 0) {
        const int steps_l = left - fs + 1;
        for (int t = fs; t < left; ++t) h_soft[t] = float(t - fs + 1) / float(steps_l);
      }
      const int fe = std::min(right + cf, T);
      if (fe - right > 0) {
        const int steps_r = fe - right + 1;
        for (int t = right; t < fe; ++t) h_soft[t] = 1.0f - float(t - right + 1) / float(steps_r);
      }
      CUDA_CHECK(cudaMemcpyAsync(d_soft_mask, h_soft.data(), T * sizeof(float), cudaMemcpyHostToDevice, stream));
      ops::dit_repaint_blend(d_out_latents_64, d_clean_src_64, d_soft_mask, T, k_acoustic_dim, stream);
    }
  }
}

}  // namespace h3::acestep
