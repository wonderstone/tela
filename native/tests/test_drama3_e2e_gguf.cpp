#include "models/drama3/drama3_e2e.h"
#include "models/drama3/drama3_gguf_loader.h"
#include "models/drama3/gguf_q4km.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace h3::drama3;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

template <class Fn>
void require_throws(Fn&& fn, const std::string& label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "expected exception for: " + label);
}

template <class T>
void push_pod(std::vector<std::byte>& buf, T v) {
  const auto* p = reinterpret_cast<const std::byte*>(&v);
  buf.insert(buf.end(), p, p + sizeof(T));
}

void push_str(std::vector<std::byte>& buf, std::string_view s) {
  push_pod<std::uint64_t>(buf, static_cast<std::uint64_t>(s.size()));
  const auto* p = reinterpret_cast<const std::byte*>(s.data());
  buf.insert(buf.end(), p, p + s.size());
}

void align_buf(std::vector<std::byte>& buf, std::size_t align) {
  while (buf.size() % align != 0u) buf.push_back(std::byte{0});
}

std::uint64_t splitmix64(std::uint64_t& s) {
  s += 0x9E3779B97F4A7C15ULL;
  std::uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

float rand_sym(std::uint64_t& rng, float scale) {
  const double u = static_cast<double>(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>((2.0 * u - 1.0) * static_cast<double>(scale));
}

struct SynthKv {
  std::string key;
  std::uint32_t vtype = 0;
  std::vector<std::byte> value_bytes;
};

struct SynthTensor {
  std::string name;
  std::vector<std::uint64_t> ggml_dims;  // inner-first
  TensorType type = TensorType::f32;
  std::vector<std::byte> payload;
};

SynthKv kv_str(std::string key, std::string_view val) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::string), {}};
  push_str(kv.value_bytes, val);
  return kv;
}

SynthKv kv_u32(std::string key, std::uint32_t val) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::uint32), {}};
  push_pod<std::uint32_t>(kv.value_bytes, val);
  return kv;
}

SynthKv kv_f32(std::string key, float val) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::float32), {}};
  push_pod<float>(kv.value_bytes, val);
  return kv;
}

SynthKv kv_str_array(std::string key, const std::vector<std::string>& items) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::array), {}};
  push_pod<std::uint32_t>(kv.value_bytes, static_cast<std::uint32_t>(MetadataType::string));
  push_pod<std::uint64_t>(kv.value_bytes, static_cast<std::uint64_t>(items.size()));
  for (const auto& s : items) push_str(kv.value_bytes, s);
  return kv;
}

std::vector<std::byte> encode_f32(const std::vector<float>& vals) {
  std::vector<std::byte> out(vals.size() * sizeof(float));
  std::memcpy(out.data(), vals.data(), out.size());
  return out;
}

std::vector<std::byte> encode_f16(const std::vector<float>& vals) {
  std::vector<std::byte> out(vals.size() * 2u);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const std::uint16_t h = fp32_to_fp16(vals[i]);
    std::memcpy(out.data() + i * 2u, &h, 2u);
  }
  return out;
}

std::vector<std::byte> encode_bf16(const std::vector<float>& vals) {
  std::vector<std::byte> out(vals.size() * 2u);
  for (std::size_t i = 0; i < vals.size(); ++i) {
    const std::uint16_t h = fp32_to_bf16(vals[i]);
    std::memcpy(out.data() + i * 2u, &h, 2u);
  }
  return out;
}

std::vector<std::byte> encode_q8_0(const std::vector<float>& vals) {
  require(vals.size() % k_qk8_0 == 0u, "Q8_0 encode size must be multiple of 32");
  const std::size_t nb = vals.size() / k_qk8_0;
  std::vector<std::byte> out(nb * sizeof(BlockQ8_0));
  for (std::size_t b = 0; b < nb; ++b) {
    float amax = 0.0f;
    for (int i = 0; i < k_qk8_0; ++i) {
      amax = std::max(amax, std::fabs(vals[b * k_qk8_0 + static_cast<std::size_t>(i)]));
    }
    const float d = amax / 127.0f;
    const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
    BlockQ8_0 blk{};
    blk.d = fp32_to_fp16(d);
    for (int i = 0; i < k_qk8_0; ++i) {
      const long q = std::lround(vals[b * k_qk8_0 + static_cast<std::size_t>(i)] * inv_d);
      blk.qs[i] = static_cast<std::int8_t>(std::clamp<long>(q, -127L, 127L));
    }
    std::memcpy(out.data() + b * sizeof(BlockQ8_0), &blk, sizeof(BlockQ8_0));
  }
  return out;
}

std::vector<std::byte> encode_q4_k(const std::vector<float>& vals) {
  require(vals.size() % k_qk_k == 0u, "Q4_K encode size must be multiple of 256");
  const std::size_t nb = vals.size() / k_qk_k;
  std::vector<std::byte> out(nb * sizeof(BlockQ4K));
  for (std::size_t b = 0; b < nb; ++b) {
    const float* src = vals.data() + b * k_qk_k;
    float min_v = src[0];
    float max_v = src[0];
    for (int i = 1; i < k_qk_k; ++i) {
      min_v = std::min(min_v, src[i]);
      max_v = std::max(max_v, src[i]);
    }
    const float span = std::max(max_v - min_v, 1e-4f);
    const float dmin_val = std::max(-min_v, 0.0f);
    BlockQ4K blk{};
    blk.d = fp32_to_fp16(span / (15.0f * 16.0f));
    blk.dmin = fp32_to_fp16(dmin_val / 16.0f);
    std::uint8_t sc[8] = {16, 16, 16, 16, 16, 16, 16, 16};
    std::uint8_t mn[8] = {16, 16, 16, 16, 16, 16, 16, 16};
    pack_scales_mins_k4(sc, mn, blk.scales);

    const float eff_d = fp16_to_fp32(blk.d) * 16.0f;
    const float eff_m = fp16_to_fp32(blk.dmin) * 16.0f;
    const float inv_d = (eff_d > 0.0f) ? (1.0f / eff_d) : 0.0f;
    for (int g = 0; g < 4; ++g) {
      for (int l = 0; l < 32; ++l) {
        const long q_lo = std::lround((src[g * 64 + l] + eff_m) * inv_d);
        const long q_hi = std::lround((src[g * 64 + 32 + l] + eff_m) * inv_d);
        const std::uint8_t lo = static_cast<std::uint8_t>(std::clamp<long>(q_lo, 0L, 15L));
        const std::uint8_t hi = static_cast<std::uint8_t>(std::clamp<long>(q_hi, 0L, 15L));
        blk.qs[g * 32 + l] = static_cast<std::uint8_t>(lo | (hi << 4));
      }
    }
    std::memcpy(out.data() + b * sizeof(BlockQ4K), &blk, sizeof(BlockQ4K));
  }
  return out;
}

SynthTensor make_tensor(std::string name, std::vector<std::uint64_t> ggml_dims, TensorType type,
                        std::uint64_t& rng, float scale, float offset = 0.0f) {
  std::size_t n = 1;
  for (std::uint64_t d : ggml_dims) n *= static_cast<std::size_t>(d);
  std::vector<float> vals(n);
  for (std::size_t i = 0; i < n; ++i) vals[i] = offset + rand_sym(rng, scale);

  SynthTensor t;
  t.name = std::move(name);
  t.ggml_dims = std::move(ggml_dims);
  t.type = type;
  switch (type) {
    case TensorType::f32: t.payload = encode_f32(vals); break;
    case TensorType::f16: t.payload = encode_f16(vals); break;
    case TensorType::bf16: t.payload = encode_bf16(vals); break;
    case TensorType::q8_0: t.payload = encode_q8_0(vals); break;
    case TensorType::q4_k: t.payload = encode_q4_k(vals); break;
    default: throw std::runtime_error("unexpected synthetic tensor type");
  }
  return t;
}

std::vector<std::byte> build_gguf_v3(const std::vector<SynthKv>& kvs,
                                     const std::vector<SynthTensor>& tensors,
                                     std::size_t alignment = 32u) {
  std::vector<std::byte> buf;
  push_pod<std::uint32_t>(buf, k_gguf_magic);
  push_pod<std::uint32_t>(buf, k_gguf_version_v3);
  push_pod<std::uint64_t>(buf, static_cast<std::uint64_t>(tensors.size()));
  push_pod<std::uint64_t>(buf, static_cast<std::uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    push_str(buf, kv.key);
    push_pod<std::uint32_t>(buf, kv.vtype);
    buf.insert(buf.end(), kv.value_bytes.begin(), kv.value_bytes.end());
  }

  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    push_str(buf, t.name);
    push_pod<std::uint32_t>(buf, static_cast<std::uint32_t>(t.ggml_dims.size()));
    for (std::uint64_t d : t.ggml_dims) push_pod<std::uint64_t>(buf, d);
    push_pod<std::uint32_t>(buf, static_cast<std::uint32_t>(t.type));
    push_pod<std::uint64_t>(buf, offset);
    const std::uint64_t sz = static_cast<std::uint64_t>(t.payload.size());
    offset += ((sz + alignment - 1u) / alignment) * alignment;
  }

  align_buf(buf, alignment);
  for (const auto& t : tensors) {
    buf.insert(buf.end(), t.payload.begin(), t.payload.end());
    align_buf(buf, alignment);
  }
  return buf;
}

void write_bytes_file(const std::filesystem::path& path, const std::vector<std::byte>& bytes) {
  std::ofstream out(path, std::ios::binary);
  require(static_cast<bool>(out), "cannot open file for write: " + path.string());
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  out.close();
  require(static_cast<bool>(out), "failed writing file: " + path.string());
}

// Builds a synthetic mini drama-3-Q4_K_M.gguf matching the exact real qwen35moe schema & dtypes.
std::vector<std::byte> build_mini_main_gguf(std::string_view arch = "qwen35moe",
                                            std::uint64_t hidden_len = 256u,
                                            std::string_view omit_tensor = "") {
  std::uint64_t rng = 0x529A1001ULL;
  constexpr std::uint32_t k_blocks = 4u;  // 3 SSM (0..2) + 1 Full Attention (3)
  constexpr std::uint32_t k_experts = 4u;
  constexpr std::uint32_t k_used = 2u;
  constexpr std::uint64_t k_exp_ffn = 256u;
  constexpr std::uint64_t k_sh_ffn = 256u;
  constexpr std::uint32_t k_heads = 4u;
  constexpr std::uint32_t k_heads_kv = 2u;
  constexpr std::uint32_t k_key_len = 16u;
  constexpr std::uint32_t k_val_len = 16u;
  constexpr std::uint32_t k_rope_dim = 8u;
  constexpr std::uint32_t k_ssm_k = 4u;
  constexpr std::uint32_t k_ssm_state = 8u;
  constexpr std::uint32_t k_ssm_groups = 2u;
  constexpr std::uint32_t k_ssm_rank = 4u;
  constexpr std::uint32_t k_ssm_inner = 32u;  // 4 * 8
  constexpr std::uint64_t k_vocab = 64u;
  constexpr std::uint32_t k_eos = 62u;
  constexpr std::uint32_t k_pad = 60u;

  std::vector<std::string> vocab;
  vocab.reserve(static_cast<std::size_t>(k_vocab));
  vocab.push_back("hello");
  vocab.push_back(" ");
  vocab.push_back("world");
  vocab.push_back("drama");
  while (vocab.size() < static_cast<std::size_t>(k_vocab)) {
    vocab.push_back("tok_" + std::to_string(vocab.size()));
  }

  std::vector<SynthKv> kvs = {
      kv_str("general.architecture", arch),
      kv_u32("general.alignment", 32u),
      kv_u32("qwen35moe.block_count", k_blocks),
      kv_u32("qwen35moe.embedding_length", static_cast<std::uint32_t>(hidden_len)),
      kv_u32("qwen35moe.feed_forward_length", static_cast<std::uint32_t>(k_exp_ffn)),
      kv_u32("qwen35moe.expert_count", k_experts),
      kv_u32("qwen35moe.expert_used_count", k_used),
      kv_u32("qwen35moe.expert_feed_forward_length", static_cast<std::uint32_t>(k_exp_ffn)),
      kv_u32("qwen35moe.expert_shared_feed_forward_length", static_cast<std::uint32_t>(k_sh_ffn)),
      kv_u32("qwen35moe.full_attention_interval", 4u),
      kv_u32("qwen35moe.attention.head_count", k_heads),
      kv_u32("qwen35moe.attention.head_count_kv", k_heads_kv),
      kv_u32("qwen35moe.attention.key_length", k_key_len),
      kv_u32("qwen35moe.attention.value_length", k_val_len),
      kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f),
      kv_u32("qwen35moe.rope.dimension_count", k_rope_dim),
      kv_f32("qwen35moe.rope.freq_base", 10000000.0f),
      kv_u32("qwen35moe.ssm.conv_kernel", k_ssm_k),
      kv_u32("qwen35moe.ssm.state_size", k_ssm_state),
      kv_u32("qwen35moe.ssm.group_count", k_ssm_groups),
      kv_u32("qwen35moe.ssm.time_step_rank", k_ssm_rank),
      kv_u32("qwen35moe.ssm.inner_size", k_ssm_inner),
      kv_str("tokenizer.ggml.model", "gpt2"),
      kv_str("tokenizer.ggml.pre", "qwen35"),
      kv_u32("tokenizer.ggml.eos_token_id", k_eos),
      kv_u32("tokenizer.ggml.padding_token_id", k_pad),
      kv_str_array("tokenizer.ggml.tokens", vocab),
  };

  std::vector<SynthTensor> ts;
  auto add = [&](SynthTensor t) {
    if (t.name != omit_tensor) ts.push_back(std::move(t));
  };

  add(make_tensor("token_embd.weight", {hidden_len, k_vocab}, TensorType::f16, rng, 0.35f));
  add(make_tensor("output_norm.weight", {hidden_len}, TensorType::f32, rng, 0.05f, 1.0f));
  add(make_tensor("output.weight", {hidden_len, k_vocab}, TensorType::q8_0, rng, 0.15f));

  const std::uint64_t qkv_ch = k_ssm_inner + 2u * k_ssm_groups * k_ssm_state;  // 64
  for (std::uint32_t i = 0; i < k_blocks; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    add(make_tensor(p + "attn_norm.weight", {hidden_len}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "post_attention_norm.weight", {hidden_len}, TensorType::f32, rng, 0.05f, 1.0f));

    if ((i + 1u) % 4u == 0u) {
      add(make_tensor(p + "attn_q.weight", {hidden_len, 2u * k_heads * k_key_len}, TensorType::q8_0,
                      rng, 0.12f));
      add(make_tensor(p + "attn_k.weight", {hidden_len, k_heads_kv * k_key_len}, TensorType::bf16,
                      rng, 0.12f));
      add(make_tensor(p + "attn_v.weight", {hidden_len, k_heads_kv * k_val_len}, TensorType::bf16,
                      rng, 0.12f));
      add(make_tensor(p + "attn_output.weight", {k_heads * k_val_len, hidden_len}, TensorType::q8_0,
                      rng, 0.12f));
      add(make_tensor(p + "attn_q_norm.weight", {k_key_len}, TensorType::f32, rng, 0.05f, 1.0f));
      add(make_tensor(p + "attn_k_norm.weight", {k_key_len}, TensorType::f32, rng, 0.05f, 1.0f));
    } else {
      add(make_tensor(p + "attn_qkv.weight", {hidden_len, qkv_ch}, TensorType::q8_0, rng, 0.12f));
      add(make_tensor(p + "attn_gate.weight", {hidden_len, k_ssm_inner}, TensorType::bf16, rng, 0.12f));
      add(make_tensor(p + "ssm_a", {k_ssm_rank}, TensorType::f32, rng, 0.1f, 0.0f));
      add(make_tensor(p + "ssm_alpha.weight", {hidden_len, k_ssm_rank}, TensorType::f32, rng, 0.1f));
      add(make_tensor(p + "ssm_beta.weight", {hidden_len, k_ssm_rank}, TensorType::f32, rng, 0.1f));
      add(make_tensor(p + "ssm_conv1d.weight", {k_ssm_k, qkv_ch}, TensorType::f32, rng, 0.2f));
      add(make_tensor(p + "ssm_dt.bias", {k_ssm_rank}, TensorType::f32, rng, 0.1f));
      add(make_tensor(p + "ssm_norm.weight", {k_ssm_state}, TensorType::f32, rng, 0.05f, 1.0f));
      add(make_tensor(p + "ssm_out.weight", {k_ssm_inner, hidden_len}, TensorType::q8_0, rng, 0.12f));
    }

    add(make_tensor(p + "ffn_gate_inp.weight", {hidden_len, k_experts}, TensorType::f32, rng, 0.2f));
    add(make_tensor(p + "ffn_gate_exps.weight", {hidden_len, k_exp_ffn, k_experts}, TensorType::q4_k,
                    rng, 0.12f));
    add(make_tensor(p + "ffn_up_exps.weight", {hidden_len, k_exp_ffn, k_experts}, TensorType::q4_k,
                    rng, 0.12f));
    add(make_tensor(p + "ffn_down_exps.weight", {k_exp_ffn, hidden_len, k_experts}, TensorType::q4_k,
                    rng, 0.12f));
    add(make_tensor(p + "ffn_gate_shexp.weight", {hidden_len, k_sh_ffn}, TensorType::q8_0, rng, 0.12f));
    add(make_tensor(p + "ffn_up_shexp.weight", {hidden_len, k_sh_ffn}, TensorType::q8_0, rng, 0.12f));
    add(make_tensor(p + "ffn_down_shexp.weight", {k_sh_ffn, hidden_len}, TensorType::q8_0, rng, 0.12f));
    add(make_tensor(p + "ffn_gate_inp_shexp.weight", {hidden_len}, TensorType::f32, rng, 0.15f));
  }

  return build_gguf_v3(kvs, ts);
}

// Builds a synthetic mini mmproj-drama-3-BF16.gguf matching the exact real drama3_gen schema.
std::vector<std::byte> build_mini_mmproj_gguf(std::string_view proj_type = "drama3_gen",
                                              std::uint64_t code_hidden = 256u,
                                              std::string_view omit_tensor = "") {
  std::uint64_t rng = 0x529B2002ULL;
  constexpr std::uint64_t k_num_cb = 10u;
  constexpr std::uint64_t k_num_res = 9u;
  constexpr std::uint64_t k_code_vocab = 64u;
  constexpr std::uint64_t k_rest_vocab = 32u;
  constexpr std::uint64_t k_code_blocks = 2u;
  constexpr std::uint64_t k_code_q = 64u;
  constexpr std::uint64_t k_code_kv = 32u;
  constexpr std::uint64_t k_code_hd = 16u;
  constexpr std::uint64_t k_code_ffn = 64u;

  constexpr std::uint64_t k_latent = 16u;
  constexpr std::uint64_t k_tfm_blocks = 2u;
  constexpr std::uint64_t k_tfm_q = 16u;
  constexpr std::uint64_t k_tfm_kv = 8u;
  constexpr std::uint64_t k_tfm_ffn = 32u;
  constexpr std::uint64_t k_up_blocks = 2u;
  constexpr std::uint64_t k_dac_dec = 32u;  // 32 -> 16 -> 8 -> 4 -> 2 -> 1

  std::vector<SynthKv> kvs = {
      kv_str("clip.gen.audio.projector_type", proj_type),
      kv_u32("general.alignment", 32u),
      kv_u32("clip.gen.audio.sample_rate", 44100u),
      kv_u32("clip.gen.audio.code.block_count", static_cast<std::uint32_t>(k_code_blocks)),
      kv_u32("clip.gen.audio.wav.tfm.head_dim", 8u),
  };

  std::vector<SynthTensor> ts;
  auto add = [&](SynthTensor t) {
    if (t.name != omit_tensor) ts.push_back(std::move(t));
  };

  // Codebook-MTP (a.gen.code.*)
  add(make_tensor("a.gen.code.embd.weight", {code_hidden, k_code_vocab, k_num_cb}, TensorType::bf16,
                  rng, 0.3f));
  add(make_tensor("a.gen.code.out_embd.weight", {code_hidden, k_code_vocab}, TensorType::bf16, rng,
                  0.3f));
  add(make_tensor("a.gen.code.head.weight", {code_hidden, k_code_vocab, k_num_res}, TensorType::bf16,
                  rng, 0.3f));

  for (std::uint64_t b = 0; b < k_code_blocks; ++b) {
    const std::string p = "a.gen.code.blk." + std::to_string(b) + ".";
    add(make_tensor(p + "embd.weight", {code_hidden, k_code_vocab}, TensorType::bf16, rng, 0.25f));
    add(make_tensor(p + "eh_proj.weight", {2u * code_hidden, code_hidden}, TensorType::bf16, rng,
                    0.12f));
    add(make_tensor(p + "enorm.weight", {code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "hnorm.weight", {code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "out_norm.weight", {code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "ln1.weight", {code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "ln2.weight", {code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "attn_q.weight", {code_hidden, k_code_q}, TensorType::bf16, rng, 0.15f));
    add(make_tensor(p + "attn_k.weight", {code_hidden, k_code_kv}, TensorType::bf16, rng, 0.15f));
    add(make_tensor(p + "attn_v.weight", {code_hidden, k_code_kv}, TensorType::bf16, rng, 0.15f));
    add(make_tensor(p + "attn_out.weight", {k_code_q, code_hidden}, TensorType::bf16, rng, 0.15f));
    add(make_tensor(p + "attn_gate.weight", {code_hidden, k_code_q}, TensorType::bf16, rng, 0.15f));
    add(make_tensor(p + "attn_q_norm.weight", {k_code_hd}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "attn_k_norm.weight", {k_code_hd}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "ffn_gate.weight", {code_hidden, k_code_ffn}, TensorType::bf16, rng, 0.15f));
    add(make_tensor(p + "ffn_up.weight", {code_hidden, k_code_ffn}, TensorType::bf16, rng, 0.15f));
    add(make_tensor(p + "ffn_down.weight", {k_code_ffn, code_hidden}, TensorType::bf16, rng, 0.15f));
  }

  // Quantizer codebooks (a.gen.wav.quant.*)
  add(make_tensor("a.gen.wav.quant.first.codebook.weight", {k_latent, k_code_vocab},
                  TensorType::bf16, rng, 0.45f));
  add(make_tensor("a.gen.wav.quant.rest.codebook.weight", {k_latent, k_rest_vocab, k_num_res},
                  TensorType::bf16, rng, 0.35f));

  // Pre-DAC Transformer (a.gen.wav.tfm.*)
  for (std::uint64_t b = 0; b < k_tfm_blocks; ++b) {
    const std::string p = "a.gen.wav.tfm.blk." + std::to_string(b) + ".";
    add(make_tensor(p + "ln1.weight", {k_latent}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "ls1.weight", {k_latent}, TensorType::f32, rng, 0.05f, 0.5f));
    add(make_tensor(p + "attn_q.weight", {k_latent, k_tfm_q}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "attn_k.weight", {k_latent, k_tfm_kv}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "attn_v.weight", {k_latent, k_tfm_kv}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "attn_out.weight", {k_tfm_q, k_latent}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "ln2.weight", {k_latent}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "ls2.weight", {k_latent}, TensorType::f32, rng, 0.05f, 0.5f));
    add(make_tensor(p + "ffn_gate.weight", {k_latent, k_tfm_ffn}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "ffn_up.weight", {k_latent, k_tfm_ffn}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "ffn_down.weight", {k_tfm_ffn, k_latent}, TensorType::bf16, rng, 0.2f));
  }
  add(make_tensor("a.gen.wav.tfm.output_norm.weight", {k_latent}, TensorType::f32, rng, 0.05f, 1.0f));

  // 2-stage ConvNeXt Upsampler (a.gen.wav.up.blk.0..1.*)
  for (std::uint64_t u = 0; u < k_up_blocks; ++u) {
    const std::string p = "a.gen.wav.up.blk." + std::to_string(u) + ".";
    // ConvTranspose1d [in=16, out=16, K=2] -> ggml [2, 16, 16]
    add(make_tensor(p + "conv.weight", {2u, k_latent, k_latent}, TensorType::bf16, rng, 0.25f));
    add(make_tensor(p + "conv.bias", {k_latent}, TensorType::f32, rng, 0.05f));
    add(make_tensor(p + "dwconv.weight", {3u, 1u, k_latent}, TensorType::bf16, rng, 0.25f));
    add(make_tensor(p + "dwconv.bias", {k_latent}, TensorType::f32, rng, 0.05f));
    add(make_tensor(p + "norm.weight", {k_latent}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "norm.bias", {k_latent}, TensorType::f32, rng, 0.02f));
    add(make_tensor(p + "pw1.weight", {k_latent, k_latent * 2u}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "pw1.bias", {k_latent * 2u}, TensorType::f32, rng, 0.02f));
    add(make_tensor(p + "pw2.weight", {k_latent * 2u, k_latent}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "pw2.bias", {k_latent}, TensorType::f32, rng, 0.02f));
    add(make_tensor(p + "gamma", {k_latent}, TensorType::f32, rng, 0.05f, 0.5f));
  }

  // 4-stage SnakeBeta/ConvT DAC Decoder (a.gen.wav.dac.*)
  // entry Conv1d [out=32, in=16, K=7] -> ggml [7, 16, 32]
  add(make_tensor("a.gen.wav.dac.entry.weight", {7u, k_latent, k_dac_dec}, TensorType::bf16, rng, 0.2f));
  add(make_tensor("a.gen.wav.dac.entry.bias", {k_dac_dec}, TensorType::f32, rng, 0.05f));

  const std::uint64_t up_kernels[4] = {16u, 16u, 8u, 4u};  // strides {8, 8, 4, 2} -> hop 512
  std::uint64_t cur_ch = k_dac_dec;
  for (int b = 0; b < 4; ++b) {
    const std::uint64_t next_ch = cur_ch / 2u;
    const std::string p = "a.gen.wav.dac.blk." + std::to_string(b) + ".";
    add(make_tensor(p + "snake.alpha", {cur_ch}, TensorType::f32, rng, 0.2f, 0.0f));
    add(make_tensor(p + "snake.beta", {cur_ch}, TensorType::f32, rng, 0.2f, 0.0f));
    // ConvTranspose1d [in=cur_ch, out=next_ch, K] -> ggml [K, next_ch, cur_ch]
    add(make_tensor(p + "conv.weight", {up_kernels[b], next_ch, cur_ch}, TensorType::bf16, rng, 0.2f));
    add(make_tensor(p + "conv.bias", {next_ch}, TensorType::f32, rng, 0.05f));

    for (int r = 0; r < 3; ++r) {
      const std::string rp = p + "res." + std::to_string(r) + ".";
      add(make_tensor(rp + "act1.alpha", {next_ch}, TensorType::f32, rng, 0.2f, 0.0f));
      add(make_tensor(rp + "act1.beta", {next_ch}, TensorType::f32, rng, 0.2f, 0.0f));
      add(make_tensor(rp + "conv1.weight", {7u, next_ch, next_ch}, TensorType::bf16, rng, 0.15f));
      add(make_tensor(rp + "conv1.bias", {next_ch}, TensorType::f32, rng, 0.02f));
      add(make_tensor(rp + "act2.alpha", {next_ch}, TensorType::f32, rng, 0.2f, 0.0f));
      add(make_tensor(rp + "act2.beta", {next_ch}, TensorType::f32, rng, 0.2f, 0.0f));
      add(make_tensor(rp + "conv2.weight", {1u, next_ch, next_ch}, TensorType::bf16, rng, 0.15f));
      add(make_tensor(rp + "conv2.bias", {next_ch}, TensorType::f32, rng, 0.02f));
    }
    cur_ch = next_ch;
  }

  add(make_tensor("a.gen.wav.dac.post_snake.alpha", {cur_ch}, TensorType::f32, rng, 0.2f, 0.0f));
  add(make_tensor("a.gen.wav.dac.post_snake.beta", {cur_ch}, TensorType::f32, rng, 0.2f, 0.0f));
  add(make_tensor("a.gen.wav.dac.post_conv.weight", {7u, cur_ch, 1u}, TensorType::bf16, rng, 0.35f));
  add(make_tensor("a.gen.wav.dac.post_conv.bias", {1u}, TensorType::f32, rng, 0.05f));

  return build_gguf_v3(kvs, ts);
}

void test_q8_0_bf16_f16_q4k_matvec_oracles() {
  std::uint64_t rng = 0x5290FACEULL;
  constexpr int k_rows = 7;
  constexpr int k_cols = 256;
  std::vector<float> w_f32(static_cast<std::size_t>(k_rows * k_cols));
  std::vector<float> x(static_cast<std::size_t>(k_cols));
  for (float& v : w_f32) v = rand_sym(rng, 1.25f);
  for (float& v : x) v = rand_sym(rng, 1.0f);

  const TensorType types[] = {TensorType::f32, TensorType::f16, TensorType::bf16, TensorType::q8_0,
                              TensorType::q4_k};
  for (TensorType tp : types) {
    std::vector<std::byte> encoded;
    if (tp == TensorType::f32) encoded = encode_f32(w_f32);
    else if (tp == TensorType::f16) encoded = encode_f16(w_f32);
    else if (tp == TensorType::bf16) encoded = encode_bf16(w_f32);
    else if (tp == TensorType::q8_0) encoded = encode_q8_0(w_f32);
    else encoded = encode_q4_k(w_f32);

    std::vector<float> deq(w_f32.size());
    dequant_to_fp32(tp, encoded.data(), deq.size(), deq.data());

    std::vector<float> y_got(static_cast<std::size_t>(k_rows), 0.0f);
    matvec_tensor_fp32(tp, encoded.data(), x.data(), y_got.data(), k_rows, k_cols);

    for (int r = 0; r < k_rows; ++r) {
      double ref = 0.0;
      for (int c = 0; c < k_cols; ++c) {
        ref += static_cast<double>(deq[std::size_t(r) * k_cols + static_cast<std::size_t>(c)]) *
               static_cast<double>(x[static_cast<std::size_t>(c)]);
      }
      require(std::fabs(static_cast<double>(y_got[static_cast<std::size_t>(r)]) - ref) < 1e-4,
              "matvec_tensor_fp32 oracle mismatch for " + std::string(tensor_type_name(tp)));
    }
  }

  // Verify Q8_0 fp16 helper matches fp32->fp16 roundtrip.
  const std::vector<std::byte> q8_bytes = encode_q8_0(w_f32);
  std::vector<float> q8_f32(w_f32.size());
  std::vector<std::uint16_t> q8_f16(w_f32.size());
  dequant_q8_0_to_fp32(reinterpret_cast<const BlockQ8_0*>(q8_bytes.data()), w_f32.size() / k_qk8_0,
                       q8_f32.data());
  dequant_q8_0_to_fp16(reinterpret_cast<const BlockQ8_0*>(q8_bytes.data()), w_f32.size() / k_qk8_0,
                       q8_f16.data());
  for (std::size_t i = 0; i < w_f32.size(); ++i) {
    require(q8_f16[i] == fp32_to_fp16(q8_f32[i]), "Q8_0 fp16 dequant mismatch");
  }
}

void test_inspect_fail_closed_and_json() {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_e2e_main.gguf";
  const auto mmproj_p = tmp_dir / "tela_test_drama3_e2e_mmproj.gguf";
  const auto bad_p = tmp_dir / "tela_test_drama3_e2e_bad.gguf";

  write_bytes_file(main_p, build_mini_main_gguf());
  write_bytes_file(mmproj_p, build_mini_mmproj_gguf());

  {
    const Drama3CheckpointAudit audit = Drama3Engine::inspect_checkpoints(main_p, mmproj_p);
    require(audit.valid, "valid synthetic checkpoints must pass inspect_checkpoints");
    require(audit.main_config.architecture == "qwen35moe", "main architecture mismatch");
    require(audit.main_ssm_blocks == 3 && audit.main_full_attn_blocks == 1,
            "hybrid SSM/Full-Attn block split mismatch");
    require(audit.mmproj_config.projector_type == "drama3_gen", "mmproj projector_type mismatch");
    require(audit.mmproj_config.num_codebooks == 10, "mmproj num_codebooks mismatch");
    require(audit.mmproj_config.wav_dac_block_count == 4, "mmproj wav_dac_block_count mismatch");
    require(audit.main_dtype_counts.count("Q4_K") > 0u &&
                audit.main_dtype_counts.count("Q8_0") > 0u &&
                audit.main_dtype_counts.count("F16") > 0u &&
                audit.main_dtype_counts.count("BF16") > 0u &&
                audit.main_dtype_counts.count("F32") > 0u,
            "main checkpoint must exercise all 5 real dtypes (F32, F16, BF16, Q8_0, Q4_K)");

    const std::string json = audit_to_json(audit);
    require(json.find("\"valid\": true") != std::string::npos, "audit JSON missing valid=true");
    require(json.find("\"qwen35moe\"") != std::string::npos, "audit JSON missing qwen35moe");
    require(json.find("\"drama3_gen\"") != std::string::npos, "audit JSON missing drama3_gen");
    require(json.find("voice cloning disabled") != std::string::npos,
            "audit JSON missing license policy");
  }

  // Fail-closed: wrong architecture
  write_bytes_file(bad_p, build_mini_main_gguf("llama"));
  require_throws([&] { (void)Drama3Engine::inspect_checkpoints(bad_p, mmproj_p); },
                 "wrong general.architecture");

  // Fail-closed: missing required SSM tensor
  write_bytes_file(bad_p, build_mini_main_gguf("qwen35moe", 256u, "blk.0.ssm_out.weight"));
  require_throws([&] { (void)Drama3Engine::inspect_checkpoints(bad_p, mmproj_p); },
                 "missing blk.0.ssm_out.weight");

  // Fail-closed: wrong mmproj projector_type
  write_bytes_file(bad_p, build_mini_mmproj_gguf("other_proj"));
  require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                 "wrong clip.gen.audio.projector_type");

  // Fail-closed: missing DAC post_conv tensor
  write_bytes_file(bad_p, build_mini_mmproj_gguf("drama3_gen", 256u, "a.gen.wav.dac.post_conv.weight"));
  require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                 "missing a.gen.wav.dac.post_conv.weight");

  // Fail-closed: main.embedding_length != mmproj.code_hidden_size
  write_bytes_file(bad_p, build_mini_mmproj_gguf("drama3_gen", 128u));
  require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                 "cross-checkpoint hidden_size mismatch");

  // Windows-safe cleanup: all mmap views already closed at scope exit.
  std::filesystem::remove(bad_p);
  std::filesystem::remove(mmproj_p);
  std::filesystem::remove(main_p);
}

void test_e2e_synthesize_wav_and_windows_safe_cleanup() {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_synth_main.gguf";
  const auto mmproj_p = tmp_dir / "tela_test_drama3_synth_mmproj.gguf";
  const auto wav1_p = tmp_dir / "tela_test_drama3_synth_out1.wav";
  const auto wav2_p = tmp_dir / "tela_test_drama3_synth_out2.wav";

  write_bytes_file(main_p, build_mini_main_gguf());
  write_bytes_file(mmproj_p, build_mini_mmproj_gguf());

  std::vector<char> wav1_bytes;
  std::vector<char> wav2_bytes;

  {
    Drama3Engine engine(main_p, mmproj_p);
    require(engine.is_loaded(), "engine must be loaded");

    Drama3SynthOptions opts;
    opts.seed = 529;
    opts.max_frames = 3;
    opts.temperature = 0.75f;
    opts.top_p = 0.9f;
    opts.top_k = 16;

    // Empty prompt must fail closed.
    require_throws([&] { (void)engine.synthesize_wav("", wav1_p, opts); }, "empty prompt");

    const Drama3SynthResult r1 = engine.synthesize_wav("hello drama world", wav1_p, opts);
    require(r1.sample_rate_hz == 44100, "expected 44.1 kHz sample rate");
    require(r1.channels == 1, "expected mono WAV output");
    require(r1.frames_generated == 3, "expected 3 acoustic frames");
    // 2x ConvNeXt upsample (2*2=4) * 4-stage DAC (8*8*4*2=512) => 2048 samples/frame => 6144 samples.
    require(r1.pcm_samples == 3u * 4u * 512u,
            "expected exact 3 * 2048 = 6144 PCM samples, got " + std::to_string(r1.pcm_samples));
    require(std::isfinite(r1.rms_level) && r1.rms_level > 1e-4,
            "synthesized WAV must be non-silent");

    // Deterministic replay with same seed & prompt must produce byte-identical WAV.
    const Drama3SynthResult r2 = engine.synthesize_wav("hello drama world", wav2_p, opts);
    require(r2.pcm_samples == r1.pcm_samples, "replay sample count mismatch");

    // Verify RIFF/WAVE PCM16 header and close ifstream BEFORE remove() (Windows-safe).
    auto read_all_and_close = [](const std::filesystem::path& p) {
      std::ifstream in(p, std::ios::binary);
      require(static_cast<bool>(in), "cannot open WAV for verification: " + p.string());
      std::vector<char> data((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
      in.close();
      return data;
    };
    wav1_bytes = read_all_and_close(wav1_p);
    wav2_bytes = read_all_and_close(wav2_p);
  }  // Drama3Engine destroyed here: unmaps main_p and mmproj_p before Windows file removal!

  require(wav1_bytes.size() == 44u + 6144u * 2u, "WAV byte length mismatch");
  require(std::memcmp(wav1_bytes.data(), "RIFF", 4) == 0 &&
              std::memcmp(wav1_bytes.data() + 8, "WAVE", 4) == 0 &&
              std::memcmp(wav1_bytes.data() + 12, "fmt ", 4) == 0 &&
              std::memcmp(wav1_bytes.data() + 36, "data", 4) == 0,
          "invalid RIFF/WAVE header");

  std::uint16_t audio_fmt = 0;
  std::uint16_t num_ch = 0;
  std::uint32_t sample_rate = 0;
  std::uint16_t bits_per_sample = 0;
  std::memcpy(&audio_fmt, wav1_bytes.data() + 20, 2);
  std::memcpy(&num_ch, wav1_bytes.data() + 22, 2);
  std::memcpy(&sample_rate, wav1_bytes.data() + 24, 4);
  std::memcpy(&bits_per_sample, wav1_bytes.data() + 34, 2);
  require(audio_fmt == 1u && num_ch == 1u && sample_rate == 44100u && bits_per_sample == 16u,
          "WAV format must be PCM16 mono 44100 Hz");
  require(wav1_bytes == wav2_bytes, "deterministic synthesis WAV mismatch on identical seed");

  // Windows-safe temp file cleanup: all handles and mmaps closed prior to remove().
  require(std::filesystem::remove(wav1_p), "failed to remove temp wav1");
  require(std::filesystem::remove(wav2_p), "failed to remove temp wav2");
  require(std::filesystem::remove(mmproj_p), "failed to remove temp mmproj");
  require(std::filesystem::remove(main_p), "failed to remove temp main");
}

}  // namespace

int main() {
  try {
    test_q8_0_bf16_f16_q4k_matvec_oracles();
    test_inspect_fail_closed_and_json();
    test_e2e_synthesize_wav_and_windows_safe_cleanup();
    std::printf("test_drama3_e2e_gguf: ALL 3 SUITES PASSED\n");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "test_drama3_e2e_gguf FAILED: %s\n", ex.what());
    return 1;
  }
}
