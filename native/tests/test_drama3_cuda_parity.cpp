#include "models/drama3/drama3_cuda_backend.h"
#include "models/drama3/drama3_e2e.h"
#include "models/drama3/drama3_gguf_loader.h"
#include "models/drama3/fish_dac.h"
#include "models/drama3/gguf_q4km.h"

#include <algorithm>
#include <array>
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

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  require(a.size() == b.size(), "vector size mismatch in max_abs_diff");
  float err = 0.0f;
  for (std::size_t i = 0; i < a.size(); ++i) {
    require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite value in parity comparison");
    err = std::max(err, std::fabs(a[i] - b[i]));
  }
  return err;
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
  require(vals.size() % k_qk8_0 == 0u, "Q8_0 size must be multiple of 32");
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
  require(vals.size() % k_qk_k == 0u, "Q4_K size must be multiple of 256");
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
    std::uint8_t sc[8] = {16, 14, 18, 12, 20, 15, 17, 13};
    std::uint8_t mn[8] = {16, 12, 14, 18, 15, 19, 13, 17};
    pack_scales_mins_k4(sc, mn, blk.scales);
    for (int g = 0; g < 4; ++g) {
      std::uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
      unpack_scale_min_k4(g * 2 + 0, blk.scales, sc1, m1);
      unpack_scale_min_k4(g * 2 + 1, blk.scales, sc2, m2);
      const float d1 = fp16_to_fp32(blk.d) * static_cast<float>(sc1);
      const float dm1 = fp16_to_fp32(blk.dmin) * static_cast<float>(m1);
      const float d2 = fp16_to_fp32(blk.d) * static_cast<float>(sc2);
      const float dm2 = fp16_to_fp32(blk.dmin) * static_cast<float>(m2);
      for (int l = 0; l < 32; ++l) {
        const long q_lo = d1 > 0.0f ? std::lround((src[g * 64 + l] + dm1) / d1) : 0L;
        const long q_hi = d2 > 0.0f ? std::lround((src[g * 64 + 32 + l] + dm2) / d2) : 0L;
        const std::uint8_t lo = static_cast<std::uint8_t>(std::clamp<long>(q_lo, 0L, 15L));
        const std::uint8_t hi = static_cast<std::uint8_t>(std::clamp<long>(q_hi, 0L, 15L));
        blk.qs[g * 32 + l] = static_cast<std::uint8_t>(lo | (hi << 4));
      }
    }
    std::memcpy(out.data() + b * sizeof(BlockQ4K), &blk, sizeof(BlockQ4K));
  }
  return out;
}

std::vector<std::byte> encode_q5_k_synthetic(std::size_t numel, std::uint64_t& rng) {
  require(numel % k_qk_k == 0u, "Q5_K size must be multiple of 256");
  const std::size_t nb = numel / k_qk_k;
  std::vector<std::byte> out(nb * sizeof(BlockQ5K));
  for (std::size_t b = 0; b < nb; ++b) {
    BlockQ5K blk{};
    blk.d = fp32_to_fp16(0.015f);
    blk.dmin = fp32_to_fp16(0.008f);
    std::uint8_t sc[8];
    std::uint8_t mn[8];
    for (int i = 0; i < 8; ++i) {
      sc[i] = static_cast<std::uint8_t>(1 + (splitmix64(rng) % 31u));
      mn[i] = static_cast<std::uint8_t>(splitmix64(rng) % 25u);
    }
    pack_scales_mins_k4(sc, mn, blk.scales);
    for (int i = 0; i < k_qk_k / 8; ++i) {
      blk.qh[i] = static_cast<std::uint8_t>(splitmix64(rng) & 0xFFu);
    }
    for (int i = 0; i < k_qk_k / 2; ++i) {
      blk.qs[i] = static_cast<std::uint8_t>(splitmix64(rng) & 0xFFu);
    }
    std::memcpy(out.data() + b * sizeof(BlockQ5K), &blk, sizeof(BlockQ5K));
  }
  return out;
}

std::vector<std::byte> encode_q6_k_synthetic(std::size_t numel, std::uint64_t& rng) {
  require(numel % k_qk_k == 0u, "Q6_K size must be multiple of 256");
  const std::size_t nb = numel / k_qk_k;
  std::vector<std::byte> out(nb * sizeof(BlockQ6K));
  for (std::size_t b = 0; b < nb; ++b) {
    BlockQ6K blk{};
    blk.d = fp32_to_fp16(0.012f);
    for (int i = 0; i < k_q6_k_scales_count; ++i) {
      blk.scales[i] = static_cast<std::int8_t>(static_cast<int>(splitmix64(rng) % 31u) - 15);
    }
    for (int i = 0; i < k_q6_k_ql_bytes; ++i) {
      blk.ql[i] = static_cast<std::uint8_t>(splitmix64(rng) & 0xFFu);
    }
    for (int i = 0; i < k_q6_k_qh_bytes; ++i) {
      blk.qh[i] = static_cast<std::uint8_t>(splitmix64(rng) & 0xFFu);
    }
    std::memcpy(out.data() + b * sizeof(BlockQ6K), &blk, sizeof(BlockQ6K));
  }
  return out;
}

// ---- Minimal GGUF v3 builder for CUDA LRU cache & E2E parity tests ----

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

struct SynthKv {
  std::string key;
  std::uint32_t vtype = 0;
  std::vector<std::byte> value_bytes;
};

struct SynthTensor {
  std::string name;
  std::vector<std::uint64_t> ggml_dims;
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

std::string utf8_cp(std::uint32_t cp) {
  std::string out;
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return out;
}

SynthTensor make_synth_tensor(std::string name, std::vector<std::uint64_t> dims, TensorType type,
                              std::uint64_t& rng, float scale, float offset = 0.0f) {
  std::size_t n = 1;
  for (std::uint64_t d : dims) n *= static_cast<std::size_t>(d);
  std::vector<float> vals(n);
  for (std::size_t i = 0; i < n; ++i) vals[i] = offset + rand_sym(rng, scale);

  SynthTensor t;
  t.name = std::move(name);
  t.ggml_dims = std::move(dims);
  t.type = type;
  switch (type) {
    case TensorType::f32: t.payload = encode_f32(vals); break;
    case TensorType::f16: t.payload = encode_f16(vals); break;
    case TensorType::bf16: t.payload = encode_bf16(vals); break;
    case TensorType::q8_0: t.payload = encode_q8_0(vals); break;
    case TensorType::q4_k: t.payload = encode_q4_k(vals); break;
    case TensorType::q5_k: t.payload = encode_q5_k_synthetic(n, rng); break;
    case TensorType::q6_k: t.payload = encode_q6_k_synthetic(n, rng); break;
  }
  return t;
}

std::vector<std::byte> build_gguf_v3(const std::vector<SynthKv>& kvs,
                                     const std::vector<SynthTensor>& tensors) {
  constexpr std::size_t k_align = 32u;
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
    offset += ((sz + k_align - 1u) / k_align) * k_align;
  }
  align_buf(buf, k_align);
  for (const auto& t : tensors) {
    buf.insert(buf.end(), t.payload.begin(), t.payload.end());
    align_buf(buf, k_align);
  }
  return buf;
}

std::pair<std::vector<std::byte>, std::vector<std::byte>> build_parity_checkpoint_pair() {
  std::uint64_t rng = 0x531C0DA1ULL;
  constexpr std::uint32_t k_blocks = 2u;   // 1 SSM (0) + 1 Full Attention (1)
  constexpr std::uint32_t k_experts = 8u;  // 8 experts/layer to test LRU evictions with 4 slots
  constexpr std::uint32_t k_used = 2u;
  constexpr std::uint64_t k_h = 256u;
  constexpr std::uint64_t k_exp_ffn = 256u;
  constexpr std::uint64_t k_sh_ffn = 256u;
  constexpr std::uint32_t k_heads = 4u;
  constexpr std::uint32_t k_heads_kv = 2u;
  constexpr std::uint32_t k_kd = 16u;
  constexpr std::uint32_t k_vd = 16u;
  constexpr std::uint32_t k_rope = 8u;
  constexpr std::uint32_t k_ssm_k = 4u;
  constexpr std::uint32_t k_ssm_state = 8u;
  constexpr std::uint32_t k_ssm_groups = 2u;
  constexpr std::uint32_t k_ssm_rank = 4u;
  constexpr std::uint64_t k_ssm_inner = 32u;
  constexpr std::uint64_t k_qkv_ch = k_ssm_inner + 2u * k_ssm_groups * k_ssm_state;

  std::array<bool, 256> direct{};
  for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
  for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
  for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;
  std::vector<std::string> tokens;
  std::uint32_t next_cp = 256u;
  for (int b = 0; b < 256; ++b) {
    tokens.push_back(direct[static_cast<std::size_t>(b)] ? utf8_cp(static_cast<std::uint32_t>(b))
                                                         : utf8_cp(next_cp++));
  }
  const std::uint32_t pad_id = static_cast<std::uint32_t>(tokens.size());
  tokens.push_back("<|endoftext|>");
  tokens.push_back("<|im_start|>");
  const std::uint32_t eos_id = static_cast<std::uint32_t>(tokens.size());
  tokens.push_back("<|im_end|>");
  tokens.push_back("<|speaker:0|>");
  tokens.push_back("<|voice|>");
  const std::uint32_t sem_begin = static_cast<std::uint32_t>(tokens.size());
  constexpr int k_sem_count = 32;
  for (int i = 0; i < k_sem_count; ++i) {
    tokens.push_back("<|semantic:" + std::to_string(i) + "|>");
  }
  const std::uint64_t vocab = tokens.size();

  std::vector<SynthKv> main_kvs = {
      kv_str("general.architecture", "qwen35moe"),
      kv_u32("qwen35moe.block_count", k_blocks),
      kv_u32("qwen35moe.embedding_length", static_cast<std::uint32_t>(k_h)),
      kv_u32("qwen35moe.feed_forward_length", static_cast<std::uint32_t>(k_sh_ffn)),
      kv_u32("qwen35moe.expert_count", k_experts),
      kv_u32("qwen35moe.expert_used_count", k_used),
      kv_u32("qwen35moe.expert_feed_forward_length", static_cast<std::uint32_t>(k_exp_ffn)),
      kv_u32("qwen35moe.expert_shared_feed_forward_length", static_cast<std::uint32_t>(k_sh_ffn)),
      kv_u32("qwen35moe.full_attention_interval", 2u),
      kv_u32("qwen35moe.attention.head_count", k_heads),
      kv_u32("qwen35moe.attention.head_count_kv", k_heads_kv),
      kv_u32("qwen35moe.attention.key_length", k_kd),
      kv_u32("qwen35moe.attention.value_length", k_vd),
      kv_u32("qwen35moe.rope.dimension_count", k_rope),
      kv_f32("qwen35moe.rope.freq_base", 10000000.0f),
      kv_f32("qwen35moe.attention.layer_norm_rms_epsilon", 1e-6f),
      kv_u32("qwen35moe.ssm.conv_kernel", k_ssm_k),
      kv_u32("qwen35moe.ssm.state_size", k_ssm_state),
      kv_u32("qwen35moe.ssm.group_count", k_ssm_groups),
      kv_u32("qwen35moe.ssm.time_step_rank", k_ssm_rank),
      kv_u32("qwen35moe.ssm.inner_size", static_cast<std::uint32_t>(k_ssm_inner)),
      kv_str("tokenizer.ggml.model", "gpt2"),
      kv_str("tokenizer.ggml.pre", "qwen35"),
      kv_u32("tokenizer.ggml.eos_token_id", eos_id),
      kv_u32("tokenizer.ggml.padding_token_id", pad_id),
      kv_str_array("tokenizer.ggml.tokens", tokens),
      kv_str_array("tokenizer.ggml.merges", std::vector<std::string>{}),
  };

  std::vector<SynthTensor> main_ts;
  main_ts.push_back(make_synth_tensor("token_embd.weight", {k_h, vocab}, TensorType::q4_k, rng, 0.25f));
  main_ts.push_back(make_synth_tensor("output_norm.weight", {k_h}, TensorType::f32, rng, 0.05f, 1.0f));
  main_ts.push_back(make_synth_tensor("output.weight", {k_h, vocab}, TensorType::q6_k, rng, 0.2f));

  for (std::uint32_t i = 0; i < k_blocks; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    main_ts.push_back(make_synth_tensor(p + "attn_norm.weight", {k_h}, TensorType::f32, rng, 0.05f, 1.0f));
    main_ts.push_back(make_synth_tensor(p + "post_attention_norm.weight", {k_h}, TensorType::f32, rng, 0.05f, 1.0f));
    if (i == 1u) {
      main_ts.push_back(make_synth_tensor(p + "attn_q.weight", {k_h, 2u * k_heads * k_kd}, TensorType::q4_k, rng, 0.15f));
      main_ts.push_back(make_synth_tensor(p + "attn_k.weight", {k_h, k_heads_kv * k_kd}, TensorType::q8_0, rng, 0.15f));
      main_ts.push_back(make_synth_tensor(p + "attn_v.weight", {k_h, k_heads_kv * k_vd}, TensorType::f16, rng, 0.15f));
      main_ts.push_back(make_synth_tensor(p + "attn_output.weight", {k_heads * k_vd, k_h}, TensorType::q8_0, rng, 0.15f));
      main_ts.push_back(make_synth_tensor(p + "attn_q_norm.weight", {k_kd}, TensorType::f32, rng, 0.05f, 1.0f));
      main_ts.push_back(make_synth_tensor(p + "attn_k_norm.weight", {k_kd}, TensorType::f32, rng, 0.05f, 1.0f));
    } else {
      main_ts.push_back(make_synth_tensor(p + "attn_qkv.weight", {k_h, k_qkv_ch}, TensorType::q4_k, rng, 0.15f));
      main_ts.push_back(make_synth_tensor(p + "attn_gate.weight", {k_h, k_ssm_inner}, TensorType::q4_k, rng, 0.15f));
      main_ts.push_back(make_synth_tensor(p + "ssm_a", {k_ssm_rank}, TensorType::f32, rng, 0.05f, -0.5f));
      main_ts.push_back(make_synth_tensor(p + "ssm_alpha.weight", {k_h, k_ssm_rank}, TensorType::f32, rng, 0.1f));
      main_ts.push_back(make_synth_tensor(p + "ssm_beta.weight", {k_h, k_ssm_rank}, TensorType::f32, rng, 0.1f));
      main_ts.push_back(make_synth_tensor(p + "ssm_conv1d.weight", {k_ssm_k, k_qkv_ch}, TensorType::f32, rng, 0.15f));
      main_ts.push_back(make_synth_tensor(p + "ssm_dt.bias", {k_ssm_rank}, TensorType::f32, rng, 0.05f));
      main_ts.push_back(make_synth_tensor(p + "ssm_norm.weight", {k_ssm_inner / k_ssm_rank}, TensorType::f32, rng, 0.05f, 1.0f));
      main_ts.push_back(make_synth_tensor(p + "ssm_out.weight", {k_ssm_inner, k_h}, TensorType::q8_0, rng, 0.15f));
    }
    main_ts.push_back(make_synth_tensor(p + "ffn_gate_inp.weight", {k_h, k_experts}, TensorType::f32, rng, 0.25f));
    main_ts.push_back(make_synth_tensor(p + "ffn_gate_exps.weight", {k_h, k_exp_ffn, k_experts}, TensorType::q4_k, rng, 0.15f));
    main_ts.push_back(make_synth_tensor(p + "ffn_up_exps.weight", {k_h, k_exp_ffn, k_experts}, TensorType::q4_k, rng, 0.15f));
    main_ts.push_back(make_synth_tensor(p + "ffn_down_exps.weight", {k_exp_ffn, k_h, k_experts}, TensorType::q8_0, rng, 0.15f));
    main_ts.push_back(make_synth_tensor(p + "ffn_gate_shexp.weight", {k_h, k_sh_ffn}, TensorType::q4_k, rng, 0.15f));
    main_ts.push_back(make_synth_tensor(p + "ffn_up_shexp.weight", {k_h, k_sh_ffn}, TensorType::q4_k, rng, 0.15f));
    main_ts.push_back(make_synth_tensor(p + "ffn_down_shexp.weight", {k_sh_ffn, k_h}, TensorType::q8_0, rng, 0.15f));
    main_ts.push_back(make_synth_tensor(p + "ffn_gate_inp_shexp.weight", {k_h}, TensorType::f32, rng, 0.1f));
  }

  constexpr std::uint64_t k_num_cb = 4u;
  constexpr std::uint64_t k_num_res = k_num_cb - 1u;
  constexpr std::uint64_t k_code_vocab = k_sem_count;
  constexpr std::uint64_t k_code_blocks = 5u;  // 2 shared + 3 residual
  constexpr std::uint64_t k_code_q = 64u;
  constexpr std::uint64_t k_code_kv = 32u;
  constexpr std::uint64_t k_code_hd = 16u;
  constexpr std::uint64_t k_code_ffn = 128u;
  constexpr std::uint64_t k_latent = 16u;
  constexpr std::uint64_t k_dac_dec = 16u;

  std::vector<SynthKv> mm_kvs = {
      kv_str("clip.gen.audio.projector_type", "drama3_gen"),
      kv_u32("clip.gen.audio.sample_rate", 44100u),
      kv_u32("clip.gen.audio.block_count", static_cast<std::uint32_t>(k_code_blocks)),
      kv_u32("clip.gen.audio.wav.tfm.block_count", 1u),
      kv_u32("clip.gen.audio.wav.tfm.head_dim", 8u),
      kv_u32("clip.gen.audio.wav.up.block_count", 2u),
      kv_u32("clip.gen.audio.wav.dac.block_count", 4u),
      kv_u32("clip.gen.audio.semantic_begin_id", sem_begin),
  };

  std::vector<SynthTensor> mm_ts;
  mm_ts.push_back(make_synth_tensor("a.gen.code.embd.weight", {k_h, k_code_vocab, k_num_cb}, TensorType::bf16, rng, 0.2f));
  mm_ts.push_back(make_synth_tensor("a.gen.code.out_embd.weight", {k_h, k_code_vocab}, TensorType::bf16, rng, 0.2f));
  mm_ts.push_back(make_synth_tensor("a.gen.code.head.weight", {k_h, k_code_vocab, k_num_res}, TensorType::bf16, rng, 0.2f));
  for (std::uint64_t b = 0; b < k_code_blocks; ++b) {
    const std::string p = "a.gen.code.blk." + std::to_string(b) + ".";
    mm_ts.push_back(make_synth_tensor(p + "embd.weight", {k_h, k_code_vocab}, TensorType::bf16, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "eh_proj.weight", {2u * k_h, k_h}, TensorType::bf16, rng, 0.15f));
    mm_ts.push_back(make_synth_tensor(p + "enorm.weight", {k_h}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "hnorm.weight", {k_h}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "out_norm.weight", {k_h}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "ln1.weight", {k_h}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "ln2.weight", {k_h}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "attn_q.weight", {k_h, k_code_q}, TensorType::bf16, rng, 0.15f));
    mm_ts.push_back(make_synth_tensor(p + "attn_k.weight", {k_h, k_code_kv}, TensorType::bf16, rng, 0.15f));
    mm_ts.push_back(make_synth_tensor(p + "attn_v.weight", {k_h, k_code_kv}, TensorType::bf16, rng, 0.15f));
    mm_ts.push_back(make_synth_tensor(p + "attn_out.weight", {k_code_q, k_h}, TensorType::bf16, rng, 0.15f));
    mm_ts.push_back(make_synth_tensor(p + "attn_gate.weight", {k_h, k_code_q}, TensorType::bf16, rng, 0.15f));
    mm_ts.push_back(make_synth_tensor(p + "attn_q_norm.weight", {k_code_hd}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "attn_k_norm.weight", {k_code_hd}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "ffn_gate.weight", {k_h, k_code_ffn}, TensorType::bf16, rng, 0.15f));
    mm_ts.push_back(make_synth_tensor(p + "ffn_up.weight", {k_h, k_code_ffn}, TensorType::bf16, rng, 0.15f));
    mm_ts.push_back(make_synth_tensor(p + "ffn_down.weight", {k_code_ffn, k_h}, TensorType::bf16, rng, 0.15f));
  }
  mm_ts.push_back(make_synth_tensor("a.gen.wav.quant.first.codebook.weight", {k_latent, k_code_vocab}, TensorType::bf16, rng, 0.4f));
  mm_ts.push_back(make_synth_tensor("a.gen.wav.quant.rest.codebook.weight", {k_latent, k_code_vocab, k_num_res}, TensorType::bf16, rng, 0.3f));
  {
    const std::string p = "a.gen.wav.tfm.blk.0.";
    mm_ts.push_back(make_synth_tensor(p + "ln1.weight", {k_latent}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "ls1.weight", {k_latent}, TensorType::f32, rng, 0.05f, 0.5f));
    mm_ts.push_back(make_synth_tensor(p + "attn_q.weight", {k_latent, k_latent}, TensorType::bf16, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "attn_k.weight", {k_latent, k_latent}, TensorType::bf16, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "attn_v.weight", {k_latent, k_latent}, TensorType::bf16, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "attn_out.weight", {k_latent, k_latent}, TensorType::bf16, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "ln2.weight", {k_latent}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "ls2.weight", {k_latent}, TensorType::f32, rng, 0.05f, 0.5f));
    mm_ts.push_back(make_synth_tensor(p + "ffn_gate.weight", {k_latent, k_latent * 2u}, TensorType::bf16, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "ffn_up.weight", {k_latent, k_latent * 2u}, TensorType::bf16, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "ffn_down.weight", {k_latent * 2u, k_latent}, TensorType::bf16, rng, 0.2f));
  }
  mm_ts.push_back(make_synth_tensor("a.gen.wav.tfm.output_norm.weight", {k_latent}, TensorType::f32, rng, 0.05f, 1.0f));
  for (std::uint64_t u = 0; u < 2u; ++u) {
    const std::string p = "a.gen.wav.up.blk." + std::to_string(u) + ".";
    // Exercise 2D [out, in] in block 0 and 3D [out, in, 1] with pw_dim > H in block 1
    // to verify both matvec_desc and scratch sizing for rank-3 pointwise weights.
    const std::uint64_t pw_dim = (u == 0u) ? (k_latent * 2u) : (k_h + 64u);
    mm_ts.push_back(make_synth_tensor(p + "conv.weight", {2u, k_latent, k_latent}, TensorType::bf16, rng, 0.25f));
    mm_ts.push_back(make_synth_tensor(p + "conv.bias", {k_latent}, TensorType::f32, rng, 0.05f));
    mm_ts.push_back(make_synth_tensor(p + "dwconv.weight", {3u, 1u, k_latent}, TensorType::bf16, rng, 0.25f));
    mm_ts.push_back(make_synth_tensor(p + "dwconv.bias", {k_latent}, TensorType::f32, rng, 0.05f));
    mm_ts.push_back(make_synth_tensor(p + "norm.weight", {k_latent}, TensorType::f32, rng, 0.05f, 1.0f));
    mm_ts.push_back(make_synth_tensor(p + "norm.bias", {k_latent}, TensorType::f32, rng, 0.02f));
    if (u == 0u) {
      mm_ts.push_back(make_synth_tensor(p + "pw1.weight", {k_latent, pw_dim}, TensorType::bf16, rng, 0.2f));
      mm_ts.push_back(make_synth_tensor(p + "pw1.bias", {pw_dim}, TensorType::f32, rng, 0.02f));
      mm_ts.push_back(make_synth_tensor(p + "pw2.weight", {pw_dim, k_latent}, TensorType::bf16, rng, 0.2f));
    } else {
      mm_ts.push_back(make_synth_tensor(p + "pw1.weight", {1u, k_latent, pw_dim}, TensorType::bf16, rng, 0.2f));
      mm_ts.push_back(make_synth_tensor(p + "pw1.bias", {pw_dim}, TensorType::f32, rng, 0.02f));
      mm_ts.push_back(make_synth_tensor(p + "pw2.weight", {1u, pw_dim, k_latent}, TensorType::bf16, rng, 0.2f));
    }
    mm_ts.push_back(make_synth_tensor(p + "pw2.bias", {k_latent}, TensorType::f32, rng, 0.02f));
    mm_ts.push_back(make_synth_tensor(p + "gamma", {k_latent}, TensorType::f32, rng, 0.05f, 0.5f));
  }
  mm_ts.push_back(make_synth_tensor("a.gen.wav.dac.entry.weight", {7u, k_latent, k_dac_dec}, TensorType::bf16, rng, 0.2f));
  mm_ts.push_back(make_synth_tensor("a.gen.wav.dac.entry.bias", {k_dac_dec}, TensorType::f32, rng, 0.05f));
  const std::uint64_t up_kernels[4] = {16u, 16u, 8u, 4u};
  std::uint64_t cur_ch = k_dac_dec;
  for (int b = 0; b < 4; ++b) {
    const std::uint64_t next_ch = cur_ch / 2u;
    const std::string p = "a.gen.wav.dac.blk." + std::to_string(b) + ".";
    mm_ts.push_back(make_synth_tensor(p + "snake.alpha", {cur_ch}, TensorType::f32, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "snake.beta", {cur_ch}, TensorType::f32, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "conv.weight", {up_kernels[b], next_ch, cur_ch}, TensorType::bf16, rng, 0.2f));
    mm_ts.push_back(make_synth_tensor(p + "conv.bias", {next_ch}, TensorType::f32, rng, 0.05f));
    for (int r = 0; r < 3; ++r) {
      const std::string rp = p + "res." + std::to_string(r) + ".";
      mm_ts.push_back(make_synth_tensor(rp + "act1.alpha", {next_ch}, TensorType::f32, rng, 0.2f));
      mm_ts.push_back(make_synth_tensor(rp + "act1.beta", {next_ch}, TensorType::f32, rng, 0.2f));
      mm_ts.push_back(make_synth_tensor(rp + "conv1.weight", {7u, next_ch, next_ch}, TensorType::bf16, rng, 0.15f));
      mm_ts.push_back(make_synth_tensor(rp + "conv1.bias", {next_ch}, TensorType::f32, rng, 0.02f));
      mm_ts.push_back(make_synth_tensor(rp + "act2.alpha", {next_ch}, TensorType::f32, rng, 0.2f));
      mm_ts.push_back(make_synth_tensor(rp + "act2.beta", {next_ch}, TensorType::f32, rng, 0.2f));
      mm_ts.push_back(make_synth_tensor(rp + "conv2.weight", {1u, next_ch, next_ch}, TensorType::bf16, rng, 0.15f));
      mm_ts.push_back(make_synth_tensor(rp + "conv2.bias", {next_ch}, TensorType::f32, rng, 0.02f));
    }
    cur_ch = next_ch;
  }
  mm_ts.push_back(make_synth_tensor("a.gen.wav.dac.post_snake.alpha", {cur_ch}, TensorType::f32, rng, 0.2f));
  mm_ts.push_back(make_synth_tensor("a.gen.wav.dac.post_snake.beta", {cur_ch}, TensorType::f32, rng, 0.2f));
  mm_ts.push_back(make_synth_tensor("a.gen.wav.dac.post_conv.weight", {7u, cur_ch, 1u}, TensorType::bf16, rng, 0.35f));
  mm_ts.push_back(make_synth_tensor("a.gen.wav.dac.post_conv.bias", {1u}, TensorType::f32, rng, 0.05f));

  return {build_gguf_v3(main_kvs, main_ts), build_gguf_v3(mm_kvs, mm_ts)};
}

void write_bytes_file(const std::filesystem::path& path, const std::vector<std::byte>& bytes) {
  std::ofstream out(path, std::ios::binary);
  require(static_cast<bool>(out), "cannot open file for write: " + path.string());
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  out.close();
  require(static_cast<bool>(out), "failed writing file: " + path.string());
}

// Suite 1: Multi-threaded CPU matvec parity (rows >= 256) for all supported GGUF dtypes (< 1e-6).
void test_cpu_multithread_matvec_parity() {
  std::uint64_t rng = 0x531C9001ULL;
  constexpr int k_rows = 300;  // >= 256 to trigger persistent thread-pool parallel path
  constexpr int k_cols = 512;

  std::vector<float> w_f32(static_cast<std::size_t>(k_rows * k_cols));
  std::vector<float> x(static_cast<std::size_t>(k_cols));
  for (float& v : w_f32) v = rand_sym(rng, 1.0f);
  for (float& v : x) v = rand_sym(rng, 0.8f);

  const std::array<std::pair<TensorType, std::vector<std::byte>>, 7> cases = {{
      {TensorType::q4_k, encode_q4_k(w_f32)},
      {TensorType::q8_0, encode_q8_0(w_f32)},
      {TensorType::q5_k, encode_q5_k_synthetic(w_f32.size(), rng)},
      {TensorType::q6_k, encode_q6_k_synthetic(w_f32.size(), rng)},
      {TensorType::bf16, encode_bf16(w_f32)},
      {TensorType::f16, encode_f16(w_f32)},
      {TensorType::f32, encode_f32(w_f32)},
  }};

  Drama3ThreadPool pool1(1);
  Drama3ThreadPool pool4(4);
  for (const auto& [dtype, bytes] : cases) {
    std::vector<float> y1(static_cast<std::size_t>(k_rows));
    std::vector<float> y4(static_cast<std::size_t>(k_rows));
    matvec_tensor_fp32_mt(dtype, bytes.data(), x.data(), y1.data(), k_rows, k_cols, &pool1);
    matvec_tensor_fp32_mt(dtype, bytes.data(), x.data(), y4.data(), k_rows, k_cols, &pool4);
    const float err = max_abs_diff(y1, y4);
    require(err < 1e-6f, "CPU MT parity failed for " + std::string(tensor_type_name(dtype)) +
                             ": err=" + std::to_string(err));
  }
}

// Suite 2: CUDA vs CPU matvec kernel parity (< 1e-3) for Q4_K, Q8_0, Q5_K, Q6_K, BF16, F16, F32.
void test_cuda_matvec_kernels_parity() {
  std::uint64_t rng = 0x531C0DA2ULL;
  constexpr int k_rows = 263;
  constexpr int k_cols = 512;

  std::vector<float> w_f32(static_cast<std::size_t>(k_rows * k_cols));
  std::vector<float> x(static_cast<std::size_t>(k_cols));
  for (float& v : w_f32) v = rand_sym(rng, 1.0f);
  for (float& v : x) v = rand_sym(rng, 0.75f);

  const std::array<std::pair<TensorType, std::vector<std::byte>>, 7> cases = {{
      {TensorType::q4_k, encode_q4_k(w_f32)},
      {TensorType::q8_0, encode_q8_0(w_f32)},
      {TensorType::q5_k, encode_q5_k_synthetic(w_f32.size(), rng)},
      {TensorType::q6_k, encode_q6_k_synthetic(w_f32.size(), rng)},
      {TensorType::bf16, encode_bf16(w_f32)},
      {TensorType::f16, encode_f16(w_f32)},
      {TensorType::f32, encode_f32(w_f32)},
  }};

  for (const auto& [dtype, bytes] : cases) {
    std::vector<float> y_cpu(static_cast<std::size_t>(k_rows));
    std::vector<float> y_gpu(static_cast<std::size_t>(k_rows));
    matvec_tensor_fp32(dtype, bytes.data(), x.data(), y_cpu.data(), k_rows, k_cols);
    drama3_cuda_matvec_host_test(dtype, bytes.data(), bytes.size(), x.data(), y_gpu.data(), k_rows,
                                 k_cols);
    const float err = max_abs_diff(y_cpu, y_gpu);
    require(err < 1e-3f, "CUDA vs CPU matvec parity failed for " +
                             std::string(tensor_type_name(dtype)) +
                             ": max_abs_err=" + std::to_string(err));
  }

  // Also verify unaligned / odd-col dense matvec paths (BF16, F16, F32).
  constexpr int k_odd_rows = 19;
  constexpr int k_odd_cols = 77;
  std::vector<float> w_odd(static_cast<std::size_t>(k_odd_rows * k_odd_cols));
  std::vector<float> x_odd(static_cast<std::size_t>(k_odd_cols));
  for (float& v : w_odd) v = rand_sym(rng, 1.0f);
  for (float& v : x_odd) v = rand_sym(rng, 0.75f);

  const std::array<std::pair<TensorType, std::vector<std::byte>>, 3> odd_cases = {{
      {TensorType::bf16, encode_bf16(w_odd)},
      {TensorType::f16, encode_f16(w_odd)},
      {TensorType::f32, encode_f32(w_odd)},
  }};
  for (const auto& [dtype, bytes] : odd_cases) {
    std::vector<float> y_cpu(static_cast<std::size_t>(k_odd_rows));
    std::vector<float> y_gpu(static_cast<std::size_t>(k_odd_rows));
    matvec_tensor_fp32(dtype, bytes.data(), x_odd.data(), y_cpu.data(), k_odd_rows, k_odd_cols);
    drama3_cuda_matvec_host_test(dtype, bytes.data(), bytes.size(), x_odd.data(), y_gpu.data(),
                                 k_odd_rows, k_odd_cols);
    const float err = max_abs_diff(y_cpu, y_gpu);
    require(err < 1e-3f, "CUDA vs CPU odd-col parity failed for " +
                             std::string(tensor_type_name(dtype)) +
                             ": max_abs_err=" + std::to_string(err));
  }
}

// Suite 3: CUDA resident manager + GPU Expert LRU Cache hit/miss/eviction + numerical parity.
void test_cuda_backend_lru_cache_and_ops_parity() {
  const auto [main_bytes, mmproj_bytes] = build_parity_checkpoint_pair();
  Drama3WeightStore main_store = Drama3WeightStore::from_buffer(main_bytes);
  Drama3WeightStore mm_store = Drama3WeightStore::from_buffer(mmproj_bytes);
  Drama3MainSchema main_sch = parse_and_validate_main_gguf(main_store);
  Drama3MmprojSchema mm_sch = parse_and_validate_mmproj_gguf(mm_store);

  Drama3CudaConfig cfg;
  cfg.max_expert_slots_override = 4;  // Force LRU eviction across 8 experts/layer.
  auto gpu = create_drama3_cuda_backend(main_sch, mm_sch, cfg);
  require(gpu->is_cuda(), "expected CUDA backend");
  const Drama3BackendStats init_st = gpu->stats();
  require(init_st.expert_cache_capacity_slots == 4, "expected 4 LRU cache slots");
  require(init_st.vram_used_mb() > 0.0, "expected positive VRAM usage");

  std::uint64_t rng = 0x531CAFE1ULL;
  const int H = main_sch.config.embedding_length;
  const int exp_ffn = main_sch.config.expert_feed_forward_length;
  std::vector<float> x(static_cast<std::size_t>(H));
  for (float& v : x) v = rand_sym(rng, 0.6f);

  // Verify row-range matvec on output.weight (Q6_K).
  {
    const int row_start = 17;
    const int num_rows = 32;
    std::vector<float> y_cpu(static_cast<std::size_t>(num_rows));
    std::vector<float> y_gpu(static_cast<std::size_t>(num_rows));
    const std::size_t row_bytes = compute_tensor_bytes(main_sch.output->type, {H});
    matvec_tensor_fp32(main_sch.output->type,
                       main_sch.output->data + static_cast<std::size_t>(row_start) * row_bytes,
                       x.data(), y_cpu.data(), num_rows, H);
    gpu->matvec_desc_row_range(*main_sch.output, row_start, num_rows, x.data(), y_gpu.data());
    require(max_abs_diff(y_cpu, y_gpu) < 1e-3f, "CUDA row_range parity failed");
  }

  // Verify 3D slice matvec on code_head (BF16).
  {
    const int rows = static_cast<int>(mm_sch.code_head->shape[1]);
    const int cols = static_cast<int>(mm_sch.code_head->shape[2]);
    std::vector<float> y_cpu(static_cast<std::size_t>(rows));
    std::vector<float> y_gpu(static_cast<std::size_t>(rows));
    const std::size_t slice_bytes = compute_tensor_bytes(mm_sch.code_head->type, {cols, rows});
    matvec_tensor_fp32(mm_sch.code_head->type, mm_sch.code_head->data + slice_bytes, x.data(),
                       y_cpu.data(), rows, cols);
    gpu->matvec_slice_3d(*mm_sch.code_head, 1, x.data(), y_gpu.data());
    require(max_abs_diff(y_cpu, y_gpu) < 1e-3f, "CUDA slice_3d parity failed");
  }

  // Verify [out, in, 1] rank-3 pointwise vocoder weights (pw1/pw2 with pw_dim > H).
  {
    const auto& ub1 = mm_sch.wav_up_blocks[1];
    require(ub1.pw1_weight->shape.size() == 3u && ub1.pw1_weight->shape[2] == 1,
            "expected 3D [out, in, 1] pw1_weight in up block 1");
    require(ub1.pw2_weight->shape.size() == 3u && ub1.pw2_weight->shape[2] == 1,
            "expected 3D [out, in, 1] pw2_weight in up block 1");
    const int in_ch = static_cast<int>(ub1.pw1_weight->shape[1]);
    const int pw_dim = static_cast<int>(ub1.pw1_weight->shape[0]);
    require(pw_dim > H, "expected pw_dim > H to exercise [out, in, 1] scratch sizing");

    std::vector<float> x_pw1(static_cast<std::size_t>(in_ch));
    for (float& v : x_pw1) v = rand_sym(rng, 0.7f);
    std::vector<float> y1_cpu(static_cast<std::size_t>(pw_dim));
    std::vector<float> y1_gpu(static_cast<std::size_t>(pw_dim));
    matvec_tensor_fp32(ub1.pw1_weight->type, ub1.pw1_weight->data, x_pw1.data(), y1_cpu.data(),
                       pw_dim, in_ch);
    gpu->matvec_desc(*ub1.pw1_weight, x_pw1.data(), y1_gpu.data());
    require(max_abs_diff(y1_cpu, y1_gpu) < 1e-3f, "CUDA [out, in, 1] pw1_weight parity failed");

    std::vector<float> y2_cpu(static_cast<std::size_t>(in_ch));
    std::vector<float> y2_gpu(static_cast<std::size_t>(in_ch));
    matvec_tensor_fp32(ub1.pw2_weight->type, ub1.pw2_weight->data, y1_cpu.data(), y2_cpu.data(),
                       in_ch, pw_dim);
    gpu->matvec_desc(*ub1.pw2_weight, y1_cpu.data(), y2_gpu.data());
    require(max_abs_diff(y2_cpu, y2_gpu) < 1e-3f, "CUDA [out, in, 1] pw2_weight parity failed");
  }

  // Helper: exact CPU MoE reference for layer 0.
  auto cpu_moe_ref = [&](int layer_idx, const int* ids, const float* ws, int top_k) {
    const auto& blk = main_sch.blocks[static_cast<std::size_t>(layer_idx)];
    const std::size_t g_sb = compute_tensor_bytes(blk.ffn_gate_exps->type, {H, exp_ffn});
    const std::size_t u_sb = compute_tensor_bytes(blk.ffn_up_exps->type, {H, exp_ffn});
    const std::size_t d_sb = compute_tensor_bytes(blk.ffn_down_exps->type, {exp_ffn, H});
    std::vector<float> g(static_cast<std::size_t>(exp_ffn));
    std::vector<float> u(static_cast<std::size_t>(exp_ffn));
    std::vector<float> a(static_cast<std::size_t>(exp_ffn));
    std::vector<float> o(static_cast<std::size_t>(H));
    std::vector<float> acc(static_cast<std::size_t>(H), 0.0f);
    for (int k = 0; k < top_k; ++k) {
      const int id = ids[k];
      matvec_tensor_fp32(blk.ffn_gate_exps->type,
                         blk.ffn_gate_exps->data + static_cast<std::size_t>(id) * g_sb, x.data(),
                         g.data(), exp_ffn, H);
      matvec_tensor_fp32(blk.ffn_up_exps->type,
                         blk.ffn_up_exps->data + static_cast<std::size_t>(id) * u_sb, x.data(),
                         u.data(), exp_ffn, H);
      for (int i = 0; i < exp_ffn; ++i) {
        const float gv = g[static_cast<std::size_t>(i)];
        const float sig = (gv >= 0.0f) ? (1.0f / (1.0f + std::exp(-gv)))
                                       : (std::exp(gv) / (1.0f + std::exp(gv)));
        a[static_cast<std::size_t>(i)] = (gv * sig) * u[static_cast<std::size_t>(i)];
      }
      matvec_tensor_fp32(blk.ffn_down_exps->type,
                         blk.ffn_down_exps->data + static_cast<std::size_t>(id) * d_sb, a.data(),
                         o.data(), H, exp_ffn);
      for (int i = 0; i < H; ++i) {
        acc[static_cast<std::size_t>(i)] += ws[k] * o[static_cast<std::size_t>(i)];
      }
    }
    return acc;
  };

  gpu->reset_stats();
  std::vector<float> y_gpu(static_cast<std::size_t>(H));
  const float w2[2] = {0.65f, 0.35f};

  // Fill 4 slots: experts {0, 1}, then {2, 3} -> 4 cold misses, 0 evictions.
  const int e01[2] = {0, 1};
  const int e23[2] = {2, 3};
  gpu->moe_experts_forward(0, e01, w2, 2, x.data(), y_gpu.data());
  require(max_abs_diff(cpu_moe_ref(0, e01, w2, 2), y_gpu) < 1e-3f, "MoE cold miss e01 parity");
  gpu->moe_experts_forward(0, e23, w2, 2, x.data(), y_gpu.data());
  require(max_abs_diff(cpu_moe_ref(0, e23, w2, 2), y_gpu) < 1e-3f, "MoE cold miss e23 parity");

  auto st = gpu->stats();
  require(st.expert_cache_lookups == 4u && st.expert_cache_misses == 4u &&
              st.expert_cache_hits == 0u && st.expert_cache_evictions == 0u,
          "expected 4 misses, 0 hits, 0 evictions after cache fill");

  // Re-access {0, 1} -> 2 hits (and promotes 0, 1 to MRU, leaving 2, 3 at LRU tail).
  gpu->moe_experts_forward(0, e01, w2, 2, x.data(), y_gpu.data());
  require(max_abs_diff(cpu_moe_ref(0, e01, w2, 2), y_gpu) < 1e-3f, "MoE cache hit e01 parity");
  st = gpu->stats();
  require(st.expert_cache_hits == 2u && st.expert_cache_misses == 4u &&
              st.expert_cache_evictions == 0u,
          "expected 2 cache hits on e01");

  // Access {4, 5} -> 2 misses + 2 evictions (evicts LRU {2, 3}).
  const int e45[2] = {4, 5};
  gpu->moe_experts_forward(0, e45, w2, 2, x.data(), y_gpu.data());
  require(max_abs_diff(cpu_moe_ref(0, e45, w2, 2), y_gpu) < 1e-3f, "MoE eviction e45 parity");
  st = gpu->stats();
  require(st.expert_cache_misses == 6u && st.expert_cache_evictions == 2u,
          "expected 2 evictions on e45");

  // Re-access {0, 1} -> STILL cached (2 more hits!).
  gpu->moe_experts_forward(0, e01, w2, 2, x.data(), y_gpu.data());
  st = gpu->stats();
  require(st.expert_cache_hits == 4u && st.expert_cache_evictions == 2u,
          "expected e01 to remain resident after LRU eviction of e23");

  // Access evicted {2, 3} -> 2 misses + 2 evictions + numerical parity!
  gpu->moe_experts_forward(0, e23, w2, 2, x.data(), y_gpu.data());
  require(max_abs_diff(cpu_moe_ref(0, e23, w2, 2), y_gpu) < 1e-3f, "MoE reload e23 parity");
  st = gpu->stats();
  require(st.expert_cache_misses == 8u && st.expert_cache_evictions == 4u &&
              st.expert_cache_hit_rate() > 0.30,
          "expected 8 misses and 4 evictions after reloading e23");
}

// Suite 5: CUDA vs CPU Fish DAC primitives (causal_conv1d, causal_conv_transpose1d,
// snake_activation) and full decode_codes_to_pcm parity (< 1e-3).
void test_cuda_fish_dac_ops_and_vocoder_parity() {
  const auto [main_bytes, mmproj_bytes] = build_parity_checkpoint_pair();
  Drama3WeightStore main_store = Drama3WeightStore::from_buffer(main_bytes);
  Drama3WeightStore mm_store = Drama3WeightStore::from_buffer(mmproj_bytes);
  Drama3MainSchema main_sch = parse_and_validate_main_gguf(main_store);
  Drama3MmprojSchema mm_sch = parse_and_validate_mmproj_gguf(mm_store);

  Drama3CudaConfig cfg;
  cfg.max_expert_slots_override = 4;
  auto gpu = create_drama3_cuda_backend(main_sch, mm_sch, cfg);

  std::uint64_t rng = 0x531DAC01ULL;

  // 1. causal_conv1d (groups=1: dilations 1, 3, 9, k=1, strided, with & without bias)
  struct Conv1dCase {
    int in_ch;
    int out_ch;
    int in_frames;
    int k;
    int stride;
    int dilation;
    bool with_bias;
  };
  const std::array<Conv1dCase, 6> conv_cases = {{
      {37, 53, 71, 7, 1, 1, true},
      {37, 53, 71, 7, 1, 3, true},
      {37, 53, 71, 7, 1, 9, false},
      {48, 96, 65, 1, 1, 1, true},
      {24, 19, 39, 5, 2, 2, true},
      {32, 1, 129, 7, 1, 1, true},
  }};
  for (const auto& tc : conv_cases) {
    const int out_frames = causal_conv1d_out_frames(tc.in_frames, tc.stride);
    std::vector<float> x(static_cast<std::size_t>(tc.in_ch * tc.in_frames));
    std::vector<float> w(static_cast<std::size_t>(tc.out_ch * tc.in_ch * tc.k));
    std::vector<float> b(static_cast<std::size_t>(tc.out_ch));
    for (float& v : x) v = rand_sym(rng, 0.8f);
    for (float& v : w) v = rand_sym(rng, 0.25f);
    for (float& v : b) v = rand_sym(rng, 0.1f);

    Conv1dLayer ref_layer;
    ref_layer.in_channels = tc.in_ch;
    ref_layer.out_channels = tc.out_ch;
    ref_layer.kernel_size = tc.k;
    ref_layer.stride = tc.stride;
    ref_layer.dilation = tc.dilation;
    ref_layer.left_pad = (tc.k - 1) * tc.dilation;
    ref_layer.right_pad = 0;
    ref_layer.weight = w;
    if (tc.with_bias) ref_layer.bias = b;

    std::vector<float> y_cpu(static_cast<std::size_t>(tc.out_ch * out_frames));
    std::vector<float> y_gpu(static_cast<std::size_t>(tc.out_ch * out_frames));
    conv1d_cpu(x.data(), tc.in_frames, ref_layer, y_cpu.data());
    gpu->causal_conv1d(x.data(), tc.in_ch, tc.out_ch, tc.in_frames, w.data(),
                       tc.with_bias ? b.data() : nullptr, tc.k, tc.stride, tc.dilation, 1,
                       y_gpu.data());
    const float err = max_abs_diff(y_cpu, y_gpu);
    require(err < 1e-3f, "CUDA causal_conv1d parity failed (k=" + std::to_string(tc.k) +
                             ", dil=" + std::to_string(tc.dilation) +
                             "): max_abs_err=" + std::to_string(err));
  }

  // 2. causal_conv1d depthwise (groups == channels, with & without bias)
  for (bool with_bias : {true, false}) {
    constexpr int C = 43;
    constexpr int T = 67;
    constexpr int K = 7;
    constexpr int dil = 3;
    std::vector<float> x(static_cast<std::size_t>(C * T));
    std::vector<float> w(static_cast<std::size_t>(C * K));
    std::vector<float> b(static_cast<std::size_t>(C));
    for (float& v : x) v = rand_sym(rng, 0.9f);
    for (float& v : w) v = rand_sym(rng, 0.4f);
    for (float& v : b) v = rand_sym(rng, 0.1f);

    std::vector<float> y_cpu(static_cast<std::size_t>(C * T));
    std::vector<float> y_gpu(static_cast<std::size_t>(C * T));
    causal_depthwise_conv1d_cpu(x.data(), C, T, w.data(), with_bias ? b.data() : nullptr, K, dil,
                                y_cpu.data());
    gpu->causal_conv1d(x.data(), C, C, T, w.data(), with_bias ? b.data() : nullptr, K, 1, dil, C,
                       y_gpu.data());
    const float err = max_abs_diff(y_cpu, y_gpu);
    require(err < 1e-3f, "CUDA causal depthwise conv1d parity failed: max_abs_err=" +
                             std::to_string(err));
  }

  // 3. causal_conv_transpose1d (exact right-only crop max(0, k - stride))
  struct ConvTCase {
    int in_ch;
    int out_ch;
    int in_frames;
    int k;
    int stride;
    bool with_bias;
  };
  const std::array<ConvTCase, 6> convt_cases = {{
      {48, 35, 9, 16, 8, true},
      {35, 19, 17, 8, 4, true},
      {19, 13, 33, 4, 2, true},
      {27, 27, 15, 2, 2, true},
      {21, 17, 11, 11, 4, false},
      {12, 9, 5, 3, 5, true},
  }};
  for (const auto& tc : convt_cases) {
    const int out_frames = causal_conv_transpose1d_out_frames(tc.in_frames, tc.k, tc.stride);
    std::vector<float> x(static_cast<std::size_t>(tc.in_ch * tc.in_frames));
    std::vector<float> w(static_cast<std::size_t>(tc.in_ch * tc.out_ch * tc.k));
    std::vector<float> b(static_cast<std::size_t>(tc.out_ch));
    for (float& v : x) v = rand_sym(rng, 0.8f);
    for (float& v : w) v = rand_sym(rng, 0.25f);
    for (float& v : b) v = rand_sym(rng, 0.1f);

    ConvTranspose1dLayer ref_layer;
    ref_layer.in_channels = tc.in_ch;
    ref_layer.out_channels = tc.out_ch;
    ref_layer.kernel_size = tc.k;
    ref_layer.stride = tc.stride;
    ref_layer.left_pad = 0;
    ref_layer.right_pad = std::max(0, tc.k - tc.stride);
    ref_layer.out_pad = 0;
    ref_layer.weight = w;
    if (tc.with_bias) ref_layer.bias = b;

    std::vector<float> y_cpu(static_cast<std::size_t>(tc.out_ch * out_frames));
    std::vector<float> y_gpu(static_cast<std::size_t>(tc.out_ch * out_frames));
    conv_transpose1d_cpu(x.data(), tc.in_frames, ref_layer, y_cpu.data());
    gpu->causal_conv_transpose1d(x.data(), tc.in_ch, tc.out_ch, tc.in_frames, w.data(),
                                 tc.with_bias ? b.data() : nullptr, tc.k, tc.stride, y_gpu.data());
    const float err = max_abs_diff(y_cpu, y_gpu);
    require(err < 1e-3f, "CUDA causal_conv_transpose1d parity failed (k=" + std::to_string(tc.k) +
                             ", s=" + std::to_string(tc.stride) +
                             "): max_abs_err=" + std::to_string(err));
  }

  // 4. snake_activation (linear Snake without beta + log-parameterized Fish DAC SnakeBeta)
  {
    constexpr int C = 35;
    constexpr int T = 73;
    std::vector<float> x_init(static_cast<std::size_t>(C * T));
    std::vector<float> alpha(static_cast<std::size_t>(C));
    std::vector<float> beta(static_cast<std::size_t>(C));
    for (float& v : x_init) v = rand_sym(rng, 2.0f);
    for (int c = 0; c < C; ++c) {
      alpha[static_cast<std::size_t>(c)] = (c == 0) ? 0.0f : rand_sym(rng, 1.5f);
      beta[static_cast<std::size_t>(c)] = rand_sym(rng, 1.5f);
    }
    alpha[1] = 15.0f;   // Verify alpha clamp to +10 (finite, bounded)
    beta[1] = 1.0f;
    alpha[2] = 0.5f;
    beta[2] = -15.0f;   // Verify beta clamp to -10 (inv_b = exp(10))

    // 4a. Linear Snake (beta == nullptr)
    std::vector<float> x_cpu = x_init;
    std::vector<float> x_gpu = x_init;
    Snake1dLayer sl;
    sl.channels = C;
    sl.alpha = alpha;
    snake1d_inplace_cpu(x_cpu.data(), sl, T);
    gpu->snake_activation(x_gpu.data(), C, T, alpha.data(), nullptr);
    require(max_abs_diff(x_cpu, x_gpu) < 1e-4f, "CUDA linear snake_activation parity failed");

    // 4b. Log-parameterized Fish DAC SnakeBeta (beta != nullptr)
    x_cpu = x_init;
    x_gpu = x_init;
    for (int c = 0; c < C; ++c) {
      const float a = std::exp(std::clamp(alpha[static_cast<std::size_t>(c)], -10.0f, 10.0f));
      const float inv_b = std::exp(-std::clamp(beta[static_cast<std::size_t>(c)], -10.0f, 10.0f));
      for (int t = 0; t < T; ++t) {
        const std::size_t idx = static_cast<std::size_t>(c) * static_cast<std::size_t>(T) +
                                static_cast<std::size_t>(t);
        const float s = std::sin(a * x_cpu[idx]);
        x_cpu[idx] = x_cpu[idx] + (s * s) * inv_b;
      }
    }
    gpu->snake_activation(x_gpu.data(), C, T, alpha.data(), beta.data());
    for (std::size_t i = 0; i < x_cpu.size(); ++i) {
      // exp(10) = 22026.5 amplifies a 1-ULP expf/sinf phase difference by ~1e-3.
      const float base_tol = (alpha[i / T] >= 10.0f) ? 5e-3f : 1e-3f;
      const float tol = base_tol + 1e-5f * std::fabs(x_cpu[i]);
      require(std::fabs(x_cpu[i] - x_gpu[i]) <= tol, "CUDA SnakeBeta snake_activation parity failed");
    }
  }

  // 5. Full Fish DAC vocoder (decode_codes_to_pcm) CUDA vs CPU parity (< 1e-3).
  {
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto main_p = tmp_dir / "tela_test_drama3_dac_parity_main.gguf";
    const auto mm_p = tmp_dir / "tela_test_drama3_dac_parity_mmproj.gguf";
    write_bytes_file(main_p, main_bytes);
    write_bytes_file(mm_p, mmproj_bytes);

    {
      Drama3EngineOptions cpu_opts;
      cpu_opts.device = Drama3Device::cpu;
      cpu_opts.threads = 2;
      Drama3Engine cpu_engine(main_p, mm_p, cpu_opts);

      Drama3EngineOptions gpu_opts;
      gpu_opts.device = Drama3Device::cuda;
      gpu_opts.max_expert_slots_override = 4;
      Drama3Engine gpu_engine(main_p, mm_p, gpu_opts);

      const int num_cb = mm_sch.config.num_codebooks;
      const int frames = 4;
      std::vector<std::int32_t> codes_qt(static_cast<std::size_t>(num_cb * frames));
      for (int q = 0; q < num_cb; ++q) {
        const int cb_sz = (q == 0) ? mm_sch.config.wav_first_codebook_size
                                   : mm_sch.config.wav_rest_codebook_size;
        for (int t = 0; t < frames; ++t) {
          codes_qt[static_cast<std::size_t>(q * frames + t)] =
              static_cast<std::int32_t>(splitmix64(rng) % static_cast<std::uint64_t>(cb_sz));
        }
      }

      const std::vector<float> pcm_cpu = cpu_engine.decode_codes_to_pcm(codes_qt.data(), frames);
      const std::vector<float> pcm_gpu = gpu_engine.decode_codes_to_pcm(codes_qt.data(), frames);
      require(!pcm_cpu.empty() && pcm_cpu.size() == pcm_gpu.size(),
              "Fish DAC PCM sample count mismatch between CPU and CUDA");
      const float err = max_abs_diff(pcm_cpu, pcm_gpu);
      require(err < 1e-3f, "CUDA vs CPU Fish DAC decode_codes_to_pcm parity failed: max_abs_err=" +
                               std::to_string(err));
    }

    std::filesystem::remove(mm_p);
    std::filesystem::remove(main_p);
  }
}

// Suite 4: Full Drama3Engine CUDA vs CPU E2E synthesis + fail-closed --device cuda check.
void test_engine_cuda_vs_cpu_and_fail_closed() {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_cuda_parity_main.gguf";
  const auto mm_p = tmp_dir / "tela_test_drama3_cuda_parity_mmproj.gguf";
  const auto wav_cpu1 = tmp_dir / "tela_test_drama3_cuda_parity_cpu1.wav";
  const auto wav_cpu4 = tmp_dir / "tela_test_drama3_cuda_parity_cpu4.wav";
  const auto wav_gpu = tmp_dir / "tela_test_drama3_cuda_parity_gpu.wav";

  const auto [main_bytes, mm_bytes] = build_parity_checkpoint_pair();
  write_bytes_file(main_p, main_bytes);
  write_bytes_file(mm_p, mm_bytes);

  {
    Drama3EngineOptions cpu_eopts;
    cpu_eopts.device = Drama3Device::cpu;
    cpu_eopts.threads = 1;
    Drama3Engine cpu_engine(main_p, mm_p, cpu_eopts);

    Drama3SynthOptions opts;
    opts.seed = 531;
    opts.max_frames = 3;
    opts.min_frames = 3;
    opts.temperature = 0.0f;  // Greedy argmax for clean CUDA vs CPU comparison
    opts.device = Drama3Device::cpu;
    opts.threads = 1;
    const Drama3SynthResult r_cpu1 = cpu_engine.synthesize_wav("hello", wav_cpu1, opts);
    require(r_cpu1.backend == "cpu" && r_cpu1.threads_used == 1, "expected cpu1 telemetry");

    opts.threads = 4;
    const Drama3SynthResult r_cpu4 = cpu_engine.synthesize_wav("hello", wav_cpu4, opts);
    require(r_cpu4.backend == "cpu" && r_cpu4.threads_used == 4, "expected cpu4 telemetry");
    require(std::fabs(r_cpu1.rms_level - r_cpu4.rms_level) < 1e-6,
            "CPU threads=1 vs threads=4 rms mismatch");

    if (!drama3_cuda_compiled() || !drama3_cuda_available()) {
      require_throws(
          [&] {
            Drama3EngineOptions bad;
            bad.device = Drama3Device::cuda;
            Drama3Engine e(main_p, mm_p, bad);
          },
          "--device cuda must fail closed when CUDA unavailable");
    } else {
      Drama3EngineOptions gpu_eopts;
      gpu_eopts.device = Drama3Device::cuda;
      gpu_eopts.max_expert_slots_override = 6;
      Drama3Engine gpu_engine(main_p, mm_p, gpu_eopts);
      Drama3SynthOptions gpu_opts = opts;
      gpu_opts.device = Drama3Device::cuda;
      const Drama3SynthResult r_gpu = gpu_engine.synthesize_wav("hello", wav_gpu, gpu_opts);
      require(r_gpu.backend == "cuda", "expected cuda telemetry");
      require(r_gpu.vram_used_mb > 0.0, "expected positive vram_used_mb");
      require(r_gpu.frames_generated == r_cpu1.frames_generated, "frame count mismatch");
      require(r_gpu.pcm_samples == r_cpu1.pcm_samples, "pcm_samples mismatch");
      require(std::fabs(r_gpu.rms_level - r_cpu1.rms_level) < 1e-3,
              "CUDA vs CPU E2E WAV RMS mismatch: cpu=" + std::to_string(r_cpu1.rms_level) +
                  " gpu=" + std::to_string(r_gpu.rms_level));
      std::filesystem::remove(wav_gpu);
    }
  }

  std::filesystem::remove(wav_cpu1);
  std::filesystem::remove(wav_cpu4);
  std::filesystem::remove(mm_p);
  std::filesystem::remove(main_p);
}

}  // namespace

int main() {
  try {
    test_cpu_multithread_matvec_parity();
    test_engine_cuda_vs_cpu_and_fail_closed();

    if (!drama3_cuda_compiled()) {
      std::printf(
          "test_drama3_cuda_parity: CPU MT PARITY & FAIL-CLOSED PASSED "
          "(CUDA hardware suites skipped: built without H3_HAS_CUDA)\n");
      return 0;
    }
    if (!drama3_cuda_available()) {
      std::printf(
          "test_drama3_cuda_parity: CPU MT PARITY PASSED "
          "(CUDA hardware suites skipped: no CUDA GPU detected)\n");
      return 77;
    }

    test_cuda_matvec_kernels_parity();
    test_cuda_backend_lru_cache_and_ops_parity();
    test_cuda_fish_dac_ops_and_vocoder_parity();
    std::printf(
        "test_drama3_cuda_parity: ALL 5 SUITES (CPU MT + CUDA SM86 + LRU CACHE + FISH DAC + E2E) "
        "PASSED\n");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "test_drama3_cuda_parity FAILED: %s\n", ex.what());
    return 1;
  }
}
