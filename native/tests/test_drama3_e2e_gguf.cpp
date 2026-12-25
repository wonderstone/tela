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

std::array<std::string, 256> test_gpt2_byte_symbols() {
  std::array<bool, 256> direct{};
  for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
  for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
  for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;
  std::array<std::string, 256> tbl;
  std::uint32_t next_cp = 256u;
  for (int b = 0; b < 256; ++b) {
    tbl[static_cast<std::size_t>(b)] =
        direct[static_cast<std::size_t>(b)] ? utf8_cp(static_cast<std::uint32_t>(b))
                                            : utf8_cp(next_cp++);
  }
  return tbl;
}

struct SynthVocabLayout {
  std::vector<std::string> tokens;
  std::vector<std::string> merges;
  std::uint32_t eos_id = 0;
  std::uint32_t pad_id = 0;
  std::uint32_t im_start_id = 0;
  std::uint32_t speaker0_id = 0;
  std::uint32_t voice_id = 0;
  std::uint32_t semantic_begin_id = 0;
  std::uint32_t hello_id = 0;
  std::uint32_t space_world_id = 0;
};

SynthVocabLayout make_bpe_vocab(std::size_t min_vocab_size, int semantic_count = 64) {
  SynthVocabLayout layout;
  const auto b2u = test_gpt2_byte_symbols();
  const std::string g_sp = b2u[static_cast<std::size_t>(' ')];  // Ġ (U+0120)

  for (int b = 0; b < 256; ++b) {
    layout.tokens.push_back(b2u[static_cast<std::size_t>(b)]);
  }

  auto add_merge = [&](const std::string& a, const std::string& b) -> std::uint32_t {
    layout.merges.push_back(a + " " + b);
    const std::uint32_t id = static_cast<std::uint32_t>(layout.tokens.size());
    layout.tokens.push_back(a + b);
    return id;
  };

  (void)add_merge("h", "e");
  (void)add_merge("he", "l");
  (void)add_merge("hel", "l");
  layout.hello_id = add_merge("hell", "o");

  (void)add_merge(g_sp, "w");
  (void)add_merge(g_sp + "w", "o");
  (void)add_merge(g_sp + "wo", "r");
  (void)add_merge(g_sp + "wor", "l");
  layout.space_world_id = add_merge(g_sp + "worl", "d");

  (void)add_merge(g_sp, "d");
  (void)add_merge(g_sp + "d", "r");
  (void)add_merge(g_sp + "dr", "a");
  (void)add_merge(g_sp + "dra", "m");
  (void)add_merge(g_sp + "dram", "a");

  const std::size_t reserved_tail = 5u + static_cast<std::size_t>(semantic_count);
  while (layout.tokens.size() + reserved_tail < min_vocab_size) {
    layout.tokens.push_back("pad_tok_" + std::to_string(layout.tokens.size()));
  }

  layout.pad_id = static_cast<std::uint32_t>(layout.tokens.size());
  layout.tokens.push_back("<|endoftext|>");
  layout.im_start_id = static_cast<std::uint32_t>(layout.tokens.size());
  layout.tokens.push_back("<|im_start|>");
  layout.eos_id = static_cast<std::uint32_t>(layout.tokens.size());
  layout.tokens.push_back("<|im_end|>");
  layout.speaker0_id = static_cast<std::uint32_t>(layout.tokens.size());
  layout.tokens.push_back("<|speaker:0|>");
  layout.voice_id = static_cast<std::uint32_t>(layout.tokens.size());
  layout.tokens.push_back("<|voice|>");

  layout.semantic_begin_id = static_cast<std::uint32_t>(layout.tokens.size());
  for (int i = 0; i < semantic_count; ++i) {
    layout.tokens.push_back("<|semantic:" + std::to_string(i) + "|>");
  }
  return layout;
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

SynthTensor make_tensor_from_vals(std::string name, std::vector<std::uint64_t> ggml_dims,
                                  TensorType type, const std::vector<float>& vals) {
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

SynthTensor make_tensor(std::string name, std::vector<std::uint64_t> ggml_dims, TensorType type,
                        std::uint64_t& rng, float scale, float offset = 0.0f) {
  std::size_t n = 1;
  for (std::uint64_t d : ggml_dims) n *= static_cast<std::size_t>(d);
  std::vector<float> vals(n);
  for (std::size_t i = 0; i < n; ++i) vals[i] = offset + rand_sym(rng, scale);
  return make_tensor_from_vals(std::move(name), std::move(ggml_dims), type, vals);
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

std::vector<char> read_all_and_close(const std::filesystem::path& p) {
  std::ifstream in(p, std::ios::binary);
  require(static_cast<bool>(in), "cannot open file for read: " + p.string());
  std::vector<char> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();
  return data;
}

struct MainBuildOpts {
  std::string arch = "qwen35moe";
  std::uint64_t hidden_len = 256u;
  std::size_t min_vocab = 384u;
  std::string omit_tensor;
  bool omit_merges = false;
  bool omit_tokens = false;
  bool scripted_two_frames_then_eos = false;
  bool nonfinite_eos_and_nan_sem_logits = false;
};

std::vector<std::byte> build_mini_main_gguf(const MainBuildOpts& opt = {},
                                            SynthVocabLayout* out_layout = nullptr) {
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
  constexpr std::uint32_t k_ssm_inner = 32u;

  const SynthVocabLayout vl = make_bpe_vocab(opt.min_vocab, 64);
  if (out_layout) *out_layout = vl;
  const std::uint64_t vocab_sz = static_cast<std::uint64_t>(vl.tokens.size());

  std::vector<SynthKv> kvs = {
      kv_str("general.architecture", opt.arch),
      kv_u32("general.alignment", 32u),
      kv_u32("qwen35moe.block_count", k_blocks),
      kv_u32("qwen35moe.embedding_length", static_cast<std::uint32_t>(opt.hidden_len)),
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
      kv_u32("tokenizer.ggml.eos_token_id", vl.eos_id),
      kv_u32("tokenizer.ggml.padding_token_id", vl.pad_id),
  };
  if (!opt.omit_tokens) kvs.push_back(kv_str_array("tokenizer.ggml.tokens", vl.tokens));
  if (!opt.omit_merges) kvs.push_back(kv_str_array("tokenizer.ggml.merges", vl.merges));

  std::vector<SynthTensor> ts;
  auto add = [&](SynthTensor t) {
    if (t.name != opt.omit_tensor) ts.push_back(std::move(t));
  };

  if (opt.scripted_two_frames_then_eos) {
    const std::size_t H = static_cast<std::size_t>(opt.hidden_len);
    std::vector<float> tok_emb(static_cast<std::size_t>(vocab_sz) * H, 0.0f);
    // Last prompt token (<|voice|>) -> axis 0
    tok_emb[static_cast<std::size_t>(vl.voice_id) * H + 0u] = 1.0f;
    // Distractor in token_embd[sem+5] / [sem+7] on axis 4 to prove feedback reads a.gen.code.out_embd[c0].
    tok_emb[static_cast<std::size_t>(vl.semantic_begin_id + 5u) * H + 4u] = 1.0f;
    tok_emb[static_cast<std::size_t>(vl.semantic_begin_id + 7u) * H + 4u] = 1.0f;
    add(make_tensor_from_vals("token_embd.weight", {opt.hidden_len, vocab_sz}, TensorType::f16,
                              tok_emb));

    add(make_tensor_from_vals("output_norm.weight", {opt.hidden_len}, TensorType::f32,
                              std::vector<float>(H, 1.0f)));

    std::vector<float> out_w(static_cast<std::size_t>(vocab_sz) * H, 0.0f);
    // Frame 0: axis 0 -> c0 = 0 gets a higher distractor logit (+50) to prove <|semantic:0|> is suppressed,
    // so c0 = 5 (+10) must win!
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 0u) * H + 0u] = 50.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 5u) * H + 0u] = 10.0f;
    // Frame 1: combined feedback = axis 1 (code_out_embd[5]) + axis 2 (code_embd[1][c1]).
    // c0 = 7 scores +20 only if BOTH axis 1 and axis 2 are present; distractors 8, 9, 10 catch missing halves or wrong tensor.
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 7u) * H + 1u] = 10.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 7u) * H + 2u] = 10.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 8u) * H + 1u] = 12.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 9u) * H + 2u] = 12.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 10u) * H + 4u] = 25.0f;
    // Frame 2: combined feedback = axis 3 (code_out_embd[7]) + axis 2 (code_embd[1][c1]) -> EOS
    out_w[static_cast<std::size_t>(vl.eos_id) * H + 3u] = 10.0f;
    out_w[static_cast<std::size_t>(vl.eos_id) * H + 2u] = 10.0f;
    add(make_tensor_from_vals("output.weight", {opt.hidden_len, vocab_sz}, TensorType::q8_0,
                              out_w));
  } else if (opt.nonfinite_eos_and_nan_sem_logits) {
    const std::size_t H = static_cast<std::size_t>(opt.hidden_len);
    std::vector<float> tok_emb(static_cast<std::size_t>(vocab_sz) * H, 0.0f);
    tok_emb[static_cast<std::size_t>(vl.voice_id) * H + 0u] = 1.0f;
    add(make_tensor_from_vals("token_embd.weight", {opt.hidden_len, vocab_sz}, TensorType::f16,
                              tok_emb));
    add(make_tensor_from_vals("output_norm.weight", {opt.hidden_len}, TensorType::f32,
                              std::vector<float>(H, 1.0f)));

    // Only 6 finite logits on axis 0 (including a tie at 9.0f), plus +Inf EOS, -Inf, and NaN
    // entries so first_step_top10 exercises finite-descending + non-finite-last + token_id ties.
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    std::vector<float> out_w(static_cast<std::size_t>(vocab_sz) * H, 0.0f);
    out_w[static_cast<std::size_t>(vl.eos_id) * H + 0u] = pinf;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 0u) * H + 0u] = 5.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 1u) * H + 0u] = qnan;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 2u) * H + 0u] = -pinf;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 3u) * H + 0u] = 10.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 4u) * H + 0u] = 9.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 5u) * H + 0u] = 9.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 6u) * H + 0u] = 8.0f;
    out_w[static_cast<std::size_t>(vl.semantic_begin_id + 7u) * H + 0u] = 7.0f;
    for (std::uint32_t s = 8u; s < 64u; ++s) {
      out_w[static_cast<std::size_t>(vl.semantic_begin_id + s) * H + 0u] = qnan;
    }
    add(make_tensor_from_vals("output.weight", {opt.hidden_len, vocab_sz}, TensorType::f32,
                              out_w));
  } else {
    add(make_tensor("token_embd.weight", {opt.hidden_len, vocab_sz}, TensorType::f16, rng, 0.35f));
    add(make_tensor("output_norm.weight", {opt.hidden_len}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor("output.weight", {opt.hidden_len, vocab_sz}, TensorType::q8_0, rng, 0.15f));
  }

  const float block_out_scale =
      (opt.scripted_two_frames_then_eos || opt.nonfinite_eos_and_nan_sem_logits) ? 0.0f : 0.12f;
  const std::uint64_t qkv_ch = k_ssm_inner + 2u * k_ssm_groups * k_ssm_state;
  for (std::uint32_t i = 0; i < k_blocks; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    add(make_tensor(p + "attn_norm.weight", {opt.hidden_len}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "post_attention_norm.weight", {opt.hidden_len}, TensorType::f32, rng, 0.05f,
                    1.0f));

    if ((i + 1u) % 4u == 0u) {
      add(make_tensor(p + "attn_q.weight", {opt.hidden_len, 2u * k_heads * k_key_len},
                      TensorType::q8_0, rng, 0.12f));
      add(make_tensor(p + "attn_k.weight", {opt.hidden_len, k_heads_kv * k_key_len},
                      TensorType::bf16, rng, 0.12f));
      add(make_tensor(p + "attn_v.weight", {opt.hidden_len, k_heads_kv * k_val_len},
                      TensorType::bf16, rng, 0.12f));
      add(make_tensor(p + "attn_output.weight", {k_heads * k_val_len, opt.hidden_len},
                      TensorType::q8_0, rng, block_out_scale));
      add(make_tensor(p + "attn_q_norm.weight", {k_key_len}, TensorType::f32, rng, 0.05f, 1.0f));
      add(make_tensor(p + "attn_k_norm.weight", {k_key_len}, TensorType::f32, rng, 0.05f, 1.0f));
    } else {
      add(make_tensor(p + "attn_qkv.weight", {opt.hidden_len, qkv_ch}, TensorType::q8_0, rng,
                      0.12f));
      add(make_tensor(p + "attn_gate.weight", {opt.hidden_len, k_ssm_inner}, TensorType::bf16, rng,
                      0.12f));
      // Real GGUF stores negative ssm_a = -exp(A_log).
      add(make_tensor(p + "ssm_a", {k_ssm_rank}, TensorType::f32, rng, 0.3f, -1.5f));
      add(make_tensor(p + "ssm_alpha.weight", {opt.hidden_len, k_ssm_rank}, TensorType::f32, rng,
                      0.1f));
      add(make_tensor(p + "ssm_beta.weight", {opt.hidden_len, k_ssm_rank}, TensorType::f32, rng,
                      0.1f));
      add(make_tensor(p + "ssm_conv1d.weight", {k_ssm_k, qkv_ch}, TensorType::f32, rng, 0.2f));
      add(make_tensor(p + "ssm_dt.bias", {k_ssm_rank}, TensorType::f32, rng, 0.1f));
      add(make_tensor(p + "ssm_norm.weight", {k_ssm_state}, TensorType::f32, rng, 0.05f, 1.0f));
      add(make_tensor(p + "ssm_out.weight", {k_ssm_inner, opt.hidden_len}, TensorType::q8_0, rng,
                      block_out_scale));
    }

    add(make_tensor(p + "ffn_gate_inp.weight", {opt.hidden_len, k_experts}, TensorType::f32, rng,
                    0.2f));
    add(make_tensor(p + "ffn_gate_exps.weight", {opt.hidden_len, k_exp_ffn, k_experts},
                    TensorType::q4_k, rng, 0.12f));
    add(make_tensor(p + "ffn_up_exps.weight", {opt.hidden_len, k_exp_ffn, k_experts},
                    TensorType::q4_k, rng, 0.12f));
    add(make_tensor(p + "ffn_down_exps.weight", {k_exp_ffn, opt.hidden_len, k_experts},
                    TensorType::q4_k, rng, block_out_scale));
    add(make_tensor(p + "ffn_gate_shexp.weight", {opt.hidden_len, k_sh_ffn}, TensorType::q8_0, rng,
                    0.12f));
    add(make_tensor(p + "ffn_up_shexp.weight", {opt.hidden_len, k_sh_ffn}, TensorType::q8_0, rng,
                    0.12f));
    add(make_tensor(p + "ffn_down_shexp.weight", {k_sh_ffn, opt.hidden_len}, TensorType::q8_0, rng,
                    block_out_scale));
    add(make_tensor(p + "ffn_gate_inp_shexp.weight", {opt.hidden_len}, TensorType::f32, rng,
                    0.15f));
  }

  return build_gguf_v3(kvs, ts);
}

struct MmprojBuildOpts {
  std::string proj_type = "drama3_gen";
  std::uint64_t code_hidden = 256u;
  std::uint32_t code_blocks = 13u;  // 4 shared + 9 residual (exact real Drama 3 schedule)
  std::uint32_t meta_code_blocks = 13u;
  bool use_legacy_code_block_key = false;
  std::string omit_tensor;
  bool scripted_axis2_out_embd = false;
};

std::vector<std::byte> build_mini_mmproj_gguf(const MmprojBuildOpts& opt = {}) {
  std::uint64_t rng = 0x529B2002ULL;
  constexpr std::uint64_t k_num_cb = 10u;
  constexpr std::uint64_t k_num_res = 9u;
  constexpr std::uint64_t k_code_vocab = 64u;
  constexpr std::uint64_t k_rest_vocab = 32u;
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
  constexpr std::uint64_t k_dac_dec = 32u;

  std::vector<SynthKv> kvs = {
      kv_str("clip.gen.audio.projector_type", opt.proj_type),
      kv_u32("general.alignment", 32u),
      kv_u32("clip.gen.audio.sample_rate", 44100u),
      kv_u32(opt.use_legacy_code_block_key ? "clip.gen.audio.code.block_count"
                                           : "clip.gen.audio.block_count",
             opt.meta_code_blocks),
      kv_u32("clip.gen.audio.wav.tfm.head_dim", 8u),
  };

  std::vector<SynthTensor> ts;
  auto add = [&](SynthTensor t) {
    if (t.name != opt.omit_tensor) ts.push_back(std::move(t));
  };

  if (opt.scripted_axis2_out_embd) {
    // Feedback formula: (a.gen.code.out_embd[c0] + a.gen.code.embd[1][c1]) / sqrt(2).
    // Put axis 1 at code_out_embd[5], axis 3 at code_out_embd[7], and axis 2 in code_embd[1][*].
    const std::size_t H = static_cast<std::size_t>(opt.code_hidden);
    std::vector<float> cb_emb(static_cast<std::size_t>(k_num_cb * k_code_vocab) * H, 0.0f);
    for (std::size_t r = 0; r < k_code_vocab; ++r) {
      cb_emb[(1u * static_cast<std::size_t>(k_code_vocab) + r) * H + 2u] = 1.0f;
    }
    add(make_tensor_from_vals("a.gen.code.embd.weight", {opt.code_hidden, k_code_vocab, k_num_cb},
                              TensorType::bf16, cb_emb));

    std::vector<float> out_emb(static_cast<std::size_t>(k_code_vocab) * H, 0.0f);
    out_emb[5u * H + 1u] = 1.0f;
    out_emb[7u * H + 3u] = 1.0f;
    add(make_tensor_from_vals("a.gen.code.out_embd.weight", {opt.code_hidden, k_code_vocab},
                              TensorType::bf16, out_emb));
  } else {
    add(make_tensor("a.gen.code.embd.weight", {opt.code_hidden, k_code_vocab, k_num_cb},
                    TensorType::bf16, rng, 0.3f));
    add(make_tensor("a.gen.code.out_embd.weight", {opt.code_hidden, k_code_vocab},
                    TensorType::bf16, rng, 0.3f));
  }
  add(make_tensor("a.gen.code.head.weight", {opt.code_hidden, k_code_vocab, k_num_res},
                  TensorType::bf16, rng, 0.3f));

  for (std::uint32_t b = 0; b < opt.code_blocks; ++b) {
    const std::string p = "a.gen.code.blk." + std::to_string(b) + ".";
    add(make_tensor(p + "embd.weight", {opt.code_hidden, k_code_vocab}, TensorType::bf16, rng,
                    0.25f));
    add(make_tensor(p + "eh_proj.weight", {2u * opt.code_hidden, opt.code_hidden},
                    TensorType::bf16, rng, 0.12f));
    add(make_tensor(p + "enorm.weight", {opt.code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "hnorm.weight", {opt.code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "out_norm.weight", {opt.code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "ln1.weight", {opt.code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "ln2.weight", {opt.code_hidden}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "attn_q.weight", {opt.code_hidden, k_code_q}, TensorType::bf16, rng,
                    0.15f));
    add(make_tensor(p + "attn_k.weight", {opt.code_hidden, k_code_kv}, TensorType::bf16, rng,
                    0.15f));
    add(make_tensor(p + "attn_v.weight", {opt.code_hidden, k_code_kv}, TensorType::bf16, rng,
                    0.15f));
    add(make_tensor(p + "attn_out.weight", {k_code_q, opt.code_hidden}, TensorType::bf16, rng,
                    0.15f));
    add(make_tensor(p + "attn_gate.weight", {opt.code_hidden, k_code_q}, TensorType::bf16, rng,
                    0.15f));
    add(make_tensor(p + "attn_q_norm.weight", {k_code_hd}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "attn_k_norm.weight", {k_code_hd}, TensorType::f32, rng, 0.05f, 1.0f));
    add(make_tensor(p + "ffn_gate.weight", {opt.code_hidden, k_code_ffn}, TensorType::bf16, rng,
                    0.15f));
    add(make_tensor(p + "ffn_up.weight", {opt.code_hidden, k_code_ffn}, TensorType::bf16, rng,
                    0.15f));
    add(make_tensor(p + "ffn_down.weight", {k_code_ffn, opt.code_hidden}, TensorType::bf16, rng,
                    0.15f));
  }

  add(make_tensor("a.gen.wav.quant.first.codebook.weight", {k_latent, k_code_vocab},
                  TensorType::bf16, rng, 0.45f));
  add(make_tensor("a.gen.wav.quant.rest.codebook.weight", {k_latent, k_rest_vocab, k_num_res},
                  TensorType::bf16, rng, 0.35f));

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
  add(make_tensor("a.gen.wav.tfm.output_norm.weight", {k_latent}, TensorType::f32, rng, 0.05f,
                  1.0f));

  for (std::uint64_t u = 0; u < k_up_blocks; ++u) {
    const std::string p = "a.gen.wav.up.blk." + std::to_string(u) + ".";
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

  add(make_tensor("a.gen.wav.dac.entry.weight", {7u, k_latent, k_dac_dec}, TensorType::bf16, rng,
                  0.2f));
  add(make_tensor("a.gen.wav.dac.entry.bias", {k_dac_dec}, TensorType::f32, rng, 0.05f));

  const std::uint64_t up_kernels[4] = {16u, 16u, 8u, 4u};
  std::uint64_t cur_ch = k_dac_dec;
  for (int b = 0; b < 4; ++b) {
    const std::uint64_t next_ch = cur_ch / 2u;
    const std::string p = "a.gen.wav.dac.blk." + std::to_string(b) + ".";
    add(make_tensor(p + "snake.alpha", {cur_ch}, TensorType::f32, rng, 0.2f, 0.0f));
    add(make_tensor(p + "snake.beta", {cur_ch}, TensorType::f32, rng, 0.2f, 0.0f));
    add(make_tensor(p + "conv.weight", {up_kernels[b], next_ch, cur_ch}, TensorType::bf16, rng,
                    0.2f));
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
  add(make_tensor("a.gen.wav.dac.post_conv.weight", {7u, cur_ch, 1u}, TensorType::bf16, rng,
                  0.35f));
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

// Blocker #1: real GPT-2/Qwen3.5 BPE merges + special tokens + Drama 3 prompt template on vocab > 4,096.
void test_bpe_tokenizer_large_vocab_and_template() {
  const SynthVocabLayout vl = make_bpe_vocab(5000u, 64);
  require(vl.tokens.size() >= 5000u, "test vocab must exceed legacy 4096 cutoff");

  Drama3BpeTokenizer tok;
  tok.init(vl.tokens, vl.merges);

  // Verify BPE merges fire on vocab > 4096 (NOT byte-level fallback).
  const std::vector<std::uint32_t> merged = tok.encode("hello world", true);
  require(merged.size() == 2u && merged[0] == vl.hello_id && merged[1] == vl.space_world_id,
          "expected BPE merged tokens [hello, Ġworld], got count=" + std::to_string(merged.size()));

  // Verify special tokens > 4096 are matched verbatim alongside BPE text.
  const std::vector<std::uint32_t> special =
      tok.encode("<|im_start|>user\n<|speaker:0|>hello world<|im_end|>", true);
  require(special.front() == vl.im_start_id, "leading special token <|im_start|> mismatch");
  require(special.back() == vl.eos_id, "trailing special token <|im_end|> mismatch");
  require(std::find(special.begin(), special.end(), vl.speaker0_id) != special.end(),
          "<|speaker:0|> special token not matched");
  require(std::find(special.begin(), special.end(), vl.hello_id) != special.end(),
          "BPE merged token 'hello' missing after special token");
  require(std::find(special.begin(), special.end(), vl.space_world_id) != special.end(),
          "BPE merged token 'Ġworld' missing after special token");

  // Verify Drama 3 text-only prompt template wrapping and engine loading on vocab > 4,096.
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_bpe_main.gguf";
  const auto mmproj_p = tmp_dir / "tela_test_drama3_bpe_mmproj.gguf";
  const auto bad_p = tmp_dir / "tela_test_drama3_bpe_bad.gguf";

  MainBuildOpts mopt;
  mopt.min_vocab = 4200u;
  SynthVocabLayout eng_vl;
  write_bytes_file(main_p, build_mini_main_gguf(mopt, &eng_vl));
  write_bytes_file(mmproj_p, build_mini_mmproj_gguf());

  {
    Drama3Engine engine(main_p, mmproj_p);
    require(engine.audit().main_config.vocab_size >= 4200, "engine vocab must exceed 4096");
    const std::vector<std::uint32_t> prompt_ids = engine.tokenize_prompt("hello world");
    require(prompt_ids.front() == eng_vl.im_start_id, "templated prompt must begin with <|im_start|>");
    require(prompt_ids.back() == eng_vl.voice_id, "templated prompt must end with <|voice|>");
    require(std::find(prompt_ids.begin(), prompt_ids.end(), eng_vl.speaker0_id) != prompt_ids.end(),
            "templated prompt must contain <|speaker:0|>");
    require(std::find(prompt_ids.begin(), prompt_ids.end(), eng_vl.hello_id) != prompt_ids.end(),
            "templated prompt must BPE-merge 'hello'");
    require(std::find(prompt_ids.begin(), prompt_ids.end(), eng_vl.space_world_id) != prompt_ids.end(),
            "templated prompt must BPE-merge 'Ġworld'");
  }

  // Fail-closed when required tokenizer metadata (merges or tokens) is missing.
  MainBuildOpts no_merges;
  no_merges.omit_merges = true;
  write_bytes_file(bad_p, build_mini_main_gguf(no_merges));
  require_throws([&] { Drama3Engine e(bad_p, mmproj_p); }, "missing tokenizer.ggml.merges");

  MainBuildOpts no_tokens;
  no_tokens.omit_tokens = true;
  write_bytes_file(bad_p, build_mini_main_gguf(no_tokens));
  require_throws([&] { Drama3Engine e(bad_p, mmproj_p); }, "missing tokenizer.ggml.tokens");

  std::filesystem::remove(bad_p);
  std::filesystem::remove(mmproj_p);
  std::filesystem::remove(main_p);
}

// Blocker #2: GGUF stores pre-converted negative ssm_a; retention at ssm_a=-2, dt=1 must be exp(-2).
void test_ssm_a_decay_coefficient_oracle() {
  const double expected_decay = std::exp(-2.0);
  const float got_decay = ssm_decay_from_gguf_a(1.0f, -2.0f);
  require(std::fabs(static_cast<double>(got_decay) - expected_decay) < 1e-6,
          "ssm_decay_from_gguf_a(dt=1, ssm_a=-2) mismatch: got " + std::to_string(got_decay) +
              ", expected " + std::to_string(expected_decay));

  // Verify 2-step Gated DeltaNet recurrence applies exp(dt * ssm_a) directly to state.
  constexpr int k_state = 2;
  constexpr int k_vdim = 2;
  float state[k_state * k_vdim] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float q[k_state] = {1.0f, 0.0f};
  const float k[k_state] = {1.0f, 0.0f};
  const float v1[k_vdim] = {1.0f, 0.5f};
  const float v2[k_vdim] = {0.0f, 0.0f};
  float y1[k_vdim] = {0.0f, 0.0f};
  float y2[k_vdim] = {0.0f, 0.0f};

  // Step 1: write v1 into empty state (beta = 1); output scales by 1/sqrt(state_size).
  const double inv_sqrt_s = 1.0 / std::sqrt(static_cast<double>(k_state));
  ssm_gated_delta_step_cpu(q, k, v1, 1.0f, -2.0f, 1.0f, k_state, k_vdim, state, y1);
  require(std::fabs(static_cast<double>(y1[0]) - 1.0 * inv_sqrt_s) < 1e-6 &&
              std::fabs(static_cast<double>(y1[1]) - 0.5 * inv_sqrt_s) < 1e-6,
          "SSM step 1 state write / 1/sqrt(d_k) scale mismatch");

  // Step 2: pure decay with ssm_a = -2, dt = 1, beta = 0 -> state retains exp(-2) ≈ 0.135335.
  ssm_gated_delta_step_cpu(q, k, v2, 1.0f, -2.0f, 0.0f, k_state, k_vdim, state, y2);
  require(std::fabs(static_cast<double>(state[0]) - expected_decay) < 1e-6,
          "SSM step 2 state retention mismatch: got " + std::to_string(state[0]));
  require(std::fabs(static_cast<double>(y2[0]) - expected_decay * inv_sqrt_s) < 1e-6 &&
              std::fabs(static_cast<double>(y2[1]) - 0.5 * expected_decay * inv_sqrt_s) < 1e-6,
          "SSM step 2 output retention / 1/sqrt(d_k) scale mismatch");

  // Tiled V-head to K-head mapping (GGUF _LinearAttentionVReorderBase): v_head % num_k_heads.
  for (int r = 0; r < 32; ++r) {
    require(ssm_qk_head_for_v_head(r, 16) == (r % 16),
            "SSM tiled V->K head mapping mismatch at r=" + std::to_string(r));
  }
  require(ssm_qk_head_for_v_head(1, 16) == 1 && ssm_qk_head_for_v_head(16, 16) == 0 &&
              ssm_qk_head_for_v_head(17, 16) == 1,
          "SSM V->K head mapping must be tiled (r % 16), not grouped (r / 2)");
}

// Strict RFC 8259 JSON + RFC 3629 UTF-8 validator (zero external dependencies).
bool is_valid_utf8_bytes(std::string_view s) noexcept {
  auto is_cont = [](unsigned char b) noexcept { return (b & 0xC0u) == 0x80u; };
  std::size_t i = 0u;
  while (i < s.size()) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80u) {
      ++i;
      continue;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
      if (i + 1u >= s.size() || !is_cont(static_cast<unsigned char>(s[i + 1u]))) return false;
      i += 2u;
      continue;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
      if (i + 2u >= s.size()) return false;
      const auto b1 = static_cast<unsigned char>(s[i + 1u]);
      const auto b2 = static_cast<unsigned char>(s[i + 2u]);
      const bool b1_ok =
          is_cont(b1) && ((b0 == 0xE0u) ? (b1 >= 0xA0u) : (b0 == 0xEDu) ? (b1 <= 0x9Fu) : true);
      if (!b1_ok || !is_cont(b2)) return false;
      i += 3u;
      continue;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
      if (i + 3u >= s.size()) return false;
      const auto b1 = static_cast<unsigned char>(s[i + 1u]);
      const auto b2 = static_cast<unsigned char>(s[i + 2u]);
      const auto b3 = static_cast<unsigned char>(s[i + 3u]);
      const bool b1_ok =
          is_cont(b1) && ((b0 == 0xF0u) ? (b1 >= 0x90u) : (b0 == 0xF4u) ? (b1 <= 0x8Fu) : true);
      if (!b1_ok || !is_cont(b2) || !is_cont(b3)) return false;
      i += 4u;
      continue;
    }
    return false;
  }
  return true;
}

struct StrictJsonValidator {
  std::string_view s;
  std::size_t p = 0u;

  void skip_ws() noexcept {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) ++p;
  }

  bool is_hex(char c) const noexcept {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
  }

  bool parse_string() {
    if (p >= s.size() || s[p] != '"') return false;
    ++p;
    while (p < s.size()) {
      const auto c = static_cast<unsigned char>(s[p++]);
      if (c == '"') return true;
      if (c < 0x20u) return false;
      if (c == '\\') {
        if (p >= s.size()) return false;
        const char esc = s[p++];
        if (esc == '"' || esc == '\\' || esc == '/' || esc == 'b' || esc == 'f' || esc == 'n' ||
            esc == 'r' || esc == 't') {
          continue;
        }
        if (esc == 'u') {
          if (p + 4u > s.size()) return false;
          for (int k = 0; k < 4; ++k) {
            if (!is_hex(s[p++])) return false;
          }
          continue;
        }
        return false;
      }
    }
    return false;
  }

  bool parse_number() {
    if (p < s.size() && s[p] == '-') ++p;
    if (p >= s.size()) return false;
    if (s[p] == '0') {
      ++p;
    } else if (s[p] >= '1' && s[p] <= '9') {
      while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    } else {
      return false;
    }
    if (p < s.size() && s[p] == '.') {
      ++p;
      if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
      while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    }
    if (p < s.size() && (s[p] == 'e' || s[p] == 'E')) {
      ++p;
      if (p < s.size() && (s[p] == '+' || s[p] == '-')) ++p;
      if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
      while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
    }
    return true;
  }

  bool parse_array(int depth) {
    if (depth > 64 || p >= s.size() || s[p] != '[') return false;
    ++p;
    skip_ws();
    if (p < s.size() && s[p] == ']') {
      ++p;
      return true;
    }
    while (true) {
      if (!parse_value(depth + 1)) return false;
      skip_ws();
      if (p >= s.size()) return false;
      if (s[p] == ']') {
        ++p;
        return true;
      }
      if (s[p] != ',') return false;
      ++p;
    }
  }

  bool parse_object(int depth) {
    if (depth > 64 || p >= s.size() || s[p] != '{') return false;
    ++p;
    skip_ws();
    if (p < s.size() && s[p] == '}') {
      ++p;
      return true;
    }
    while (true) {
      skip_ws();
      if (!parse_string()) return false;
      skip_ws();
      if (p >= s.size() || s[p] != ':') return false;
      ++p;
      if (!parse_value(depth + 1)) return false;
      skip_ws();
      if (p >= s.size()) return false;
      if (s[p] == '}') {
        ++p;
        return true;
      }
      if (s[p] != ',') return false;
      ++p;
    }
  }

  bool parse_value(int depth) {
    skip_ws();
    if (p >= s.size()) return false;
    const char c = s[p];
    if (c == '"') return parse_string();
    if (c == '{') return parse_object(depth);
    if (c == '[') return parse_array(depth);
    if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
    if (s.compare(p, 4u, "true") == 0) {
      p += 4u;
      return true;
    }
    if (s.compare(p, 5u, "false") == 0) {
      p += 5u;
      return true;
    }
    if (s.compare(p, 4u, "null") == 0) {
      p += 4u;
      return true;
    }
    return false;
  }
};

bool validate_strict_json_utf8(std::string_view doc) {
  if (!is_valid_utf8_bytes(doc)) return false;
  StrictJsonValidator v{doc, 0u};
  if (!v.parse_value(0)) return false;
  v.skip_ws();
  return v.p == doc.size();
}

// Step 5 (#534): verify Code Tower interleaved partial RoPE, speaker tag detection, and diagnostics JSON.
void test_code_tower_interleaved_rope_and_diagnostics() {
  // 1. Interleaved partial RoPE: first rope_dim=4 dims rotated as (0,1),(2,3); trailing dims [4..7] untouched.
  float vec[8] = {1.0f, 0.0f, 0.0f, 1.0f, 3.5f, -2.25f, 7.0f, 9.0f};
  apply_rope_interleaved_partial(vec, 1, 8, 4, 3, 10000000.0);
  const double a0 = 3.0;  // 3 / 1e7^(0/4)
  const double a1 = 3.0 / std::pow(10000000.0, 2.0 / 4.0);
  require(std::fabs(static_cast<double>(vec[0]) - std::cos(a0)) < 1e-6 &&
              std::fabs(static_cast<double>(vec[1]) - std::sin(a0)) < 1e-6,
          "interleaved RoPE pair (0,1) mismatch");
  require(std::fabs(static_cast<double>(vec[2]) - (-std::sin(a1))) < 1e-6 &&
              std::fabs(static_cast<double>(vec[3]) - std::cos(a1)) < 1e-6,
          "interleaved RoPE pair (2,3) mismatch");
  require(vec[4] == 3.5f && vec[5] == -2.25f && vec[6] == 7.0f && vec[7] == 9.0f,
          "interleaved partial RoPE must leave dimensions >= rope_dim untouched");

  // 2. Leading speaker tag detection matches llama.cpp speaker_tag_pos.
  const SynthVocabLayout vl = make_bpe_vocab(5000u, 64);
  Drama3BpeTokenizer tok;
  tok.init(vl.tokens, vl.merges);
  const std::string mid_tag = tok.format_text_only_speech_prompt("hello <|speaker:1|> world");
  require(mid_tag.find("<|im_start|>user\n<|speaker:0|> hello <|speaker:1|> world") !=
              std::string::npos,
          "non-leading <|speaker:1|> must still prepend <|speaker:0|> ");
  const std::string lead_tag = tok.format_text_only_speech_prompt("<|speaker:0|> hello world");
  require(lead_tag.find("<|im_start|>user\n<|speaker:0|> hello world") != std::string::npos &&
              lead_tag.find("<|speaker:0|> <|speaker:0|>") == std::string::npos,
          "leading <|speaker:0|> must not be duplicated");

  // 3. --dump-diagnostics JSON records prompt IDs, first_step_top10, and per-frame semantic codes.
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_diag_main.gguf";
  const auto mmproj_p = tmp_dir / "tela_test_drama3_diag_mmproj.gguf";
  const auto wav_p = tmp_dir / "tela_test_drama3_diag_out.wav";
  const auto diag_p = tmp_dir / "tela_test_drama3_diag.json";

  MainBuildOpts mopt;
  mopt.scripted_two_frames_then_eos = true;
  MmprojBuildOpts mmopt;
  mmopt.scripted_axis2_out_embd = true;
  write_bytes_file(main_p, build_mini_main_gguf(mopt));
  write_bytes_file(mmproj_p, build_mini_mmproj_gguf(mmopt));

  {
    Drama3Engine engine(main_p, mmproj_p);
    Drama3SynthOptions opts;
    opts.seed = 534;
    opts.max_frames = 6;
    opts.min_frames = 1;
    opts.temperature = 0.0f;
    opts.dump_diagnostics_path = diag_p;
    const Drama3SynthResult res = engine.synthesize_wav("hello", wav_p, opts);
    require(res.stopped_by_eos && res.frames_generated == 2,
            "diagnostics run expected 2 frames then EOS");

    const std::vector<char> diag_bytes = read_all_and_close(diag_p);
    const std::string diag_json(diag_bytes.begin(), diag_bytes.end());
    require(validate_strict_json_utf8(diag_json),
            "diagnostics JSON failed strict RFC 8259 + UTF-8 validation");
    require(diag_json.find("\"prompt_token_ids\"") != std::string::npos,
            "diagnostics JSON missing prompt_token_ids");
    require(diag_json.find("\"first_step_top10\"") != std::string::npos,
            "diagnostics JSON missing first_step_top10");
    require(diag_json.find("\"semantic_code\": 5") != std::string::npos &&
                diag_json.find("\"semantic_code\": 7") != std::string::npos,
            "diagnostics JSON missing expected per-frame semantic codes 5 and 7");
    require(diag_json.find("\"stopped_by_eos\": true") != std::string::npos,
            "diagnostics JSON missing stopped_by_eos=true");

    // Reject diagnostics path overwriting inputs or output WAV.
    opts.dump_diagnostics_path = wav_p;
    require_throws([&] { (void)engine.synthesize_wav("hello", wav_p, opts); },
                   "dump_diagnostics_path colliding with out_wav_path");
  }

  std::filesystem::remove(diag_p);
  std::filesystem::remove(wav_p);
  std::filesystem::remove(mmproj_p);
  std::filesystem::remove(main_p);
}

// Blocker #3: output.weight semantic+EOS head, combined feedback, EOS early stop, and 4+9 tower.
void test_frame_generation_eos_feedback_and_4plus9_tower() {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_eos_main.gguf";
  const auto mmproj_p = tmp_dir / "tela_test_drama3_eos_mmproj.gguf";
  const auto wav_p = tmp_dir / "tela_test_drama3_eos_out.wav";

  MainBuildOpts mopt;
  mopt.scripted_two_frames_then_eos = true;
  MmprojBuildOpts mmopt;
  mmopt.scripted_axis2_out_embd = true;

  write_bytes_file(main_p, build_mini_main_gguf(mopt));
  write_bytes_file(mmproj_p, build_mini_mmproj_gguf(mmopt));

  {
    Drama3Engine engine(main_p, mmproj_p);
    require(engine.audit().mmproj_config.code_block_count == 13,
            "expected 13 code tower blocks (4 shared + 9 residual)");

    Drama3SynthOptions opts;
    opts.seed = 529;
    opts.max_frames = 6;
    opts.min_frames = 1;
    opts.temperature = 0.0f;  // greedy argmax over output.weight semantic band + EOS
    opts.repetition_penalty = 1.0f;

    const Drama3SynthResult res = engine.synthesize_wav("hello", wav_p, opts);
    require(res.stopped_by_eos, "generation must stop via EOS sampled from output.weight");
    require(res.frames_generated == 2,
            "expected exactly 2 frames before EOS (< max_frames=6), got " +
                std::to_string(res.frames_generated));
    require(res.pcm_samples == 2u * 4u * 512u,
            "expected 2 * 2048 = 4096 PCM samples, got " + std::to_string(res.pcm_samples));
  }

  std::filesystem::remove(wav_p);
  std::filesystem::remove(mmproj_p);
  std::filesystem::remove(main_p);
}

// Blocker #4: causal left padding & causal right-only transposed-conv crop (Fish DAC parity).
void test_causal_dac_left_padding_and_right_crop() {
  // 3-tap impulse check: x=[1,0,0,0], w=[0,1,0] -> causal=[0,1,0,0] (NOT centered=[1,0,0,0]).
  const float x4[4] = {1.0f, 0.0f, 0.0f, 0.0f};
  const float w3[3] = {0.0f, 1.0f, 0.0f};
  float y_dw[4] = {};
  causal_depthwise_conv1d_cpu(x4, 1, 4, w3, nullptr, 3, 1, y_dw);
  const float expected[4] = {0.0f, 1.0f, 0.0f, 0.0f};
  for (int i = 0; i < 4; ++i) {
    require(std::fabs(y_dw[i] - expected[i]) < 1e-6f,
            "causal depthwise 3-tap impulse mismatch at idx " + std::to_string(i));
  }

  // Causal dilated Conv1d check: dilation=3, K=3 -> left_pad=6, right_pad=0.
  Conv1dLayer c1;
  c1.in_channels = 1;
  c1.out_channels = 1;
  c1.kernel_size = 3;
  c1.stride = 1;
  c1.dilation = 3;
  c1.left_pad = (c1.kernel_size - 1) * c1.dilation;
  c1.right_pad = 0;
  c1.weight = {0.0f, 1.0f, 0.0f};
  const float x7[7] = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float y7[7] = {};
  conv1d_cpu(x7, 7, c1, y7);
  for (int i = 0; i < 7; ++i) {
    const float exp_v = (i == 3) ? 1.0f : 0.0f;
    require(std::fabs(y7[i] - exp_v) < 1e-6f,
            "causal dilated conv1d impulse mismatch at idx " + std::to_string(i));
  }

  // Causal ConvTranspose1d right-only crop: K=4, S=2, crop_left=0, crop_right=2.
  ConvTranspose1dLayer ct;
  ct.in_channels = 1;
  ct.out_channels = 1;
  ct.kernel_size = 4;
  ct.stride = 2;
  ct.left_pad = 0;
  ct.right_pad = ct.kernel_size - ct.stride;
  ct.out_pad = 0;
  ct.weight = {10.0f, 20.0f, 30.0f, 40.0f};
  const float x2[2] = {1.0f, 0.0f};
  float y_ct[4] = {};
  require(conv_transpose1d_out_frames(2, ct) == 4, "causal ConvT output frame length mismatch");
  conv_transpose1d_cpu(x2, 2, ct, y_ct);
  const float exp_ct[4] = {10.0f, 20.0f, 30.0f, 40.0f};
  for (int i = 0; i < 4; ++i) {
    require(std::fabs(y_ct[i] - exp_ct[i]) < 1e-6f,
            "causal ConvT right-only crop mismatch at idx " + std::to_string(i));
  }

  // End-to-end Fish DAC causality check: modifying future frame t=1 must not alter early frame t=0 PCM.
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_causal_main.gguf";
  const auto mmproj_p = tmp_dir / "tela_test_drama3_causal_mmproj.gguf";
  write_bytes_file(main_p, build_mini_main_gguf());
  write_bytes_file(mmproj_p, build_mini_mmproj_gguf());

  {
    Drama3Engine engine(main_p, mmproj_p);
    // [Q=10, T=2]
    std::vector<std::int32_t> codes_a(10u * 2u, 1);
    std::vector<std::int32_t> codes_b = codes_a;
    for (int q = 0; q < 10; ++q) {
      codes_b[static_cast<std::size_t>(q) * 2u + 1u] = 17;  // alter future frame t=1 only
    }
    const std::vector<float> pcm_a = engine.decode_codes_to_pcm(codes_a.data(), 2);
    const std::vector<float> pcm_b = engine.decode_codes_to_pcm(codes_b.data(), 2);
    require(pcm_a.size() == 2u * 2048u && pcm_b.size() == pcm_a.size(), "DAC PCM size mismatch");
    for (std::size_t i = 0; i < 2048u; ++i) {
      require(std::fabs(pcm_a[i] - pcm_b[i]) < 1e-5f,
              "future frame t=1 leaked causally backward into frame t=0 sample " +
                  std::to_string(i));
    }
  }

  std::filesystem::remove(mmproj_p);
  std::filesystem::remove(main_p);
}

// Blocker #5: strict --inspect block count & completeness validation (no silent truncation).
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
    require(audit.mmproj_config.code_block_count == 13, "mmproj code_block_count mismatch");
    require(audit.mmproj_config.num_codebooks == 10, "mmproj num_codebooks mismatch");
    require(audit.mmproj_config.wav_tfm_block_count == 2, "mmproj wav_tfm_block_count mismatch");
    require(audit.mmproj_config.wav_up_block_count == 2, "mmproj wav_up_block_count mismatch");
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

  // Fallback compatibility when only legacy clip.gen.audio.code.block_count is present.
  {
    MmprojBuildOpts legacy_key;
    legacy_key.use_legacy_code_block_key = true;
    write_bytes_file(bad_p, build_mini_mmproj_gguf(legacy_key));
    const Drama3CheckpointAudit audit = Drama3Engine::inspect_checkpoints(main_p, bad_p);
    require(audit.valid && audit.mmproj_config.code_block_count == 13,
            "legacy clip.gen.audio.code.block_count fallback failed");
  }

  // Blocker #5 negative test: deleting a.gen.wav.tfm.blk.1.ln1.weight MUST fail closed.
  {
    MmprojBuildOpts missing_tfm1_ln1;
    missing_tfm1_ln1.omit_tensor = "a.gen.wav.tfm.blk.1.ln1.weight";
    write_bytes_file(bad_p, build_mini_mmproj_gguf(missing_tfm1_ln1));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                   "missing a.gen.wav.tfm.blk.1.ln1.weight");
  }

  // Deleting a.gen.wav.up.blk.1.conv.weight MUST fail closed.
  {
    MmprojBuildOpts missing_up1;
    missing_up1.omit_tensor = "a.gen.wav.up.blk.1.conv.weight";
    write_bytes_file(bad_p, build_mini_mmproj_gguf(missing_up1));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                   "missing a.gen.wav.up.blk.1.conv.weight");
  }

  // Deleting a.gen.wav.dac.blk.2.res.1.conv1.weight MUST fail closed.
  {
    MmprojBuildOpts missing_dac_res;
    missing_dac_res.omit_tensor = "a.gen.wav.dac.blk.2.res.1.conv1.weight";
    write_bytes_file(bad_p, build_mini_mmproj_gguf(missing_dac_res));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                   "missing a.gen.wav.dac.blk.2.res.1.conv1.weight");
  }

  // Standard key clip.gen.audio.block_count mismatch MUST fail closed.
  {
    MmprojBuildOpts bad_code_meta;
    bad_code_meta.code_blocks = 12u;
    bad_code_meta.meta_code_blocks = 13u;
    write_bytes_file(bad_p, build_mini_mmproj_gguf(bad_code_meta));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                   "clip.gen.audio.block_count mismatch");
  }

  // Wrong architecture, missing SSM tensor, wrong projector_type, missing post_conv, dim mismatch.
  {
    MainBuildOpts bad_arch;
    bad_arch.arch = "llama";
    write_bytes_file(bad_p, build_mini_main_gguf(bad_arch));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(bad_p, mmproj_p); },
                   "wrong general.architecture");
  }
  {
    MainBuildOpts missing_ssm;
    missing_ssm.omit_tensor = "blk.0.ssm_out.weight";
    write_bytes_file(bad_p, build_mini_main_gguf(missing_ssm));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(bad_p, mmproj_p); },
                   "missing blk.0.ssm_out.weight");
  }
  {
    MmprojBuildOpts bad_proj;
    bad_proj.proj_type = "other_proj";
    write_bytes_file(bad_p, build_mini_mmproj_gguf(bad_proj));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                   "wrong clip.gen.audio.projector_type");
  }
  {
    MmprojBuildOpts missing_post;
    missing_post.omit_tensor = "a.gen.wav.dac.post_conv.weight";
    write_bytes_file(bad_p, build_mini_mmproj_gguf(missing_post));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                   "missing a.gen.wav.dac.post_conv.weight");
  }
  {
    MmprojBuildOpts bad_dim;
    bad_dim.code_hidden = 128u;
    write_bytes_file(bad_p, build_mini_mmproj_gguf(bad_dim));
    require_throws([&] { (void)Drama3Engine::inspect_checkpoints(main_p, bad_p); },
                   "cross-checkpoint hidden_size mismatch");
  }

  std::filesystem::remove(bad_p);
  std::filesystem::remove(mmproj_p);
  std::filesystem::remove(main_p);
}

// Blocker #6: reject output paths colliding with model, mmproj, or @prompt_file without truncating.
void test_reject_output_overwriting_inputs() {
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_ow_main.gguf";
  const auto mmproj_p = tmp_dir / "tela_test_drama3_ow_mmproj.gguf";
  const auto prompt_p = tmp_dir / "tela_test_drama3_ow_prompt.txt";
  const auto prompt_link_p = tmp_dir / "tela_test_drama3_ow_prompt_link.txt";

  const std::vector<std::byte> main_bytes = build_mini_main_gguf();
  const std::vector<std::byte> mmproj_bytes = build_mini_mmproj_gguf();
  write_bytes_file(main_p, main_bytes);
  write_bytes_file(mmproj_p, mmproj_bytes);

  const std::string prompt_contents = "hello drama world\n";
  {
    std::ofstream pf(prompt_p, std::ios::binary);
    require(static_cast<bool>(pf), "cannot write temp prompt file");
    pf.write(prompt_contents.data(), static_cast<std::streamsize>(prompt_contents.size()));
    pf.close();
  }

  std::error_code sym_ec;
  std::filesystem::remove(prompt_link_p, sym_ec);
  std::filesystem::create_symlink(prompt_p, prompt_link_p, sym_ec);
  const bool have_symlink = !sym_ec;

  {
    Drama3Engine engine(main_p, mmproj_p);
    Drama3SynthOptions opts;
    opts.max_frames = 2;

    require_throws([&] { (void)engine.synthesize_wav("hello", main_p, opts); },
                   "output colliding with main checkpoint");
    require_throws([&] { (void)engine.synthesize_wav("hello", mmproj_p, opts); },
                   "output colliding with mmproj checkpoint");

    require_throws([&] {
      reject_output_overwriting_inputs(prompt_p, {main_p, mmproj_p, prompt_p});
    }, "output colliding with @prompt_file");

    if (have_symlink) {
      require_throws([&] {
        reject_output_overwriting_inputs(prompt_link_p, {main_p, mmproj_p, prompt_p});
      }, "output symlink colliding with @prompt_file");
    }
  }

  // Verify none of the input files were truncated or modified.
  require(std::filesystem::file_size(main_p) == main_bytes.size(), "main checkpoint size altered");
  require(std::filesystem::file_size(mmproj_p) == mmproj_bytes.size(),
          "mmproj checkpoint size altered");
  const std::vector<char> prompt_after = read_all_and_close(prompt_p);
  require(std::string(prompt_after.begin(), prompt_after.end()) == prompt_contents,
          "prompt file contents altered");

  if (have_symlink) std::filesystem::remove(prompt_link_p, sym_ec);
  std::filesystem::remove(prompt_p);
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
    opts.min_frames = 3;
    opts.temperature = 0.75f;
    opts.top_p = 0.9f;
    opts.top_k = 16;
    opts.device = Drama3Device::cpu;
    opts.threads = 1;

    require_throws([&] { (void)engine.synthesize_wav("", wav1_p, opts); }, "empty prompt");

    const Drama3SynthResult r1 = engine.synthesize_wav("hello drama world", wav1_p, opts);
    require(r1.sample_rate_hz == 44100, "expected 44.1 kHz sample rate");
    require(r1.channels == 1, "expected mono WAV output");
    require(r1.frames_generated == 3, "expected 3 acoustic frames");
    require(r1.pcm_samples == 3u * 4u * 512u,
            "expected exact 3 * 2048 = 6144 PCM samples, got " + std::to_string(r1.pcm_samples));
    require(std::isfinite(r1.rms_level) && r1.rms_level > 1e-4,
            "synthesized WAV must be non-silent");
    require(r1.backend == "cpu" && r1.threads_used == 1, "expected cpu threads=1 telemetry");
    require(r1.total_ms > 0.0 && r1.tok_per_s > 0.0, "expected positive timing telemetry");

    Drama3SynthOptions opts_mt = opts;
    opts_mt.threads = 4;
    const Drama3SynthResult r2 = engine.synthesize_wav("hello drama world", wav2_p, opts_mt);
    require(r2.pcm_samples == r1.pcm_samples, "replay sample count mismatch");
    require(r2.backend == "cpu" && r2.threads_used == 4, "expected cpu threads=4 telemetry");
    require(std::fabs(r2.rms_level - r1.rms_level) < 1e-6,
            "multi-threaded CPU rms parity drift >= 1e-6");

    wav1_bytes = read_all_and_close(wav1_p);
    wav2_bytes = read_all_and_close(wav2_p);
  }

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

  require(std::filesystem::remove(wav1_p), "failed to remove temp wav1");
  require(std::filesystem::remove(wav2_p), "failed to remove temp wav2");
  require(std::filesystem::remove(mmproj_p), "failed to remove temp mmproj");
  require(std::filesystem::remove(main_p), "failed to remove temp main");
}

// Card #534 R2 Blocker #1: Main-token RAS computes full-vocab top-p before top-k=30 cap,
// keeping rank-30 EOS eligible while residual sample_logits preserves top-k-first ordering.
void test_ras_full_vocab_top_p_before_top_k_cap() {
  // 101 entries: local 0 suppressed (<|semantic:0|>), 100 allowed candidates spaced by 0.001.
  // Ranks 0..28 -> semantic 1..29, rank 29 (30th highest) -> EOS (100), ranks 30..99 -> semantic 30..99.
  constexpr int k_vocab = 101;
  constexpr std::uint32_t k_eos = 100u;
  std::vector<float> logits(static_cast<std::size_t>(k_vocab), 0.0f);
  logits[0] = 50.0f;  // suppressed <|semantic:0|>
  for (int r = 0; r < 29; ++r) {
    logits[static_cast<std::size_t>(r + 1)] = 1.0f - 0.001f * static_cast<float>(r);
  }
  logits[k_eos] = 1.0f - 0.001f * 29.0f;  // rank 30 (0-indexed 29)
  for (int r = 30; r < 100; ++r) {
    logits[static_cast<std::size_t>(r)] = 1.0f - 0.001f * static_cast<float>(r);
  }

  const std::uint32_t suppress[1] = {0u};
  // Put top-16 semantic tokens in recent history so primary draws trigger RAS repeats.
  std::vector<std::uint32_t> history;
  for (std::uint32_t id = 1u; id <= 16u; ++id) history.push_back(id);

  SamplingParams primary;
  primary.temperature = 1.0f;
  primary.top_p = 0.9f;
  primary.top_k = 0;
  primary.repetition_penalty = 1.0f;
  primary.repetition_window = 16;

  SamplingParams ras = primary;
  ras.top_p = 0.95f;
  ras.top_k = 30;

  SamplerWorkspace ws;
  int ras_triggers = 0;
  int ras_eos_hits = 0;
  for (std::uint64_t seed = 1; seed <= 3000; ++seed) {
    primary.seed = seed;
    ras.seed = seed;
    const MainSampleResult r = sample_main_token(
        logits.data(), k_vocab, k_eos, primary, ras, /*ras_enabled=*/true, history.data(),
        history.size(), /*step=*/5ULL, &ws, suppress, 1u);
    require(r.token != 0u, "suppressed <|semantic:0|> was sampled");
    if (r.ras_triggered) {
      ++ras_triggers;
      require(r.token <= 29u || r.token == k_eos,
              "RAS exceeded top-30 cap by sampling rank>=31 token " + std::to_string(r.token));
      if (r.token == k_eos) ++ras_eos_hits;
    }
  }
  require(ras_triggers > 100, "expected RAS repeat triggers > 100, got " + std::to_string(ras_triggers));
  require(ras_eos_hits > 0,
          "rank-30 EOS must remain eligible under full-vocab top-p=0.95 then top-k=30 RAS");

  // Residual sampler (sample_logits) MUST retain top-k-first behavior: truncating to 30 first
  // yields 29/30 > 0.95 cumulative mass, excluding rank-30 EOS (100).
  for (std::uint64_t seed = 1; seed <= 3000; ++seed) {
    ras.seed = seed;
    const std::uint32_t res_tok = sample_logits(logits.data(), k_vocab, ras, nullptr, 0u, 5ULL,
                                                1000ULL, &ws, suppress, 1u);
    require(res_tok != k_eos && res_tok >= 1u && res_tok <= 29u,
            "residual top-k-first sampler unexpectedly retained rank-30 candidate " +
                std::to_string(res_tok));
  }

  // When full-vocab top-p narrows below top_k=30, sample_logits_top_p_then_k must still honor top_p.
  std::vector<float> peaked(100u, 0.0f);
  peaked[1] = 12.0f;
  peaked[2] = 12.0f;
  for (std::uint64_t seed = 1; seed <= 500; ++seed) {
    ras.seed = seed;
    const std::uint32_t tok =
        sample_logits_top_p_then_k(peaked.data(), 100, ras, nullptr, 0u, 0ULL, 0ULL, &ws);
    require(tok == 1u || tok == 2u, "peaked distribution leaked outside full-vocab top-p nucleus");
  }
}

// Card #534 R2 Blocker #2: Strict valid JSON in --dump-diagnostics for non-finite logits + invalid UTF-8.
void test_diagnostics_json_strict_nonfinite_and_invalid_utf8() {
  // 1. Self-check strict JSON validator rejects raw nan/inf and invalid UTF-8 bytes.
  require(!validate_strict_json_utf8("{\"x\": nan}"), "validator must reject raw nan");
  require(!validate_strict_json_utf8("{\"x\": inf}"), "validator must reject raw inf");
  require(!validate_strict_json_utf8("{\"x\": \"\xFF\"}"), "validator must reject 0xFF");
  require(!validate_strict_json_utf8("{\"x\": \"\xED\xA0\x80\"}"), "validator must reject surrogate");

  // 2. Verify logit_rank_before strict weak ordering across finite, +/-Inf, NaN, and ties.
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float pinf = std::numeric_limits<float>::infinity();
  struct RankItem {
    float logit;
    std::uint32_t id;
  };
  const std::vector<RankItem> items = {
      {pinf, 1u}, {pinf, 5u}, {-pinf, 2u}, {qnan, 3u}, {qnan, 4u},
      {10.0f, 9u}, {9.0f, 6u}, {9.0f, 7u}, {0.0f, 8u}, {-0.0f, 10u}, {-5.0f, 11u},
  };
  for (std::size_t i = 0; i < items.size(); ++i) {
    require(!logit_rank_before(items[i].logit, items[i].id, items[i].logit, items[i].id),
            "logit_rank_before must be irreflexive");
    for (std::size_t j = 0; j < items.size(); ++j) {
      const bool ij = logit_rank_before(items[i].logit, items[i].id, items[j].logit, items[j].id);
      const bool ji = logit_rank_before(items[j].logit, items[j].id, items[i].logit, items[i].id);
      require(!(ij && ji), "logit_rank_before must be asymmetric");
      for (std::size_t k = 0; k < items.size(); ++k) {
        const bool jk = logit_rank_before(items[j].logit, items[j].id, items[k].logit, items[k].id);
        const bool ik = logit_rank_before(items[i].logit, items[i].id, items[k].logit, items[k].id);
        if (ij && jk) require(ik, "logit_rank_before must be transitive");
      }
    }
  }
  require(logit_rank_before(-5.0f, 100u, pinf, 1u), "finite must rank before +Inf");
  require(logit_rank_before(-5.0f, 100u, qnan, 1u), "finite must rank before NaN");
  require(logit_rank_before(pinf, 1u, qnan, 3u), "non-finite tie-break must use token_id ascending");

  // 3. Verify json_escape_utf8 preserves valid UTF-8 and escapes control chars + invalid UTF-8.
  std::string raw_sample = "你好\xC4\xA0\xF0\x9F\x8E\xB5\"\\\x01";
  raw_sample.push_back('\0');
  raw_sample.append("\x80\xC0\xAF\xC3" "a\xED\xA0\x80\xF4\x90\x80\x80\xFF");
  const std::string escaped = json_escape_utf8(raw_sample);
  const std::string wrapped = std::string("{\"s\":\"") + escaped + "\"}";
  require(validate_strict_json_utf8(wrapped), "json_escape_utf8 output failed strict JSON check");
  require(escaped.find("你好") != std::string::npos, "valid 3-byte Chinese UTF-8 must be preserved");
  require(escaped.find("\xF0\x9F\x8E\xB5") != std::string::npos,
          "valid 4-byte UTF-8 must be preserved");
  require(escaped.find("\\u0000") != std::string::npos &&
              escaped.find("\\u0001") != std::string::npos,
          "control bytes must be \\u00xx escaped");
  require(escaped.find("\\uFFFDa") != std::string::npos,
          "truncated UTF-8 lead byte must become \\uFFFD without swallowing following ASCII");

  // 4. End-to-end --dump-diagnostics with +Inf EOS logit, NaN/-Inf semantic logits, and invalid UTF-8 prompt.
  const auto tmp_dir = std::filesystem::temp_directory_path();
  const auto main_p = tmp_dir / "tela_test_drama3_diag_badutf8_main.gguf";
  const auto mmproj_p = tmp_dir / "tela_test_drama3_diag_badutf8_mmproj.gguf";
  const auto wav_p = tmp_dir / "tela_test_drama3_diag_badutf8_out.wav";
  const auto diag_p = tmp_dir / "tela_test_drama3_diag_badutf8.json";

  MainBuildOpts mopt;
  mopt.nonfinite_eos_and_nan_sem_logits = true;
  SynthVocabLayout vl;
  write_bytes_file(main_p, build_mini_main_gguf(mopt, &vl));
  write_bytes_file(mmproj_p, build_mini_mmproj_gguf());

  {
    Drama3Engine engine(main_p, mmproj_p);
    Drama3SynthOptions opts;
    opts.seed = 534;
    opts.max_frames = 1;
    opts.min_frames = 1;
    opts.temperature = 0.0f;
    opts.dump_diagnostics_path = diag_p;

    const std::string bad_prompt =
        std::string("你好 \"bad\" \\ \x01\x80\xC0\xAF\xC3") + "a\xED\xA0\x80\xFF";
    const Drama3SynthResult res = engine.synthesize_wav(bad_prompt, wav_p, opts);
    require(!res.stopped_by_eos && res.frames_generated == 1,
            "non-finite EOS synthesis expected 1 finite frame");

    const std::vector<char> diag_bytes = read_all_and_close(diag_p);
    const std::string diag_json(diag_bytes.begin(), diag_bytes.end());
    require(validate_strict_json_utf8(diag_json),
            "emitted --dump-diagnostics JSON with non-finite EOS + invalid UTF-8 is invalid JSON");
    require(diag_json.find("\"first_step_eos_logit\": null") != std::string::npos,
            "non-finite first_step_eos_logit must serialize as null");
    require(diag_json.find("\"eos_logit\": null") != std::string::npos,
            "non-finite per-frame eos_logit must serialize as null");
    require(diag_json.find("你好") != std::string::npos &&
                diag_json.find("\\uFFFDa") != std::string::npos,
            "diagnostics formatted_prompt must preserve valid UTF-8 and escape invalid bytes");

    // Verify top-10 ordering: finite descending (sem 3, 4, 5 [tie], 6, 7, 0), then non-finite
    // with EOS (smaller token_id) before sem 1, 2, 8, each serialized with "logit": null.
    const std::string r1 = "\"rank\": 1, \"token_id\": " + std::to_string(vl.semantic_begin_id + 3u);
    const std::string r2 = "\"rank\": 2, \"token_id\": " + std::to_string(vl.semantic_begin_id + 4u);
    const std::string r3 = "\"rank\": 3, \"token_id\": " + std::to_string(vl.semantic_begin_id + 5u);
    const std::string r6 = "\"rank\": 6, \"token_id\": " + std::to_string(vl.semantic_begin_id + 0u);
    const std::string r7 = "\"rank\": 7, \"token_id\": " + std::to_string(vl.eos_id) +
                           ", \"semantic_code\": -1, \"token\": \"<|im_end|>\", \"logit\": null";
    const std::string r8 = "\"rank\": 8, \"token_id\": " + std::to_string(vl.semantic_begin_id + 1u) +
                           ", \"semantic_code\": 1, \"token\": \"<|semantic:1|>\", \"logit\": null";
    const std::string r9 = "\"rank\": 9, \"token_id\": " + std::to_string(vl.semantic_begin_id + 2u) +
                           ", \"semantic_code\": 2, \"token\": \"<|semantic:2|>\", \"logit\": null";
    require(diag_json.find(r1) != std::string::npos && diag_json.find(r2) != std::string::npos &&
                diag_json.find(r3) != std::string::npos && diag_json.find(r6) != std::string::npos &&
                diag_json.find(r7) != std::string::npos && diag_json.find(r8) != std::string::npos &&
                diag_json.find(r9) != std::string::npos,
            "first_step_top10 non-finite/tie ordering or null logit serialization mismatch");
  }

  std::filesystem::remove(diag_p);
  std::filesystem::remove(wav_p);
  std::filesystem::remove(mmproj_p);
  std::filesystem::remove(main_p);
}

}  // namespace

int main() {
  try {
    test_q8_0_bf16_f16_q4k_matvec_oracles();
    test_bpe_tokenizer_large_vocab_and_template();
    test_ssm_a_decay_coefficient_oracle();
    test_code_tower_interleaved_rope_and_diagnostics();
    test_frame_generation_eos_feedback_and_4plus9_tower();
    test_causal_dac_left_padding_and_right_crop();
    test_inspect_fail_closed_and_json();
    test_reject_output_overwriting_inputs();
    test_e2e_synthesize_wav_and_windows_safe_cleanup();
    test_ras_full_vocab_top_p_before_top_k_cap();
    test_diagnostics_json_strict_nonfinite_and_invalid_utf8();
    std::printf("test_drama3_e2e_gguf: ALL 11 SUITES PASSED\n");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "test_drama3_e2e_gguf FAILED: %s\n", ex.what());
    return 1;
  }
}
