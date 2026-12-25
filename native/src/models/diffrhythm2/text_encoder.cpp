#include "h3/diffrhythm2_text_encoder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <regex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::diffrhythm2 {

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr std::uintmax_t k_max_weights_bytes = 4ull * 1024 * 1024 * 1024;
constexpr std::uint64_t k_max_header_bytes = 32ull * 1024 * 1024;
constexpr std::uintmax_t k_max_json_bytes = 128ull * 1024 * 1024;
constexpr std::size_t k_probe_chunk_bytes = 1024u * 1024u;
constexpr int k_max_layers = 64;
constexpr int k_max_seq_cap = 4096;
constexpr std::int32_t k_max_phone_id = 499;  // shifted phone ids stay strictly below [start]=500
constexpr const char* k_metaspace = "\xE2\x96\x81";

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("diffrhythm2 text_encoder: " + what); }

std::string ascii_lower(std::string_view s) {
  std::string out(s.size(), '\0');
  for (std::size_t i = 0; i < s.size(); ++i)
    out[i] = (s[i] >= 'A' && s[i] <= 'Z') ? char(s[i] - 'A' + 'a') : s[i];
  return out;
}

struct Utf8Cp {
  std::uint32_t cp = 0;
  std::size_t len = 1;
};

Utf8Cp decode_utf8(std::string_view s, std::size_t pos) {
  const unsigned char b0 = static_cast<unsigned char>(s[pos]);
  if (b0 < 0x80u) return {b0, 1};
  if ((b0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
    const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
    if ((b1 & 0xC0u) == 0x80u) {
      const std::uint32_t cp = (std::uint32_t(b0 & 0x1Fu) << 6) | std::uint32_t(b1 & 0x3Fu);
      if (cp >= 0x80u) return {cp, 2};
    }
  } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
    const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      const std::uint32_t cp = (std::uint32_t(b0 & 0x0Fu) << 12) | (std::uint32_t(b1 & 0x3Fu) << 6) |
                               std::uint32_t(b2 & 0x3Fu);
      if (cp >= 0x800u && !(cp >= 0xD800u && cp <= 0xDFFFu)) return {cp, 3};
    }
  } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
    const unsigned char b1 = static_cast<unsigned char>(s[pos + 1]);
    const unsigned char b2 = static_cast<unsigned char>(s[pos + 2]);
    const unsigned char b3 = static_cast<unsigned char>(s[pos + 3]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
      const std::uint32_t cp = (std::uint32_t(b0 & 0x07u) << 18) | (std::uint32_t(b1 & 0x3Fu) << 12) |
                               (std::uint32_t(b2 & 0x3Fu) << 6) | std::uint32_t(b3 & 0x3Fu);
      if (cp >= 0x10000u && cp <= 0x10FFFFu) return {cp, 4};
    }
  }
  return {0xFFFDu, 1};
}

bool is_unicode_whitespace(std::uint32_t cp) {
  if (cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du)) return true;
  if (cp == 0x85u || cp == 0xA0u || cp == 0x1680u || cp == 0x180Eu) return true;
  if (cp >= 0x2000u && cp <= 0x200Au) return true;
  return cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

std::string_view trim_whitespace(std::string_view s) {
  while (!s.empty()) {
    const Utf8Cp u = decode_utf8(s, 0);
    if (!is_unicode_whitespace(u.cp)) break;
    s.remove_prefix(u.len);
  }
  while (!s.empty()) {
    std::size_t back = s.size() - 1;
    while (back > 0 && (static_cast<unsigned char>(s[back]) & 0xC0u) == 0x80u) --back;
    const Utf8Cp u = decode_utf8(s, back);
    if (back + u.len != s.size() || !is_unicode_whitespace(u.cp)) break;
    s.remove_suffix(u.len);
  }
  return s;
}

std::vector<std::uint8_t> decode_base64(std::string_view in) {
  static constexpr std::array<std::int8_t, 128> k_dec = [] {
    std::array<std::int8_t, 128> t{};
    t.fill(-1);
    for (int i = 0; i < 26; ++i) t[std::size_t('A' + i)] = std::int8_t(i);
    for (int i = 0; i < 26; ++i) t[std::size_t('a' + i)] = std::int8_t(26 + i);
    for (int i = 0; i < 10; ++i) t[std::size_t('0' + i)] = std::int8_t(52 + i);
    t[std::size_t('+')] = 62;
    t[std::size_t('/')] = 63;
    return t;
  }();
  std::vector<std::uint8_t> out;
  out.reserve((in.size() * 3) / 4);
  std::uint32_t acc = 0;
  int bits = 0;
  for (const char ch : in) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c == '=' || c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
    if (c >= 128 || k_dec[c] < 0) fail("invalid base64 byte in precompiled_charsmap");
    acc = (acc << 6) | std::uint32_t(k_dec[c]);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(std::uint8_t((acc >> bits) & 0xFFu));
    }
  }
  return out;
}

float f16_to_f32(std::uint16_t h) {
  const bool neg = (h & 0x8000u) != 0;
  const std::uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
  float x = 0.0f;
  if (exp == 0x1fu) x = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
  else if (exp == 0) x = std::ldexp(float(mant), -24);
  else x = std::ldexp(float(mant | 0x400u), int(exp) - 25);
  return neg ? -x : x;
}

float bf16_to_f32(std::uint16_t h) {
  const std::uint32_t bits = std::uint32_t(h) << 16;
  float x = 0.0f;
  std::memcpy(&x, &bits, sizeof(x));
  return x;
}

float gelu_exact(float x) {
  constexpr float k_inv_sqrt2 = 0.7071067811865475244f;
  return 0.5f * x * (1.0f + std::erff(x * k_inv_sqrt2));
}

json read_json_file(const fs::path& path, const std::string& label) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) fail("missing " + label + " at " + path.string());
  const std::uintmax_t sz = fs::file_size(path, ec);
  if (ec || sz == 0 || sz > k_max_json_bytes) fail("invalid size for " + label + " at " + path.string());
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + label + " at " + path.string());
  std::string text(static_cast<std::size_t>(sz), '\0');
  in.read(text.data(), static_cast<std::streamsize>(text.size()));
  if (in.gcount() != static_cast<std::streamsize>(text.size())) fail("short read on " + label);
  json parsed = json::parse(text, nullptr, false);
  if (parsed.is_discarded() || !parsed.is_object()) fail("invalid JSON object in " + label);
  return parsed;
}

// ---- Bounded safetensors header / tensor reader ----

enum class FloatDtype : std::uint8_t { f32, f16, bf16 };

struct StEntry {
  FloatDtype dtype = FloatDtype::f32;
  std::size_t elem_bytes = 4;
  std::vector<std::int64_t> shape;
  std::size_t count = 0;
  std::uint64_t begin = 0, end = 0;
};

struct StHeader {
  std::uint64_t data_offset = 0;
  std::uint64_t data_bytes = 0;
  std::unordered_map<std::string, StEntry> tensors;
};

StHeader read_safetensors_header(const fs::path& path) {
  std::error_code ec;
  if (!fs::is_regular_file(path, ec)) fail("missing weights file " + path.string());
  const std::uintmax_t file_size = fs::file_size(path, ec);
  if (ec) fail("cannot stat " + path.string());
  if (file_size < 8 || file_size > k_max_weights_bytes) fail("invalid safetensors file size: " + path.string());
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  std::uint64_t hdr_len = 0;
  in.read(reinterpret_cast<char*>(&hdr_len), 8);
  if (in.gcount() != 8) fail("truncated header length in " + path.string());
  if (hdr_len == 0 || hdr_len > k_max_header_bytes || hdr_len > file_size - 8)
    fail("safetensors header exceeds bounds in " + path.string());
  std::string hdr_str(static_cast<std::size_t>(hdr_len), '\0');
  in.read(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  if (in.gcount() != static_cast<std::streamsize>(hdr_str.size())) fail("truncated header in " + path.string());
  json hdr = json::parse(hdr_str, nullptr, false);
  if (hdr.is_discarded() || !hdr.is_object()) fail("unreadable JSON header in " + path.string());

  StHeader out;
  out.data_offset = 8 + hdr_len;
  out.data_bytes = static_cast<std::uint64_t>(file_size) - out.data_offset;
  for (auto it = hdr.begin(); it != hdr.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    if (!it.value().is_object()) fail("malformed tensor entry " + it.key());
    const auto& obj = it.value();
    const auto dt = obj.find("dtype"), sh = obj.find("shape"), off = obj.find("data_offsets");
    if (dt == obj.end() || !dt->is_string() || sh == obj.end() || !sh->is_array() || off == obj.end() ||
        !off->is_array() || off->size() != 2)
      fail("incomplete tensor header for " + it.key());
    StEntry e;
    const std::string dts = dt->get<std::string>();
    if (dts == "F32") {
      e.dtype = FloatDtype::f32;
      e.elem_bytes = 4;
    } else if (dts == "F16") {
      e.dtype = FloatDtype::f16;
      e.elem_bytes = 2;
    } else if (dts == "BF16") {
      e.dtype = FloatDtype::bf16;
      e.elem_bytes = 2;
    } else {
      continue;  // non-float metadata tensors ignored unless explicitly required
    }
    e.count = 1;
    for (const json& dim : *sh) {
      if (!dim.is_number_unsigned()) fail("negative/non-integer dim in " + it.key());
      const std::uint64_t d = dim.get<std::uint64_t>();
      if (d > std::uint64_t(std::numeric_limits<std::int64_t>::max())) fail("dim overflow in " + it.key());
      if (d != 0 && e.count > (k_max_weights_bytes / e.elem_bytes) / d) fail("element count overflow in " + it.key());
      e.shape.push_back(std::int64_t(d));
      e.count *= static_cast<std::size_t>(d);
    }
    if (!(*off)[0].is_number_unsigned() || !(*off)[1].is_number_unsigned()) fail("bad data_offsets in " + it.key());
    e.begin = (*off)[0].get<std::uint64_t>();
    e.end = (*off)[1].get<std::uint64_t>();
    if (e.begin > e.end || e.end > out.data_bytes || e.end - e.begin != std::uint64_t(e.count) * e.elem_bytes)
      fail("data_offsets mismatch in " + it.key());
    out.tensors.emplace(it.key(), std::move(e));
  }
  return out;
}

std::string shape_str(const std::vector<std::int64_t>& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.size(); ++i) out += (i ? "," : "") + std::to_string(s[i]);
  return out + "]";
}

const StEntry& require_tensor(const StHeader& hdr, const std::string& name, const std::vector<std::int64_t>& expected) {
  const auto it = hdr.tensors.find(name);
  if (it == hdr.tensors.end()) fail("missing required tensor '" + name + "'");
  if (it->second.shape != expected)
    fail("tensor '" + name + "' has shape " + shape_str(it->second.shape) + ", expected " + shape_str(expected));
  return it->second;
}

const StEntry* optional_tensor(const StHeader& hdr, const std::string& name, const std::vector<std::int64_t>& expected) {
  const auto it = hdr.tensors.find(name);
  if (it == hdr.tensors.end()) return nullptr;
  if (it->second.shape != expected)
    fail("tensor '" + name + "' has shape " + shape_str(it->second.shape) + ", expected " + shape_str(expected));
  return &it->second;
}

bool raw_elem_finite(FloatDtype dt, const std::uint8_t* p) {
  if (dt == FloatDtype::f32) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, p, 4);
    return (bits & 0x7F800000u) != 0x7F800000u;
  }
  std::uint16_t bits = 0;
  std::memcpy(&bits, p, 2);
  return dt == FloatDtype::f16 ? ((bits & 0x7C00u) != 0x7C00u) : ((bits & 0x7F80u) != 0x7F80u);
}

void validate_tensor_data(std::ifstream& in, std::uint64_t data_offset, const StEntry& e, const std::string& name,
                          std::vector<std::uint8_t>& scratch) {
  const std::size_t total_bytes = e.count * e.elem_bytes;
  if (total_bytes == 0) return;
  const std::size_t step_bytes = (scratch.size() / e.elem_bytes) * e.elem_bytes;
  in.clear();
  in.seekg(static_cast<std::streamoff>(data_offset + e.begin), std::ios::beg);
  std::size_t done = 0;
  while (done < total_bytes) {
    const std::size_t chunk = std::min(step_bytes, total_bytes - done);
    in.read(reinterpret_cast<char*>(scratch.data()), static_cast<std::streamsize>(chunk));
    if (in.gcount() != static_cast<std::streamsize>(chunk)) fail("short read on tensor '" + name + "'");
    for (std::size_t off = 0; off < chunk; off += e.elem_bytes) {
      if (!raw_elem_finite(e.dtype, scratch.data() + off)) fail("non-finite weight in tensor '" + name + "'");
    }
    done += chunk;
  }
}

std::vector<float> decode_f32_tensor(std::ifstream& in, std::uint64_t data_offset, const StEntry& e,
                                     const std::string& name) {
  const std::size_t bytes = e.count * e.elem_bytes;
  std::vector<std::uint8_t> raw(bytes);
  in.seekg(static_cast<std::streamoff>(data_offset + e.begin), std::ios::beg);
  in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes));
  if (in.gcount() != static_cast<std::streamsize>(bytes)) fail("short read on tensor '" + name + "'");
  std::vector<float> out(e.count, 0.0f);
  for (std::size_t i = 0; i < e.count; ++i) {
    if (e.dtype == FloatDtype::f32) {
      std::memcpy(&out[i], raw.data() + i * 4, 4);
    } else {
      std::uint16_t bits = 0;
      std::memcpy(&bits, raw.data() + i * 2, 2);
      out[i] = e.dtype == FloatDtype::f16 ? f16_to_f32(bits) : bf16_to_f32(bits);
    }
    if (!std::isfinite(out[i])) fail("non-finite weight in tensor '" + name + "'");
  }
  return out;
}

// Compact raw table for the large word embedding matrix [vocab, hidden], decoded per-row on demand.
struct RawMatrix {
  FloatDtype dtype = FloatDtype::f32;
  std::size_t elem_bytes = 4;
  int rows = 0, cols = 0;
  std::vector<std::uint8_t> bytes;

  void load(std::ifstream& in, std::uint64_t data_offset, const StEntry& e, const std::string& name) {
    dtype = e.dtype;
    elem_bytes = e.elem_bytes;
    rows = int(e.shape[0]);
    cols = int(e.shape[1]);
    bytes.resize(e.count * e.elem_bytes);
    in.seekg(static_cast<std::streamoff>(data_offset + e.begin), std::ios::beg);
    in.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (in.gcount() != static_cast<std::streamsize>(bytes.size())) fail("short read on tensor '" + name + "'");
    for (std::size_t off = 0; off < bytes.size(); off += elem_bytes) {
      if (!raw_elem_finite(dtype, bytes.data() + off)) fail("non-finite weight in tensor '" + name + "'");
    }
  }

  void row_into(int r, float* dst) const {
    if (r < 0 || r >= rows) fail("embedding row " + std::to_string(r) + " out of range");
    const std::uint8_t* src = bytes.data() + std::size_t(r) * std::size_t(cols) * elem_bytes;
    for (int c = 0; c < cols; ++c) {
      if (dtype == FloatDtype::f32) {
        std::memcpy(&dst[c], src + std::size_t(c) * 4, 4);
      } else {
        std::uint16_t bits = 0;
        std::memcpy(&bits, src + std::size_t(c) * 2, 2);
        dst[c] = dtype == FloatDtype::f16 ? f16_to_f32(bits) : bf16_to_f32(bits);
      }
      if (!std::isfinite(dst[c])) fail("non-finite word embedding at row " + std::to_string(r));
    }
  }
};

void validate_config(const TextEncoderConfig& cfg, int expected_cond_dim) {
  if (cfg.format != k_text_encoder_format)
    fail("unsupported format '" + cfg.format + "', expected '" + std::string(k_text_encoder_format) + "'");
  if (cfg.dim_latent <= 0) fail("dim_latent must be positive");
  if (expected_cond_dim > 0 && cfg.dim_latent != expected_cond_dim)
    fail("dim_latent " + std::to_string(cfg.dim_latent) + " does not match DiT cond_dim " +
         std::to_string(expected_cond_dim));
  const auto& r = cfg.roberta;
  if (r.vocab_size <= 3 || r.hidden_size <= 0 || r.num_hidden_layers <= 0 || r.num_hidden_layers > k_max_layers ||
      r.num_attention_heads <= 0 || r.hidden_size % r.num_attention_heads != 0 || r.intermediate_size <= 0 ||
      r.max_position_embeddings <= r.pad_token_id + 3 || r.type_vocab_size <= 0 || r.layer_norm_eps <= 0.0f)
    fail("invalid roberta config dimensions");
  if (r.bos_token_id < 0 || r.bos_token_id >= r.vocab_size || r.eos_token_id < 0 || r.eos_token_id >= r.vocab_size ||
      r.unk_token_id < 0 || r.unk_token_id >= r.vocab_size || r.pad_token_id < 0 || r.pad_token_id >= r.vocab_size)
    fail("roberta special token ids out of vocab range");
  const auto& m = cfg.mulan;
  if (m.dim <= 0 || m.tf_depth < 0 || m.tf_depth > k_max_layers || m.heads <= 0 || m.dim_head <= 0 ||
      m.ff_hidden <= 0 || m.max_seq_len <= 0 || m.max_seq_len > k_max_seq_cap || m.layer_norm_eps <= 0.0f)
    fail("invalid mulan head config dimensions");
  if (!m.has_pre_proj && m.dim != r.hidden_size)
    fail("mulan.dim " + std::to_string(m.dim) + " != roberta.hidden_size " + std::to_string(r.hidden_size) +
         " with has_pre_proj=false");
  if (m.ff_activation != "geglu" && m.ff_activation != "gelu")
    fail("mulan.ff_activation must be 'geglu' or 'gelu', got '" + m.ff_activation + "'");
  if (m.pooling != "mean" && m.pooling != "cls")
    fail("mulan.pooling must be 'mean' or 'cls', got '" + m.pooling + "'");
}

std::vector<std::pair<std::string, const StEntry*>> validate_weights_header(const StHeader& hdr,
                                                                            const TextEncoderConfig& cfg) {
  std::vector<std::pair<std::string, const StEntry*>> checked;
  auto req = [&](const std::string& name, const std::vector<std::int64_t>& shape) {
    checked.emplace_back(name, &require_tensor(hdr, name, shape));
  };
  auto opt = [&](const std::string& name, const std::vector<std::int64_t>& shape) {
    if (const StEntry* e = optional_tensor(hdr, name, shape)) checked.emplace_back(name, e);
  };

  const auto& r = cfg.roberta;
  const auto& m = cfg.mulan;
  const std::int64_t rh = r.hidden_size, ri = r.intermediate_size;
  req("roberta.embeddings.word_embeddings.weight", {r.vocab_size, rh});
  req("roberta.embeddings.position_embeddings.weight", {r.max_position_embeddings, rh});
  req("roberta.embeddings.token_type_embeddings.weight", {r.type_vocab_size, rh});
  req("roberta.embeddings.LayerNorm.weight", {rh});
  req("roberta.embeddings.LayerNorm.bias", {rh});
  for (int l = 0; l < r.num_hidden_layers; ++l) {
    const std::string p = "roberta.encoder.layer." + std::to_string(l) + ".";
    for (const char* proj : {"query", "key", "value"}) {
      req(p + "attention.self." + proj + ".weight", {rh, rh});
      req(p + "attention.self." + proj + ".bias", {rh});
    }
    req(p + "attention.output.dense.weight", {rh, rh});
    req(p + "attention.output.dense.bias", {rh});
    req(p + "attention.output.LayerNorm.weight", {rh});
    req(p + "attention.output.LayerNorm.bias", {rh});
    req(p + "intermediate.dense.weight", {ri, rh});
    req(p + "intermediate.dense.bias", {ri});
    req(p + "output.dense.weight", {rh, ri});
    req(p + "output.dense.bias", {rh});
    req(p + "output.LayerNorm.weight", {rh});
    req(p + "output.LayerNorm.bias", {rh});
  }

  const std::int64_t md = m.dim, inner = std::int64_t(m.heads) * m.dim_head;
  const std::int64_t ff_w1_rows = m.ff_activation == "geglu" ? std::int64_t(2) * m.ff_hidden : std::int64_t(m.ff_hidden);
  if (m.has_pre_proj) {
    req("mulan.pre_proj.weight", {md, rh});
    opt("mulan.pre_proj.bias", {md});
  }
  if (m.has_cls_token) req("mulan.cls_token", {md});
  if (m.has_pos_emb) req("mulan.pos_emb.weight", {m.max_seq_len, md});
  for (int l = 0; l < m.tf_depth; ++l) {
    const std::string p = "mulan.layers." + std::to_string(l) + ".";
    req(p + "attn.norm.weight", {md});
    opt(p + "attn.norm.bias", {md});
    req(p + "attn.to_q.weight", {inner, md});
    opt(p + "attn.to_q.bias", {inner});
    req(p + "attn.to_kv.weight", {2 * inner, md});
    opt(p + "attn.to_kv.bias", {2 * inner});
    if (m.qk_norm) {
      req(p + "attn.q_scale", {m.dim_head});
      req(p + "attn.k_scale", {m.dim_head});
    }
    req(p + "attn.to_out.weight", {md, inner});
    opt(p + "attn.to_out.bias", {md});
    req(p + "ff.norm.weight", {md});
    opt(p + "ff.norm.bias", {md});
    req(p + "ff.w1.weight", {ff_w1_rows, md});
    opt(p + "ff.w1.bias", {ff_w1_rows});
    req(p + "ff.w2.weight", {md, m.ff_hidden});
    opt(p + "ff.w2.bias", {md});
  }
  if (m.has_final_norm) {
    req("mulan.norm.weight", {md});
    opt("mulan.norm.bias", {md});
  }
  req("mulan.to_latents.weight", {cfg.dim_latent, md});
  opt("mulan.to_latents.bias", {cfg.dim_latent});
  return checked;
}

// ---- SentencePiece Unigram tokenizer (HuggingFace tokenizer.json) ----

struct PrecompiledCharsMap {
  std::vector<std::uint32_t> trie;
  std::string pool;

  void parse(std::string_view b64) {
    trie.clear();
    pool.clear();
    if (b64.empty()) return;
    const std::vector<std::uint8_t> blob = decode_base64(b64);
    if (blob.empty()) return;
    if (blob.size() < 4) fail("precompiled_charsmap too short");
    std::uint32_t trie_bytes = 0;
    std::memcpy(&trie_bytes, blob.data(), 4);
    if (trie_bytes % 4 != 0 || 4u + std::size_t(trie_bytes) > blob.size())
      fail("precompiled_charsmap trie size out of bounds");
    trie.resize(trie_bytes / 4);
    if (trie_bytes > 0) std::memcpy(trie.data(), blob.data() + 4, trie_bytes);
    pool.assign(reinterpret_cast<const char*>(blob.data() + 4 + trie_bytes), blob.size() - 4 - trie_bytes);
  }

  std::string apply(std::string_view input) const {
    if (trie.empty()) return std::string(input);
    const auto offset = [](std::uint32_t u) -> std::uint32_t {
      return (u >> 10) << ((u & (1u << 9)) >> 6);
    };
    const auto has_leaf = [](std::uint32_t u) -> bool { return ((u >> 8) & 1u) != 0; };
    const auto label = [](std::uint32_t u) -> std::uint32_t { return u & ((1u << 31) | 0xFFu); };

    std::string out;
    out.reserve(input.size() + 16);
    for (std::size_t i = 0; i < input.size();) {
      std::size_t best_len = 0;
      std::size_t best_val = std::string::npos;
      std::size_t node_pos = offset(trie[0]);
      for (std::size_t k = 0; i + k < input.size(); ++k) {
        const unsigned char c = static_cast<unsigned char>(input[i + k]);
        if (c == 0) break;
        node_pos ^= std::size_t(c);
        if (node_pos >= trie.size()) break;
        const std::uint32_t unit = trie[node_pos];
        if (label(unit) != std::uint32_t(c)) break;
        node_pos ^= std::size_t(offset(unit));
        if (has_leaf(unit) && node_pos < trie.size()) {
          const std::size_t val = std::size_t(trie[node_pos] & 0x7FFFFFFFu);
          if (val < pool.size()) {
            best_len = k + 1;
            best_val = val;
          }
        }
      }
      if (best_len > 0 && best_val != std::string::npos) {
        const std::size_t nul = pool.find('\0', best_val);
        const std::size_t rep_len = (nul == std::string::npos) ? (pool.size() - best_val) : (nul - best_val);
        out.append(pool.data() + best_val, rep_len);
        i += best_len;
      } else {
        const Utf8Cp u = decode_utf8(input, i);
        out.append(input.data() + i, u.len);
        i += u.len;
      }
    }
    return out;
  }
};

struct NormalizerOp {
  enum class Kind : std::uint8_t { precompiled, replace_str, replace_ws_run, replace_space2, replace_regex, strip, nfkc, lower };
  Kind kind = Kind::nfkc;
  PrecompiledCharsMap precompiled;
  std::string pattern;
  std::string content;
  bool strip_left = true;
  bool strip_right = true;

  std::string apply(std::string_view s) const {
    switch (kind) {
      case Kind::precompiled:
        return precompiled.apply(s);
      case Kind::replace_str: {
        if (pattern.empty()) return std::string(s);
        std::string out;
        out.reserve(s.size());
        std::size_t pos = 0;
        while (pos < s.size()) {
          const std::size_t hit = s.find(pattern, pos);
          if (hit == std::string_view::npos) {
            out.append(s.data() + pos, s.size() - pos);
            break;
          }
          out.append(s.data() + pos, hit - pos);
          out += content;
          pos = hit + pattern.size();
        }
        return out;
      }
      case Kind::replace_ws_run: {
        std::string out;
        out.reserve(s.size());
        bool in_ws = false;
        for (std::size_t i = 0; i < s.size();) {
          const Utf8Cp u = decode_utf8(s, i);
          if (is_unicode_whitespace(u.cp)) {
            if (!in_ws) {
              out += content;
              in_ws = true;
            }
          } else {
            in_ws = false;
            out.append(s.data() + i, u.len);
          }
          i += u.len;
        }
        return out;
      }
      case Kind::replace_space2: {
        std::string out;
        out.reserve(s.size());
        for (std::size_t i = 0; i < s.size();) {
          if (s[i] == ' ') {
            std::size_t j = i;
            while (j < s.size() && s[j] == ' ') ++j;
            if (j - i >= 2) out += content;
            else out.push_back(' ');
            i = j;
          } else {
            out.push_back(s[i++]);
          }
        }
        return out;
      }
      case Kind::replace_regex: {
        try {
          return std::regex_replace(std::string(s), std::regex(pattern), content);
        } catch (const std::regex_error&) {
          return std::string(s);
        }
      }
      case Kind::strip: {
        std::string_view v = s;
        if (strip_left) {
          while (!v.empty()) {
            const Utf8Cp u = decode_utf8(v, 0);
            if (!is_unicode_whitespace(u.cp)) break;
            v.remove_prefix(u.len);
          }
        }
        if (strip_right) {
          while (!v.empty()) {
            std::size_t back = v.size() - 1;
            while (back > 0 && (static_cast<unsigned char>(v[back]) & 0xC0u) == 0x80u) --back;
            const Utf8Cp u = decode_utf8(v, back);
            if (back + u.len != v.size() || !is_unicode_whitespace(u.cp)) break;
            v.remove_suffix(u.len);
          }
        }
        return std::string(v);
      }
      case Kind::nfkc: {
        std::string out;
        out.reserve(s.size());
        for (std::size_t i = 0; i < s.size();) {
          const Utf8Cp u = decode_utf8(s, i);
          if (u.cp == 0xFEFFu || (u.cp >= 0x200Bu && u.cp <= 0x200Du)) {
            // Strip zero-width format characters.
          } else if (is_unicode_whitespace(u.cp)) {
            out.push_back(' ');
          } else if (u.cp >= 0xFF01u && u.cp <= 0xFF5Eu) {
            out.push_back(char(u.cp - 0xFF01u + 0x21u));
          } else {
            out.append(s.data() + i, u.len);
          }
          i += u.len;
        }
        return out;
      }
      case Kind::lower:
        return ascii_lower(s);
    }
    return std::string(s);
  }
};

void parse_normalizer(const json& node, std::vector<NormalizerOp>& ops) {
  if (!node.is_object()) return;
  const std::string type = node.value("type", "");
  if (type == "Sequence") {
    if (const auto it = node.find("normalizers"); it != node.end() && it->is_array()) {
      for (const json& child : *it) parse_normalizer(child, ops);
    }
  } else if (type == "Precompiled") {
    NormalizerOp op;
    op.kind = NormalizerOp::Kind::precompiled;
    if (const auto it = node.find("precompiled_charsmap"); it != node.end() && it->is_string())
      op.precompiled.parse(it->get<std::string>());
    ops.push_back(std::move(op));
  } else if (type == "Replace") {
    const auto pit = node.find("pattern");
    const auto cit = node.find("content");
    if (pit == node.end() || !pit->is_object() || cit == node.end() || !cit->is_string()) return;
    NormalizerOp op;
    op.content = cit->get<std::string>();
    if (const auto sit = pit->find("String"); sit != pit->end() && sit->is_string()) {
      op.kind = NormalizerOp::Kind::replace_str;
      op.pattern = sit->get<std::string>();
      ops.push_back(std::move(op));
    } else if (const auto rit = pit->find("Regex"); rit != pit->end() && rit->is_string()) {
      const std::string rx = rit->get<std::string>();
      if (rx == " {2,}") {
        op.kind = NormalizerOp::Kind::replace_space2;
      } else if (rx == "\\s+" || rx == "[\\s]+") {
        op.kind = NormalizerOp::Kind::replace_ws_run;
      } else {
        op.kind = NormalizerOp::Kind::replace_regex;
        op.pattern = rx;
      }
      ops.push_back(std::move(op));
    }
  } else if (type == "Strip") {
    NormalizerOp op;
    op.kind = NormalizerOp::Kind::strip;
    op.strip_left = node.value("strip_left", true);
    op.strip_right = node.value("strip_right", true);
    ops.push_back(std::move(op));
  } else if (type == "NFKC" || type == "NFC") {
    NormalizerOp op;
    op.kind = NormalizerOp::Kind::nfkc;
    ops.push_back(std::move(op));
  } else if (type == "Lowercase") {
    NormalizerOp op;
    op.kind = NormalizerOp::Kind::lower;
    ops.push_back(std::move(op));
  }
}

struct UnigramTokenizer {
  struct Entry {
    std::int32_t id = 0;
    double score = 0.0;
  };
  enum class PrependScheme : std::uint8_t { always, first, never };

  std::unordered_map<std::string, Entry> pieces;
  std::size_t max_piece_bytes = 0;
  int vocab_size = 0;
  std::int32_t bos_id = 0, eos_id = 2, unk_id = 3, pad_id = 1;
  std::vector<NormalizerOp> normalizers;
  bool use_whitespace_split = false;
  bool use_metaspace = true;
  std::string metaspace_rep = k_metaspace;
  PrependScheme prepend_scheme = PrependScheme::always;
  bool metaspace_split = true;

  void parse_pre_tokenizer(const json& node) {
    if (!node.is_object()) return;
    const std::string type = node.value("type", "");
    if (type == "Sequence") {
      if (const auto it = node.find("pretokenizers"); it != node.end() && it->is_array()) {
        for (const json& child : *it) parse_pre_tokenizer(child);
      }
    } else if (type == "WhitespaceSplit" || type == "Whitespace") {
      use_whitespace_split = true;
    } else if (type == "Metaspace") {
      use_metaspace = true;
      if (const auto rit = node.find("replacement"); rit != node.end() && rit->is_string() && !rit->get<std::string>().empty())
        metaspace_rep = rit->get<std::string>();
      if (const auto sit = node.find("prepend_scheme"); sit != node.end() && sit->is_string()) {
        const std::string ps = sit->get<std::string>();
        if (ps == "never") prepend_scheme = PrependScheme::never;
        else if (ps == "first") prepend_scheme = PrependScheme::first;
        else prepend_scheme = PrependScheme::always;
      } else if (const auto ait = node.find("add_prefix_space"); ait != node.end() && ait->is_boolean()) {
        prepend_scheme = ait->get<bool>() ? PrependScheme::always : PrependScheme::never;
      }
      if (const auto spit = node.find("split"); spit != node.end() && spit->is_boolean())
        metaspace_split = spit->get<bool>();
    }
  }

  void load(const fs::path& path, const RobertaConfig& r) {
    const json j = read_json_file(path, "tokenizer.json");
    const auto mit = j.find("model");
    if (mit == j.end() || !mit->is_object()) fail("tokenizer.json missing 'model' object");
    const std::string type = mit->value("type", "");
    if (type != "Unigram") fail("tokenizer.json model.type must be 'Unigram', got '" + type + "'");
    const auto vit = mit->find("vocab");
    if (vit == mit->end() || !vit->is_array() || vit->empty()) fail("tokenizer.json missing model.vocab array");
    if (int(vit->size()) != r.vocab_size)
      fail("tokenizer.json vocab size " + std::to_string(vit->size()) + " != roberta.vocab_size " +
           std::to_string(r.vocab_size));
    if (const auto uit = mit->find("unk_id"); uit != mit->end() && uit->is_number_integer()) {
      if (uit->get<int>() != r.unk_token_id)
        fail("tokenizer.json model.unk_id " + std::to_string(uit->get<int>()) + " != roberta.unk_token_id " +
             std::to_string(r.unk_token_id));
    }

    pieces.clear();
    pieces.reserve(vit->size());
    max_piece_bytes = 0;
    for (std::size_t i = 0; i < vit->size(); ++i) {
      const json& item = (*vit)[i];
      if (!item.is_array() || item.size() != 2 || !item[0].is_string() || !item[1].is_number())
        fail("tokenizer.json malformed vocab entry at " + std::to_string(i));
      const std::string piece = item[0].get<std::string>();
      const double score = item[1].get<double>();
      if (!piece.empty()) {
        pieces.emplace(piece, Entry{std::int32_t(i), score});
        max_piece_bytes = std::max(max_piece_bytes, piece.size());
      }
    }
    vocab_size = r.vocab_size;
    bos_id = r.bos_token_id;
    eos_id = r.eos_token_id;
    unk_id = r.unk_token_id;
    pad_id = r.pad_token_id;

    normalizers.clear();
    if (const auto nit = j.find("normalizer"); nit != j.end() && !nit->is_null()) parse_normalizer(*nit, normalizers);

    use_whitespace_split = false;
    use_metaspace = true;
    metaspace_rep = k_metaspace;
    prepend_scheme = PrependScheme::always;
    metaspace_split = true;
    if (const auto pit = j.find("pre_tokenizer"); pit != j.end() && !pit->is_null()) {
      use_metaspace = false;
      parse_pre_tokenizer(*pit);
      if (!use_metaspace && !use_whitespace_split) use_metaspace = true;
    }
  }

  std::vector<std::string> pretokenize(std::string_view raw) const {
    std::string text(raw);
    for (const NormalizerOp& op : normalizers) text = op.apply(text);

    // Strip leading/trailing Unicode whitespace (SentencePiece remove_extra_whitespaces behavior).
    const std::string_view trimmed = trim_whitespace(text);
    if (trimmed.empty()) return {};

    auto split_metaspace = [&](const std::string& s, std::vector<std::string>& dst) {
      if (!metaspace_split) {
        dst.push_back(s);
        return;
      }
      const std::size_t rep_len = metaspace_rep.size();
      std::size_t start = 0;
      while (start < s.size()) {
        const std::size_t search_from =
            (s.compare(start, rep_len, metaspace_rep) == 0) ? (start + rep_len) : (start + 1);
        const std::size_t next =
            (search_from < s.size()) ? s.find(metaspace_rep, search_from) : std::string::npos;
        if (next == std::string::npos) {
          dst.push_back(s.substr(start));
          break;
        }
        dst.push_back(s.substr(start, next - start));
        start = next;
      }
    };

    std::vector<std::string> segments;
    if (use_whitespace_split) {
      std::string cur;
      for (std::size_t i = 0; i < trimmed.size();) {
        const Utf8Cp u = decode_utf8(trimmed, i);
        if (is_unicode_whitespace(u.cp)) {
          if (!cur.empty()) {
            segments.push_back(std::move(cur));
            cur.clear();
          }
        } else {
          cur.append(trimmed.data() + i, u.len);
        }
        i += u.len;
      }
      if (!cur.empty()) segments.push_back(std::move(cur));
      if (use_metaspace) {
        std::vector<std::string> out;
        for (std::size_t k = 0; k < segments.size(); ++k) {
          const bool add = (prepend_scheme == PrependScheme::always) || (prepend_scheme == PrependScheme::first && k == 0);
          std::string seg = segments[k];
          if (add && seg.compare(0, metaspace_rep.size(), metaspace_rep) != 0)
            seg = metaspace_rep + seg;
          split_metaspace(seg, out);
        }
        return out;
      }
      return segments;
    }

    if (!use_metaspace) {
      segments.emplace_back(trimmed);
      return segments;
    }

    // Hugging Face Metaspace: replaces ASCII space ' ' with metaspace_rep (leaving interior NBSP etc. intact
    // unless normalized earlier), prepends if configured, and splits before metaspace_rep when split=true.
    std::string joined;
    joined.reserve(trimmed.size() + 16);
    const bool add_prefix = (prepend_scheme == PrependScheme::always) || (prepend_scheme == PrependScheme::first);
    if (add_prefix && trimmed.compare(0, metaspace_rep.size(), metaspace_rep) != 0) joined += metaspace_rep;
    for (std::size_t i = 0; i < trimmed.size();) {
      const Utf8Cp u = decode_utf8(trimmed, i);
      if (u.cp == ' ') {
        joined += metaspace_rep;
      } else {
        joined.append(trimmed.data() + i, u.len);
      }
      i += u.len;
    }
    split_metaspace(joined, segments);
    return segments;
  }

  void encode_segment(std::string_view seg, std::vector<std::int32_t>& out) const {
    if (seg.empty()) return;
    std::vector<std::size_t> pos;
    pos.reserve(seg.size() + 1);
    for (std::size_t i = 0; i < seg.size();) {
      pos.push_back(i);
      i += decode_utf8(seg, i).len;
    }
    pos.push_back(seg.size());

    const std::size_t n = pos.size() - 1;
    constexpr double k_neg_inf = -1e300;
    constexpr double k_unk_penalty = -100.0;
    std::vector<double> best(n + 1, k_neg_inf);
    std::vector<std::size_t> prev(n + 1, 0);
    std::vector<std::int32_t> tok(n + 1, unk_id);
    best[0] = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
      if (best[i] <= k_neg_inf * 0.5) continue;
      bool matched = false;
      for (std::size_t j = i + 1; j <= n; ++j) {
        const std::size_t byte_len = pos[j] - pos[i];
        if (byte_len > max_piece_bytes) break;
        const auto it = pieces.find(std::string(seg.substr(pos[i], byte_len)));
        if (it != pieces.end()) {
          matched = true;
          const double cand = best[i] + it->second.score;
          if (cand > best[j]) {
            best[j] = cand;
            prev[j] = i;
            tok[j] = it->second.id;
          }
        }
      }
      if (!matched) {
        const double cand = best[i] + k_unk_penalty;
        if (cand > best[i + 1]) {
          best[i + 1] = cand;
          prev[i + 1] = i;
          tok[i + 1] = unk_id;
        }
      }
    }

    std::vector<std::int32_t> rev;
    for (std::size_t cur = n; cur > 0; cur = prev[cur]) rev.push_back(tok[cur]);
    std::reverse(rev.begin(), rev.end());
    for (const std::int32_t id : rev) {
      if (id == unk_id && !out.empty() && out.back() == unk_id) continue;  // SentencePiece fuse_unk
      out.push_back(id);
    }
  }

  std::vector<std::int32_t> encode(std::string_view raw, int max_tokens) const {
    if (max_tokens < 2) fail("max_tokens must be >= 2");
    const std::vector<std::string> segments = pretokenize(raw);
    std::vector<std::int32_t> body;
    for (const std::string& seg : segments) encode_segment(seg, body);
    const std::size_t room = static_cast<std::size_t>(max_tokens - 2);
    if (body.size() > room) body.resize(room);
    std::vector<std::int32_t> ids;
    ids.reserve(body.size() + 2);
    ids.push_back(bos_id);
    ids.insert(ids.end(), body.begin(), body.end());
    ids.push_back(eos_id);
    return ids;
  }
};

// ---- DiffRhythm 2 lyric phone vocab / lexicon (ASLP-lab/DiffRhythm2 g2p) ----

struct LyricTable {
  bool loaded = false;
  std::unordered_map<std::string, std::vector<std::int32_t>> words;
  std::unordered_map<std::string, std::vector<std::int32_t>> chars;
  std::unordered_map<std::string, std::vector<std::int32_t>> graphemes;
  std::int32_t word_sep_id = 0;
  int vocab_count = 0;

  static void validate_phone_list(const json& arr, int max_phone_id, std::vector<std::int32_t>& out,
                                  const std::string& ctx) {
    if (!arr.is_array() || arr.empty()) fail(ctx + " must be a non-empty array of phone ids");
    out.clear();
    out.reserve(arr.size());
    for (const json& v : arr) {
      if (!v.is_number_integer()) fail(ctx + " contains a non-integer phone id");
      const std::int64_t id = v.get<std::int64_t>();
      if (id < 1 || id > max_phone_id)
        fail(ctx + " phone id " + std::to_string(id) + " outside [1, " + std::to_string(max_phone_id) + "]");
      out.push_back(std::int32_t(id));
    }
  }

  void load(const fs::path& dir) {
    loaded = false;
    words.clear();
    chars.clear();
    graphemes.clear();
    word_sep_id = 0;
    vocab_count = 0;

    const json vj = read_json_file(dir / "lyric_vocab.json", "lyric_vocab.json");
    const json* vmap = &vj;
    if (const auto it = vj.find("vocab"); it != vj.end() && it->is_object()) vmap = &*it;
    if (vmap->empty()) fail("lyric_vocab.json is empty");
    int max_shifted = 0;
    std::int32_t vocab_sep = 0;
    std::int32_t vocab_comma = 0;
    for (auto it = vmap->begin(); it != vmap->end(); ++it) {
      if (!it.value().is_number_integer()) fail("lyric_vocab.json has non-integer id for '" + it.key() + "'");
      const std::int64_t raw = it.value().get<std::int64_t>();
      if (raw < 0 || raw >= k_max_phone_id)
        fail("lyric_vocab.json raw phone id " + std::to_string(raw) + " outside [0, " +
             std::to_string(k_max_phone_id - 1) + "]");
      const int shifted = int(raw) + 1;
      max_shifted = std::max(max_shifted, shifted);
      if (it.key() == "_") vocab_sep = std::int32_t(shifted);
      if (it.key() == ",") vocab_comma = std::int32_t(shifted);
      ++vocab_count;
    }

    const json lj = read_json_file(dir / "lyric_lexicon.json", "lyric_lexicon.json");
    if (const auto sit = lj.find("word_separator_id"); sit != lj.end()) {
      if (!sit->is_number_integer()) fail("lyric_lexicon.json 'word_separator_id' must be an integer");
      const std::int64_t sid = sit->get<std::int64_t>();
      if (sid < 1 || sid > max_shifted)
        fail("lyric_lexicon.json 'word_separator_id' " + std::to_string(sid) + " outside [1, " +
             std::to_string(max_shifted) + "]");
      if (vocab_sep > 0 && std::int32_t(sid) != vocab_sep)
        fail("lyric_lexicon.json 'word_separator_id' " + std::to_string(sid) + " != lyric_vocab.json '_' id " +
             std::to_string(vocab_sep));
      word_sep_id = std::int32_t(sid);
    } else {
      word_sep_id = vocab_sep;
    }
    if (word_sep_id <= 0) fail("lyric_vocab.json missing word separator '_' token (and lyric_lexicon.json missing 'word_separator_id')");

    auto load_map = [&](const char* key, std::unordered_map<std::string, std::vector<std::int32_t>>& dst, bool req) {
      const auto it = lj.find(key);
      if (it == lj.end()) {
        if (req) fail("lyric_lexicon.json missing '" + std::string(key) + "' object");
        return;
      }
      if (!it->is_object()) fail("lyric_lexicon.json '" + std::string(key) + "' must be an object");
      dst.reserve(it->size());
      for (auto e = it->begin(); e != it->end(); ++e) {
        std::vector<std::int32_t> ids;
        validate_phone_list(e.value(), max_shifted, ids, std::string("lyric_lexicon.") + key + "[" + e.key() + "]");
        dst.emplace(e.key(), std::move(ids));
      }
    };
    load_map("words", words, false);
    load_map("chars", chars, false);
    load_map("graphemes", graphemes, false);
    if (vocab_comma > 0) {
      chars.try_emplace(",", std::vector<std::int32_t>{vocab_comma});
      chars.try_emplace("\xEF\xBC\x8C", std::vector<std::int32_t>{vocab_comma});
    }
    if (words.empty() && chars.empty())
      fail("lyric_lexicon.json must populate at least one of 'words' or 'chars'");
    loaded = true;
  }

  std::vector<std::int32_t> encode_line(std::string_view line) const {
    enum class Script : std::uint8_t { none, en, zh };
    std::vector<std::int32_t> out;
    bool has_emitted = false;
    bool pending_sep = false;
    Script last_script = Script::none;

    auto emit_boundary = [&](Script next_script) {
      if (has_emitted && (pending_sep || (last_script != Script::none && last_script != next_script)))
        out.push_back(word_sep_id);
      pending_sep = false;
      has_emitted = true;
      last_script = next_script;
    };

    std::size_t i = 0;
    while (i < line.size()) {
      const Utf8Cp u = decode_utf8(line, i);
      if (is_unicode_whitespace(u.cp)) {
        if (has_emitted && last_script != Script::none) pending_sep = true;
        i += u.len;
        continue;
      }
      if (u.len == 1) {
        const unsigned char c = static_cast<unsigned char>(line[i]);
        if (c == ',' || c == '.' || c == '!' || c == '?' || c == ';' || c == ':' || c == '"' || c == '(' ||
            c == ')' || c == '-') {
          const std::string punc(1, char(c));
          if (const auto pit = chars.find(punc); pit != chars.end()) {
            out.insert(out.end(), pit->second.begin(), pit->second.end());
            has_emitted = true;
            pending_sep = false;
            last_script = Script::none;
          } else if (has_emitted) {
            pending_sep = true;
          }
          ++i;
          continue;
        }
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) {
          const std::size_t start = i;
          while (i < line.size()) {
            const unsigned char ch = static_cast<unsigned char>(line[i]);
            if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || ch == '\'') ++i;
            else break;
          }
          const std::string word = ascii_lower(line.substr(start, i - start));
          if (const auto it = words.find(word); it != words.end()) {
            emit_boundary(Script::en);
            out.insert(out.end(), it->second.begin(), it->second.end());
            continue;
          }
          std::vector<std::int32_t> g_ids;
          for (char ch : word) {
            if (ch == '\'') continue;
            const std::string key(1, ch);
            if (const auto gi = graphemes.find(key); gi != graphemes.end())
              g_ids.insert(g_ids.end(), gi->second.begin(), gi->second.end());
          }
          if (g_ids.empty())
            throw std::invalid_argument("diffrhythm2: lyric word '" + word + "' not found in lyric_lexicon.json");
          emit_boundary(Script::en);
          out.insert(out.end(), g_ids.begin(), g_ids.end());
          continue;
        }
      }

      const std::string ch_str(line.data() + i, u.len);
      i += u.len;
      if (const auto it = chars.find(ch_str); it != chars.end()) {
        const bool is_punc = (ch_str == "\xEF\xBC\x8C" || ch_str == "\xE3\x80\x82" || ch_str == "\xEF\xBC\x81" ||
                              ch_str == "\xEF\xBC\x9F" || ch_str == "\xE3\x80\x81" || ch_str == "\xEF\xBC\x9B" ||
                              ch_str == "\xEF\xBC\x9A");
        if (is_punc) {
          out.insert(out.end(), it->second.begin(), it->second.end());
          has_emitted = true;
          pending_sep = false;
          last_script = Script::none;
        } else {
          emit_boundary(Script::zh);
          out.insert(out.end(), it->second.begin(), it->second.end());
        }
      } else if (u.len > 1) {
        if (ch_str == "\xEF\xBC\x8C" || ch_str == "\xE3\x80\x82" || ch_str == "\xEF\xBC\x81" ||
            ch_str == "\xEF\xBC\x9F" || ch_str == "\xE3\x80\x81" || ch_str == "\xEF\xBC\x9B" ||
            ch_str == "\xEF\xBC\x9A" || ch_str == "\xE2\x80\x9C" || ch_str == "\xE2\x80\x9D" ||
            ch_str == "\xE2\x80\x98" || ch_str == "\xE2\x80\x99" || ch_str == "\xEF\xBC\x88" ||
            ch_str == "\xEF\xBC\x89") {
          if (ch_str == "\xEF\xBC\x8C") {
            if (const auto cit = chars.find(","); cit != chars.end()) {
              out.insert(out.end(), cit->second.begin(), cit->second.end());
              has_emitted = true;
              pending_sep = false;
              last_script = Script::none;
              continue;
            }
          }
          if (has_emitted) pending_sep = true;
          continue;
        }
        throw std::invalid_argument("diffrhythm2: lyric character '" + ch_str + "' not found in lyric_lexicon.json");
      }
    }
    return out;
  }
};

// ---- Pure C++20 FP32 neural network ops ----

struct Linear {
  int out = 0, in = 0;
  std::vector<float> weight;  // [out, in] row-major
  std::vector<float> bias;    // [out] or empty
};

struct LayerNorm {
  int dim = 0;
  std::vector<float> weight;  // [dim]
  std::vector<float> bias;    // [dim] or empty
};

void linear_forward(const float* x, int rows, const Linear& l, float* y) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + std::size_t(r) * l.in;
    float* yr = y + std::size_t(r) * l.out;
    for (int o = 0; o < l.out; ++o) {
      const float* wr = l.weight.data() + std::size_t(o) * l.in;
      double acc = l.bias.empty() ? 0.0 : double(l.bias[std::size_t(o)]);
      for (int i = 0; i < l.in; ++i) acc += double(xr[i]) * double(wr[i]);
      yr[o] = float(acc);
    }
  }
}

void layernorm_forward(const float* x, int rows, const LayerNorm& ln, float eps, float* y) {
  const int d = ln.dim;
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + std::size_t(r) * d;
    float* yr = y + std::size_t(r) * d;
    double mean = 0.0;
    for (int c = 0; c < d; ++c) mean += double(xr[c]);
    mean /= double(d);
    double var = 0.0;
    for (int c = 0; c < d; ++c) {
      const double diff = double(xr[c]) - mean;
      var += diff * diff;
    }
    var /= double(d);
    const double inv = 1.0 / std::sqrt(var + double(eps));
    for (int c = 0; c < d; ++c) {
      const double norm = (double(xr[c]) - mean) * inv;
      const double b = ln.bias.empty() ? 0.0 : double(ln.bias[std::size_t(c)]);
      yr[c] = float(norm * double(ln.weight[std::size_t(c)]) + b);
    }
  }
}

void multihead_attn(const float* q, const float* k, const float* v, int rows, int heads, int dim_head, float scale,
                    const std::vector<float>* q_scale, const std::vector<float>* k_scale, float* out) {
  const int inner = heads * dim_head;
  std::vector<float> qn, kn;
  const float* qp = q;
  const float* kp = k;
  if (q_scale && k_scale) {
    qn.resize(std::size_t(rows) * inner);
    kn.resize(std::size_t(rows) * inner);
    for (int r = 0; r < rows; ++r) {
      for (int h = 0; h < heads; ++h) {
        const std::size_t off = std::size_t(r) * inner + std::size_t(h) * dim_head;
        double qsq = 0.0, ksq = 0.0;
        for (int d = 0; d < dim_head; ++d) {
          qsq += double(q[off + d]) * double(q[off + d]);
          ksq += double(k[off + d]) * double(k[off + d]);
        }
        const double qinv = 1.0 / std::max(std::sqrt(qsq), 1e-12);
        const double kinv = 1.0 / std::max(std::sqrt(ksq), 1e-12);
        for (int d = 0; d < dim_head; ++d) {
          qn[off + d] = float(double(q[off + d]) * qinv * double((*q_scale)[std::size_t(d)]));
          kn[off + d] = float(double(k[off + d]) * kinv * double((*k_scale)[std::size_t(d)]));
        }
      }
    }
    qp = qn.data();
    kp = kn.data();
  }

  std::vector<float> scores(std::size_t(rows), 0.0f);
  for (int h = 0; h < heads; ++h) {
    for (int i = 0; i < rows; ++i) {
      const float* qi = qp + std::size_t(i) * inner + std::size_t(h) * dim_head;
      float max_s = -std::numeric_limits<float>::infinity();
      for (int j = 0; j < rows; ++j) {
        const float* kj = kp + std::size_t(j) * inner + std::size_t(h) * dim_head;
        double dot = 0.0;
        for (int d = 0; d < dim_head; ++d) dot += double(qi[d]) * double(kj[d]);
        const float s = float(dot * double(scale));
        scores[std::size_t(j)] = s;
        max_s = std::max(max_s, s);
      }
      double sum_exp = 0.0;
      for (int j = 0; j < rows; ++j) {
        scores[std::size_t(j)] = std::exp(scores[std::size_t(j)] - max_s);
        sum_exp += double(scores[std::size_t(j)]);
      }
      const double inv_sum = 1.0 / std::max(sum_exp, 1e-30);
      float* oi = out + std::size_t(i) * inner + std::size_t(h) * dim_head;
      for (int d = 0; d < dim_head; ++d) {
        double acc = 0.0;
        for (int j = 0; j < rows; ++j) {
          const float* vj = v + std::size_t(j) * inner + std::size_t(h) * dim_head;
          acc += double(scores[std::size_t(j)]) * inv_sum * double(vj[d]);
        }
        oi[d] = float(acc);
      }
    }
  }
}

struct RobertaLayer {
  Linear q, k, v, attn_out;
  LayerNorm attn_ln;
  Linear inter, ff_out;
  LayerNorm ff_ln;
};

struct MulanLayer {
  LayerNorm attn_ln;
  Linear to_q, to_kv, to_out;
  std::vector<float> q_scale, k_scale;
  LayerNorm ff_ln;
  Linear w1, w2;
};

Linear load_linear(std::ifstream& in, const StHeader& hdr, const std::string& base, int out_dim, int in_dim,
                   bool require_bias, std::size_t& bytes_acc) {
  Linear l;
  l.out = out_dim;
  l.in = in_dim;
  const StEntry& w = require_tensor(hdr, base + ".weight", {out_dim, in_dim});
  l.weight = decode_f32_tensor(in, hdr.data_offset, w, base + ".weight");
  bytes_acc += l.weight.size() * sizeof(float);
  if (require_bias) {
    const StEntry& b = require_tensor(hdr, base + ".bias", {out_dim});
    l.bias = decode_f32_tensor(in, hdr.data_offset, b, base + ".bias");
    bytes_acc += l.bias.size() * sizeof(float);
  } else if (const StEntry* b = optional_tensor(hdr, base + ".bias", {out_dim})) {
    l.bias = decode_f32_tensor(in, hdr.data_offset, *b, base + ".bias");
    bytes_acc += l.bias.size() * sizeof(float);
  }
  return l;
}

LayerNorm load_ln(std::ifstream& in, const StHeader& hdr, const std::string& base, int dim, bool require_bias,
                  std::size_t& bytes_acc) {
  LayerNorm ln;
  ln.dim = dim;
  const StEntry& w = require_tensor(hdr, base + ".weight", {dim});
  ln.weight = decode_f32_tensor(in, hdr.data_offset, w, base + ".weight");
  bytes_acc += ln.weight.size() * sizeof(float);
  if (require_bias) {
    const StEntry& b = require_tensor(hdr, base + ".bias", {dim});
    ln.bias = decode_f32_tensor(in, hdr.data_offset, b, base + ".bias");
    bytes_acc += ln.bias.size() * sizeof(float);
  } else if (const StEntry* b = optional_tensor(hdr, base + ".bias", {dim})) {
    ln.bias = decode_f32_tensor(in, hdr.data_offset, *b, base + ".bias");
    bytes_acc += ln.bias.size() * sizeof(float);
  }
  return ln;
}

}  // namespace

std::string missing_text_encoder_error(const fs::path& text_encoder_dir, const std::string& detail) {
  const std::string dir_str = text_encoder_dir.empty() ? "<diffrhythm2-model-dir>/text_encoder" : text_encoder_dir.string();
  return "natural-language style/lyrics conditioning unavailable (" + detail +
         "): convert OpenMuQ/MuQ-MuLan-large (and optional ASLP-lab/DiffRhythm2 g2p vocab/lexicon) into '" + dir_str +
         "' using: python tools/convert_diffrhythm2_text_encoder.py --out \"" + dir_str +
         "\" --diffrhythm2-root <ASLP-lab/DiffRhythm2_dir> (or pass precomputed 'cond_path' / 'token_ids'+'style_emb')";
}

std::string missing_lyric_g2p_error(const fs::path& text_encoder_dir, const std::string& detail) {
  const std::string dir_str = text_encoder_dir.empty() ? "<diffrhythm2-model-dir>/text_encoder" : text_encoder_dir.string();
  return "sung lyrics G2P tables unavailable (" + detail +
         "): export ASLP-lab/DiffRhythm2 g2p/g2p/vocab.json + lyric_lexicon.json into '" + dir_str +
         "' using: python tools/convert_diffrhythm2_text_encoder.py --out \"" + dir_str +
         "\" --diffrhythm2-root <ASLP-lab/DiffRhythm2_dir> (or set \"instrumental\": true / pass structure tags only / 'cond_path')";
}

std::int32_t struct_tag_id(std::string_view line) {
  const std::string low = ascii_lower(trim_whitespace(line));
  static const std::array<std::pair<const char*, std::int32_t>, 13> k_tags = {{
      {"[start]", k_struct_start},
      {"[end]", k_struct_end},
      {"[intro]", k_struct_intro},
      {"[verse]", k_struct_verse},
      {"[chorus]", k_struct_chorus},
      {"[outro]", k_struct_outro},
      {"[inst]", k_struct_inst},
      {"[solo]", k_struct_solo},
      {"[bridge]", k_struct_bridge},
      {"[hook]", k_struct_hook},
      {"[break]", k_struct_break},
      {"[stop]", k_struct_stop},
      {"[space]", k_struct_space},
  }};
  for (const auto& [tag, id] : k_tags)
    if (low == tag) return id;
  return -1;
}

bool lyrics_need_g2p(std::string_view lyrics) {
  std::size_t pos = 0;
  while (pos <= lyrics.size()) {
    const std::size_t nl = lyrics.find('\n', pos);
    const std::string_view line = trim_whitespace(nl == std::string_view::npos ? lyrics.substr(pos) : lyrics.substr(pos, nl - pos));
    if (!line.empty()) {
      const bool bracketed = line.size() >= 2 && line.front() == '[' && line.back() == ']';
      if (!bracketed) return true;
      if (struct_tag_id(line) < 0) return true;
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }
  return false;
}

TextEncoderConfig load_text_encoder_config(const fs::path& config_json) {
  const json j = read_json_file(config_json, "text_encoder/config.json");
  TextEncoderConfig c;
  c.format = j.value("format", "");
  c.dim_latent = j.value("dim_latent", c.dim_latent);
  if (const auto rit = j.find("roberta"); rit != j.end() && rit->is_object()) {
    c.roberta.vocab_size = rit->value("vocab_size", c.roberta.vocab_size);
    c.roberta.hidden_size = rit->value("hidden_size", c.roberta.hidden_size);
    c.roberta.num_hidden_layers = rit->value("num_hidden_layers", c.roberta.num_hidden_layers);
    c.roberta.num_attention_heads = rit->value("num_attention_heads", c.roberta.num_attention_heads);
    c.roberta.intermediate_size = rit->value("intermediate_size", c.roberta.intermediate_size);
    c.roberta.max_position_embeddings = rit->value("max_position_embeddings", c.roberta.max_position_embeddings);
    c.roberta.type_vocab_size = rit->value("type_vocab_size", c.roberta.type_vocab_size);
    c.roberta.pad_token_id = rit->value("pad_token_id", c.roberta.pad_token_id);
    c.roberta.bos_token_id = rit->value("bos_token_id", c.roberta.bos_token_id);
    c.roberta.eos_token_id = rit->value("eos_token_id", c.roberta.eos_token_id);
    c.roberta.unk_token_id = rit->value("unk_token_id", c.roberta.unk_token_id);
    c.roberta.layer_norm_eps = rit->value("layer_norm_eps", c.roberta.layer_norm_eps);
  } else {
    fail("text_encoder/config.json missing 'roberta' object");
  }
  if (const auto mit = j.find("mulan"); mit != j.end() && mit->is_object()) {
    c.mulan.dim = mit->value("dim", c.mulan.dim);
    c.mulan.tf_depth = mit->value("tf_depth", c.mulan.tf_depth);
    c.mulan.heads = mit->value("heads", c.mulan.heads);
    c.mulan.dim_head = mit->value("dim_head", c.mulan.dim_head);
    c.mulan.ff_hidden = mit->value("ff_hidden", c.mulan.ff_hidden);
    c.mulan.max_seq_len = mit->value("max_seq_len", c.mulan.max_seq_len);
    c.mulan.has_pre_proj = mit->value("has_pre_proj", c.mulan.has_pre_proj);
    c.mulan.has_cls_token = mit->value("has_cls_token", c.mulan.has_cls_token);
    c.mulan.has_pos_emb = mit->value("has_pos_emb", c.mulan.has_pos_emb);
    c.mulan.has_final_norm = mit->value("has_final_norm", c.mulan.has_final_norm);
    c.mulan.qk_norm = mit->value("qk_norm", c.mulan.qk_norm);
    c.mulan.attn_scale = mit->value("attn_scale", c.mulan.attn_scale);
    c.mulan.ff_activation = mit->value("ff_activation", c.mulan.ff_activation);
    c.mulan.pooling = mit->value("pooling", c.mulan.pooling);
    c.mulan.l2_norm = mit->value("l2_norm", c.mulan.l2_norm);
    c.mulan.layer_norm_eps = mit->value("layer_norm_eps", c.mulan.layer_norm_eps);
  } else {
    fail("text_encoder/config.json missing 'mulan' object");
  }
  validate_config(c, 0);
  return c;
}

TextFrontendStatus probe_text_encoder_impl(const fs::path& text_encoder_dir, int expected_cond_dim, bool scan_data) {
  TextFrontendStatus st;
  try {
    std::error_code ec;
    if (text_encoder_dir.empty() || !fs::is_directory(text_encoder_dir, ec)) {
      st.error = missing_text_encoder_error(text_encoder_dir, "missing directory");
      st.lyric_g2p_error = missing_lyric_g2p_error(text_encoder_dir, "missing text_encoder directory");
      return st;
    }
    const fs::path cfg_path = text_encoder_dir / "config.json";
    const fs::path wt_path = text_encoder_dir / "weights.safetensors";
    const fs::path tok_path = text_encoder_dir / "tokenizer.json";
    if (!fs::is_regular_file(cfg_path, ec) || !fs::is_regular_file(wt_path, ec) || !fs::is_regular_file(tok_path, ec)) {
      st.error = missing_text_encoder_error(text_encoder_dir, "requires config.json, weights.safetensors, and tokenizer.json");
      st.lyric_g2p_error = missing_lyric_g2p_error(text_encoder_dir, "text_encoder component incomplete");
      return st;
    }
    st.config = load_text_encoder_config(cfg_path);
    validate_config(st.config, expected_cond_dim);
    const StHeader hdr = read_safetensors_header(wt_path);
    const auto checked = validate_weights_header(hdr, st.config);
    if (scan_data) {
      std::ifstream in(wt_path, std::ios::binary);
      if (!in) fail("cannot open " + wt_path.string());
      std::vector<std::uint8_t> scratch(k_probe_chunk_bytes);
      for (const auto& [name, entry] : checked)
        validate_tensor_data(in, hdr.data_offset, *entry, name, scratch);
    }
    UnigramTokenizer tok;
    tok.load(tok_path, st.config.roberta);
    st.ready = true;
  } catch (const std::exception& e) {
    st.ready = false;
    st.error = missing_text_encoder_error(text_encoder_dir, e.what());
    st.lyric_g2p_error = missing_lyric_g2p_error(text_encoder_dir, "text_encoder failed validation");
    return st;
  }

  try {
    std::error_code ec;
    const fs::path vocab_path = text_encoder_dir / "lyric_vocab.json";
    const fs::path lex_path = text_encoder_dir / "lyric_lexicon.json";
    if (!fs::is_regular_file(vocab_path, ec) || !fs::is_regular_file(lex_path, ec)) {
      st.lyric_g2p_ready = false;
      st.lyric_g2p_error = missing_lyric_g2p_error(text_encoder_dir, "missing lyric_vocab.json or lyric_lexicon.json");
      return st;
    }
    LyricTable lt;
    lt.load(text_encoder_dir);
    st.lyric_g2p_ready = lt.loaded;
  } catch (const std::exception& e) {
    st.lyric_g2p_ready = false;
    st.lyric_g2p_error = missing_lyric_g2p_error(text_encoder_dir, e.what());
  }
  return st;
}

TextFrontendStatus probe_text_encoder(const fs::path& text_encoder_dir, int expected_cond_dim) {
  return probe_text_encoder_impl(text_encoder_dir, expected_cond_dim, true);
}

struct TextEncoder::Impl {
  bool loaded = false;
  fs::path dir;
  TextEncoderConfig cfg;
  std::size_t weights_bytes = 0;

  UnigramTokenizer tokenizer;
  LyricTable lyrics;

  RawMatrix word_emb;
  std::vector<float> pos_emb;
  std::vector<float> type_emb;
  LayerNorm emb_ln;
  std::vector<RobertaLayer> roberta_layers;

  Linear pre_proj;
  std::vector<float> cls_token;
  std::vector<float> mulan_pos_emb;
  std::vector<MulanLayer> mulan_layers;
  LayerNorm final_ln;
  Linear to_latents;
};

TextEncoder::TextEncoder() : impl_(std::make_unique<Impl>()) {}
TextEncoder::~TextEncoder() = default;
TextEncoder::TextEncoder(TextEncoder&&) noexcept = default;
TextEncoder& TextEncoder::operator=(TextEncoder&&) noexcept = default;

void TextEncoder::load(const fs::path& text_encoder_dir, int expected_cond_dim) {
  release();
  const TextFrontendStatus st = probe_text_encoder_impl(text_encoder_dir, expected_cond_dim, false);
  if (!st.ready) throw std::runtime_error("diffrhythm2: " + st.error);

  try {
  Impl& m = *impl_;
  m.dir = text_encoder_dir;
  m.cfg = st.config;
  m.tokenizer.load(text_encoder_dir / "tokenizer.json", m.cfg.roberta);

  const fs::path wt_path = text_encoder_dir / "weights.safetensors";
  const StHeader hdr = read_safetensors_header(wt_path);
  validate_weights_header(hdr, m.cfg);
  std::ifstream in(wt_path, std::ios::binary);
  if (!in) fail("cannot open " + wt_path.string());

  std::size_t bytes = 0;
  const auto& r = m.cfg.roberta;
  const auto& mc = m.cfg.mulan;
  m.word_emb.load(in, hdr.data_offset, require_tensor(hdr, "roberta.embeddings.word_embeddings.weight", {r.vocab_size, r.hidden_size}),
                  "roberta.embeddings.word_embeddings.weight");
  bytes += m.word_emb.bytes.size();
  m.pos_emb = decode_f32_tensor(in, hdr.data_offset,
                                require_tensor(hdr, "roberta.embeddings.position_embeddings.weight",
                                               {r.max_position_embeddings, r.hidden_size}),
                                "roberta.embeddings.position_embeddings.weight");
  bytes += m.pos_emb.size() * sizeof(float);
  m.type_emb = decode_f32_tensor(in, hdr.data_offset,
                                 require_tensor(hdr, "roberta.embeddings.token_type_embeddings.weight",
                                                {r.type_vocab_size, r.hidden_size}),
                                 "roberta.embeddings.token_type_embeddings.weight");
  bytes += m.type_emb.size() * sizeof(float);
  m.emb_ln = load_ln(in, hdr, "roberta.embeddings.LayerNorm", r.hidden_size, true, bytes);

  m.roberta_layers.resize(static_cast<std::size_t>(r.num_hidden_layers));
  for (int l = 0; l < r.num_hidden_layers; ++l) {
    const std::string p = "roberta.encoder.layer." + std::to_string(l) + ".";
    RobertaLayer& rl = m.roberta_layers[static_cast<std::size_t>(l)];
    rl.q = load_linear(in, hdr, p + "attention.self.query", r.hidden_size, r.hidden_size, true, bytes);
    rl.k = load_linear(in, hdr, p + "attention.self.key", r.hidden_size, r.hidden_size, true, bytes);
    rl.v = load_linear(in, hdr, p + "attention.self.value", r.hidden_size, r.hidden_size, true, bytes);
    rl.attn_out = load_linear(in, hdr, p + "attention.output.dense", r.hidden_size, r.hidden_size, true, bytes);
    rl.attn_ln = load_ln(in, hdr, p + "attention.output.LayerNorm", r.hidden_size, true, bytes);
    rl.inter = load_linear(in, hdr, p + "intermediate.dense", r.intermediate_size, r.hidden_size, true, bytes);
    rl.ff_out = load_linear(in, hdr, p + "output.dense", r.hidden_size, r.intermediate_size, true, bytes);
    rl.ff_ln = load_ln(in, hdr, p + "output.LayerNorm", r.hidden_size, true, bytes);
  }

  if (mc.has_pre_proj)
    m.pre_proj = load_linear(in, hdr, "mulan.pre_proj", mc.dim, r.hidden_size, false, bytes);
  if (mc.has_cls_token) {
    m.cls_token = decode_f32_tensor(in, hdr.data_offset, require_tensor(hdr, "mulan.cls_token", {mc.dim}),
                                    "mulan.cls_token");
    bytes += m.cls_token.size() * sizeof(float);
  }
  if (mc.has_pos_emb) {
    m.mulan_pos_emb = decode_f32_tensor(in, hdr.data_offset,
                                        require_tensor(hdr, "mulan.pos_emb.weight", {mc.max_seq_len, mc.dim}),
                                        "mulan.pos_emb.weight");
    bytes += m.mulan_pos_emb.size() * sizeof(float);
  }

  const int inner = mc.heads * mc.dim_head;
  const int ff_w1_rows = mc.ff_activation == "geglu" ? 2 * mc.ff_hidden : mc.ff_hidden;
  m.mulan_layers.resize(static_cast<std::size_t>(mc.tf_depth));
  for (int l = 0; l < mc.tf_depth; ++l) {
    const std::string p = "mulan.layers." + std::to_string(l) + ".";
    MulanLayer& ml = m.mulan_layers[static_cast<std::size_t>(l)];
    ml.attn_ln = load_ln(in, hdr, p + "attn.norm", mc.dim, false, bytes);
    ml.to_q = load_linear(in, hdr, p + "attn.to_q", inner, mc.dim, false, bytes);
    ml.to_kv = load_linear(in, hdr, p + "attn.to_kv", 2 * inner, mc.dim, false, bytes);
    if (mc.qk_norm) {
      ml.q_scale = decode_f32_tensor(in, hdr.data_offset, require_tensor(hdr, p + "attn.q_scale", {mc.dim_head}),
                                     p + "attn.q_scale");
      ml.k_scale = decode_f32_tensor(in, hdr.data_offset, require_tensor(hdr, p + "attn.k_scale", {mc.dim_head}),
                                     p + "attn.k_scale");
      bytes += (ml.q_scale.size() + ml.k_scale.size()) * sizeof(float);
    }
    ml.to_out = load_linear(in, hdr, p + "attn.to_out", mc.dim, inner, false, bytes);
    ml.ff_ln = load_ln(in, hdr, p + "ff.norm", mc.dim, false, bytes);
    ml.w1 = load_linear(in, hdr, p + "ff.w1", ff_w1_rows, mc.dim, false, bytes);
    ml.w2 = load_linear(in, hdr, p + "ff.w2", mc.dim, mc.ff_hidden, false, bytes);
  }
  if (mc.has_final_norm) m.final_ln = load_ln(in, hdr, "mulan.norm", mc.dim, false, bytes);
  m.to_latents = load_linear(in, hdr, "mulan.to_latents", m.cfg.dim_latent, mc.dim, false, bytes);

  if (st.lyric_g2p_ready) m.lyrics.load(text_encoder_dir);
  m.weights_bytes = bytes;
  m.loaded = true;
  } catch (...) {
    release();
    throw;
  }
}

void TextEncoder::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.weights_bytes = 0;
  m.tokenizer = UnigramTokenizer{};
  m.lyrics = LyricTable{};
  m.word_emb = RawMatrix{};
  m.pos_emb.clear();
  m.type_emb.clear();
  m.roberta_layers.clear();
  m.pre_proj = Linear{};
  m.cls_token.clear();
  m.mulan_pos_emb.clear();
  m.mulan_layers.clear();
  m.final_ln = LayerNorm{};
  m.to_latents = Linear{};
}

bool TextEncoder::loaded() const noexcept { return impl_ && impl_->loaded; }
bool TextEncoder::lyric_g2p_loaded() const noexcept { return impl_ && impl_->loaded && impl_->lyrics.loaded; }
const TextEncoderConfig& TextEncoder::config() const noexcept { return impl_->cfg; }
std::size_t TextEncoder::weights_bytes() const noexcept { return impl_->weights_bytes; }
const fs::path& TextEncoder::dir() const noexcept { return impl_->dir; }

std::vector<std::int32_t> TextEncoder::tokenize_style(std::string_view text) const {
  if (!loaded()) fail("tokenize_style before load");
  const auto& r = impl_->cfg.roberta;
  const int max_len = r.max_position_embeddings - r.pad_token_id - 1;
  return impl_->tokenizer.encode(text, max_len);
}

std::vector<float> TextEncoder::encode_style(std::string_view text) const {
  if (!loaded()) fail("encode_style before load");
  if (trim_whitespace(text).empty()) throw std::invalid_argument("diffrhythm2: style text must be non-empty");
  const Impl& m = *impl_;
  const auto& r = m.cfg.roberta;
  const auto& mc = m.cfg.mulan;
  const int max_len = r.max_position_embeddings - r.pad_token_id - 1;
  const std::vector<std::int32_t> ids = m.tokenizer.encode(text, max_len);
  const int seq = int(ids.size());
  const int rh = r.hidden_size;

  // 1. XLM-RoBERTa embeddings: word + position(pad_id + 1 + i) + token_type(0) -> LayerNorm.
  std::vector<float> x(std::size_t(seq) * rh, 0.0f);
  std::vector<float> row(std::size_t(rh), 0.0f);
  for (int i = 0; i < seq; ++i) {
    m.word_emb.row_into(ids[std::size_t(i)], row.data());
    const int pos_id = r.pad_token_id + 1 + i;
    const float* pe = m.pos_emb.data() + std::size_t(pos_id) * rh;
    const float* te = m.type_emb.data();
    float* dst = x.data() + std::size_t(i) * rh;
    for (int c = 0; c < rh; ++c) dst[c] = row[std::size_t(c)] + pe[c] + te[c];
  }
  std::vector<float> buf(std::size_t(seq) * rh, 0.0f);
  layernorm_forward(x.data(), seq, m.emb_ln, r.layer_norm_eps, buf.data());
  x.swap(buf);

  // 2. XLM-RoBERTa Post-LN bidirectional encoder layers.
  std::vector<float> q(std::size_t(seq) * rh), k(std::size_t(seq) * rh), v(std::size_t(seq) * rh);
  std::vector<float> ctx(std::size_t(seq) * rh), proj(std::size_t(seq) * rh);
  std::vector<float> inter(std::size_t(seq) * r.intermediate_size);
  const float roberta_scale = float(1.0 / std::sqrt(double(r.head_dim())));
  for (const RobertaLayer& rl : m.roberta_layers) {
    linear_forward(x.data(), seq, rl.q, q.data());
    linear_forward(x.data(), seq, rl.k, k.data());
    linear_forward(x.data(), seq, rl.v, v.data());
    multihead_attn(q.data(), k.data(), v.data(), seq, r.num_attention_heads, r.head_dim(), roberta_scale, nullptr,
                   nullptr, ctx.data());
    linear_forward(ctx.data(), seq, rl.attn_out, proj.data());
    for (std::size_t i = 0; i < x.size(); ++i) buf[i] = x[i] + proj[i];
    layernorm_forward(buf.data(), seq, rl.attn_ln, r.layer_norm_eps, x.data());

    linear_forward(x.data(), seq, rl.inter, inter.data());
    for (float& z : inter) z = gelu_exact(z);
    linear_forward(inter.data(), seq, rl.ff_out, proj.data());
    for (std::size_t i = 0; i < x.size(); ++i) buf[i] = x[i] + proj[i];
    layernorm_forward(buf.data(), seq, rl.ff_ln, r.layer_norm_eps, x.data());
  }

  // 3. MuQ-MuLan TextTransformer head.
  const int md = mc.dim;
  std::vector<float> h;
  int mseq = seq;
  if (mc.has_pre_proj) {
    h.resize(std::size_t(mseq) * md);
    linear_forward(x.data(), mseq, m.pre_proj, h.data());
  } else {
    h = std::move(x);
  }
  if (mc.has_cls_token) {
    std::vector<float> with_cls(std::size_t(mseq + 1) * md);
    std::memcpy(with_cls.data(), m.cls_token.data(), std::size_t(md) * sizeof(float));
    std::memcpy(with_cls.data() + md, h.data(), h.size() * sizeof(float));
    h.swap(with_cls);
    ++mseq;
  }
  if (mc.has_pos_emb) {
    if (mseq > mc.max_seq_len) fail("sequence length " + std::to_string(mseq) + " exceeds mulan.max_seq_len");
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += m.mulan_pos_emb[i];
  }

  const int inner = mc.heads * mc.dim_head;
  const float mulan_scale = mc.attn_scale > 0.0f ? mc.attn_scale : float(1.0 / std::sqrt(double(mc.dim_head)));
  const bool geglu = mc.ff_activation == "geglu";
  std::vector<float> normed(std::size_t(mseq) * md);
  std::vector<float> mq(std::size_t(mseq) * inner), mkv(std::size_t(mseq) * 2 * inner);
  std::vector<float> mk(std::size_t(mseq) * inner), mv(std::size_t(mseq) * inner), mctx(std::size_t(mseq) * inner);
  std::vector<float> mout(std::size_t(mseq) * md);
  std::vector<float> ff1(std::size_t(mseq) * (geglu ? 2 * mc.ff_hidden : mc.ff_hidden));
  std::vector<float> ff_act(std::size_t(mseq) * mc.ff_hidden);

  for (const MulanLayer& ml : m.mulan_layers) {
    layernorm_forward(h.data(), mseq, ml.attn_ln, mc.layer_norm_eps, normed.data());
    linear_forward(normed.data(), mseq, ml.to_q, mq.data());
    linear_forward(normed.data(), mseq, ml.to_kv, mkv.data());
    for (int i = 0; i < mseq; ++i) {
      const float* row_kv = mkv.data() + std::size_t(i) * 2 * inner;
      std::memcpy(mk.data() + std::size_t(i) * inner, row_kv, std::size_t(inner) * sizeof(float));
      std::memcpy(mv.data() + std::size_t(i) * inner, row_kv + inner, std::size_t(inner) * sizeof(float));
    }
    const std::vector<float>* qs = mc.qk_norm ? &ml.q_scale : nullptr;
    const std::vector<float>* ks = mc.qk_norm ? &ml.k_scale : nullptr;
    multihead_attn(mq.data(), mk.data(), mv.data(), mseq, mc.heads, mc.dim_head, mulan_scale, qs, ks, mctx.data());
    linear_forward(mctx.data(), mseq, ml.to_out, mout.data());
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += mout[i];

    layernorm_forward(h.data(), mseq, ml.ff_ln, mc.layer_norm_eps, normed.data());
    linear_forward(normed.data(), mseq, ml.w1, ff1.data());
    if (geglu) {
      for (int i = 0; i < mseq; ++i) {
        const float* r1 = ff1.data() + std::size_t(i) * 2 * mc.ff_hidden;
        float* dst = ff_act.data() + std::size_t(i) * mc.ff_hidden;
        for (int c = 0; c < mc.ff_hidden; ++c) dst[c] = r1[c] * gelu_exact(r1[mc.ff_hidden + c]);
      }
    } else {
      for (std::size_t i = 0; i < ff_act.size(); ++i) ff_act[i] = gelu_exact(ff1[i]);
    }
    linear_forward(ff_act.data(), mseq, ml.w2, mout.data());
    for (std::size_t i = 0; i < h.size(); ++i) h[i] += mout[i];
  }

  if (mc.has_final_norm) {
    layernorm_forward(h.data(), mseq, m.final_ln, mc.layer_norm_eps, normed.data());
    h.swap(normed);
  }

  // 4. Pool -> project to dim_latent -> L2 normalize.
  std::vector<float> pooled(std::size_t(md), 0.0f);
  if (mc.pooling == "cls") {
    std::memcpy(pooled.data(), h.data(), std::size_t(md) * sizeof(float));
  } else {
    for (int i = 0; i < mseq; ++i)
      for (int c = 0; c < md; ++c) pooled[std::size_t(c)] += h[std::size_t(i) * md + c];
    const float inv = 1.0f / float(mseq);
    for (float& z : pooled) z *= inv;
  }

  std::vector<float> style(std::size_t(m.cfg.dim_latent), 0.0f);
  linear_forward(pooled.data(), 1, m.to_latents, style.data());
  if (mc.l2_norm) {
    double sq = 0.0;
    for (float z : style) {
      if (!std::isfinite(z)) fail("non-finite style embedding before normalization");
      sq += double(z) * double(z);
    }
    const double norm = std::sqrt(sq);
    if (!(norm > 1e-12)) fail("zero-norm style embedding from text encoder");
    const float inv = float(1.0 / norm);
    for (float& z : style) z *= inv;
  }
  for (float z : style)
    if (!std::isfinite(z)) fail("non-finite style embedding output");
  return style;
}

std::vector<std::int32_t> TextEncoder::encode_lyrics(std::string_view lyrics, bool instrumental, int max_token_id,
                                                     int max_tokens) const {
  if (max_token_id < k_struct_space || max_tokens < 4) fail("invalid lyric token bounds");
  const std::string_view trimmed = trim_whitespace(lyrics);
  if (instrumental || trimmed.empty()) return {k_struct_start, k_struct_stop, k_struct_inst, k_struct_stop};

  std::vector<std::int32_t> ids;
  bool saw_start = false;
  std::size_t pos = 0;
  while (pos <= lyrics.size()) {
    const std::size_t nl = lyrics.find('\n', pos);
    const std::string_view line = trim_whitespace(nl == std::string_view::npos ? lyrics.substr(pos) : lyrics.substr(pos, nl - pos));
    if (!line.empty()) {
      const bool bracketed = line.size() >= 2 && line.front() == '[' && line.back() == ']';
      if (bracketed) {
        const std::int32_t tag = struct_tag_id(line);
        if (tag < 0)
          throw std::invalid_argument(
              "diffrhythm2: unrecognized lyric structure tag '" + std::string(line) +
              "' (allowed: [start], [end], [intro], [verse], [chorus], [outro], [inst], [solo], [bridge], [hook], "
              "[break], [stop], [space])");
        if (tag == k_struct_start) saw_start = true;
        ids.push_back(tag);
        ids.push_back(k_struct_stop);
      } else {
        if (!lyric_g2p_loaded()) throw std::invalid_argument("diffrhythm2: " + missing_lyric_g2p_error(dir(), "lyric_vocab.json / lyric_lexicon.json not loaded"));
        const std::vector<std::int32_t> line_ids = impl_->lyrics.encode_line(line);
        if (line_ids.empty())
          throw std::invalid_argument("diffrhythm2: lyric line '" + std::string(line) + "' produced zero phone tokens");
        ids.insert(ids.end(), line_ids.begin(), line_ids.end());
        ids.push_back(k_struct_stop);
      }
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1;
  }

  if (ids.empty()) return {k_struct_start, k_struct_stop, k_struct_inst, k_struct_stop};
  if (!saw_start) {
    ids.insert(ids.begin(), {k_struct_start, k_struct_stop});
  }
  if (ids.size() > static_cast<std::size_t>(max_tokens))
    throw std::invalid_argument("diffrhythm2: encoded lyrics produced " + std::to_string(ids.size()) +
                                " tokens, exceeding max " + std::to_string(max_tokens));
  for (const std::int32_t id : ids)
    if (id < 1 || id > max_token_id)
      fail("encoded lyric token id " + std::to_string(id) + " outside [1, " + std::to_string(max_token_id) + "]");
  return ids;
}

}  // namespace h3::diffrhythm2
