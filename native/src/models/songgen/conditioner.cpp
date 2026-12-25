#include "h3/songgen_conditioner.h"

#include "core/os.h"
#include "models/text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::songgen {

namespace {

namespace fs = std::filesystem;

constexpr const char* k_lm_format = "tela.songgen.lm/1";
constexpr std::int32_t k_pad_token_id = 151643;       // <|endoftext|>
constexpr std::int32_t k_im_start_token_id = 151644;  // <|im_start|>
constexpr std::int32_t k_im_end_token_id = 151645;    // <|im_end|>
constexpr std::int32_t k_base_vocab_size = 151646;    // Qwen2-7B vocab (0..151645)
constexpr std::int32_t k_struct_base_id = 151646;     // [verse] = 151646 -> structure_emb index 1 (id - 151645)
constexpr std::int32_t k_dot_token_id = 13;           // '.' in Qwen2 base vocab
constexpr int k_default_desc_max_v1 = 300;
constexpr int k_default_desc_max_v2 = 600;
constexpr int k_default_type_max_v1 = 50;
constexpr int k_default_type_max_v2 = 100;

// conf/vocab.yaml in exact release order (IDs 151646..151658; structure_emb indices 1..13).
constexpr std::array<std::string_view, 13> k_struct_tokens = {
    "[verse]",        "[chorus]",       "[bridge]",      "[intro-short]", "[intro-medium]",
    "[intro-long]",   "[outro-short]",  "[outro-medium]", "[outro-long]",  "[inst-short]",
    "[inst-medium]",  "[inst-long]",    "[silence]",
};

// QwTextConditioner (v2) added tokens (IDs 151646..151651; '.' keeps base ID 13).
constexpr std::array<std::string_view, 6> k_v2_type_tokens = {
    "[Musicality-very-high]", "[Musicality-high]",     "[Musicality-medium]",
    "[Musicality-low]",       "[Musicality-very-low]", "[Pure-Music]",
};

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("songgen conditioner: " + what); }

enum class WeightDtype : std::uint8_t { f32, bf16, f16 };

struct WeightView {
  WeightDtype dtype = WeightDtype::f32;
  std::vector<std::int64_t> shape;
  const std::byte* data = nullptr;
  std::size_t bytes = 0;

  std::size_t elem_bytes() const noexcept { return dtype == WeightDtype::f32 ? 4 : 2; }
};

float bf16_to_f32(std::uint16_t raw) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(raw) << 16;
  float out = 0.0f;
  std::memcpy(&out, &bits, 4);
  return out;
}

float f16_to_f32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1Fu;
  const std::uint32_t mant = h & 0x03FFu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      std::uint32_t m = mant;
      std::uint32_t e = 127 - 14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, 4);
  return out;
}

void decode_row(const WeightView& view, std::int64_t row, int dim, float* dst, bool accumulate) {
  const std::size_t stride = static_cast<std::size_t>(dim) * view.elem_bytes();
  const std::byte* src = view.data + static_cast<std::size_t>(row) * stride;
  if (view.dtype == WeightDtype::f32) {
    for (int i = 0; i < dim; ++i) {
      float v = 0.0f;
      std::memcpy(&v, src + static_cast<std::size_t>(i) * 4, 4);
      dst[i] = accumulate ? (dst[i] + v) : v;
    }
  } else if (view.dtype == WeightDtype::bf16) {
    for (int i = 0; i < dim; ++i) {
      std::uint16_t raw = 0;
      std::memcpy(&raw, src + static_cast<std::size_t>(i) * 2, 2);
      const float v = bf16_to_f32(raw);
      dst[i] = accumulate ? (dst[i] + v) : v;
    }
  } else {
    for (int i = 0; i < dim; ++i) {
      std::uint16_t raw = 0;
      std::memcpy(&raw, src + static_cast<std::size_t>(i) * 2, 2);
      const float v = f16_to_f32(raw);
      dst[i] = accumulate ? (dst[i] + v) : v;
    }
  }
}

// Lightweight zero-CUDA safetensors header parser indexing only `cond.*` float/bf16/f16 tensors.
std::unordered_map<std::string, WeightView> index_cond_tensors(const os::MappedFile& mapped, const fs::path& path) {
  if (mapped.size() < 8) fail(path.string() + ": shorter than 8-byte safetensors header");
  std::uint64_t header_bytes = 0;
  std::memcpy(&header_bytes, mapped.data(), 8);
  if (header_bytes > mapped.size() - 8) fail(path.string() + ": safetensors header runs past EOF");
  const std::byte* data = mapped.data() + 8 + header_bytes;
  const std::size_t data_bytes = mapped.size() - 8 - header_bytes;
  const auto header = nlohmann::json::parse(reinterpret_cast<const char*>(mapped.data() + 8),
                                            reinterpret_cast<const char*>(data), nullptr, false);
  if (!header.is_object()) fail(path.string() + ": malformed safetensors JSON header");

  std::unordered_map<std::string, WeightView> out;
  for (const auto& [name, entry] : header.items()) {
    if (!name.starts_with("cond.")) continue;
    if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") ||
        !entry.contains("data_offsets") || !entry["dtype"].is_string() || !entry["shape"].is_array() ||
        !entry["data_offsets"].is_array() || entry["data_offsets"].size() != 2)
      fail(path.string() + ": malformed safetensors entry " + name);
    const std::string dt = entry["dtype"].get<std::string>();
    WeightView view;
    if (dt == "F32") view.dtype = WeightDtype::f32;
    else if (dt == "BF16") view.dtype = WeightDtype::bf16;
    else if (dt == "F16") view.dtype = WeightDtype::f16;
    else fail(path.string() + ": unsupported dtype '" + dt + "' for conditioner tensor " + name);
    std::size_t expected = view.elem_bytes();
    for (const auto& d : entry["shape"]) {
      if (!d.is_number_unsigned()) fail(path.string() + ": malformed shape for " + name);
      const std::int64_t dim = d.get<std::int64_t>();
      view.shape.push_back(dim);
      if (dim > 0 && expected > std::size_t(-1) / static_cast<std::size_t>(dim))
        fail(path.string() + ": byte size overflow for " + name);
      expected *= static_cast<std::size_t>(dim);
    }
    const std::size_t begin = entry["data_offsets"][0].get<std::size_t>();
    const std::size_t end = entry["data_offsets"][1].get<std::size_t>();
    if (begin > end || end > data_bytes || end - begin != expected)
      fail(path.string() + ": invalid data_offsets for " + name);
    view.data = data + begin;
    view.bytes = end - begin;
    out.emplace(name, std::move(view));
  }
  return out;
}

const WeightView& require_2d(const std::unordered_map<std::string, WeightView>& map, const std::string& name,
                             int min_rows, int dim) {
  const auto it = map.find(name);
  if (it == map.end()) fail("lm/model.safetensors lacks required conditioner tensor '" + name + "'");
  const WeightView& v = it->second;
  if (v.shape.size() != 2 || v.shape[0] < min_rows || v.shape[1] != dim)
    fail("tensor '" + name + "' has unexpected shape (expected [>=" + std::to_string(min_rows) + ", " +
         std::to_string(dim) + "])");
  return v;
}

std::vector<float> read_vec(const std::unordered_map<std::string, WeightView>& map, const std::string& name, int dim) {
  const auto it = map.find(name);
  if (it == map.end()) fail("lm/model.safetensors lacks required conditioner tensor '" + name + "'");
  const WeightView& v = it->second;
  const bool ok_1d = v.shape.size() == 1 && v.shape[0] == dim;
  const bool ok_2d = v.shape.size() == 2 && v.shape[0] == 1 && v.shape[1] == dim;
  if (!ok_1d && !ok_2d)
    fail("tensor '" + name + "' has unexpected shape (expected [1, " + std::to_string(dim) + "])");
  std::vector<float> out(static_cast<std::size_t>(dim), 0.0f);
  decode_row(v, 0, dim, out.data(), false);
  return out;
}

std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
  return out;
}

std::string trim_ascii(std::string_view s) {
  std::size_t lo = 0, hi = s.size();
  while (lo < hi && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n')) ++lo;
  while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n')) --hi;
  return std::string(s.substr(lo, hi - lo));
}

// Mirrors generate.py's `lyric.replace("  ", " ")`.
std::string collapse_double_spaces(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size();) {
    if (i + 1 < s.size() && s[i] == ' ' && s[i + 1] == ' ') {
      out.push_back(' ');
      i += 2;
    } else {
      out.push_back(s[i++]);
    }
  }
  return out;
}

nlohmann::json read_json_file(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  return nlohmann::json::parse(in);
}

}  // namespace

bool has_tokenizer_files(const fs::path& dir) {
  if (dir.empty()) return false;
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;
  const bool bpe_pair = fs::is_regular_file(dir / "vocab.json", ec) && fs::is_regular_file(dir / "merges.txt", ec);
  const bool tok_json = fs::is_regular_file(dir / "tokenizer.json", ec);
  return bpe_pair || tok_json;
}

void validate_tokenizer_dir(const fs::path& dir) {
  if (!has_tokenizer_files(dir))
    fail("tokenizer directory '" + dir.string() +
         "' is missing Qwen2-7B BPE files (expected vocab.json + merges.txt or tokenizer.json)");
  constexpr std::array<std::pair<std::string_view, std::int32_t>, 3> k_core_specials = {{
      {"<|endoftext|>", k_pad_token_id},
      {"<|im_start|>", k_im_start_token_id},
      {"<|im_end|>", k_im_end_token_id},
  }};
  (void)text_encoder::Tokenizer::from_base_bpe(dir, k_core_specials);
}

fs::path find_tokenizer_dir(std::span<const fs::path> candidates) {
  std::string searched;
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    if (i) searched += ", ";
    searched += candidates[i].string();
  }
  for (const fs::path& cand : candidates) {
    if (!has_tokenizer_files(cand)) continue;
    try {
      validate_tokenizer_dir(cand);
      return cand;
    } catch (const std::exception& e) {
      fail("invalid Qwen2-7B BPE tokenizer in '" + cand.string() +
           "' (expected Qwen2-7B vocab.json + merges.txt or tokenizer.json); searched: [" + searched + "]; detail: " +
           e.what());
    }
  }
  fail("Qwen2 BPE tokenizer files missing (expected vocab.json + merges.txt or tokenizer.json); searched: [" +
       searched + "]. Place Qwen2-7B vocab.json + merges.txt (or tokenizer.json) in <songgen-model-dir>/tokenizer/ "
                  "(or <songgen-model-dir>/prompt_encoder/), ship assets/qwen2-tokenizer next to h3, or pass "
                  "--songgen-tokenizer-dir <dir>");
}

fs::path find_tokenizer_dir(const fs::path& model_root, const fs::path& explicit_dir) {
  if (!explicit_dir.empty()) {
    const std::array<fs::path, 1> only = {explicit_dir};
    return find_tokenizer_dir(std::span<const fs::path>(only));
  }
  std::vector<fs::path> candidates;
  if (!model_root.empty()) {
    candidates.push_back(model_root / "tokenizer");
    candidates.push_back(model_root / "qwen2-tokenizer");
    candidates.push_back(model_root / "lm" / "tokenizer");
    candidates.push_back(model_root / "prompt_encoder");
  }
  if (const fs::path exe = os::executable_dir(); !exe.empty()) {
    for (const char* rel : {"assets/qwen2-tokenizer", "../assets/qwen2-tokenizer", "../../assets/qwen2-tokenizer",
                            "../../../assets/qwen2-tokenizer"})
      candidates.push_back(exe / rel);
  }
#ifdef H3_ASSETS_DIR
  candidates.push_back(fs::path(H3_ASSETS_DIR) / "qwen2-tokenizer");
#endif
  return find_tokenizer_dir(std::span<const fs::path>(candidates));
}

struct TextConditioner::Impl {
  bool loaded = false;
  ConditionerInfo info;
  os::MappedFile mapped;
  WeightView desc_proj;
  WeightView desc_struct;
  WeightView type_proj;
  // Precomputed prompt_audio rows when no reference audio is supplied (both cond and uncond):
  // primary row 0 = EOT_emb, rows 1..prompt_max_len-1 = emb.0[pad_code];
  // track   row 0 = layer2_EOT_emb, rows 1..prompt_max_len-1 = sum_{k>=1} emb.k[pad_code].
  std::vector<float> prompt_primary;  // [prompt_max_len, dim]
  std::vector<float> prompt_track;    // [prompt_max_len, dim]
  text_encoder::Tokenizer desc_tok;
  text_encoder::Tokenizer type_tok;

  void encode_description(std::optional<std::string_view> lyrics, float* dst, int* out_tokens) const;
  void encode_type_info(std::optional<std::string_view> style, float* dst, int* out_tokens) const;
};

void TextConditioner::Impl::encode_description(std::optional<std::string_view> lyrics, float* dst,
                                               int* out_tokens) const {
  std::string text = "<|im_start|>";
  if (lyrics) text.append(*lyrics);
  std::vector<std::int32_t> ids = desc_tok.encode(text);
  const int raw_len = static_cast<int>(ids.size());
  if (out_tokens) *out_tokens = raw_len;

  std::vector<std::int32_t> struct_idx(ids.size(), 0);
  std::vector<std::size_t> sp_list;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] >= k_struct_base_id && ids[i] < k_struct_base_id + static_cast<std::int32_t>(k_struct_tokens.size()))
      sp_list.push_back(i);
  }
  sp_list.push_back(ids.size());
  for (std::size_t s = 0; s + 1 < sp_list.size(); ++s) {
    const std::int32_t code = ids[sp_list[s]] - 151645;  // QwTokenizerConditioner: tokens[b, st] - 151645
    for (std::size_t pos = sp_list[s]; pos < sp_list[s + 1]; ++pos) struct_idx[pos] = code;
  }

  const int max_len = info.desc_max_len;
  const int dim = info.dim;
  for (int t = 0; t < max_len; ++t) {
    const std::int32_t tok = t < raw_len ? ids[static_cast<std::size_t>(t)] : k_pad_token_id;
    const std::int32_t st = t < raw_len ? struct_idx[static_cast<std::size_t>(t)] : 0;
    if (tok < 0 || tok >= info.desc_vocab)
      fail("description token id " + std::to_string(tok) + " outside [0, " + std::to_string(info.desc_vocab) + ")");
    if (st < 0 || st >= desc_struct.shape[0])
      fail("structure index " + std::to_string(st) + " outside [0, " + std::to_string(desc_struct.shape[0]) + ")");
    float* row = dst + static_cast<std::size_t>(t) * static_cast<std::size_t>(dim);
    decode_row(desc_proj, tok, dim, row, false);
    decode_row(desc_struct, st, dim, row, true);
  }
}

void TextConditioner::Impl::encode_type_info(std::optional<std::string_view> style, float* dst, int* out_tokens) const {
  std::string text = "<|im_start|>";
  if (style) text.append(*style);
  std::vector<std::int32_t> ids = type_tok.encode(text);
  const int raw_len = static_cast<int>(ids.size());
  if (out_tokens) *out_tokens = raw_len;

  const int max_len = info.type_max_len;
  const int dim = info.dim;
  for (int t = 0; t < max_len; ++t) {
    const std::int32_t tok = t < raw_len ? ids[static_cast<std::size_t>(t)] : k_pad_token_id;
    if (tok < 0 || tok >= info.type_vocab)
      fail("type_info token id " + std::to_string(tok) + " outside [0, " + std::to_string(info.type_vocab) + ")");
    float* row = dst + static_cast<std::size_t>(t) * static_cast<std::size_t>(dim);
    decode_row(type_proj, tok, dim, row, false);
  }
}

TextConditioner::TextConditioner() : impl_(std::make_unique<Impl>()) {}
TextConditioner::~TextConditioner() = default;
TextConditioner::TextConditioner(TextConditioner&&) noexcept = default;
TextConditioner& TextConditioner::operator=(TextConditioner&&) noexcept = default;

void TextConditioner::load(const fs::path& lm_dir, const fs::path& tokenizer_dir) {
  release();
  if (!has_tokenizer_files(tokenizer_dir))
    fail("tokenizer directory '" + tokenizer_dir.string() +
         "' lacks Qwen2 BPE files (expected vocab.json + merges.txt or tokenizer.json)");

  const nlohmann::json cfg = read_json_file(lm_dir / "config.json");
  if (cfg.value("format", std::string()) != k_lm_format)
    fail((lm_dir / "config.json").string() + ": format is not " + k_lm_format);
  const int dim = cfg.at("dim").get<int>();
  const int code_depth = cfg.at("code_depth").get<int>();
  const int vocab_out = cfg.at("vocab_out").get<int>();
  const int code_size = cfg.value("code_size", vocab_out - 1);
  const int frame_rate = cfg.value("frame_rate", 25);
  const double prompt_len = cfg.value("prompt_len", 10.0);
  const std::vector<int> track_codebooks = cfg.at("track_codebooks").get<std::vector<int>>();
  if (dim <= 0 || code_depth < 2 || code_size <= 0 || frame_rate <= 0)
    fail("invalid dimensions in " + (lm_dir / "config.json").string());

  const fs::path sf_path = lm_dir / "model.safetensors";
  os::MappedFile mapped(sf_path);
  const auto tensors = index_cond_tensors(mapped, sf_path);

  const int min_desc_vocab = k_base_vocab_size + static_cast<int>(k_struct_tokens.size());
  const WeightView desc_proj = require_2d(tensors, "cond.description.output_proj.weight", min_desc_vocab, dim);
  const WeightView desc_struct = require_2d(tensors, "cond.description.structure_emb.weight",
                                            static_cast<int>(k_struct_tokens.size()) + 1, dim);
  const WeightView type_proj = require_2d(tensors, "cond.type_info.output_proj.weight", k_base_vocab_size, dim);

  const int pad_code = code_size + 1;  // QuantizedEmbeddingConditioner: padding_idx = code_size + 1 (16385)
  const WeightView emb0 = require_2d(tensors, "cond.prompt_audio.emb.0.weight", pad_code + 1, dim);
  std::vector<WeightView> emb_tracks;
  emb_tracks.reserve(track_codebooks.size());
  for (int k : track_codebooks)
    emb_tracks.push_back(
        require_2d(tensors, "cond.prompt_audio.emb." + std::to_string(k) + ".weight", pad_code + 1, dim));
  const std::vector<float> eot_primary = read_vec(tensors, "cond.prompt_audio.EOT_emb", dim);
  const std::vector<float> eot_track = read_vec(tensors, "cond.prompt_audio.layer2_EOT_emb", dim);

  const int type_vocab = static_cast<int>(type_proj.shape[0]);
  const std::string ver_hint = cfg.value("conditioner_version", std::string());
  const bool is_v2 = ver_hint == "v2" ||
                     (ver_hint.empty() && type_vocab >= k_base_vocab_size + static_cast<int>(k_v2_type_tokens.size()));

  int desc_max_len = is_v2 ? k_default_desc_max_v2 : k_default_desc_max_v1;
  int prompt_max_len = static_cast<int>(std::lround(prompt_len * frame_rate)) + 2;
  int type_max_len = is_v2 ? k_default_type_max_v2 : k_default_type_max_v1;
  if (cfg.contains("conditioner_max_len") && cfg["conditioner_max_len"].is_object()) {
    const auto& ml = cfg["conditioner_max_len"];
    desc_max_len = ml.value("description", desc_max_len);
    prompt_max_len = ml.value("prompt_audio", prompt_max_len);
    type_max_len = ml.value("type_info", type_max_len);
  }
  if (desc_max_len <= 0 || prompt_max_len < 2 || type_max_len <= 0)
    fail("conditioner_max_len entries must be positive");

  // Build exact Qwen2-7B + SongGeneration special token tables (avoiding Qwen2.5/3 151646+ ID collisions).
  std::vector<std::pair<std::string_view, std::int32_t>> desc_added = {
      {"<|endoftext|>", k_pad_token_id},
      {"<|im_start|>", k_im_start_token_id},
      {"<|im_end|>", k_im_end_token_id},
  };
  for (std::size_t i = 0; i < k_struct_tokens.size(); ++i)
    desc_added.emplace_back(k_struct_tokens[i], k_struct_base_id + static_cast<std::int32_t>(i));
  if (is_v2) desc_added.emplace_back(".", k_dot_token_id);

  std::vector<std::pair<std::string_view, std::int32_t>> type_added = {
      {"<|endoftext|>", k_pad_token_id},
      {"<|im_start|>", k_im_start_token_id},
      {"<|im_end|>", k_im_end_token_id},
  };
  if (is_v2) {
    for (std::size_t i = 0; i < k_v2_type_tokens.size(); ++i)
      type_added.emplace_back(k_v2_type_tokens[i], k_base_vocab_size + static_cast<std::int32_t>(i));
    type_added.emplace_back(".", k_dot_token_id);
  }

  text_encoder::Tokenizer desc_tok = text_encoder::Tokenizer::from_base_bpe(tokenizer_dir, desc_added);
  text_encoder::Tokenizer type_tok = text_encoder::Tokenizer::from_base_bpe(tokenizer_dir, type_added);

  // Materialize the constant null-prompt_audio block once (EOT + 251 padding rows).
  const std::size_t d = static_cast<std::size_t>(dim);
  std::vector<float> pad_p(d, 0.0f), pad_t(d, 0.0f);
  decode_row(emb0, pad_code, dim, pad_p.data(), false);
  for (std::size_t i = 0; i < emb_tracks.size(); ++i) decode_row(emb_tracks[i], pad_code, dim, pad_t.data(), i > 0);

  std::vector<float> prompt_primary(static_cast<std::size_t>(prompt_max_len) * d);
  std::vector<float> prompt_track(static_cast<std::size_t>(prompt_max_len) * d);
  std::copy(eot_primary.begin(), eot_primary.end(), prompt_primary.begin());
  std::copy(eot_track.begin(), eot_track.end(), prompt_track.begin());
  for (int r = 1; r < prompt_max_len; ++r) {
    std::copy(pad_p.begin(), pad_p.end(), prompt_primary.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * d));
    std::copy(pad_t.begin(), pad_t.end(), prompt_track.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * d));
  }

  Impl& m = *impl_;
  m.mapped = std::move(mapped);
  m.desc_proj = desc_proj;
  m.desc_struct = desc_struct;
  m.type_proj = type_proj;
  m.prompt_primary = std::move(prompt_primary);
  m.prompt_track = std::move(prompt_track);
  m.desc_tok = std::move(desc_tok);
  m.type_tok = std::move(type_tok);
  m.info = ConditionerInfo{dim, desc_max_len, prompt_max_len, type_max_len, static_cast<int>(desc_proj.shape[0]),
                           type_vocab, is_v2, tokenizer_dir};
  m.loaded = true;
}

void TextConditioner::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.mapped = os::MappedFile{};
  m.prompt_primary.clear();
  m.prompt_track.clear();
  m.desc_tok = text_encoder::Tokenizer{};
  m.type_tok = text_encoder::Tokenizer{};
  m.info = ConditionerInfo{};
}

bool TextConditioner::loaded() const noexcept { return impl_->loaded; }
const ConditionerInfo& TextConditioner::info() const { return impl_->info; }

ConditionRows TextConditioner::encode(const TextPrompt& prompt, bool with_uncond) const {
  const Impl& m = *impl_;
  if (!m.loaded) fail("conditioner not loaded");
  const std::string clean_style = ascii_lower(trim_ascii(prompt.style));
  const std::string clean_lyrics = collapse_double_spaces(trim_ascii(prompt.lyrics));
  if (prompt.instrumental && !clean_lyrics.empty())
    fail("instrumental request cannot carry non-empty lyrics");
  if (clean_style.empty() && clean_lyrics.empty())
    fail("at least one of style/description or lyrics must be non-empty");

  const bool pure_music = prompt.instrumental || prompt.bgm_mode;
  // v2 checkpoints (type_vocab >= 151652) accept '.' paired with [Pure-Music]; v1 checkpoints
  // (songgeneration_base_new) require explicit instrumental structure spans so the LM has a valid
  // structure_emb plan and avoids opening white-noise bursts / collapse.
  const std::string cond_lyrics =
      (pure_music || clean_lyrics.empty())
          ? (m.info.is_v2 ? std::string(".")
                          : std::string("[intro-short] ; [inst-medium] ; [inst-medium] ; [outro-short]"))
          : clean_lyrics;
  std::optional<std::string> cond_style;
  std::optional<std::string> uncond_style;
  if (m.info.is_v2) {
    if (pure_music) {
      cond_style = clean_style.empty() ? std::string("[Musicality-very-high], [Pure-Music], .")
                                       : "[Musicality-very-high], [Pure-Music], " + clean_style;
    } else {
      cond_style = clean_style.empty() ? std::string("[Musicality-very-high], .")
                                       : "[Musicality-very-high], " + clean_style;
    }
    uncond_style = "[Musicality-very-low], .";
  } else {
    if (!clean_style.empty()) cond_style = clean_style;
  }

  const int total_rows = m.info.total_rows();
  const std::size_t d = static_cast<std::size_t>(m.info.dim);
  const std::size_t desc_elems = static_cast<std::size_t>(m.info.desc_max_len) * d;
  const std::size_t prompt_elems = static_cast<std::size_t>(m.info.prompt_max_len) * d;
  const std::size_t total_elems = static_cast<std::size_t>(total_rows) * d;

  ConditionRows out;
  out.rows = total_rows;
  out.dim = m.info.dim;
  out.cond_prefix.resize(total_elems);
  out.cond_track.resize(total_elems);

  // Fuser prepend order: [description, prompt_audio, type_info].
  m.encode_description(cond_lyrics, out.cond_prefix.data(), &out.desc_tokens);
  std::copy_n(out.cond_prefix.data(), desc_elems, out.cond_track.data());

  std::copy(m.prompt_primary.begin(), m.prompt_primary.end(), out.cond_prefix.data() + desc_elems);
  std::copy(m.prompt_track.begin(), m.prompt_track.end(), out.cond_track.data() + desc_elems);

  const std::size_t type_off = desc_elems + prompt_elems;
  m.encode_type_info(cond_style ? std::optional<std::string_view>(*cond_style) : std::nullopt,
                     out.cond_prefix.data() + type_off, &out.type_tokens);
  std::copy_n(out.cond_prefix.data() + type_off, static_cast<std::size_t>(m.info.type_max_len) * d,
              out.cond_track.data() + type_off);

  if (with_uncond) {
    out.uncond_prefix.resize(total_elems);
    out.uncond_track.resize(total_elems);
    m.encode_description(std::nullopt, out.uncond_prefix.data(), nullptr);
    std::copy_n(out.uncond_prefix.data(), desc_elems, out.uncond_track.data());

    std::copy(m.prompt_primary.begin(), m.prompt_primary.end(), out.uncond_prefix.data() + desc_elems);
    std::copy(m.prompt_track.begin(), m.prompt_track.end(), out.uncond_track.data() + desc_elems);

    m.encode_type_info(uncond_style ? std::optional<std::string_view>(*uncond_style) : std::nullopt,
                       out.uncond_prefix.data() + type_off, nullptr);
    std::copy_n(out.uncond_prefix.data() + type_off, static_cast<std::size_t>(m.info.type_max_len) * d,
                out.uncond_track.data() + type_off);
  }
  return out;
}

}  // namespace h3::songgen
