#include "models/ltx23/ltx23_tokenizer.h"

#include "core/safetensors.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>

namespace h3::ltx23 {
namespace {

class ProtoReader {
 public:
  ProtoReader(const std::byte* data, std::size_t size) : data_(data), size_(size) {}

  bool eof() const noexcept { return pos_ >= size_; }

  std::uint64_t read_varint() {
    std::uint64_t v = 0;
    int shift = 0;
    while (pos_ < size_) {
      const std::uint8_t b = static_cast<std::uint8_t>(data_[pos_++]);
      v |= static_cast<std::uint64_t>(b & 0x7Fu) << shift;
      if ((b & 0x80u) == 0u) return v;
      shift += 7;
      if (shift > 63) throw std::runtime_error("ltx23 tokenizer: corrupt varint");
    }
    throw std::runtime_error("ltx23 tokenizer: truncated varint");
  }

  float read_f32() {
    if (pos_ + 4 > size_) throw std::runtime_error("ltx23 tokenizer: truncated float32");
    float v = 0.0f;
    std::memcpy(&v, data_ + pos_, 4);
    pos_ += 4;
    return v;
  }

  std::span<const std::byte> read_bytes() {
    const std::uint64_t len = read_varint();
    if (len > size_ - pos_) throw std::runtime_error("ltx23 tokenizer: truncated bytes field");
    const std::span<const std::byte> s(data_ + pos_, static_cast<std::size_t>(len));
    pos_ += static_cast<std::size_t>(len);
    return s;
  }

  void skip_field(std::uint32_t wire_type) {
    switch (wire_type) {
      case 0: (void)read_varint(); return;
      case 1:
        if (pos_ + 8 > size_) throw std::runtime_error("ltx23 tokenizer: truncated fixed64");
        pos_ += 8;
        return;
      case 2: (void)read_bytes(); return;
      case 5:
        if (pos_ + 4 > size_) throw std::runtime_error("ltx23 tokenizer: truncated fixed32");
        pos_ += 4;
        return;
      default:
        throw std::runtime_error("ltx23 tokenizer: unsupported protobuf wire type " + std::to_string(wire_type));
    }
  }

 private:
  const std::byte* data_ = nullptr;
  std::size_t size_ = 0;
  std::size_t pos_ = 0;
};

struct RawPiece {
  std::string piece;
  float score = 0.0f;
  std::uint32_t type = 1;  // 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
};

RawPiece parse_sentence_piece(std::span<const std::byte> msg) {
  ProtoReader r(msg.data(), msg.size());
  RawPiece out;
  while (!r.eof()) {
    const std::uint64_t tag = r.read_varint();
    const std::uint32_t field = static_cast<std::uint32_t>(tag >> 3);
    const std::uint32_t wire = static_cast<std::uint32_t>(tag & 7u);
    if (field == 1 && wire == 2) {
      const auto s = r.read_bytes();
      out.piece.assign(reinterpret_cast<const char*>(s.data()), s.size());
    } else if (field == 2 && wire == 5) {
      out.score = r.read_f32();
    } else if (field == 3 && wire == 0) {
      out.type = static_cast<std::uint32_t>(r.read_varint());
    } else {
      r.skip_field(wire);
    }
  }
  return out;
}

std::string replace_ascii_space_sp(std::string_view s) {
  // Replace ' ' (0x20) with SentencePiece space marker U+2581 ("\xE2\x96\x81").
  std::string out;
  out.reserve(s.size() + 32);
  for (unsigned char c : s) {
    if (c == ' ') out.append("\xE2\x96\x81");
    else out.push_back(static_cast<char>(c));
  }
  return out;
}

std::size_t utf8_char_len(unsigned char b) noexcept {
  if (b < 0x80u) return 1;
  if ((b & 0xE0u) == 0xC0u) return 2;
  if ((b & 0xF0u) == 0xE0u) return 3;
  if ((b & 0xF8u) == 0xF0u) return 4;
  return 1;
}

int parse_hex_byte_token(std::string_view p) {
  // Matches `<0xXX>`
  if (p.size() != 6 || !p.starts_with("<0x") || p[5] != '>') return -1;
  auto hex = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    return -1;
  };
  const int hi = hex(p[3]), lo = hex(p[4]);
  if (hi < 0 || lo < 0) return -1;
  return (hi << 4) | lo;
}

}  // namespace

Gemma3Tokenizer Gemma3Tokenizer::from_safetensors(const Safetensors& file, const Gemma3Config& cfg) {
  if (!file.has("spiece_model")) {
    throw std::runtime_error("ltx23 tokenizer: safetensors checkpoint lacks spiece_model tensor");
  }
  const TensorView& tv = file.at("spiece_model");
  if (tv.dtype != Dtype::u8 || tv.bytes == 0) {
    throw std::runtime_error("ltx23 tokenizer: invalid spiece_model tensor dtype/size");
  }
  return from_model_bytes({tv.data, tv.bytes}, cfg);
}

Gemma3Tokenizer Gemma3Tokenizer::from_model_file(const std::filesystem::path& model_path, const Gemma3Config& cfg) {
  std::error_code ec;
  if (std::filesystem::is_symlink(model_path, ec)) {
    throw std::runtime_error("ltx23 tokenizer: symlink path rejected: " + model_path.string());
  }
  const std::filesystem::path target =
      std::filesystem::is_directory(model_path, ec) ? (model_path / "tokenizer.model") : model_path;
  if (std::filesystem::is_symlink(target, ec) || !std::filesystem::is_regular_file(target, ec)) {
    throw std::runtime_error("ltx23 tokenizer: expected regular non-symlink model file: " + target.string());
  }
  std::ifstream in(target, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("ltx23 tokenizer: cannot open " + target.string());
  const auto sz = in.tellg();
  if (sz <= 0) throw std::runtime_error("ltx23 tokenizer: empty model file " + target.string());
  std::vector<std::byte> buf(static_cast<std::size_t>(sz));
  in.seekg(0);
  if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
    throw std::runtime_error("ltx23 tokenizer: failed reading " + target.string());
  }
  return from_model_bytes(buf, cfg);
}

Gemma3Tokenizer Gemma3Tokenizer::from_model_bytes(std::span<const std::byte> proto_bytes, const Gemma3Config& cfg) {
  Gemma3Tokenizer tok;
  tok.cfg_ = cfg;
  std::fill(std::begin(tok.byte_ids_), std::end(tok.byte_ids_), cfg.unk_id);
  tok.special_by_first_.resize(256);

  ProtoReader r(proto_bytes.data(), proto_bytes.size());
  while (!r.eof()) {
    const std::uint64_t tag = r.read_varint();
    const std::uint32_t field = static_cast<std::uint32_t>(tag >> 3);
    const std::uint32_t wire = static_cast<std::uint32_t>(tag & 7u);
    if (field == 1 && wire == 2) {
      RawPiece rp = parse_sentence_piece(r.read_bytes());
      const std::int32_t id = static_cast<std::int32_t>(tok.id_to_piece_.size());
      tok.id_to_piece_.push_back(rp.piece);
      if (rp.type == 1) {
        tok.vocab_.emplace(rp.piece, Entry{id, rp.score});
      } else if (rp.type == 6) {
        const int b = parse_hex_byte_token(rp.piece);
        if (b >= 0 && b < 256) tok.byte_ids_[b] = id;
      } else if (rp.type == 3 || rp.type == 4) {
        tok.special_map_.emplace(rp.piece, id);
      }
    } else {
      r.skip_field(wire);
    }
  }

  // Ensure Gemma-3 multimodal special token is registered matching LTX-2.3 tokenizer args.
  if (tok.special_map_.find("<image_soft_token>") == tok.special_map_.end()) {
    tok.special_map_.emplace("<image_soft_token>", cfg.image_soft_token_id);
  }
  if (static_cast<std::int32_t>(tok.id_to_piece_.size()) <= cfg.image_soft_token_id) {
    tok.id_to_piece_.resize(static_cast<std::size_t>(cfg.image_soft_token_id) + 1);
    tok.id_to_piece_[cfg.image_soft_token_id] = "<image_soft_token>";
  }

  for (const auto& [piece, id] : tok.special_map_) {
    if (piece.empty()) continue;
    tok.special_by_first_[static_cast<unsigned char>(piece[0])].emplace_back(piece, id);
  }
  for (auto& bucket : tok.special_by_first_) {
    std::sort(bucket.begin(), bucket.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
  }
  tok.loaded_ = !tok.vocab_.empty();
  if (!tok.loaded_) throw std::runtime_error("ltx23 tokenizer: parsed empty vocabulary");
  return tok;
}

void Gemma3Tokenizer::encode_segment(std::string_view norm_segment, std::vector<std::int32_t>& out) const {
  if (norm_segment.empty()) return;

  struct Symbol {
    std::size_t begin = 0;
    std::size_t len = 0;
    int prev = -1;
    int next = -1;
    bool alive = true;
  };
  std::vector<Symbol> syms;
  syms.reserve(norm_segment.size());

  std::size_t i = 0;
  while (i < norm_segment.size()) {
    const std::size_t clen = std::min(utf8_char_len(static_cast<unsigned char>(norm_segment[i])),
                                      norm_segment.size() - i);
    const int idx = static_cast<int>(syms.size());
    syms.push_back(Symbol{i, clen, idx - 1, idx + 1, true});
    i += clen;
  }
  if (!syms.empty()) syms.back().next = -1;

  struct Cand {
    float score = 0.0f;
    int left = -1;
    std::size_t merged_len = 0;
    bool operator<(const Cand& o) const noexcept {
      if (score != o.score) return score < o.score;
      return left > o.left;  // leftmost tie-breaker
    }
  };
  std::priority_queue<Cand> pq;

  auto try_push = [&](int left) {
    if (left < 0 || !syms[left].alive) return;
    const int right = syms[left].next;
    if (right < 0 || !syms[right].alive) return;
    if (syms[left].begin + syms[left].len != syms[right].begin) return;
    const std::size_t mlen = syms[left].len + syms[right].len;
    const std::string_view merged = norm_segment.substr(syms[left].begin, mlen);
    const auto it = vocab_.find(merged);
    if (it != vocab_.end()) {
      pq.push(Cand{it->second.score, left, mlen});
    }
  };

  for (int k = 0; k + 1 < static_cast<int>(syms.size()); ++k) {
    try_push(k);
  }

  while (!pq.empty()) {
    const Cand c = pq.top();
    pq.pop();
    const int left = c.left;
    if (left < 0 || !syms[left].alive) continue;
    const int right = syms[left].next;
    if (right < 0 || !syms[right].alive) continue;
    if (syms[left].len + syms[right].len != c.merged_len) continue;

    syms[left].len = c.merged_len;
    syms[right].alive = false;
    const int after = syms[right].next;
    syms[left].next = after;
    if (after >= 0) syms[after].prev = left;

    try_push(syms[left].prev);
    try_push(left);
  }

  for (int cur = 0; cur >= 0; cur = syms[cur].next) {
    const std::string_view piece = norm_segment.substr(syms[cur].begin, syms[cur].len);
    const auto it = vocab_.find(piece);
    if (it != vocab_.end()) {
      out.push_back(it->second.id);
    } else {
      for (unsigned char b : piece) {
        out.push_back(byte_ids_[b]);
      }
    }
  }
}

std::vector<std::int32_t> Gemma3Tokenizer::encode_raw(std::string_view text, bool add_bos) const {
  if (!loaded_) throw std::runtime_error("ltx23 tokenizer: not initialized");
  std::vector<std::int32_t> out;
  out.reserve(text.size() + 8);
  if (add_bos) out.push_back(cfg_.bos_id);

  const std::string norm = replace_ascii_space_sp(text);
  std::size_t seg_start = 0;
  std::size_t i = 0;
  while (i < norm.size()) {
    const unsigned char fb = static_cast<unsigned char>(norm[i]);
    const auto& bucket = special_by_first_[fb];
    std::int32_t hit_id = -1;
    std::size_t hit_len = 0;
    for (const auto& [tok, id] : bucket) {
      if (norm.size() - i >= tok.size() &&
          std::string_view(norm.data() + i, tok.size()) == tok) {
        hit_id = id;
        hit_len = tok.size();
        break;
      }
    }
    if (hit_len > 0) {
      if (i > seg_start) {
        encode_segment(std::string_view(norm.data() + seg_start, i - seg_start), out);
      }
      out.push_back(hit_id);
      i += hit_len;
      seg_start = i;
    } else {
      ++i;
    }
  }
  if (seg_start < norm.size()) {
    encode_segment(std::string_view(norm.data() + seg_start, norm.size() - seg_start), out);
  }
  return out;
}

TokenizedPrompt Gemma3Tokenizer::encode_prompt(std::string_view prompt, bool apply_chat_template,
                                               std::string_view system_prompt, int pad_to_min_len) const {
  const std::string text =
      apply_chat_template ? format_gemma3_prompt(prompt, system_prompt) : std::string(prompt);
  std::vector<std::int32_t> raw = encode_raw(text, true);
  const int min_len = (pad_to_min_len >= 0) ? pad_to_min_len : cfg_.min_tokens;

  TokenizedPrompt res;
  res.valid_tokens = static_cast<int>(raw.size());
  if (static_cast<int>(raw.size()) < min_len) {
    const int pads = min_len - static_cast<int>(raw.size());
    res.ids.assign(static_cast<std::size_t>(pads), cfg_.pad_id);
    res.ids.insert(res.ids.end(), raw.begin(), raw.end());
    res.attention_mask.assign(static_cast<std::size_t>(pads), 0);
    res.attention_mask.resize(static_cast<std::size_t>(min_len), 1);
  } else {
    res.ids = std::move(raw);
    res.attention_mask.assign(res.ids.size(), 1);
  }
  return res;
}

std::optional<std::int32_t> Gemma3Tokenizer::piece_to_id(std::string_view piece) const {
  if (const auto it = special_map_.find(piece); it != special_map_.end()) return it->second;
  if (const auto it = vocab_.find(piece); it != vocab_.end()) return it->second.id;
  return std::nullopt;
}

std::optional<std::string_view> Gemma3Tokenizer::id_to_piece(std::int32_t id) const {
  if (id < 0 || static_cast<std::size_t>(id) >= id_to_piece_.size()) return std::nullopt;
  return std::string_view(id_to_piece_[static_cast<std::size_t>(id)]);
}

}  // namespace h3::ltx23
