#include "models/yue2/tiktoken.h"

#include "models/text/tokenizer.h"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::yue2 {

namespace {

int b64_val(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

std::string base64_decode(std::string_view s) {
  std::string out;
  out.reserve((s.size() * 3) / 4);
  int val = 0;
  int valb = -8;
  for (unsigned char c : s) {
    if (c == '=') break;
    const int d = b64_val(c);
    if (d < 0) throw std::runtime_error("yue2_tiktoken: invalid base64 character");
    val = (val << 6) + d;
    valb += 6;
    if (valb >= 0) {
      out.push_back(static_cast<char>((val >> valb) & 0xFF));
      valb -= 8;
    }
  }
  return out;
}

std::string sanitize_utf8_replace(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  std::size_t i = 0;
  const auto push_repl = [&]() { out.append("\xEF\xBF\xBD"); };
  while (i < raw.size()) {
    const unsigned char c0 = static_cast<unsigned char>(raw[i]);
    if (c0 < 0x80) {
      out.push_back(static_cast<char>(c0));
      ++i;
    } else if ((c0 & 0xE0) == 0xC0) {
      if (i + 1 < raw.size() && (static_cast<unsigned char>(raw[i + 1]) & 0xC0) == 0x80 && c0 >= 0xC2) {
        out.append(raw.substr(i, 2));
        i += 2;
      } else {
        push_repl();
        ++i;
      }
    } else if ((c0 & 0xF0) == 0xE0) {
      if (i + 2 < raw.size()) {
        const unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(raw[i + 2]);
        const std::uint32_t cp = ((c0 & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
          out.append(raw.substr(i, 3));
          i += 3;
          continue;
        }
      }
      push_repl();
      ++i;
    } else if ((c0 & 0xF8) == 0xF0) {
      if (i + 3 < raw.size()) {
        const unsigned char c1 = static_cast<unsigned char>(raw[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(raw[i + 2]);
        const unsigned char c3 = static_cast<unsigned char>(raw[i + 3]);
        const std::uint32_t cp = ((c0 & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu);
        if ((c1 & 0xC0) == 0x80 && (c2 & 0xC0) == 0x80 && (c3 & 0xC0) == 0x80 && cp >= 0x10000 && cp <= 0x10FFFF) {
          out.append(raw.substr(i, 4));
          i += 4;
          continue;
        }
      }
      push_repl();
      ++i;
    } else {
      push_repl();
      ++i;
    }
  }
  return out;
}

}  // namespace

YuE2Tokenizer::YuE2Tokenizer(const std::filesystem::path& tiktoken_file) { load(tiktoken_file); }

void YuE2Tokenizer::load(const std::filesystem::path& tiktoken_file) {
  std::ifstream in(tiktoken_file, std::ios::binary);
  if (!in) throw std::runtime_error("yue2_tiktoken: cannot open " + tiktoken_file.string());

  ranks_.clear();
  ranks_.reserve(kEod * 2);
  id_to_bytes_.clear();
  id_to_bytes_.resize(kEod + 8 + 200);

  std::string line;
  std::int32_t count = 0;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    const std::size_t sp = line.find_first_of(" \t");
    if (sp == std::string::npos) throw std::runtime_error("yue2_tiktoken: malformed line");
    std::string tok_bytes = base64_decode(std::string_view(line).substr(0, sp));
    const std::size_t rpos = line.find_first_not_of(" \t", sp);
    if (rpos == std::string::npos) throw std::runtime_error("yue2_tiktoken: missing rank");
    const std::int32_t rank = std::stoi(line.substr(rpos));
    if (rank < 0 || rank >= kEod) throw std::runtime_error("yue2_tiktoken: rank out of ordinary range");
    ranks_.emplace(tok_bytes, rank);
    id_to_bytes_[static_cast<std::size_t>(rank)] = std::move(tok_bytes);
    ++count;
  }
  if (count != kEod) {
    throw std::runtime_error("yue2_tiktoken: expected 151643 ordinary tokens, got " + std::to_string(count));
  }

  static const char* kBaseSpecials[] = {
      "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<R>", "<S>", "<X>", "<mask>", "<sep>"
  };
  for (int i = 0; i < 8; ++i) id_to_bytes_[static_cast<std::size_t>(kEod + i)] = kBaseSpecials[i];
  for (int i = 0; i < 200; ++i) {
    id_to_bytes_[static_cast<std::size_t>(kEod + 8 + i)] = "<extra_" + std::to_string(i) + ">";
  }
  id_to_bytes_[static_cast<std::size_t>(kAbcStart)] = "<abc>";
  id_to_bytes_[static_cast<std::size_t>(kAbcEnd)] = "</abc>";
}

void YuE2Tokenizer::bpe_encode_piece(std::string_view raw_bytes, std::vector<std::int32_t>& out) const {
  if (raw_bytes.empty()) return;
  if (const auto direct = ranks_.find(raw_bytes); direct != ranks_.end()) {
    out.push_back(direct->second);
    return;
  }
  if (raw_bytes.size() == 1) {
    throw std::runtime_error("yue2_tiktoken: single byte missing from ranks");
  }

  struct Part {
    std::size_t start;
    std::int32_t rank;
  };
  const std::size_t n = raw_bytes.size();
  std::vector<Part> parts;
  parts.reserve(n + 1);
  for (std::size_t i = 0; i < n; ++i) parts.push_back(Part{i, std::numeric_limits<std::int32_t>::max()});
  parts.push_back(Part{n, std::numeric_limits<std::int32_t>::max()});

  auto get_rank = [&](std::size_t idx) -> std::int32_t {
    if (idx + 2 >= parts.size()) return std::numeric_limits<std::int32_t>::max();
    const std::string_view span = raw_bytes.substr(parts[idx].start, parts[idx + 2].start - parts[idx].start);
    const auto it = ranks_.find(span);
    return (it != ranks_.end()) ? it->second : std::numeric_limits<std::int32_t>::max();
  };

  for (std::size_t i = 0; i + 2 < parts.size(); ++i) parts[i].rank = get_rank(i);

  while (parts.size() > 2) {
    std::int32_t min_rank = std::numeric_limits<std::int32_t>::max();
    std::size_t min_idx = 0;
    for (std::size_t i = 0; i + 2 < parts.size(); ++i) {
      if (parts[i].rank < min_rank) {
        min_rank = parts[i].rank;
        min_idx = i;
      }
    }
    if (min_rank == std::numeric_limits<std::int32_t>::max()) break;
    parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(min_idx + 1));
    parts[min_idx].rank = get_rank(min_idx);
    if (min_idx > 0) parts[min_idx - 1].rank = get_rank(min_idx - 1);
  }

  for (std::size_t i = 0; i + 1 < parts.size(); ++i) {
    const std::string_view tok = raw_bytes.substr(parts[i].start, parts[i + 1].start - parts[i].start);
    const auto it = ranks_.find(tok);
    if (it == ranks_.end()) throw std::runtime_error("yue2_tiktoken: unmerged piece missing from ranks");
    out.push_back(it->second);
  }
}

std::vector<std::int32_t> YuE2Tokenizer::encode(std::string_view text) const {
  if (!loaded()) throw std::runtime_error("yue2_tiktoken: tokenizer not loaded");
  std::vector<std::int32_t> out;
  if (text.empty()) return out;
  const std::vector<std::string> pieces = h3::text_encoder::qwen2_pretokenize_nfc(text);
  for (const std::string& p : pieces) bpe_encode_piece(p, out);
  return out;
}

std::string YuE2Tokenizer::decode(std::span<const std::int32_t> ids) const {
  if (!loaded()) throw std::runtime_error("yue2_tiktoken: tokenizer not loaded");
  std::string raw;
  const std::int32_t n_vocab = static_cast<std::int32_t>(id_to_bytes_.size());
  for (const std::int32_t id : ids) {
    if (id >= 0 && id < n_vocab) raw.append(id_to_bytes_[static_cast<std::size_t>(id)]);
  }
  return sanitize_utf8_replace(raw);
}

std::vector<std::int32_t> YuE2Tokenizer::token_prefixes(const SongRequest& req,
                                                        std::span<const std::int32_t> abc_ids) const {
  std::vector<std::int32_t> base;
  base.push_back(kEod);
  const std::vector<std::int32_t> txt_ids = encode(req.text());
  base.insert(base.end(), txt_ids.begin(), txt_ids.end());
  if (req.cot == "off") {
    base.push_back(kAbcStart);
    base.push_back(kAbcEnd);
    base.push_back(kMusicStart);
    return base;
  }
  std::vector<std::int32_t> owned_abc;
  std::span<const std::int32_t> use_abc = abc_ids;
  if (use_abc.empty()) {
    if (req.abc.empty()) {
      base.push_back(kAbcStart);
      return base;
    }
    owned_abc = encode(req.abc);
    use_abc = owned_abc;
  }
  for (std::int32_t t : use_abc) {
    if (t < 0 || t >= kEod) throw std::invalid_argument("yue2: ABC IDs must remain inside ordinary text vocab");
  }
  base.push_back(kAbcStart);
  base.insert(base.end(), use_abc.begin(), use_abc.end());
  base.push_back(kAbcEnd);
  base.push_back(kMusicStart);
  return base;
}

std::vector<std::int32_t> YuE2Tokenizer::negative_prefix(const SongRequest& req,
                                                         std::span<const std::int32_t> abc_ids) const {
  std::vector<std::int32_t> base;
  base.push_back(kEod);
  const std::vector<std::int32_t> inst_ids = encode(instruction_for_cot(req.cot));
  base.insert(base.end(), inst_ids.begin(), inst_ids.end());
  if (req.cot == "off") {
    base.push_back(kMusicStart);
    return base;
  }
  if (abc_ids.empty() && req.abc.empty()) {
    throw std::invalid_argument("yue2: symbolic CFG must retain exact positive-branch ABC IDs");
  }
  std::vector<std::int32_t> owned_abc;
  std::span<const std::int32_t> use_abc = abc_ids;
  if (use_abc.empty()) {
    owned_abc = encode(req.abc);
    use_abc = owned_abc;
  }
  for (std::int32_t t : use_abc) {
    if (t < 0 || t >= kEod) throw std::invalid_argument("yue2: ABC IDs must remain inside ordinary text vocab");
  }
  base.push_back(kAbcStart);
  base.insert(base.end(), use_abc.begin(), use_abc.end());
  base.push_back(kAbcEnd);
  base.push_back(kMusicStart);
  return base;
}

}  // namespace h3::yue2
