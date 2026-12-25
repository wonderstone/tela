#include "models/text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::text_encoder {

namespace {

#include "models/text/unicode.inc"
#include "models/text/marks.inc"

std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("tokenizer: cannot open " + path.string());
  const std::streamsize size = in.tellg();
  std::string out(std::size_t(std::max<std::streamsize>(size, 0)), '\0');
  in.seekg(0);
  if (size > 0 && !in.read(out.data(), size)) throw std::runtime_error("tokenizer: failed reading " + path.string());
  return out;
}

template <class Map>
struct VocabSax : nlohmann::json::json_sax_t {
  Map& vocab;
  int depth = 0;
  std::size_t entries = 0;
  std::string current_key;

  explicit VocabSax(Map& v) : vocab(v) {}

  bool null() override { return false; }
  bool boolean(bool) override { return false; }
  bool number_integer(number_integer_t val) override {
    if (depth != 1) return false;
    ++entries;
    vocab.emplace(std::move(current_key), std::int32_t(val));
    return true;
  }
  bool number_unsigned(number_unsigned_t val) override {
    if (depth != 1) return false;
    ++entries;
    vocab.emplace(std::move(current_key), std::int32_t(val));
    return true;
  }
  bool number_float(number_float_t, const string_t&) override { return false; }
  bool string(string_t&) override { return false; }
  bool binary(binary_t&) override { return false; }
  bool start_object(std::size_t) override { return ++depth == 1; }
  bool end_object() override { return --depth >= 0; }
  bool start_array(std::size_t) override { return false; }
  bool end_array() override { return false; }
  bool key(string_t& val) override {
    current_key = std::move(val);
    return true;
  }
  bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception& ex) override { throw ex; }
};

struct AddedTokensDecoderSax : nlohmann::json::json_sax_t {
  std::unordered_map<std::string, Tokenizer::AddedToken, Tokenizer::StringHash, Tokenizer::StringEq>& added;
  int depth = 0;
  bool in_decoder = false;
  std::string key_d1;
  std::string key_d2;
  std::string key_d3;
  std::int32_t cur_id = -1;
  bool has_id = false;
  std::string cur_content;
  bool has_content = false;
  bool cur_special = false;

  explicit AddedTokensDecoderSax(
      std::unordered_map<std::string, Tokenizer::AddedToken, Tokenizer::StringHash, Tokenizer::StringEq>& out)
      : added(out) {}

  bool null() override { return true; }
  bool boolean(bool val) override {
    if (in_decoder && depth == 3 && key_d3 == "special") cur_special = val;
    return true;
  }
  bool number_integer(number_integer_t) override { return true; }
  bool number_unsigned(number_unsigned_t) override { return true; }
  bool number_float(number_float_t, const string_t&) override { return true; }
  bool string(string_t& val) override {
    if (in_decoder && depth == 3 && key_d3 == "content") {
      cur_content = std::move(val);
      has_content = true;
    }
    return true;
  }
  bool binary(binary_t&) override { return true; }
  bool start_object(std::size_t) override {
    ++depth;
    if (depth == 2 && key_d1 == "added_tokens_decoder") {
      in_decoder = true;
    } else if (in_decoder && depth == 3) {
      has_content = false;
      cur_content.clear();
      cur_special = false;
      has_id = false;
      try {
        std::size_t pos = 0;
        const long long id_val = std::stoll(key_d2, &pos, 10);
        if (pos == key_d2.size() && id_val >= 0 && id_val <= 16777216) {
          cur_id = std::int32_t(id_val);
          has_id = true;
        }
      } catch (...) {
        has_id = false;
      }
    }
    return true;
  }
  bool end_object() override {
    if (in_decoder && depth == 3 && has_id && has_content) {
      added.insert_or_assign(std::move(cur_content), Tokenizer::AddedToken{cur_id, cur_special});
    } else if (in_decoder && depth == 2) {
      in_decoder = false;
    }
    --depth;
    return depth >= 0;
  }
  bool start_array(std::size_t) override {
    ++depth;
    return true;
  }
  bool end_array() override {
    --depth;
    return depth >= 0;
  }
  bool key(string_t& val) override {
    if (depth == 1) key_d1 = std::move(val);
    else if (depth == 2 && in_decoder) key_d2 = std::move(val);
    else if (depth == 3 && in_decoder) key_d3 = std::move(val);
    return true;
  }
  bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception& ex) override { throw ex; }
};

void append_utf8(std::uint32_t cp, std::string& out) {
  if (cp < 0x80) {
    out.push_back(char(cp));
  } else if (cp < 0x800) {
    out.push_back(char(0xC0 | (cp >> 6)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(char(0xE0 | (cp >> 12)));
    out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(char(0xF0 | (cp >> 18)));
    out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(char(0x80 | (cp & 0x3F)));
  }
}

void decode_utf8(std::string_view s, std::vector<std::uint32_t>& out) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(s.data());
  const std::size_t n = s.size();
  std::size_t i = 0;
  while (i < n) {
    const std::uint8_t b0 = p[i];
    if (b0 < 0x80) {
      out.push_back(b0);
      ++i;
    } else if (b0 >= 0xC2 && b0 <= 0xDF && i + 1 < n && (p[i + 1] & 0xC0) == 0x80) {
      out.push_back(((std::uint32_t(b0 & 0x1F) << 6) | (p[i + 1] & 0x3F)));
      i += 2;
    } else if (b0 >= 0xE0 && b0 <= 0xEF && i + 2 < n && (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80) {
      const std::uint32_t cp = (std::uint32_t(b0 & 0x0F) << 12) | (std::uint32_t(p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
      if (cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF)) {
        out.push_back(cp);
        i += 3;
      } else {
        out.push_back(0xFFFD);
        ++i;
      }
    } else if (b0 >= 0xF0 && b0 <= 0xF4 && i + 3 < n && (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 &&
               (p[i + 3] & 0xC0) == 0x80) {
      const std::uint32_t cp = (std::uint32_t(b0 & 0x07) << 18) | (std::uint32_t(p[i + 1] & 0x3F) << 12) |
                               (std::uint32_t(p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
      if (cp >= 0x10000 && cp <= 0x10FFFF) {
        out.push_back(cp);
        i += 4;
      } else {
        out.push_back(0xFFFD);
        ++i;
      }
    } else {
      out.push_back(0xFFFD);
      ++i;
    }
  }
}

template <std::size_t N>
bool in_ranges(std::uint32_t cp, const std::uint32_t (&table)[N][2]) {
  std::size_t lo = 0, hi = N;
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (cp < table[mid][0]) hi = mid;
    else if (cp > table[mid][1]) lo = mid + 1;
    else return true;
  }
  return false;
}

bool is_letter(std::uint32_t cp) {
  if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
  return in_ranges(cp, letter_ranges);
}

bool is_number(std::uint32_t cp) {
  if (cp < 0x80) return cp >= '0' && cp <= '9';
  return in_ranges(cp, number_ranges);
}

// \p{M}: Qwen3.5's pre-tokenizer keeps combining marks in letter runs ([\p{L}\p{M}]+), Qwen2's does not.
bool is_mark(std::uint32_t cp) { return cp >= 0x300 && in_ranges(cp, mark_ranges); }

bool is_space(std::uint32_t cp) {
  if (cp < 0x80) return cp == ' ' || (cp >= '\t' && cp <= '\r');
  return in_ranges(cp, space_ranges);
}

std::uint8_t combining_class(std::uint32_t cp) {
  if (cp < 0x300) return 0;
  std::size_t lo = 0, hi = std::size(combining_ranges);
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    if (cp < combining_ranges[mid][0]) hi = mid;
    else if (cp > combining_ranges[mid][1]) lo = mid + 1;
    else return std::uint8_t(combining_ranges[mid][2]);
  }
  return 0;
}

void decompose_cp(std::uint32_t cp, std::vector<std::uint32_t>& out) {

  if (cp >= 0xAC00 && cp <= 0xD7A3) {
    const std::uint32_t s = cp - 0xAC00;
    out.push_back(0x1100 + s / 588);
    out.push_back(0x1161 + (s % 588) / 28);
    if (const std::uint32_t t = s % 28; t > 0) out.push_back(0x11A7 + t);
    return;
  }
  if (cp >= 0x80) {
    std::size_t lo = 0, hi = std::size(decomposition_index);
    while (lo < hi) {
      const std::size_t mid = lo + (hi - lo) / 2;
      if (cp < decomposition_index[mid][0]) hi = mid;
      else if (cp > decomposition_index[mid][0]) lo = mid + 1;
      else {
        const std::uint32_t off = decomposition_index[mid][1], len = decomposition_index[mid][2];
        for (std::uint32_t k = 0; k < len; ++k) out.push_back(decomposition_pool[off + k]);
        return;
      }
    }
  }
  out.push_back(cp);
}

std::optional<std::uint32_t> compose_pair(std::uint32_t a, std::uint32_t b) {
  if (a >= 0x1100 && a <= 0x1112 && b >= 0x1161 && b <= 0x1175) {
    return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
  }
  if (a >= 0xAC00 && a <= 0xD7A3 && ((a - 0xAC00) % 28) == 0 && b >= 0x11A8 && b <= 0x11C2) {
    return a + (b - 0x11A7);
  }
  const std::uint64_t key = (std::uint64_t(a) << 32) | b;
  std::size_t lo = 0, hi = std::size(composition_pairs);
  while (lo < hi) {
    const std::size_t mid = lo + (hi - lo) / 2;
    const std::uint64_t cur = (std::uint64_t(composition_pairs[mid][0]) << 32) | composition_pairs[mid][1];
    if (key < cur) hi = mid;
    else if (key > cur) lo = mid + 1;
    else return composition_pairs[mid][2];
  }
  return std::nullopt;
}

std::vector<std::uint32_t> nfc(std::string_view piece) {
  bool is_ascii = true;
  for (unsigned char c : piece) {
    if (c >= 0x80) {
      is_ascii = false;
      break;
    }
  }
  std::vector<std::uint32_t> out;
  out.reserve(piece.size());
  if (is_ascii) {
    for (unsigned char c : piece) out.push_back(c);
    return out;
  }

  std::vector<std::uint32_t> raw, nfd;
  raw.reserve(piece.size());
  decode_utf8(piece, raw);
  nfd.reserve(raw.size() * 2);
  for (std::uint32_t cp : raw) decompose_cp(cp, nfd);

  for (std::size_t i = 0; i < nfd.size();) {
    if (combining_class(nfd[i]) == 0) {
      ++i;
      continue;
    }
    std::size_t j = i + 1;
    while (j < nfd.size() && combining_class(nfd[j]) > 0) ++j;
    for (std::size_t a = i + 1; a < j; ++a) {
      const std::uint32_t cur = nfd[a];
      const std::uint8_t cur_ccc = combining_class(cur);
      std::size_t b = a;
      while (b > i && combining_class(nfd[b - 1]) > cur_ccc) {
        nfd[b] = nfd[b - 1];
        --b;
      }
      nfd[b] = cur;
    }
    i = j;
  }

  std::size_t starter_idx = std::size_t(-1);
  std::uint8_t last_ccc = 0;
  for (std::uint32_t cp : nfd) {
    const std::uint8_t ccc = combining_class(cp);
    if (starter_idx != std::size_t(-1) && (last_ccc == 0 || last_ccc < ccc)) {
      if (const auto composed = compose_pair(out[starter_idx], cp)) {
        out[starter_idx] = *composed;
        continue;
      }
    }
    if (ccc == 0) {
      starter_idx = out.size();
      last_ccc = 0;
    } else {
      last_ccc = ccc;
    }
    out.push_back(cp);
  }
  return out;
}

struct ByteUtf8Table {
  std::array<std::array<char, 2>, 256> bytes{};
  std::array<std::uint8_t, 256> len{};
};

constexpr ByteUtf8Table make_byte_table() {
  ByteUtf8Table t{};
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const std::uint32_t cp = direct ? std::uint32_t(b) : std::uint32_t(256 + extra++);
    if (cp < 0x80) {
      t.bytes[b][0] = char(cp);
      t.len[b] = 1;
    } else {
      t.bytes[b][0] = char(0xC0 | (cp >> 6));
      t.bytes[b][1] = char(0x80 | (cp & 0x3F));
      t.len[b] = 2;
    }
  }
  return t;
}

inline constexpr ByteUtf8Table byte_table = make_byte_table();

constexpr std::array<std::int16_t, 512> make_rev_byte_table() {
  std::array<std::int16_t, 512> rev{};
  rev.fill(-1);
  int extra = 0;
  for (int b = 0; b < 256; ++b) {
    const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
    const std::uint32_t cp = direct ? std::uint32_t(b) : std::uint32_t(256 + extra++);
    rev[cp] = std::int16_t(b);
  }
  return rev;
}

inline constexpr auto rev_byte_table = make_rev_byte_table();

std::string unbyte_piece(std::string_view piece) {
  std::vector<std::uint32_t> cps;
  decode_utf8(piece, cps);
  std::string out;
  out.reserve(cps.size());
  for (std::uint32_t cp : cps) {
    if (cp < rev_byte_table.size() && rev_byte_table[cp] >= 0) {
      out.push_back(char(std::uint8_t(rev_byte_table[cp])));
    } else {
      append_utf8(cp, out);
    }
  }
  return out;
}

std::uint32_t ascii_lower(std::uint32_t cp) { return (cp >= 'A' && cp <= 'Z') ? cp + 32 : cp; }

// marks selects the Qwen3.5 regex: letter runs take combining marks and punctuation runs exclude them.
template <class Emit>
void pretokenize(std::span<const std::uint32_t> cps, bool marks, Emit&& emit) {
  const auto is_word = [marks](std::uint32_t cp) { return is_letter(cp) || (marks && is_mark(cp)); };
  const std::size_t n = cps.size();
  std::size_t i = 0;
  while (i < n) {

    if (cps[i] == '\'' && i + 1 < n) {
      const std::uint32_t c1 = ascii_lower(cps[i + 1]);
      if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        emit(cps.subspan(i, 2));
        i += 2;
        continue;
      }
      if (i + 2 < n) {
        const std::uint32_t c2 = ascii_lower(cps[i + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
          emit(cps.subspan(i, 3));
          i += 3;
          continue;
        }
      }
    }

    if (is_word(cps[i])) {
      std::size_t j = i + 1;
      while (j < n && is_word(cps[j])) ++j;
      emit(cps.subspan(i, j - i));
      i = j;
      continue;
    }
    if (cps[i] != '\r' && cps[i] != '\n' && !is_number(cps[i]) && i + 1 < n && is_word(cps[i + 1])) {
      std::size_t j = i + 2;
      while (j < n && is_word(cps[j])) ++j;
      emit(cps.subspan(i, j - i));
      i = j;
      continue;
    }

    if (is_number(cps[i])) {
      emit(cps.subspan(i, 1));
      ++i;
      continue;
    }

    const auto is_punct = [&](std::uint32_t cp) { return !is_space(cp) && !is_word(cp) && !is_number(cp); };
    if (is_punct(cps[i]) || (cps[i] == ' ' && i + 1 < n && is_punct(cps[i + 1]))) {
      std::size_t j = (cps[i] == ' ') ? i + 2 : i + 1;
      while (j < n && is_punct(cps[j])) ++j;
      while (j < n && (cps[j] == '\r' || cps[j] == '\n')) ++j;
      emit(cps.subspan(i, j - i));
      i = j;
      continue;
    }

    std::size_t k = i;
    std::size_t last_nl = std::size_t(-1);
    while (k < n && is_space(cps[k])) {
      if (cps[k] == '\r' || cps[k] == '\n') last_nl = k;
      ++k;
    }

    if (last_nl != std::size_t(-1)) {
      emit(cps.subspan(i, last_nl + 1 - i));
      i = last_nl + 1;
      continue;
    }

    if (k == n) {
      emit(cps.subspan(i, k - i));
      i = k;
      continue;
    }
    if (k - i > 1) {
      emit(cps.subspan(i, k - 1 - i));
      i = k - 1;
      continue;
    }

    emit(cps.subspan(i, k - i));
    i = k;
  }
}

template <class VocabMap>
void bpe_encode(std::span<const std::uint32_t> cps, const VocabMap& vocab,
                const std::unordered_map<std::string, int>& ranks, std::vector<std::int32_t>& out) {
  std::string utf8;
  utf8.reserve(cps.size() * 2);
  for (std::uint32_t cp : cps) append_utf8(cp, utf8);

  std::vector<std::string> word;
  word.reserve(utf8.size());
  for (unsigned char b : utf8) word.emplace_back(byte_table.bytes[b].data(), byte_table.len[b]);

  std::string pair_key;
  while (word.size() > 1) {
    int best_rank = -1;
    std::size_t best_idx = 0;
    for (std::size_t i = 0; i + 1 < word.size(); ++i) {
      pair_key.clear();
      pair_key.append(word[i]);
      pair_key.push_back(' ');
      pair_key.append(word[i + 1]);
      if (const auto it = ranks.find(pair_key); it != ranks.end() && (best_rank < 0 || it->second < best_rank)) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_rank < 0) break;

    const std::string first = word[best_idx];
    const std::string second = word[best_idx + 1];
    std::size_t write = 0;
    for (std::size_t i = 0; i < word.size();) {
      if (i + 1 < word.size() && word[i] == first && word[i + 1] == second) {
        word[write] = first + second;
        ++write;
        i += 2;
      } else {
        if (write != i) word[write] = std::move(word[i]);
        ++write;
        ++i;
      }
    }
    word.resize(write);
  }

  for (const std::string& piece : word) {
    const auto it = vocab.find(piece);
    if (it == vocab.end()) throw std::runtime_error("tokenizer: BPE piece missing from vocab: " + piece);
    out.push_back(it->second);
  }
}

template <class VocabMap>
void encode_chunk(std::string_view chunk, bool marks, const VocabMap& vocab,
                  const std::unordered_map<std::string, int>& ranks, std::vector<std::int32_t>& out) {
  if (chunk.empty()) return;
  const std::vector<std::uint32_t> cps = nfc(chunk);
  pretokenize(cps, marks, [&](std::span<const std::uint32_t> tok) { bpe_encode(tok, vocab, ranks, out); });
}


template <class VocabMap, class AddedMap>
struct TokenizerJsonSax : nlohmann::json::json_sax_t {
  VocabMap& vocab;
  std::unordered_map<std::string, int>& ranks;
  AddedMap& added;

  int depth = 0;
  std::string key_d1, key_d2, key_d3;
  bool marks = false;  // a pre_tokenizer regex with \p{M} (Qwen3.5)

  // added_tokens item state (object at depth 2 inside depth-1 array "added_tokens")
  bool in_added_arr = false;
  bool in_added_obj = false;
  bool has_id = false, has_content = false, cur_special = false;
  std::int32_t cur_id = -1;
  std::string cur_content;

  // model state
  bool in_model = false;
  bool in_vocab = false;
  bool in_merges = false;
  bool in_merge_pair = false;
  int merge_rank = 0;
  std::size_t vocab_entries = 0;
  std::size_t merge_entries = 0;
  std::string model_type;
  std::string merge_a, merge_b;
  int merge_elem = 0;

  TokenizerJsonSax(VocabMap& v, std::unordered_map<std::string, int>& r, AddedMap& a)
      : vocab(v), ranks(r), added(a) {}

  bool null() override { return true; }
  bool boolean(bool val) override {
    if (in_added_obj && depth == 3 && key_d3 == "special") cur_special = val;
    return true;
  }
  bool number_integer(number_integer_t val) override {
    if (in_added_obj && depth == 3 && key_d3 == "id") { cur_id = std::int32_t(val); has_id = true; }
    else if (in_vocab && depth == 3) { ++vocab_entries; vocab.emplace(std::move(key_d3), std::int32_t(val)); }
    return true;
  }
  bool number_unsigned(number_unsigned_t val) override {
    if (in_added_obj && depth == 3 && key_d3 == "id") { cur_id = std::int32_t(val); has_id = true; }
    else if (in_vocab && depth == 3) { ++vocab_entries; vocab.emplace(std::move(key_d3), std::int32_t(val)); }
    return true;
  }
  bool number_float(number_float_t, const string_t&) override { return true; }
  bool string(string_t& val) override {
    if (depth >= 2 && key_d1 == "pre_tokenizer" && val.find("\\p{M}") != std::string::npos) marks = true;
    if (in_model && depth == 2 && key_d2 == "type") {
      model_type = val;
    } else if (in_added_obj && depth == 3 && key_d3 == "content") {
      cur_content = std::move(val);
      has_content = true;
    } else if (in_merges && depth == 3 && !in_merge_pair) {
      ++merge_entries;
      ranks.emplace(std::move(val), merge_rank++);
    } else if (in_merge_pair && depth == 4) {
      if (merge_elem == 0) merge_a = std::move(val);
      else if (merge_elem == 1) merge_b = std::move(val);
      ++merge_elem;
    }
    return true;
  }
  bool binary(binary_t&) override { return true; }
  bool start_object(std::size_t) override {
    ++depth;
    if (depth == 2 && key_d1 == "model") in_model = true;
    else if (in_added_arr && depth == 3) {
      in_added_obj = true;
      has_id = false;
      has_content = false;
      cur_special = false;
      cur_id = -1;
      cur_content.clear();
    } else if (in_model && depth == 3 && key_d2 == "vocab") {
      in_vocab = true;
    }
    return true;
  }
  bool end_object() override {
    if (in_vocab && depth == 3) {
      in_vocab = false;
    } else if (in_added_obj && depth == 3) {
      if (has_id && has_content) added.insert_or_assign(std::move(cur_content), Tokenizer::AddedToken{cur_id, cur_special});
      in_added_obj = false;
    } else if (in_model && depth == 2) {
      in_model = false;
    }
    --depth;
    return depth >= 0;
  }
  bool start_array(std::size_t) override {
    ++depth;
    if (depth == 2 && key_d1 == "added_tokens") in_added_arr = true;
    else if (in_model && depth == 3 && key_d2 == "merges") in_merges = true;
    else if (in_merges && depth == 4) {
      in_merge_pair = true;
      merge_elem = 0;
      merge_a.clear();
      merge_b.clear();
    }
    return true;
  }
  bool end_array() override {
    if (in_merge_pair && depth == 4) {
      if (merge_elem >= 2) {
        std::string pair = merge_a;
        pair.push_back(' ');
        pair += merge_b;
        ++merge_entries;
        ranks.emplace(std::move(pair), merge_rank++);
      }
      in_merge_pair = false;
    } else if (in_merges && depth == 3) {
      in_merges = false;
    } else if (in_added_arr && depth == 2) {
      in_added_arr = false;
    }
    --depth;
    return depth >= 0;
  }
  bool key(string_t& val) override {
    if (depth == 1) key_d1 = std::move(val);
    else if (depth == 2) key_d2 = std::move(val);
    else if (depth == 3) key_d3 = std::move(val);
    return true;
  }
  bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception& ex) override { throw ex; }
};

constexpr std::size_t k_qwen2_base_vocab_size = 151643;
constexpr std::size_t k_qwen2_base_merges_count = 151387;

// Invariant anchors for Qwen2-7B base BPE (IDs 0..151642, merges 0..151386).
constexpr std::array<std::pair<std::string_view, std::int32_t>, 13> k_qwen2_vocab_anchors = {{
    {"!", 0},
    {".", 13},
    {"0", 15},
    {"9", 24},
    {"A", 32},
    {"a", 64},
    {"\xC4\x8A", 198},                                                   // Ċ
    {"\xC4\xA0", 220},                                                   // Ġ
    {"\xC4\xA0" "a", 264},                                               // Ġa
    {"\xC4\xA0" "the", 279},                                             // Ġthe
    {"\xC3\xA4\xC2\xBD\xC5\x82", 56568},                                 // ä½ł
    {"\xC3\xA5\xC2\xA5\xC2\xBD", 52801},                                 // å¥½
    {"\xC3\xA4\xC2\xB8\xC4\xB8\xC3\xA7\xC4\xB7\xC4\xAE", 99489},         // ä¸ĸçķĮ
}};

constexpr std::array<std::pair<std::string_view, int>, 12> k_qwen2_merge_anchors = {{
    {"\xC4\xA0 \xC4\xA0", 0},
    {"\xC4\xA0\xC4\xA0 \xC4\xA0\xC4\xA0", 1},
    {"i n", 2},
    {"\xC4\xA0 t", 3},
    {"e r", 5},
    {"a t", 10},
    {"\xC4\xA0 C", 100},
    {"ect or", 1000},
    {"Int erval", 10000},
    {"sl ash", 50000},
    {"\xC3\xA4\xC2\xBA \xC2\xA1", 100000},
    {"\xC3\xA2\xC2\xBD \xC4\xB9", 151386},
}};

constexpr std::array<std::pair<std::string_view, std::int32_t>, 3> k_qwen2_special_anchors = {{
    {"<|endoftext|>", 151643},
    {"<|im_start|>", 151644},
    {"<|im_end|>", 151645},
}};

template <class VocabMap, class AddedMap>
void validate_qwen2_base_bpe(const VocabMap& vocab, std::size_t vocab_entries,
                             const std::unordered_map<std::string, int>& ranks, std::size_t merge_entries,
                             const AddedMap& file_added,
                             std::span<const std::pair<std::string_view, std::int32_t>> caller_added,
                             std::string_view model_type, const std::filesystem::path& dir) {
  const auto bad = [&](const std::string& reason) -> void {
    throw std::runtime_error("tokenizer: Qwen2-7B base BPE validation failed in " + dir.string() + ": " + reason);
  };
  if (!model_type.empty() && model_type != "BPE")
    bad("expected model.type 'BPE', got '" + std::string(model_type) + "'");
  if (vocab.size() != k_qwen2_base_vocab_size || vocab_entries != k_qwen2_base_vocab_size)
    bad("expected base vocab size " + std::to_string(k_qwen2_base_vocab_size) + ", got " +
        std::to_string(vocab.size()) + " unique (" + std::to_string(vocab_entries) + " entries)");

  std::vector<std::uint8_t> seen(k_qwen2_base_vocab_size, 0);
  for (const auto& [piece, id] : vocab) {
    if (id < 0 || std::size_t(id) >= k_qwen2_base_vocab_size)
      bad("base vocab token '" + piece + "' has out-of-range id " + std::to_string(id));
    if (seen[std::size_t(id)]++) bad("duplicate base vocab id " + std::to_string(id));
  }
  for (const auto& [piece, want_id] : k_qwen2_vocab_anchors) {
    const auto it = vocab.find(piece);
    if (it == vocab.end() || it->second != want_id)
      bad("vocab anchor '" + std::string(piece) + "' expected id " + std::to_string(want_id) + ", got " +
          (it == vocab.end() ? std::string("missing") : std::to_string(it->second)));
  }

  if (ranks.size() != k_qwen2_base_merges_count || merge_entries != k_qwen2_base_merges_count)
    bad("expected " + std::to_string(k_qwen2_base_merges_count) + " BPE merges, got " + std::to_string(ranks.size()) +
        " unique (" + std::to_string(merge_entries) + " entries)");
  for (const auto& [pair, want_rank] : k_qwen2_merge_anchors) {
    const auto it = ranks.find(std::string(pair));
    if (it == ranks.end() || it->second != want_rank)
      bad("merge anchor rank " + std::to_string(want_rank) + " mismatch (got " +
          (it == ranks.end() ? std::string("missing") : std::to_string(it->second)) + ")");
  }

  for (const auto& [tok, want_id] : k_qwen2_special_anchors) {
    if (const auto it = file_added.find(tok); it != file_added.end() && it->second.id != want_id)
      bad("special token '" + std::string(tok) + "' expected id " + std::to_string(want_id) + ", got " +
          std::to_string(it->second.id));
  }
  for (const auto& [tok, id] : caller_added) {
    for (const auto& [special, want_id] : k_qwen2_special_anchors) {
      if (tok == special && id != want_id)
        bad("caller special token '" + std::string(tok) + "' expected id " + std::to_string(want_id) + ", got " +
            std::to_string(id));
    }
  }
}

}  // namespace

Tokenizer::Tokenizer(const std::filesystem::path& dir, bool add_h3_extras) {
  vocab_.reserve(200000);
  {
    const std::string json_buf = read_file(dir / "vocab.json");
    VocabSax sax(vocab_);
    if (!nlohmann::json::sax_parse(json_buf, &sax) || sax.depth != 0)
      throw std::runtime_error("tokenizer: malformed vocab.json in " + dir.string());
  }

  ranks_.reserve(200000);
  {
    const std::string merges_buf = read_file(dir / "merges.txt");
    const std::string_view sv(merges_buf);
    std::size_t pos = 0;
    int rank = 0;
    while (pos < sv.size()) {
      std::size_t nl = sv.find('\n', pos);
      if (nl == std::string_view::npos) nl = sv.size();
      std::string_view line = sv.substr(pos, nl - pos);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      pos = nl + 1;
      if (line.empty() || (rank == 0 && line.starts_with("#version:"))) continue;
      ranks_.emplace(std::string(line), rank++);
    }
  }

  const auto added_tokens_path = dir / "added_tokens.json";
  if (std::filesystem::exists(added_tokens_path)) {
    std::unordered_map<std::string, std::int32_t> raw_added;
    raw_added.reserve(70000);
    const std::string added_buf = read_file(added_tokens_path);
    VocabSax sax(raw_added);
    if (!nlohmann::json::sax_parse(added_buf, &sax) || sax.depth != 0)
      throw std::runtime_error("tokenizer: malformed added_tokens.json in " + dir.string());
    added_map_.reserve(raw_added.size());
    for (auto& [tok, id] : raw_added) {
      added_map_.insert_or_assign(tok, AddedToken{id, false});
    }
  }

  const auto cfg_path = dir / "tokenizer_config.json";
  if (std::filesystem::exists(cfg_path)) {
    const std::string cfg_buf = read_file(cfg_path);
    AddedTokensDecoderSax sax(added_map_);
    if (!nlohmann::json::sax_parse(cfg_buf, &sax) || sax.depth != 0)
      throw std::runtime_error("tokenizer: malformed tokenizer_config.json in " + dir.string());
  }

  finalize(add_h3_extras, dir.string());
}

Tokenizer Tokenizer::from_json_str(std::string_view json_text, bool add_h3_extras) {
  Tokenizer tok;
  tok.vocab_.reserve(200000);
  tok.ranks_.reserve(200000);
  tok.added_map_.reserve(256);
  TokenizerJsonSax sax(tok.vocab_, tok.ranks_, tok.added_map_);
  if (!nlohmann::json::sax_parse(json_text, &sax) || sax.depth != 0) {
    throw std::runtime_error("tokenizer: malformed tokenizer.json");
  }
  tok.marks_ = sax.marks;
  tok.finalize(add_h3_extras, "tokenizer.json");
  return tok;
}

Tokenizer Tokenizer::from_base_bpe(const std::filesystem::path& dir,
                                   std::span<const std::pair<std::string_view, std::int32_t>> added_tokens) {
  namespace fs = std::filesystem;
  Tokenizer tok;
  tok.vocab_.reserve(200000);
  tok.ranks_.reserve(200000);
  tok.added_map_.reserve(added_tokens.size() + 8);
  std::error_code ec;
  const fs::path vocab_path = dir / "vocab.json";
  const fs::path merges_path = dir / "merges.txt";
  const fs::path tok_json_path = dir / "tokenizer.json";
  std::size_t vocab_entries = 0;
  std::size_t merge_entries = 0;
  std::string model_type;
  std::unordered_map<std::string, AddedToken, StringHash, StringEq> file_added;
  if (fs::is_regular_file(vocab_path, ec) && fs::is_regular_file(merges_path, ec)) {
    const std::string json_buf = read_file(vocab_path);
    VocabSax sax(tok.vocab_);
    if (!nlohmann::json::sax_parse(json_buf, &sax) || sax.depth != 0)
      throw std::runtime_error("tokenizer: malformed vocab.json in " + dir.string());
    vocab_entries = sax.entries;
    const std::string merges_buf = read_file(merges_path);
    const std::string_view sv(merges_buf);
    std::size_t pos = 0;
    int rank = 0;
    while (pos < sv.size()) {
      std::size_t nl = sv.find('\n', pos);
      if (nl == std::string_view::npos) nl = sv.size();
      std::string_view line = sv.substr(pos, nl - pos);
      if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
      pos = nl + 1;
      if (line.empty() || (rank == 0 && line.starts_with("#version:"))) continue;
      ++merge_entries;
      tok.ranks_.emplace(std::string(line), rank++);
    }
  } else if (fs::is_regular_file(tok_json_path, ec)) {
    const std::string json_buf = read_file(tok_json_path);
    TokenizerJsonSax sax(tok.vocab_, tok.ranks_, file_added);
    if (!nlohmann::json::sax_parse(json_buf, &sax) || sax.depth != 0)
      throw std::runtime_error("tokenizer: malformed tokenizer.json in " + dir.string());
    vocab_entries = sax.vocab_entries;
    merge_entries = sax.merge_entries;
    model_type = std::move(sax.model_type);
  } else {
    throw std::runtime_error("tokenizer: missing Qwen2 BPE files (expected vocab.json + merges.txt or tokenizer.json) in " +
                             dir.string());
  }
  validate_qwen2_base_bpe(tok.vocab_, vocab_entries, tok.ranks_, merge_entries, file_added, added_tokens, model_type,
                          dir);
  tok.marks_ = false;
  for (const auto& [content, id] : added_tokens) {
    if (content.empty() || id < 0)
      throw std::runtime_error("tokenizer: invalid added token in " + dir.string());
    tok.added_map_.insert_or_assign(std::string(content), AddedToken{id, true});
  }
  tok.finalize(false, dir.string());
  return tok;
}

void Tokenizer::finalize(bool add_h3_extras, std::string_view label) {
  std::int32_t max_id = 0;
  for (const auto& [_, id] : vocab_) {
    if (id > max_id) max_id = id;
  }
  for (const auto& [_, info] : added_map_) {
    if (info.id > max_id) max_id = info.id;
  }
  if (add_h3_extras) {
    max_id = std::max<std::int32_t>(max_id, 151675);
  }
  if (max_id < 0 || max_id > 16777216) {
    throw std::runtime_error("tokenizer: unsupported max token id in " + std::string(label));
  }

  decode_table_.assign(std::size_t(max_id) + 1, DecodeEntry{});
  for (const auto& [piece, id] : vocab_) {
    if (id >= 0) {
      decode_table_[std::size_t(id)] = DecodeEntry{piece, unbyte_piece(piece), false, true};
    }
  }
  for (const auto& [tok, info] : added_map_) {
    if (info.id >= 0) {
      decode_table_[std::size_t(info.id)] = DecodeEntry{tok, tok, info.special, true};
    }
  }

  if (add_h3_extras) {
    constexpr std::pair<const char*, std::int32_t> h3_extras[] = {
        {"<d>", 151669},
        {"</d>", 151670},
        {"<|cutoff|>", 151671},
        {"<|lyrics_start|>", 151672},
        {"<|lyrics_end|>", 151673},
        {"<|caption_start|>", 151674},
        {"<|caption_end|>", 151675},
    };
    for (const auto& [tok, id] : h3_extras) {
      if (!decode_table_[std::size_t(id)].valid && !added_map_.contains(tok)) {
        added_map_.emplace(tok, AddedToken{id, true});
        decode_table_[std::size_t(id)] = DecodeEntry{tok, tok, true, true};
      }
    }
  }

  for (const auto& [tok, _] : added_map_) {
    if (tok.empty()) continue;
    const auto b = std::uint8_t(tok[0]);
    starts_added_[b] = true;
    added_lens_[b].push_back(tok.size());
  }
  for (auto& lens : added_lens_) {
    if (lens.empty()) continue;
    std::sort(lens.begin(), lens.end(), std::greater<std::size_t>{});
    lens.erase(std::unique(lens.begin(), lens.end()), lens.end());
  }
}

std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
  std::vector<std::int32_t> out;
  if (text.empty()) return out;

  std::size_t chunk_start = 0;
  std::size_t i = 0;
  while (i < text.size()) {
    const auto b = std::uint8_t(text[i]);
    if (starts_added_[b]) {
      const std::string_view rest = text.substr(i);
      std::optional<std::pair<std::size_t, std::int32_t>> hit;
      for (const std::size_t len : added_lens_[b]) {
        if (rest.size() < len) continue;
        if (const auto it = added_map_.find(rest.substr(0, len)); it != added_map_.end()) {
          hit = std::pair{len, it->second.id};
          break;
        }
      }
      if (hit) {
        encode_chunk(text.substr(chunk_start, i - chunk_start), marks_, vocab_, ranks_, out);
        out.push_back(hit->second);
        i += hit->first;
        chunk_start = i;
        continue;
      }
    }
    ++i;
  }
  encode_chunk(text.substr(chunk_start), marks_, vocab_, ranks_, out);
  return out;
}

std::string Tokenizer::decode(std::span<const std::int32_t> ids, bool skip_special_tokens) const {
  std::string out;
  out.reserve(ids.size() * 4);
  for (const std::int32_t id : ids) {
    if (id < 0 || std::size_t(id) >= decode_table_.size() || !decode_table_[std::size_t(id)].valid) {
      throw std::runtime_error("tokenizer: cannot decode invalid token id " + std::to_string(id));
    }
    const DecodeEntry& e = decode_table_[std::size_t(id)];
    if (skip_special_tokens && e.special) continue;
    out.append(e.bytes);
  }
  return out;
}

std::optional<std::int32_t> Tokenizer::token_to_id(std::string_view token) const {
  if (const auto it = added_map_.find(token); it != added_map_.end()) return it->second.id;
  if (const auto it = vocab_.find(token); it != vocab_.end()) return it->second;
  return std::nullopt;
}

std::optional<std::string_view> Tokenizer::id_to_token(std::int32_t id) const {
  if (id < 0 || std::size_t(id) >= decode_table_.size()) return std::nullopt;
  const DecodeEntry& e = decode_table_[std::size_t(id)];
  if (!e.valid) return std::nullopt;
  return std::string_view(e.raw);
}

std::vector<std::string> qwen2_pretokenize_nfc(std::string_view text) {
  std::vector<std::string> pieces;
  if (text.empty()) return pieces;
  const std::vector<std::uint32_t> cps = nfc(text);
  pretokenize(cps, false, [&](std::span<const std::uint32_t> tok) {
    std::string utf8;
    utf8.reserve(tok.size() * 2);
    for (std::uint32_t cp : tok) append_utf8(cp, utf8);
    pieces.push_back(std::move(utf8));
  });
  return pieces;
}

}  // namespace h3::text_encoder
