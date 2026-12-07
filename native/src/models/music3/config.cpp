#include "models/music3/config.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace h3::music3 {
namespace {

bool is_hspace(char c) { return c == ' ' || c == '\t'; }

std::string trim_hspace(std::string_view sv) {
  std::size_t a = 0, b = sv.size();
  while (a < b && std::isspace(static_cast<unsigned char>(sv[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(sv[b - 1]))) --b;
  return std::string(sv.substr(a, b - a));
}

std::string rstrip_line(std::string_view sv) {
  std::size_t b = sv.size();
  while (b > 0 && (sv[b - 1] == ' ' || sv[b - 1] == '\t' || sv[b - 1] == '\r')) --b;
  return std::string(sv.substr(0, b));
}

void replace_all(std::string& s, std::string_view from, std::string_view to) {
  if (from.empty()) return;
  std::size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
}

bool is_hr_line(std::string_view line) {
  std::size_t i = 0;
  while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
  std::size_t j = line.size();
  while (j > i && std::isspace(static_cast<unsigned char>(line[j - 1]))) --j;
  if (j - i < 3) return false;
  const char c = line[i];
  if (c != '-' && c != '*' && c != '_') return false;
  for (std::size_t k = i; k < j; ++k) {
    if (line[k] != c) return false;
  }
  return true;
}

std::string strip_markdown_line(std::string_view raw) {
  std::string line = rstrip_line(raw);
  // ^\s{0,3}#{1,6}\s+
  {
    std::size_t p = 0;
    while (p < line.size() && p < 3 && is_hspace(line[p])) ++p;
    std::size_t h = p;
    while (h < line.size() && line[h] == '#') ++h;
    if (h > p && h - p <= 6 && h < line.size() && is_hspace(line[h])) {
      while (h < line.size() && is_hspace(line[h])) ++h;
      line.erase(0, h);
    }
  }
  // ^\s*[*+-]\s+
  {
    std::size_t p = 0;
    while (p < line.size() && is_hspace(line[p])) ++p;
    if (p + 1 < line.size() && (line[p] == '*' || line[p] == '+' || line[p] == '-') && is_hspace(line[p + 1])) {
      std::size_t q = p + 1;
      while (q < line.size() && is_hspace(line[q])) ++q;
      line.erase(0, q);
    }
  }
  // Paired **...** -> ...
  for (;;) {
    bool changed = false;
    std::size_t pos = 0;
    while ((pos = line.find("**", pos)) != std::string::npos) {
      const std::size_t end = line.find("**", pos + 2);
      if (end == std::string::npos) break;
      const std::string_view inner(line.data() + pos + 2, end - (pos + 2));
      if (!inner.empty() && inner.find('*') == std::string_view::npos) {
        std::string repl(inner);
        line.replace(pos, end - pos + 2, repl);
        pos += repl.size();
        changed = true;
      } else {
        pos += 2;
      }
    }
    if (!changed) break;
  }
  // Single *...* -> ...
  {
    std::size_t pos = 0;
    while ((pos = line.find('*', pos)) != std::string::npos) {
      const std::size_t end = line.find('*', pos + 1);
      if (end == std::string::npos) break;
      if (end > pos + 1) {
        std::string repl(line.data() + pos + 1, end - (pos + 1));
        line.replace(pos, end - pos + 1, repl);
        pos += repl.size();
      } else {
        ++pos;
      }
    }
  }
  return rstrip_line(line);
}

// Self-contained RFC 7693 BLAKE2b-64 with personalization support (matches hashlib.blake2b(digest_size=8, person=...)).
std::uint64_t rotr64(std::uint64_t x, int n) { return (x >> n) | (x << (64 - n)); }

std::uint64_t load64_le(const std::uint8_t* p) {
  std::uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= std::uint64_t(p[i]) << (8 * i);
  return v;
}

void blake2b_compress(std::array<std::uint64_t, 8>& h, const std::array<std::uint8_t, 128>& block,
                      std::uint64_t t, bool last) {
  static constexpr std::uint64_t kIV[8] = {
      0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
      0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
  static constexpr std::uint8_t kSigma[12][16] = {
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
      {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
      {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
      {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
      {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
      {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
      {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
      {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
      {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
      {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
      {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
      {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
  };
  std::array<std::uint64_t, 16> m{};
  for (int i = 0; i < 16; ++i) m[i] = load64_le(block.data() + i * 8);
  std::array<std::uint64_t, 16> v{};
  for (int i = 0; i < 8; ++i) {
    v[i] = h[i];
    v[i + 8] = kIV[i];
  }
  v[12] ^= t;
  if (last) v[14] = ~v[14];

  auto mix = [&](int a, int b, int c, int d, std::uint64_t x, std::uint64_t y) {
    v[a] = v[a] + v[b] + x;
    v[d] = rotr64(v[d] ^ v[a], 32);
    v[c] = v[c] + v[d];
    v[b] = rotr64(v[b] ^ v[c], 24);
    v[a] = v[a] + v[b] + y;
    v[d] = rotr64(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr64(v[b] ^ v[c], 63);
  };
  for (int r = 0; r < 12; ++r) {
    const auto& s = kSigma[r];
    mix(0, 4, 8, 12, m[s[0]], m[s[1]]);
    mix(1, 5, 9, 13, m[s[2]], m[s[3]]);
    mix(2, 6, 10, 14, m[s[4]], m[s[5]]);
    mix(3, 7, 11, 15, m[s[6]], m[s[7]]);
    mix(0, 5, 10, 15, m[s[8]], m[s[9]]);
    mix(1, 6, 11, 12, m[s[10]], m[s[11]]);
    mix(2, 7, 8, 13, m[s[12]], m[s[13]]);
    mix(3, 4, 9, 14, m[s[14]], m[s[15]]);
  }
  for (int i = 0; i < 8; ++i) h[i] ^= v[i] ^ v[i + 8];
}

}  // namespace

std::string clean_caption(std::string_view caption) {
  std::string text;
  text.reserve(caption.size());
  for (std::size_t i = 0; i < caption.size();) {
    if (i + 1 < caption.size() && caption[i] == '<' && caption[i + 1] == '|') {
      const std::size_t close = caption.find("|>", i + 2);
      if (close != std::string_view::npos) {
        const std::string_view inner_raw = caption.substr(i + 2, close - (i + 2));
        if (inner_raw.find('|') == std::string_view::npos) {
          const std::string inner = trim_hspace(inner_raw);
          std::size_t sp = 0;
          while (sp < inner.size() && !std::isspace(static_cast<unsigned char>(inner[sp]))) ++sp;
          if (sp < inner.size()) {
            std::size_t sp2 = sp;
            while (sp2 < inner.size() && std::isspace(static_cast<unsigned char>(inner[sp2]))) ++sp2;
            text.append(inner.substr(0, sp));
            text.append(" is ");
            text.append(inner.substr(sp2));
          } else {
            text.append(inner);
          }
          i = close + 2;
          continue;
        }
      }
    }
    text.push_back(caption[i++]);
  }

  // Process lines matching .splitlines() + "\n".join()
  std::string joined;
  joined.reserve(text.size());
  std::size_t pos = 0;
  bool first_line = true;
  while (pos <= text.size()) {
    const std::size_t nl = text.find('\n', pos);
    const std::size_t end = (nl == std::string::npos) ? text.size() : nl;
    if (pos == text.size() && nl == std::string::npos && !first_line) break;
    std::string cleaned = strip_markdown_line(std::string_view(text.data() + pos, end - pos));
    if (is_hr_line(cleaned)) cleaned.clear();
    if (!first_line) joined.push_back('\n');
    joined.append(cleaned);
    first_line = false;
    if (nl == std::string::npos) break;
    pos = nl + 1;
  }

  replace_all(joined, "\xe2\x80\xa2 ", "");
  replace_all(joined, "    ", "");

  std::string out;
  out.reserve(joined.size());
  int nl_run = 0;
  for (char c : joined) {
    if (c == '\n') {
      if (nl_run == 0) out.push_back('\n');
      ++nl_run;
    } else {
      nl_run = 0;
      out.push_back(c);
    }
  }
  return out;
}

std::string normalize_lyrics(std::string_view lyrics) {
  std::vector<std::string> parts;
  std::size_t pos = 0;
  while (pos < lyrics.size()) {
    const std::size_t ob = lyrics.find('[', pos);
    if (ob == std::string_view::npos) {
      if (pos < lyrics.size()) parts.emplace_back(lyrics.substr(pos));
      break;
    }
    const std::size_t cb = lyrics.find(']', ob + 1);
    if (cb == std::string_view::npos) {
      parts.emplace_back(lyrics.substr(pos));
      break;
    }
    // Trim whitespace immediately around [...] matching \s*(\[[^\]]+\])\s*
    std::size_t left = ob;
    while (left > pos && std::isspace(static_cast<unsigned char>(lyrics[left - 1]))) --left;
    if (left > pos) parts.emplace_back(lyrics.substr(pos, left - pos));

    std::string tag(lyrics.substr(ob, cb - ob + 1));
    for (char& c : tag) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    parts.push_back(std::move(tag));

    pos = cb + 1;
    while (pos < lyrics.size() && std::isspace(static_cast<unsigned char>(lyrics[pos]))) ++pos;
  }

  std::string body;
  for (std::size_t i = 0; i < parts.size(); ++i) {
    if (parts[i].empty()) continue;
    if (!body.empty()) body.push_back('\n');
    body.append(parts[i]);
  }
  replace_all(body, " ^ ", "\n");
  return "[start]\n" + body;
}

std::string build_prompt(std::string_view caption, std::string_view lyrics) {
  return "<|im_start|><|caption_start|>" + clean_caption(caption) +
         "<|caption_end|><|lyrics_start|>" + normalize_lyrics(lyrics) +
         "<|lyrics_end|><|im_end|><|audio_start|>";
}

int latent_length_for_frames(int audio_frames) {
  const double v = static_cast<double>(audio_frames) * 44100.0 / 24000.0 * 960.0 / 512.0;
  return std::max(1, static_cast<int>(v));
}

std::uint64_t derive_music3_seed(std::uint64_t seed, std::string_view tag) {
  static constexpr std::uint64_t kIV[8] = {
      0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
      0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
  std::array<std::uint64_t, 8> h{};
  for (int i = 0; i < 8; ++i) h[i] = kIV[i];
  // Parameter block: digest_size=8, fanout=1, depth=1; person="minimax-ttm" at bytes 48..63
  std::array<std::uint8_t, 64> param{};
  param[0] = 8;
  param[2] = 1;
  param[3] = 1;
  const char person[] = "minimax-ttm";
  std::memcpy(param.data() + 48, person, sizeof(person) - 1);
  for (int i = 0; i < 8; ++i) h[i] ^= load64_le(param.data() + i * 8);

  std::vector<std::uint8_t> msg;
  msg.reserve(16 + tag.size());
  for (int i = 0; i < 8; ++i) msg.push_back(static_cast<std::uint8_t>((seed >> (8 * i)) & 0xff));
  const std::uint32_t tlen = static_cast<std::uint32_t>(tag.size());
  for (int i = 0; i < 4; ++i) msg.push_back(static_cast<std::uint8_t>((tlen >> (8 * i)) & 0xff));
  msg.insert(msg.end(), tag.begin(), tag.end());

  std::size_t off = 0;
  while (msg.size() - off > 128) {
    std::array<std::uint8_t, 128> blk{};
    std::memcpy(blk.data(), msg.data() + off, 128);
    off += 128;
    blake2b_compress(h, blk, static_cast<std::uint64_t>(off), false);
  }
  std::array<std::uint8_t, 128> last_blk{};
  std::memcpy(last_blk.data(), msg.data() + off, msg.size() - off);
  blake2b_compress(h, last_blk, static_cast<std::uint64_t>(msg.size()), true);
  return h[0] & ((std::uint64_t(1) << 63) - 1);
}

}  // namespace h3::music3
