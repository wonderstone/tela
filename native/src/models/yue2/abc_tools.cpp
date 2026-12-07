#include "models/yue2/abc_tools.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace h3::yue2::abc {

namespace {

constexpr int kDurationsDesc[] = {48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1};

bool is_supported_duration(int u) {
  for (int d : kDurationsDesc) {
    if (d == u) return true;
  }
  return false;
}

bool is_known_section(std::string_view s) {
  static constexpr std::string_view kSecs[] = {
      "intro", "verse", "pre-chorus", "chorus", "bridge", "interlude", "outro", "instrumental"
  };
  for (auto x : kSecs) {
    if (x == s) return true;
  }
  return false;
}

int natural_pc(char upper) {
  switch (upper) {
    case 'C': return 0;
    case 'D': return 2;
    case 'E': return 4;
    case 'F': return 5;
    case 'G': return 7;
    case 'A': return 9;
    case 'B': return 11;
    default: return -1;
  }
}

int letter_idx(char upper) {
  switch (upper) {
    case 'C': return 0;
    case 'D': return 1;
    case 'E': return 2;
    case 'F': return 3;
    case 'G': return 4;
    case 'A': return 5;
    case 'B': return 6;
    default: return -1;
  }
}

std::array<int, 7> key_accidentals(std::string_view key) {
  struct KV { std::string_view name; int count; };
  static constexpr KV kKeys[] = {
      {"Cb", -7}, {"Gb", -6}, {"Db", -5}, {"Ab", -4}, {"Eb", -3}, {"Bb", -2}, {"F", -1}, {"C", 0},
      {"G", 1}, {"D", 2}, {"A", 3}, {"E", 4}, {"B", 5}, {"F#", 6}, {"C#", 7},
      {"Abm", -7}, {"Ebm", -6}, {"Bbm", -5}, {"Fm", -4}, {"Cm", -3}, {"Gm", -2}, {"Dm", -1}, {"Am", 0},
      {"Em", 1}, {"Bm", 2}, {"F#m", 3}, {"C#m", 4}, {"G#m", 5}, {"D#m", 6}, {"A#m", 7},
  };
  int found = -999;
  for (const auto& kv : kKeys) {
    if (kv.name == key) {
      found = kv.count;
      break;
    }
  }
  if (found == -999) {
    throw std::invalid_argument("abc: unsupported key '" + std::string(key) + "'");
  }
  std::array<int, 7> res{};
  res.fill(0);
  const char* sharps = "FCGDAEB";
  const char* flats = "BEADGCF";
  const int n = std::abs(found);
  const char* order = (found > 0) ? sharps : flats;
  const int val = (found > 0) ? 1 : -1;
  for (int i = 0; i < n; ++i) res[letter_idx(order[i])] = val;
  return res;
}

bool match_pitch_name(std::string_view s, std::size_t& pos) {
  if (pos >= s.size() || s[pos] < 'A' || s[pos] > 'G') return false;
  ++pos;
  if (pos + 1 < s.size() && s[pos] == 'b' && s[pos + 1] == 'b') {
    pos += 2;
  } else if (pos + 1 < s.size() && s[pos] == '#' && s[pos + 1] == '#') {
    pos += 2;
  } else if (pos < s.size() && (s[pos] == 'b' || s[pos] == '#')) {
    ++pos;
  }
  return true;
}

bool is_valid_chord(std::string_view c) {
  std::size_t pos = 0;
  if (!match_pitch_name(c, pos)) return false;
  static constexpr std::string_view kQuals[] = {
      "m(maj7)", "7sus4", "m7b5", "maj7", "dim7", "sus4", "sus2", "dim", "aug", "m7", "m6", "m", "7", "6", ""
  };
  for (auto q : kQuals) {
    if (q.empty()) break;
    if (c.substr(pos).starts_with(q)) {
      pos += q.size();
      break;
    }
  }
  if (pos < c.size() && c[pos] == '/') {
    ++pos;
    if (!match_pitch_name(c, pos)) return false;
  }
  return pos == c.size();
}

std::pair<int, int> parse_meter(std::string_view s) {
  const std::size_t slash = s.find('/');
  if (slash == std::string_view::npos || slash == 0 || slash + 1 >= s.size()) {
    throw std::invalid_argument("abc: unsupported meter '" + std::string(s) + "'");
  }
  auto parse_pos_int = [&](std::string_view p) -> int {
    if (p.empty() || p[0] < '1' || p[0] > '9') throw std::invalid_argument("abc: invalid meter int");
    int v = 0;
    for (char ch : p) {
      if (ch < '0' || ch > '9') throw std::invalid_argument("abc: invalid meter char");
      v = v * 10 + (ch - '0');
      if (v > 10000) throw std::invalid_argument("abc: meter out of range");
    }
    return v;
  };
  const int n = parse_pos_int(s.substr(0, slash));
  const int d = parse_pos_int(s.substr(slash + 1));
  if (d > 1024 || (d & (d - 1)) != 0) {
    throw std::invalid_argument("abc: unsupported meter denominator " + std::to_string(d));
  }
  return {n, d};
}

std::vector<std::string> split_lines_preserve(std::string_view text) {
  std::vector<std::string> lines;
  std::size_t pos = 0;
  while (pos <= text.size()) {
    const std::size_t nl = text.find('\n', pos);
    if (nl == std::string_view::npos) {
      if (pos < text.size()) {
        std::string s(text.substr(pos));
        if (!s.empty() && s.back() == '\r') s.pop_back();
        lines.push_back(std::move(s));
      }
      break;
    }
    std::string s(text.substr(pos, nl - pos));
    if (!s.empty() && s.back() == '\r') s.pop_back();
    lines.push_back(std::move(s));
    pos = nl + 1;
  }
  return lines;
}

std::string trim_ascii(std::string_view s) {
  std::size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  std::size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return std::string(s.substr(a, b - a));
}

struct ParsedToken {
  enum Kind { kChord, kKey, kNote };
  Kind kind = kNote;
  std::string text;      // chord or key
  std::string acc;
  char note = 'z';
  std::string oct;
  std::string dur_str;
  bool tie = false;
  std::size_t start = 0;
  std::size_t end = 0;
};

ParsedToken match_abc_token(std::string_view body, std::size_t cursor) {
  if (body[cursor] == '"') {
    const std::size_t q = body.find('"', cursor + 1);
    if (q == std::string_view::npos) throw std::invalid_argument("abc: unterminated chord");
    ParsedToken tok;
    tok.kind = ParsedToken::kChord;
    tok.text = std::string(body.substr(cursor + 1, q - cursor - 1));
    tok.start = cursor;
    tok.end = q + 1;
    return tok;
  }
  if (body.substr(cursor).starts_with("[K:")) {
    const std::size_t rb = body.find(']', cursor + 3);
    if (rb == std::string_view::npos || rb == cursor + 3) {
      throw std::invalid_argument("abc: malformed [K:...] field");
    }
    ParsedToken tok;
    tok.kind = ParsedToken::kKey;
    tok.text = std::string(body.substr(cursor + 3, rb - (cursor + 3)));
    tok.start = cursor;
    tok.end = rb + 1;
    return tok;
  }

  std::size_t p = cursor;
  ParsedToken tok;
  tok.kind = ParsedToken::kNote;
  tok.start = cursor;

  if (body.substr(p).starts_with("^^") || body.substr(p).starts_with("__")) {
    tok.acc = std::string(body.substr(p, 2));
    p += 2;
  } else if (body[p] == '^' || body[p] == '_' || body[p] == '=') {
    tok.acc = std::string(body.substr(p, 1));
    p += 1;
  }

  if (p >= body.size()) throw std::invalid_argument("abc: expected note after accidental");
  const char n = body[p];
  if (!((n >= 'A' && n <= 'G') || (n >= 'a' && n <= 'g') || n == 'z')) {
    throw std::invalid_argument("abc: unsupported token near '" + std::string(body.substr(cursor, 24)) + "'");
  }
  tok.note = n;
  ++p;

  while (p < body.size() && (body[p] == ',' || body[p] == '\'')) {
    tok.oct.push_back(body[p]);
    ++p;
  }
  while (p < body.size() && body[p] >= '0' && body[p] <= '9') {
    tok.dur_str.push_back(body[p]);
    ++p;
  }
  if (p < body.size() && body[p] == '-') {
    tok.tie = true;
    ++p;
  }
  tok.end = p;
  return tok;
}

void parse_bar(std::string_view body, Voice& voice, const Rat& unit, const std::string& ctx) {
  const Rat length(4LL * voice.meter_n, voice.meter_d);
  const Rat start = voice.time;
  Rat offset(0, 1);
  std::array<int, 7> local{};
  std::array<bool, 7> has_local{};

  if (body == "Z") {
    if (voice.has_pending) throw std::invalid_argument(ctx + ": tie enters Z rest");
    offset = length;
  } else {
    std::size_t cursor = 0;
    while (cursor < body.size()) {
      if (std::isspace(static_cast<unsigned char>(body[cursor]))) {
        ++cursor;
        continue;
      }
      const ParsedToken tok = match_abc_token(body, cursor);
      cursor = tok.end;
      if (offset >= length) throw std::invalid_argument(ctx + ": event after measure end");
      if (tok.kind == ParsedToken::kChord) {
        if (!is_valid_chord(tok.text)) throw std::invalid_argument(ctx + ": invalid chord '" + tok.text + "'");
        voice.chords.push_back(ChordEvent{start + offset, tok.text});
        continue;
      }
      if (tok.kind == ParsedToken::kKey) {
        (void)key_accidentals(tok.text);
        voice.key = tok.text;
        voice.keys.push_back(KeyEvent{start + offset, tok.text});
        has_local.fill(false);
        continue;
      }

      const int units = tok.dur_str.empty() ? 1 : std::stoi(tok.dur_str);
      if (!is_supported_duration(units)) {
        throw std::invalid_argument(ctx + ": unsupported duration " + std::to_string(units));
      }
      const Rat duration = Rat(units * 4LL, 1) * unit;
      if (offset + duration > length) throw std::invalid_argument(ctx + ": note exceeds bar length");
      if (tok.oct.find(',') != std::string::npos && tok.oct.find('\'') != std::string::npos) {
        throw std::invalid_argument(ctx + ": mixed octave marks");
      }

      if (tok.note == 'z') {
        if (!tok.acc.empty() || !tok.oct.empty() || tok.tie) {
          throw std::invalid_argument(ctx + ": rest with acc/oct/tie");
        }
        if (voice.has_pending) throw std::invalid_argument(ctx + ": tie enters rest");
      } else {
        const bool lower = (tok.note >= 'a' && tok.note <= 'g');
        const char upper = lower ? static_cast<char>(tok.note - 32) : tok.note;
        const int li = letter_idx(upper);
        int oct_shift = 0;
        for (char c : tok.oct) oct_shift += (c == '\'') ? 1 : -1;
        const int written = 60 + natural_pc(upper) + (lower ? 12 : 0) + 12 * oct_shift;
        int alt = has_local[li] ? local[li] : key_accidentals(voice.key)[li];
        if (!tok.acc.empty()) {
          if (tok.acc == "=") alt = 0;
          else if (tok.acc == "_") alt = -1;
          else if (tok.acc == "__") alt = -2;
          else if (tok.acc == "^") alt = 1;
          else if (tok.acc == "^^") alt = 2;
          local[li] = alt;
          has_local[li] = true;
        }
        int pitch = written + alt;
        if (voice.has_pending) {
          if (tok.acc.empty() && written == voice.pending_written) {
            pitch = voice.pending_pitch;
          }
          if (pitch != voice.pending_pitch) {
            throw std::invalid_argument(ctx + ": tie changes pitch");
          }
          voice.notes.back().duration = voice.notes.back().duration + duration;
        } else {
          if (pitch < 0 || pitch > 127) throw std::invalid_argument(ctx + ": MIDI pitch out of range");
          voice.notes.push_back(NoteEvent{start + offset, pitch, duration});
        }
        voice.has_pending = tok.tie;
        voice.pending_pitch = pitch;
        voice.pending_written = written;
      }
      offset = offset + duration;
    }
  }
  if (offset != length) throw std::invalid_argument(ctx + ": bar duration mismatch");
  voice.bars.push_back(BarSpan{start, length, voice.meter_n, voice.meter_d});
  voice.time = voice.time + length;
}

std::vector<int> decompose_lengths(std::int64_t left) {
  if (left <= 0) throw std::invalid_argument("abc: non-positive duration unit count");
  std::vector<int> out;
  for (int part : kDurationsDesc) {
    while (left >= part) {
      out.push_back(part);
      left -= part;
    }
  }
  if (left != 0) throw std::invalid_argument("abc: duration remainder unrepresentable");
  return out;
}

std::string spell_pitch(int pitch, std::string_view key, std::array<int, 7>& active, std::array<bool, 7>& has_active) {
  const auto sig = key_accidentals(key);
  int sig_sum = 0;
  for (int s : sig) sig_sum += s;
  const bool prefer_sharp = (sig_sum >= 0);

  static constexpr char kLetters[] = "CDEFGAB";
  std::tuple<int, int, int, int, int, int> best{999, 999, 999, 99, 0, 0};
  bool found = false;
  for (int li = 0; li < 7; ++li) {
    const int pc = natural_pc(kLetters[li]);
    for (int alt : {-1, 0, 1}) {
      const int base = pitch - alt - 60 - pc;
      if (base % 12 != 0) continue;
      const int oct = base / 12;
      const int s0 = (alt != sig[li]) ? 1 : 0;
      const int s1 = std::abs(alt);
      const int s2 = prefer_sharp ? (alt < 0 ? 1 : 0) : (alt > 0 ? 1 : 0);
      std::tuple<int, int, int, int, int, int> cand{s0, s1, s2, li, alt, oct};
      if (!found || cand < best) {
        best = cand;
        found = true;
      }
    }
  }
  const int li = std::get<3>(best);
  const int alt = std::get<4>(best);
  const int oct = std::get<5>(best);
  std::string acc;
  const int cur = has_active[li] ? active[li] : sig[li];
  if (alt != cur) {
    acc = (alt == -1) ? "_" : (alt == 0 ? "=" : "^");
    active[li] = alt;
    has_active[li] = true;
  }
  std::string name;
  const char uc = kLetters[li];
  if (oct < 0) {
    name.push_back(uc);
    name.append(static_cast<std::size_t>(-oct), ',');
  } else if (oct == 0) {
    name.push_back(uc);
  } else {
    name.push_back(static_cast<char>(uc + 32));
    name.append(static_cast<std::size_t>(oct - 1), '\'');
  }
  return acc + name;
}

std::string compress_bars(const std::vector<std::string>& bars, std::size_t a, std::size_t b) {
  std::string out;
  std::size_t i = a;
  while (i < b) {
    if (bars[i] != "Z") {
      out.append(bars[i]);
      out.push_back('|');
      ++i;
      continue;
    }
    std::size_t end = i + 1;
    while (end < b && bars[end] == "Z") ++end;
    const std::size_t cnt = end - i;
    out.push_back('Z');
    if (cnt > 1) out.append(std::to_string(cnt));
    out.push_back('|');
    i = end;
  }
  return out;
}

}  // namespace

Score parse_abc(std::string_view text) {
  const std::vector<std::string> lines = split_lines_preserve(text);
  if (lines.size() < 12) throw std::invalid_argument("abc: incomplete two-voice ABC");
  if (lines[0] != "X:1" || lines[1] != "T:") throw std::invalid_argument("abc: expected X:1 and blank T:");
  if (!lines[2].starts_with("M:")) throw std::invalid_argument("abc: missing M:");
  const auto header_meter = parse_meter(std::string_view(lines[2]).substr(2));
  if (!lines[3].starts_with("L:1/")) throw std::invalid_argument("abc: expected L:1/<pow2>");
  const int unit_den = std::stoi(lines[3].substr(4));
  if (unit_den <= 0 || unit_den > 1024 || (unit_den & (unit_den - 1)) != 0) {
    throw std::invalid_argument("abc: unsupported L: denominator");
  }
  const Rat unit(1, unit_den);
  if (!lines[4].starts_with("Q:1/4=")) throw std::invalid_argument("abc: expected Q:1/4=<BPM>");
  const int bpm = std::stoi(lines[4].substr(6));
  if (bpm <= 0) throw std::invalid_argument("abc: invalid BPM");
  if (lines[5] != "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"" ||
      lines[6] != "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"") {
    throw std::invalid_argument("abc: invalid Vocal/Ins voice definitions");
  }
  if (!lines[7].starts_with("K:")) throw std::invalid_argument("abc: missing K:");
  const std::string header_key = lines[7].substr(2);
  (void)key_accidentals(header_key);

  Score score;
  score.text = std::string(text);
  score.unit = unit;
  score.bpm = bpm;
  score.vocal.meter_n = header_meter.first;
  score.vocal.meter_d = header_meter.second;
  score.vocal.key = header_key;
  score.vocal.keys.push_back(KeyEvent{Rat(0, 1), header_key});
  score.ins.meter_n = header_meter.first;
  score.ins.meter_d = header_meter.second;
  score.ins.key = header_key;
  score.ins.keys.push_back(KeyEvent{Rat(0, 1), header_key});
  score.music_line_voice.assign(lines.size(), -1);

  std::size_t cursor = 8;
  int group = 0;
  while (cursor < lines.size()) {
    while (cursor < lines.size() && lines[cursor].starts_with("% ")) ++cursor;
    if (cursor == lines.size()) throw std::invalid_argument("abc: dangling section comment");
    ++group;
    int counts[2] = {0, 0};
    for (int vi = 0; vi < 2; ++vi) {
      const char* vname = (vi == 0) ? "Vocal" : "Ins";
      Voice& voice = (vi == 0) ? score.vocal : score.ins;
      const std::string ctx = "group " + std::to_string(group) + ", " + vname;
      if (cursor >= lines.size() || lines[cursor] != (std::string("V: ") + vname)) {
        throw std::invalid_argument(ctx + ": expected V: " + vname);
      }
      ++cursor;
      bool seen_m = false, seen_k = false;
      while (cursor < lines.size() && (lines[cursor].starts_with("M:") || lines[cursor].starts_with("K:"))) {
        if (lines[cursor].starts_with("M:")) {
          if (seen_m) throw std::invalid_argument(ctx + ": duplicate M:");
          seen_m = true;
          const auto m = parse_meter(std::string_view(lines[cursor]).substr(2));
          voice.meter_n = m.first;
          voice.meter_d = m.second;
        } else {
          if (seen_k) throw std::invalid_argument(ctx + ": duplicate K:");
          seen_k = true;
          const std::string k = lines[cursor].substr(2);
          (void)key_accidentals(k);
          voice.key = k;
          voice.keys.push_back(KeyEvent{voice.time, k});
        }
        ++cursor;
      }
      if (cursor >= lines.size()) throw std::invalid_argument(ctx + ": missing music line");
      const std::string& mline = lines[cursor];
      if (mline.empty() || mline.back() != '|') throw std::invalid_argument(ctx + ": line must end with |");
      score.music_line_voice[cursor] = vi;
      ++cursor;

      std::vector<std::string> bars;
      const std::string_view body(mline.data(), mline.size() - 1);
      std::size_t bpos = 0;
      while (bpos <= body.size()) {
        const std::size_t pipe = body.find('|', bpos);
        const std::string_view seg = (pipe == std::string_view::npos)
                                         ? body.substr(bpos)
                                         : body.substr(bpos, pipe - bpos);
        const std::string t = trim_ascii(seg);
        if (t.empty()) throw std::invalid_argument(ctx + ": empty measure");
        if (t == "Z" || (t.size() == 2 && t[0] == 'Z' && t[1] >= '2' && t[1] <= '4')) {
          const int zc = (t.size() == 1) ? 1 : (t[1] - '0');
          for (int zi = 0; zi < zc; ++zi) bars.push_back("Z");
        } else {
          bars.push_back(t);
        }
        if (pipe == std::string_view::npos) break;
        bpos = pipe + 1;
      }
      if (bars.empty() || bars.size() > 4) throw std::invalid_argument(ctx + ": expected 1..4 bars");
      counts[vi] = static_cast<int>(bars.size());
      for (const auto& bar : bars) {
        parse_bar(bar, voice, unit, ctx + ", bar " + std::to_string(voice.bars.size() + 1));
      }
    }
    if (counts[0] != counts[1]) throw std::invalid_argument("abc: voices have mismatched bar counts in group");
  }
  if (score.vocal.has_pending || score.ins.has_pending) throw std::invalid_argument("abc: unresolved tie at EOF");
  if (!score.ins.chords.empty()) throw std::invalid_argument("abc: chords belong in Vocal, not Ins");
  if (score.vocal.bars != score.ins.bars) throw std::invalid_argument("abc: voice bar grids differ");
  if (score.vocal.keys != score.ins.keys) throw std::invalid_argument("abc: voice key timelines differ");
  return score;
}

double nominal_duration_seconds(const Score& score) {
  return score.vocal.time.to_double() * 60.0 / static_cast<double>(score.bpm);
}

void validate_instrumental_score(std::string_view text) {
  const Score score = parse_abc(text);
  if (!score.vocal.notes.empty()) {
    throw std::invalid_argument("abc: Vocal voice must not contain sounding notes");
  }
  if (score.ins.notes.empty()) {
    throw std::invalid_argument("abc: Ins voice contains no sounding notes");
  }
  for (const auto& b : score.ins.bars) {
    if (score.unit.den % (4 * b.meter_d) != 0) {
      throw std::invalid_argument("abc: L is too coarse for four-subbeat grid");
    }
  }
  const auto lines = split_lines_preserve(text);
  std::string previous_sec;
  for (const auto& ln : lines) {
    if (ln.starts_with("% ")) {
      const std::string lbl = ln.substr(2);
      if (!is_known_section(lbl) || lbl == previous_sec) {
        throw std::invalid_argument("abc: invalid or duplicate section label '" + lbl + "'");
      }
      previous_sec = lbl;
    }
  }
  for (std::size_t idx = 0; idx < score.music_line_voice.size(); ++idx) {
    if (score.music_line_voice[idx] < 0) continue;
    const std::string& line = lines[idx];
    const std::string_view sv(line.data(), line.size() - 1);
    std::size_t bpos = 0;
    bool prev_was_z = false;
    while (bpos <= sv.size()) {
      const std::size_t pipe = sv.find('|', bpos);
      const std::string_view bar = (pipe == std::string_view::npos) ? sv.substr(bpos) : sv.substr(bpos, pipe - bpos);
      const bool is_z = (bar == "Z" || (bar.size() == 2 && bar[0] == 'Z' && bar[1] >= '2' && bar[1] <= '4'));
      if (is_z && prev_was_z) throw std::invalid_argument("abc: adjacent Z rests not compressed");
      prev_was_z = is_z;
      std::size_t cur = 0;
      bool only_small_rests = !bar.empty();
      while (cur < bar.size()) {
        if (std::isspace(static_cast<unsigned char>(bar[cur]))) {
          ++cur;
          continue;
        }
        if (bar[cur] == 'Z') {
          only_small_rests = false;
          break;
        }
        const auto tok = match_abc_token(bar, cur);
        cur = tok.end;
        if (tok.kind == ParsedToken::kNote) {
          if (tok.dur_str == "1") throw std::invalid_argument("abc: explicit duration 1 must be omitted");
          if (tok.note != 'z') only_small_rests = false;
        } else {
          only_small_rests = false;
        }
      }
      if (!is_z && only_small_rests) throw std::invalid_argument("abc: use Z for unannotated full-bar rest");
      if (pipe == std::string_view::npos) break;
      bpos = pipe + 1;
    }
  }
}

std::string lyric_tags_for_abc(std::string_view text) {
  const auto lines = split_lines_preserve(text);
  std::vector<std::string> tags;
  for (const auto& ln : lines) {
    if (ln.starts_with("% ")) {
      std::string lbl = ln.substr(2);
      // Title-case matching Python str.title() on ASCII section names
      bool new_word = true;
      for (char& ch : lbl) {
        if (std::isalpha(static_cast<unsigned char>(ch))) {
          ch = new_word ? static_cast<char>(std::toupper(static_cast<unsigned char>(ch)))
                        : static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
          new_word = false;
        } else {
          new_word = true;
        }
      }
      tags.push_back("[" + lbl + "]");
    }
  }
  if (tags.empty()) return "";
  std::string out;
  for (std::size_t i = 0; i < tags.size(); ++i) {
    if (i > 0) out.append("\n\n");
    out.append(tags[i]);
  }
  out.push_back('\n');
  return out;
}

std::string strip_chords(std::string_view text, std::string_view keep_voice) {
  const Score src = parse_abc(text);
  std::vector<std::string> raw_lines;
  {
    std::size_t pos = 0;
    while (pos < text.size()) {
      const std::size_t nl = text.find('\n', pos);
      if (nl == std::string_view::npos) {
        raw_lines.emplace_back(text.substr(pos));
        break;
      }
      raw_lines.emplace_back(text.substr(pos, nl - pos + 1));
      pos = nl + 1;
    }
  }
  for (std::size_t idx = 0; idx < src.music_line_voice.size(); ++idx) {
    const int vi = src.music_line_voice[idx];
    if (vi < 0) continue;
    const char* vname = (vi == 0) ? "Vocal" : "Ins";
    const bool zero_notes = (keep_voice != "both" && keep_voice != vname);
    const std::string& line = raw_lines[idx];
    std::string nl_end;
    std::string_view body(line);
    if (!body.empty() && body.back() == '\n') {
      nl_end = "\n";
      body.remove_suffix(1);
    }
    if (!body.empty() && body.back() == '\r') {
      nl_end = "\r" + nl_end;
      body.remove_suffix(1);
    }
    std::string out;
    std::size_t cur = 0;
    while (cur < body.size()) {
      if (body[cur] == '|' || body[cur] == 'Z' || std::isspace(static_cast<unsigned char>(body[cur]))) {
        out.push_back(body[cur]);
        ++cur;
        continue;
      }
      if (body[cur] >= '2' && body[cur] <= '4' && !out.empty() && out.back() == 'Z') {
        out.push_back(body[cur]);
        ++cur;
        continue;
      }
      const auto tok = match_abc_token(body, cur);
      cur = tok.end;
      if (tok.kind == ParsedToken::kChord) {
        continue;
      }
      if (tok.kind == ParsedToken::kNote && zero_notes) {
        out.push_back('z');
        out.append(tok.dur_str);
      } else {
        out.append(body.substr(tok.start, tok.end - tok.start));
      }
    }
    out.append(nl_end);
    raw_lines[idx] = std::move(out);
  }
  std::string out;
  for (const auto& s : raw_lines) out.append(s);
  return out;
}

std::string convert_vocal_to_ins(std::string_view text, bool overlap_vocal, bool keep_chords,
                                 TransferSummary* summary) {
  const Score src = parse_abc(text);
  if (src.vocal.notes.empty() && src.ins.notes.empty()) {
    throw std::invalid_argument("abc: score has no sounding notes");
  }

  std::vector<NoteEvent> merged = src.vocal.notes;
  int overlapped = 0;
  for (const auto& n : src.ins.notes) {
    std::vector<std::pair<Rat, Rat>> pieces{{n.onset, n.onset + n.duration}};
    for (const auto& vn : src.vocal.notes) {
      const Rat left = vn.onset;
      const Rat right = vn.onset + vn.duration;
      std::vector<std::pair<Rat, Rat>> rem;
      for (const auto& [a, b] : pieces) {
        if (right <= a || left >= b) {
          rem.emplace_back(a, b);
        } else {
          if (a < left) rem.emplace_back(a, left);
          if (right < b) rem.emplace_back(right, b);
        }
      }
      pieces = std::move(rem);
    }
    if (pieces.size() != 1 || pieces[0].first != n.onset || pieces[0].second != n.onset + n.duration) {
      if (!overlap_vocal) throw std::invalid_argument("abc: Vocal and Ins overlap");
      ++overlapped;
    }
    for (const auto& [a, b] : pieces) {
      if (a < b) merged.push_back(NoteEvent{a, n.pitch, b - a});
    }
  }
  std::sort(merged.begin(), merged.end());
  for (std::size_t i = 1; i < merged.size(); ++i) {
    if (merged[i - 1].onset + merged[i - 1].duration > merged[i].onset) {
      throw std::invalid_argument("abc: overlapping merged melody notes");
    }
  }

  // Extract % section comments keyed by bar start time
  const auto lines = split_lines_preserve(text);
  std::unordered_map<std::int64_t, std::pair<std::int64_t, std::string>> sec_by_bar_num;
  struct BarSecKey { Rat start; std::string label; };
  std::vector<BarSecKey> sections;
  {
    std::size_t bcursor = 0;
    std::string pending;
    for (std::size_t i = 0; i < lines.size(); ++i) {
      if (lines[i].starts_with("% ")) {
        pending = lines[i].substr(2);
        if (!is_known_section(pending)) {
          throw std::invalid_argument("abc: unknown section label '" + pending + "'");
        }
      }
      if (src.music_line_voice[i] != 0) continue;  // Vocal
      if (!pending.empty()) {
        sections.push_back(BarSecKey{src.vocal.bars[bcursor].start, pending});
        pending.clear();
      }
      const std::string& ln = lines[i];
      const std::string_view sv(ln.data(), ln.size() - 1);
      std::size_t bp = 0;
      while (bp <= sv.size()) {
        const std::size_t pipe = sv.find('|', bp);
        const std::string seg = trim_ascii((pipe == std::string_view::npos) ? sv.substr(bp) : sv.substr(bp, pipe - bp));
        if (seg == "Z" || (seg.size() == 2 && seg[0] == 'Z' && seg[1] >= '2' && seg[1] <= '4')) {
          bcursor += (seg.size() == 1) ? 1 : (seg[1] - '0');
        } else {
          ++bcursor;
        }
        if (pipe == std::string_view::npos) break;
        bp = pipe + 1;
      }
    }
  }

  // Deduplicate adjacent equal-onset/symbol chords
  std::vector<ChordEvent> chords;
  if (keep_chords) {
    for (const auto& c : src.vocal.chords) {
      if (!chords.empty() && chords.back().onset == c.onset) {
        if (chords.back().symbol != c.symbol) throw std::invalid_argument("abc: conflicting chords at same onset");
        continue;
      }
      chords.push_back(c);
    }
  }

  std::int64_t unit_den = 32;
  for (const auto& b : src.vocal.bars) unit_den = std::lcm(unit_den, 4LL * b.meter_d);
  for (const auto& n : merged) {
    unit_den = std::lcm(unit_den, (n.onset / Rat(4, 1)).den);
    unit_den = std::lcm(unit_den, (n.duration / Rat(4, 1)).den);
  }
  for (const auto& c : chords) unit_den = std::lcm(unit_den, (c.onset / Rat(4, 1)).den);
  if (unit_den > 1024 || (unit_den & (unit_den - 1)) != 0) {
    throw std::invalid_argument("abc: compiled rhythm outside power-of-two grid");
  }
  const Rat unit_q(4, unit_den);

  struct CompiledBar {
    Rat start, end;
    std::string meter;
    std::string key;
    std::string section;
  };
  std::vector<CompiledBar> bars;
  std::string cur_sec;
  for (const auto& b : src.vocal.bars) {
    std::string k = src.vocal.keys[0].key;
    for (const auto& ke : src.vocal.keys) {
      if (ke.onset <= b.start) k = ke.key;
    }
    for (const auto& sk : sections) {
      if (sk.start == b.start) cur_sec = sk.label;
    }
    bars.push_back(CompiledBar{
        b.start, b.start + b.length,
        std::to_string(b.meter_n) + "/" + std::to_string(b.meter_d),
        k, cur_sec
    });
  }

  std::vector<std::string> ins_bars, vocal_bars;
  for (const auto& bar : bars) {
    // Ins melody notes intersecting [bar.start, bar.end)
    std::string ins_str;
    Rat cursor = bar.start;
    std::array<int, 7> active{};
    std::array<bool, 7> has_active{};
    bool has_note = false;
    for (const auto& n : merged) {
      if (n.onset < bar.end && (n.onset + n.duration) > bar.start) {
        has_note = true;
        const Rat a = (bar.start > n.onset) ? bar.start : n.onset;
        const Rat b = (bar.end < n.onset + n.duration) ? bar.end : (n.onset + n.duration);
        if (a > cursor) {
          const Rat u = (a - cursor) / unit_q;
          for (int cnt : decompose_lengths(u.num)) {
            ins_str.push_back('z');
            if (cnt != 1) ins_str.append(std::to_string(cnt));
          }
        }
        const Rat u = (b - a) / unit_q;
        const auto parts = decompose_lengths(u.num);
        for (std::size_t pi = 0; pi < parts.size(); ++pi) {
          const bool tie = (pi + 1 < parts.size()) || (b < n.onset + n.duration);
          ins_str.append(spell_pitch(n.pitch, bar.key, active, has_active));
          if (parts[pi] != 1) ins_str.append(std::to_string(parts[pi]));
          if (tie) ins_str.push_back('-');
        }
        cursor = b;
      }
    }
    if (cursor < bar.end) {
      const Rat u = (bar.end - cursor) / unit_q;
      for (int cnt : decompose_lengths(u.num)) {
        ins_str.push_back('z');
        if (cnt != 1) ins_str.append(std::to_string(cnt));
      }
    }
    ins_bars.push_back(has_note ? ins_str : "Z");

    // Vocal harmony chords in bar
    std::string cur_chord;
    for (const auto& c : chords) {
      if (c.onset <= bar.start) cur_chord = c.symbol;
    }
    std::vector<std::pair<Rat, std::string>> changes{{bar.start, cur_chord}};
    bool any_sym = !cur_chord.empty();
    for (const auto& c : chords) {
      if (bar.start < c.onset && c.onset < bar.end) {
        changes.emplace_back(c.onset, c.symbol);
        if (!c.symbol.empty()) any_sym = true;
      }
    }
    if (!any_sym) {
      vocal_bars.push_back("Z");
    } else {
      std::string v_str;
      for (std::size_t ci = 0; ci < changes.size(); ++ci) {
        const Rat stop = (ci + 1 < changes.size()) ? changes[ci + 1].first : bar.end;
        if (!changes[ci].second.empty()) v_str.append("\"" + changes[ci].second + "\"");
        const Rat u = (stop - changes[ci].first) / unit_q;
        for (int cnt : decompose_lengths(u.num)) {
          v_str.push_back('z');
          if (cnt != 1) v_str.append(std::to_string(cnt));
        }
      }
      vocal_bars.push_back(std::move(v_str));
    }
  }

  std::ostringstream oss;
  oss << "X:1\nT:\nM:" << bars[0].meter << "\nL:1/" << unit_den << "\nQ:1/4=" << src.bpm << "\n"
      << "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n"
      << "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n"
      << "K:" << bars[0].key << "\n";

  std::size_t idx = 0;
  while (idx < bars.size()) {
    const auto& bar = bars[idx];
    const auto& prev = idx ? bars[idx - 1] : bar;
    std::size_t end = idx + 1;
    while (end < bars.size() && (end - idx) < 4 &&
           bars[end].meter == bar.meter && bars[end].key == bar.key && bars[end].section == bar.section) {
      ++end;
    }
    if (!bar.section.empty() && (idx == 0 || bar.section != prev.section)) {
      oss << "% " << bar.section << "\n";
    }
    for (int vi = 0; vi < 2; ++vi) {
      oss << "V: " << (vi == 0 ? "Vocal" : "Ins") << "\n";
      if (bar.meter != prev.meter) oss << "M:" << bar.meter << "\n";
      if (bar.key != prev.key) oss << "K:" << bar.key << "\n";
      oss << compress_bars(vi == 0 ? vocal_bars : ins_bars, idx, end) << "\n";
    }
    idx = end;
  }

  const std::string out = oss.str();
  const Score check = parse_abc(out);
  if (check.ins.notes != merged || !check.vocal.notes.empty()) {
    throw std::runtime_error("abc: voice transfer verification failed");
  }
  if (summary) {
    summary->vocal_notes_moved = static_cast<int>(src.vocal.notes.size());
    summary->ins_notes_before = static_cast<int>(src.ins.notes.size());
    summary->ins_notes_after = static_cast<int>(check.ins.notes.size());
    summary->ins_notes_overlapped = overlapped;
    summary->has_chords = !check.vocal.chords.empty();
    summary->nominal_duration_seconds = nominal_duration_seconds(check);
  }
  return out;
}

TrimResult trim_sections_to_target(std::string_view text, double target_seconds) {
  TrimResult res;
  const Score orig = parse_abc(text);
  res.original_seconds = nominal_duration_seconds(orig);

  const auto lines = split_lines_preserve(text);
  std::vector<std::string> head;
  struct Sec { std::string name; std::vector<std::string> lines; };
  std::vector<Sec> secs;
  for (const auto& ln : lines) {
    if (ln.starts_with("% ")) {
      secs.push_back(Sec{trim_ascii(std::string_view(ln).substr(2)), {ln}});
    } else if (!secs.empty()) {
      secs.back().lines.push_back(ln);
    } else {
      head.push_back(ln);
    }
  }
  if (secs.size() < 3) {
    res.error = "too_few_sections";
    return res;
  }

  std::size_t first_verse = 1;
  for (std::size_t i = 0; i < secs.size(); ++i) {
    std::string lower = secs[i].name;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower.find("verse") != std::string::npos) {
      first_verse = i;
      break;
    }
  }
  bool has_chorus = false;
  for (const auto& s : secs) {
    std::string lower = s.name;
    for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lower.find("chorus") != std::string::npos) has_chorus = true;
  }

  std::vector<std::size_t> optional;
  for (std::size_t i = 0; i < secs.size(); ++i) {
    if (i != 0 && i != first_verse && i + 1 != secs.size()) optional.push_back(i);
  }
  if (optional.size() > 12) {
    res.error = "too_many_optional_sections";
    return res;
  }

  auto untie_tail = [](std::vector<std::string> block) {
    bool seen_v = false, seen_i = false;
    for (std::size_t idx = block.size(); idx-- > 0;) {
      const std::string& ln = block[idx];
      if (ln.starts_with("V:") || ln.starts_with("%")) continue;
      int voice = -1;
      for (std::size_t j = idx + 1; j-- > 0;) {
        if (block[j] == "V: Vocal") { voice = 0; break; }
        if (block[j] == "V: Ins") { voice = 1; break; }
      }
      if (voice < 0) continue;
      bool& seen = (voice == 0) ? seen_v : seen_i;
      if (seen) continue;
      seen = true;
      // Strip trailing '-|' or '-' at end of line
      std::string& s = block[idx];
      while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
      if (s.ends_with("-|")) {
        s.erase(s.size() - 2, 1);
      } else if (!s.empty() && s.back() == '-') {
        s.pop_back();
      }
    }
    return block;
  };

  double best_score = 1e30;
  bool has_best = false;
  std::string best_abc;
  double best_sec = 0.0;
  std::vector<std::size_t> best_keep;

  const std::uint32_t masks = 1u << optional.size();
  for (std::uint32_t m = 0; m < masks; ++m) {
    std::vector<std::size_t> keep;
    for (std::size_t i = 0; i < secs.size(); ++i) {
      bool drop = false;
      for (std::size_t oi = 0; oi < optional.size(); ++oi) {
        if (optional[oi] == i && ((m >> oi) & 1u)) {
          drop = true;
          break;
        }
      }
      if (!drop) keep.push_back(i);
    }

    std::string cand;
    for (const auto& h : head) {
      cand.append(h);
      cand.push_back('\n');
    }
    for (std::size_t ki = 0; ki < keep.size(); ++ki) {
      const std::size_t i = keep[ki];
      const bool non_contig = (ki + 1 < keep.size()) && (keep[ki + 1] != i + 1);
      const auto block = non_contig ? untie_tail(secs[i].lines) : secs[i].lines;
      for (const auto& l : block) {
        cand.append(l);
        cand.push_back('\n');
      }
    }
    try {
      const Score s = parse_abc(cand);
      const double secs_len = nominal_duration_seconds(s);
      double sc = std::abs(secs_len - target_seconds);
      if (secs_len < target_seconds * 0.85) sc += 0.5 * (target_seconds * 0.85 - secs_len);
      if (has_chorus) {
        bool kept_ch = false;
        for (std::size_t i : keep) {
          std::string lower = secs[i].name;
          for (char& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          if (lower.find("chorus") != std::string::npos) {
            kept_ch = true;
            break;
          }
        }
        if (!kept_ch) sc += 0.2 * target_seconds;
      }
      if (!has_best || sc < best_score) {
        has_best = true;
        best_score = sc;
        best_abc = std::move(cand);
        best_sec = secs_len;
        best_keep = std::move(keep);
      }
    } catch (...) {
      continue;
    }
  }

  if (!has_best) {
    res.error = "no_valid_trim";
    return res;
  }
  res.ok = true;
  res.trimmed_abc = std::move(best_abc);
  res.trimmed_seconds = best_sec;
  for (std::size_t i = 0; i < secs.size(); ++i) {
    if (std::find(best_keep.begin(), best_keep.end(), i) != best_keep.end()) {
      res.kept_sections.push_back(secs[i].name);
    } else {
      res.dropped_sections.push_back(secs[i].name);
    }
  }
  return res;
}

}  // namespace h3::yue2::abc
