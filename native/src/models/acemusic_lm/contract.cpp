#include "models/acemusic_lm/contract.h"

#include "h3/acemusic_lm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <regex>

namespace h3::acemusic::lm {

namespace {

using contract::PlanError;

constexpr std::size_t k_prompt_chars = 4096;
constexpr const char* k_system_prompt = "# Instruction\nGenerate audio semantic tokens based on the given conditions:";
constexpr const char* k_task_instruction = "Generate audio semantic tokens based on the given conditions:";

// One code point at s[i] (advancing i); malformed bytes read as themselves.
std::uint32_t next_cp(std::string_view s, std::size_t& i) {
  const auto b0 = std::uint8_t(s[i]);
  int len = b0 < 0x80 ? 1 : (b0 >> 5) == 0x6 ? 2 : (b0 >> 4) == 0xE ? 3 : (b0 >> 3) == 0x1E ? 4 : 1;
  if (i + std::size_t(len) > s.size()) len = 1;
  std::uint32_t cp = len == 1 ? b0 : len == 2 ? (b0 & 0x1Fu) : len == 3 ? (b0 & 0x0Fu) : (b0 & 0x07u);
  for (int k = 1; k < len; ++k) cp = (cp << 6) | (std::uint8_t(s[i + std::size_t(k)]) & 0x3Fu);
  i += std::size_t(len);
  return cp;
}

void append_cp(std::uint32_t cp, std::string& out) {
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

std::vector<std::uint32_t> code_points(std::string_view s) {
  std::vector<std::uint32_t> cps;
  for (std::size_t i = 0; i < s.size();) cps.push_back(next_cp(s, i));
  return cps;
}

std::string utf8(std::span<const std::uint32_t> cps) {
  std::string out;
  for (const std::uint32_t cp : cps) append_cp(cp, out);
  return out;
}

bool py_space(std::uint32_t cp) {
  return (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x20) || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
         cp == 0x3000;
}

bool bidi_mark(std::uint32_t cp) {
  return cp == 0xFEFF || (cp >= 0x200B && cp <= 0x200F) || cp == 0x061C || (cp >= 0x202A && cp <= 0x202E) ||
         (cp >= 0x2066 && cp <= 0x2069);
}

template <class Pred>
std::string strip_if(std::string_view s, Pred pred, bool left = true, bool right = true) {
  const std::vector<std::uint32_t> cps = code_points(s);
  std::size_t a = 0, b = cps.size();
  while (left && a < b && pred(cps[a])) ++a;
  while (right && b > a && pred(cps[b - 1])) --b;
  return utf8(std::span(cps).subspan(a, b - a));
}

// str.splitlines(): \n \r \r\n \v \f \x1c-\x1e \x85 U+2028 U+2029, no trailing empty piece.
std::vector<std::string> split_lines(std::string_view s) {
  std::vector<std::string> lines;
  std::string cur;
  bool open = false;
  for (std::size_t i = 0; i < s.size();) {
    const std::size_t at = i;
    const std::uint32_t cp = next_cp(s, i);
    const bool brk = cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C || (cp >= 0x1C && cp <= 0x1E) ||
                     cp == 0x85 || cp == 0x2028 || cp == 0x2029;
    if (!brk) {
      cur.append(s.substr(at, i - at));
      open = true;
      continue;
    }
    if (cp == '\r' && i < s.size() && s[i] == '\n') ++i;
    lines.push_back(std::move(cur));
    cur.clear();
    open = false;
  }
  if (open) lines.push_back(std::move(cur));
  return lines;
}

std::string replace_all(std::string s, std::string_view from, std::string_view to) {
  if (from.empty()) return s;
  for (std::size_t at = s.find(from); at != std::string::npos; at = s.find(from, at + to.size()))
    s.replace(at, from.size(), to);
  return s;
}

std::string strip_line_marks(std::string_view line) {
  return contract::strip(strip_if(contract::strip(line), bidi_mark));
}

bool is_instrumental_lyric(std::string_view text) {
  static const std::regex star(R"(\[\s*\*\s*\])");
  static const std::regex tags(R"((?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^\]]+\]\s*)+)");
  if (strip_line_marks(text).empty()) return true;
  for (const std::string& line : split_lines(text)) {
    const std::string stripped = strip_line_marks(line);
    if (stripped.empty() || std::regex_match(stripped, star) || std::regex_match(stripped, tags)) continue;
    return false;
  }
  return true;
}

bool is_one_of(std::string_view s, std::initializer_list<std::string_view> set) {
  return std::find(set.begin(), set.end(), s) != set.end();
}

std::string lower_ascii(std::string_view s) {
  std::string out(s);
  for (char& c : out)
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  return out;
}

// ---- the YAML subset of the plan ----------------------------------------------------------------------------------

struct Scalar {
  std::string text;
  bool null = false;
};

std::string fold(const std::vector<std::string>& pieces) {
  std::string out;
  bool started = false;
  for (const std::string& piece : pieces) {
    const std::string t = contract::strip(piece);
    if (t.empty()) {
      if (started) out.push_back('\n');
      continue;
    }
    if (started && !out.empty() && out.back() != '\n') out.push_back(' ');
    out += t;
    started = true;
  }
  return out;
}

std::string unescape_double(std::string_view s) {
  std::string out;
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (s[i] != '\\' || i + 1 >= s.size()) {
      out.push_back(s[i]);
      continue;
    }
    const char e = s[++i];
    switch (e) {
      case 'n': out.push_back('\n'); break;
      case 't': out.push_back('\t'); break;
      case 'r': out.push_back('\r'); break;
      case '0': out.push_back('\0'); break;
      case '"': out.push_back('"'); break;
      case '\\': out.push_back('\\'); break;
      case '/': out.push_back('/'); break;
      case ' ': out.push_back(' '); break;
      case 'x':
      case 'u':
      case 'U': {
        const std::size_t digits = e == 'x' ? 2 : e == 'u' ? 4 : 8;
        if (i + digits >= s.size()) throw PlanError("CoT is not valid YAML: short escape");
        const std::string hex(s.substr(i + 1, digits));
        char* end = nullptr;
        const unsigned long cp = std::strtoul(hex.c_str(), &end, 16);
        if (hex.size() != digits || end != hex.c_str() + digits) throw PlanError("CoT is not valid YAML: bad escape");
        append_cp(std::uint32_t(cp), out);
        i += digits;
        break;
      }
      default: throw PlanError("CoT is not valid YAML: unknown escape");
    }
  }
  return out;
}

Scalar finish(const std::vector<std::string>& pieces) {
  const std::string first = pieces.empty() ? std::string() : contract::strip(pieces.front());
  Scalar s;
  if (!first.empty() && (first.front() == '"' || first.front() == '\'')) {
    const char quote = first.front();
    const std::string joined = fold(pieces);
    if (joined.size() < 2 || joined.back() != quote) throw PlanError("CoT is not valid YAML: unclosed quote");
    const std::string inner = joined.substr(1, joined.size() - 2);
    s.text = quote == '"' ? unescape_double(inner) : replace_all(inner, "''", "'");
    return s;
  }
  if (is_one_of(first, {"|", "|-", "|+", ">", ">-", ">+"})) {
    std::vector<std::string> body(pieces.begin() + 1, pieces.end());
    std::size_t indent = std::string::npos;
    for (const std::string& line : body)
      if (!contract::strip(line).empty()) indent = std::min(indent, line.find_first_not_of(' '));
    std::string out;
    const bool literal = first.front() == '|';
    for (std::size_t i = 0; i < body.size(); ++i) {
      const std::string line = indent == std::string::npos || body[i].size() < indent ? std::string()
                                                                                       : body[i].substr(indent);
      if (i) out.push_back(literal || line.empty() ? '\n' : ' ');
      out += line;
    }
    while (!out.empty() && out.back() == '\n') out.pop_back();
    if (first.size() == 1 || first[1] == '+') out.push_back('\n');
    s.text = out;
    return s;
  }
  std::vector<std::string> plain;
  for (const std::string& piece : pieces) {
    const std::size_t comment = piece.find(" #");
    plain.push_back(comment == std::string::npos ? piece : piece.substr(0, comment));
  }
  if (!plain.empty() && contract::strip(plain.front()).starts_with("#")) plain.front().clear();
  s.text = fold(plain);
  s.null = is_one_of(s.text, {"", "~", "null", "Null", "NULL"});
  return s;
}

struct Field {
  std::string key;
  std::size_t begin = 0;  // offset of the key in the parsed text
  std::size_t end = 0;    // one past the value's last non-space character
  std::vector<std::string> pieces;
};

// Top-level `key: value` fields with their continuation lines; anything else is not a mapping of scalars.
std::vector<Field> fields_of(std::string_view body) {
  std::vector<Field> fields;
  std::size_t at = 0;
  while (at <= body.size()) {
    std::size_t nl = body.find('\n', at);
    if (nl == std::string_view::npos) nl = body.size();
    std::string_view line = body.substr(at, nl - at);
    if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
    const std::string trimmed = contract::strip(line);
    const auto content_end = [&] { return at + line.find_last_not_of(" \t") + 1; };
    if (trimmed.empty()) {
      if (!fields.empty()) fields.back().pieces.emplace_back();
    } else if (line.front() == ' ' || line.front() == '\t') {
      if (fields.empty()) throw PlanError("CoT is not valid YAML: indented text before any field");
      fields.back().pieces.emplace_back(line);
      fields.back().end = content_end();
    } else if (line.front() == '#' || trimmed == "---" || trimmed == "...") {
      // a comment or a document marker
    } else {
      std::size_t colon = std::string_view::npos;
      for (std::size_t i = 0; i < line.size(); ++i)
        if (line[i] == ':' && (i + 1 == line.size() || line[i + 1] == ' ' || line[i + 1] == '\t')) {
          colon = i;
          break;
        }
      if (colon == std::string_view::npos || colon == 0 || line.front() == '-' || line.front() == '[' ||
          line.front() == '{' || line.front() == '"' || line.front() == '\'')
        throw PlanError("CoT YAML must be a mapping");
      Field f;
      f.key = contract::strip(line.substr(0, colon));
      f.begin = at;
      f.end = content_end();
      f.pieces.emplace_back(line.substr(colon + 1));
      fields.push_back(std::move(f));
    }
    if (nl == body.size()) break;
    at = nl + 1;
  }
  return fields;
}

std::string meta_text(std::string_view value) {
  const std::string t = contract::strip(value);
  return is_one_of(t, {"", "-1", "None", "none", "null", "N/A"}) ? std::string("N/A") : t;
}

// The language of lyrics by script, standing in for py3langid when the plan names none.
std::string script_language(std::string_view words) {
  struct Count {
    const char* code;
    int n = 0;
  };
  std::array<Count, 10> counts{{{"ja"}, {"ko"}, {"zh"}, {"ru"}, {"ar"}, {"he"}, {"th"}, {"hi"}, {"el"}, {"en"}}};
  for (std::size_t i = 0; i < words.size();) {
    const std::uint32_t cp = next_cp(words, i);
    if ((cp >= 0x3040 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF)) ++counts[0].n;
    else if ((cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x3130 && cp <= 0x318F))
      ++counts[1].n;
    else if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)) ++counts[2].n;
    else if (cp >= 0x0400 && cp <= 0x04FF) ++counts[3].n;
    else if (cp >= 0x0600 && cp <= 0x06FF) ++counts[4].n;
    else if (cp >= 0x0590 && cp <= 0x05FF) ++counts[5].n;
    else if (cp >= 0x0E00 && cp <= 0x0E7F) ++counts[6].n;
    else if (cp >= 0x0900 && cp <= 0x097F) ++counts[7].n;
    else if (cp >= 0x0370 && cp <= 0x03FF) ++counts[8].n;
    else if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) ++counts[9].n;
  }
  if (counts[0].n) return "ja";  // kana: Japanese even among kanji
  if (counts[1].n) return "ko";
  const auto best = std::max_element(counts.begin(), counts.end(), [](const Count& a, const Count& b) {
    return a.n < b.n;
  });
  return best->n ? best->code : "en";
}

}  // namespace

namespace contract {

std::string strip(std::string_view s) { return strip_if(s, py_space); }

std::string extract_cot(std::string_view text, bool& complete) {
  constexpr std::string_view marker = "</think>";
  const std::size_t at = text.find(marker);
  complete = at != std::string_view::npos;
  return complete ? std::string(text.substr(0, at + marker.size())) : std::string(text);
}

Meta parse_cot_metadata(std::string_view cot) {
  const std::string body = strip(replace_all(replace_all(std::string(cot), "<think>", ""), "</think>", ""));
  if (body.empty()) throw PlanError("CoT YAML must be a mapping, got NoneType");
  std::map<std::string, Scalar> parsed;
  for (const Field& f : fields_of(body)) parsed[f.key] = finish(f.pieces);
  if (parsed.empty()) throw PlanError("CoT YAML must be a mapping");
  Meta meta;
  for (const char* key : {"caption", "bpm", "keyscale", "timesignature", "duration", "language"}) {
    const auto it = parsed.find(key);
    if (it == parsed.end() || it->second.null) continue;
    std::string value = it->second.text;
    if (std::string_view(key) == "caption") {
      value = strip(value);
      if (value.empty() || is_one_of(lower_ascii(value), {"n/a", "none", "null"})) continue;
    }
    if (value.empty() || value == "N/A") continue;
    meta[key] = value;
  }
  return meta;
}

std::optional<std::string> given_plan_prefix(std::string_view text, const Given& given) {
  struct Written {
    std::size_t start;
    std::string key, value;
  };
  std::vector<Written> written;
  for (std::size_t at = 0; at <= text.size();) {
    std::size_t nl = text.find('\n', at);
    if (nl == std::string_view::npos) nl = text.size();
    const std::string_view line = text.substr(at, nl - at);
    std::size_t k = 0;
    while (k < line.size() && ((line[k] >= 'a' && line[k] <= 'z') || line[k] == '_')) ++k;
    if (k > 0 && k < line.size() && line[k] == ':')
      written.push_back({at, std::string(line.substr(0, k)), strip(line.substr(k + 1))});
    if (nl == text.size()) break;
    at = nl + 1;
  }
  const auto order = [](std::string_view key) {
    for (std::size_t i = 0; i < std::size(k_plan_fields); ++i)
      if (key == k_plan_fields[i]) return int(i);
    return -1;
  };
  for (const char* key : k_plan_fields) {
    const auto g = std::find_if(given.begin(), given.end(), [&](const auto& p) { return p.first == key; });
    if (g == given.end()) continue;
    const auto w = std::find_if(written.begin(), written.end(), [&](const Written& f) { return f.key == key; });
    if (w != written.end() && w->value == g->second) continue;
    std::size_t cut = 0;
    if (w != written.end()) {
      cut = w->start;
    } else {
      std::size_t later = std::string_view::npos;
      for (const Written& f : written)
        if (order(f.key) > order(key)) later = std::min(later, f.start);
      if (later == std::string_view::npos) {
        later = text.find("</think>");
        if (later == std::string_view::npos) throw PlanError("the plan has no </think>");
      }
      cut = later;
    }
    return std::string(text.substr(0, cut)) + key + ": " + g->second + "\n";
  }
  return std::nullopt;
}

std::string replace_cot_field(std::string_view cot, std::string_view key, std::string_view value) {
  const std::size_t open = cot.find("<think>");
  if (open == std::string_view::npos) throw PlanError("the plan has no <think>");
  const std::size_t start = open + std::string_view("<think>").size();
  const std::size_t end = cot.find("</think>", start);
  if (end == std::string_view::npos) throw PlanError("the plan has no </think>");
  const std::vector<Field> fields = fields_of(cot.substr(start, end - start));
  const Field* match = nullptr;
  for (const Field& f : fields) {
    if (f.key != key) continue;
    if (match) throw PlanError("CoT YAML has duplicate " + std::string(key) + " fields");
    match = &f;
  }
  const std::string field = std::string(key) + ": " + std::string(value);
  if (match)
    return std::string(cot.substr(0, start + match->begin)) + field + std::string(cot.substr(start + match->end));
  std::string head(cot.substr(0, end));
  while (!head.empty() && py_space(std::uint8_t(head.back()))) head.pop_back();
  return head + "\n" + field + "\n" + std::string(cot.substr(end));
}

double inferred_duration(const Meta& meta) {
  const auto it = meta.find("duration");
  if (it == meta.end()) throw PlanError("CoT duration must be a finite number");
  const std::string text = strip(it->second);
  char* end = nullptr;
  const double value = std::strtod(text.c_str(), &end);
  if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(value))
    throw PlanError("CoT duration must be a finite number");
  return value;
}

int code_generation_budget(double seconds) {
  if (!std::isfinite(seconds) || !(seconds > 0.0) || seconds > k_max_duration)
    throw std::invalid_argument("duration_seconds must be finite and in (0, 600]");
  const double budget = std::floor(seconds * k_rate_hz);
  if (budget < 2) throw std::invalid_argument("duration_seconds must allow at least one music-token pair");
  if (budget > k_max_code_tokens) throw std::invalid_argument("duration exceeds the music-token budget");
  return int(budget);
}

std::string format_g15(double x) {
  std::array<char, 64> buf{};
  std::snprintf(buf.data(), buf.size(), "%.15g", x);
  return buf.data();
}

std::string plan_language_text(std::string_view language) {
  const std::string text(language);
  const bool retyped = text.empty() ||
                       is_one_of(text, {"y", "Y", "n", "N", "yes", "Yes", "YES", "no", "No", "NO", "true", "True",
                                        "TRUE", "false", "False", "FALSE", "on", "On", "ON", "off", "Off", "OFF",
                                        "~", "null", "Null", "NULL"}) ||
                       [&] {
                         char* end = nullptr;
                         std::strtod(text.c_str(), &end);
                         return end == text.c_str() + text.size();
                       }();
  return retyped ? "'" + replace_all(text, "'", "''") + "'" : text;
}

std::string given_number_text(std::string_view value) {
  const std::string text = strip(value);
  char* end = nullptr;
  const double x = std::strtod(text.c_str(), &end);
  const bool number = !text.empty() && end == text.c_str() + text.size() && std::isfinite(x);
  if (number && text.find_first_of(".eE") != std::string::npos && x == std::floor(x) && std::abs(x) < 1e15)
    return format_g15(x);
  return text;
}

}  // namespace contract

std::string prepare_user_prompt(std::string_view caption, std::string_view lyrics) {
  const auto bom = [](std::uint32_t cp) { return cp == 0xFEFF; };
  const std::string text = contract::strip(strip_if(caption, bom, true, false));
  if (text.empty()) throw std::invalid_argument("LM caption cannot be empty");
  std::string normalized = replace_all(replace_all(strip_if(lyrics, bom, true, false), "\r\n", "\n"), "\r", "\n");
  std::string joined;
  const std::vector<std::string> lines = split_lines(normalized);
  for (std::size_t i = 0; i < lines.size(); ++i) joined += (i ? "\n" : "") + contract::strip(lines[i]);
  if (is_instrumental_lyric(joined)) joined = "[Instrumental]";
  const std::string prompt = "# Caption\n" + text + "\n\n# Lyric\n" + joined + "\n";
  const std::vector<std::uint32_t> cps = code_points(prompt);
  return cps.size() > k_prompt_chars ? utf8(std::span(cps).first(k_prompt_chars)) : prompt;
}

std::string build_chat_prompt(std::string_view user) {
  return std::string("<|im_start|>system\n") + k_system_prompt + "<|im_end|>\n<|im_start|>user\n" + std::string(user) +
         "<|im_end|>\n<|im_start|>assistant\n";
}

std::string dit_language(std::string_view planned, std::string_view lyrics) {
  static const std::regex tag(R"(\[[^\]]*\])");
  const std::string words = contract::strip(std::regex_replace(std::string(lyrics), tag, " "));
  if (words.empty()) return "zxx";
  const std::string text(planned);
  const std::string first = contract::strip(std::string_view(text).substr(0, text.find(',')));
  if (!first.empty() && !is_one_of(first, {"unknown", "und", "zxx", "None", "none", "null", "N/A"})) return first;
  const std::string guess = script_language(words);
  std::fprintf(stderr,
               "[acemusic:lm:warn] the plan names no vocal language; the DiT gets \"%s\" from the lyrics' script "
               "(py3langid is not ported)\n",
               guess.c_str());
  return guess;
}

std::pair<std::string, std::string> format_condition(const Condition& c) {
  std::string timesignature = meta_text(c.timesignature);
  if (timesignature != "N/A") {
    timesignature = contract::strip(replace_all(timesignature, "time signature", ""));
    if (timesignature.empty()) timesignature = "N/A";
  }
  const std::string metadata = "- bpm: " + meta_text(c.bpm) + "\n- timesignature: " + timesignature +
                               "\n- keyscale: " + meta_text(c.keyscale) + "\n- duration: " +
                               std::to_string(static_cast<long long>(std::ceil(c.duration_seconds))) + " seconds\n";
  std::string prompt = std::string("# Instruction\n") + k_task_instruction + "\n\n# Caption\n" + c.caption +
                       "\n\n# Metas\n" + metadata + "<|endoftext|>\n";
  std::string lyric = "# Languages\n" + dit_language(c.vocal_language, c.lyrics) + "\n\n# Lyric\n" + c.lyrics +
                      "<|endoftext|>\n";
  return {std::move(prompt), std::move(lyric)};
}

}  // namespace h3::acemusic::lm
