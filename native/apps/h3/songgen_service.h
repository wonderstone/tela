// SongGeneration (LeVo) service core with no CUDA in it: the /generate request contract, the shared peak ceiling over
// the song's outputs, the WAV / base64 reply encoders and the resident -> yielded -> lazily reloaded lifecycle over an
// abstract backend, so the HTTP surface is testable on a CPU. The GPU backend (LeLM + Flow1dVAE + VAE) lives in
// songgen_serve.cpp.
#pragma once

#include "peak_limit.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::cli::sg {

constexpr int k_port = 18700;
constexpr const char* k_model = "songgen-levo";
constexpr int k_frame_rate = 25;  // LeLM tokens per second (lm/config.json frame_rate)
constexpr int k_sample_rate = 48000;
constexpr int k_channels = 2;
constexpr int k_default_steps = 10;     // generate_audio's num_steps
constexpr double k_default_cfg = 1.5;   // LeLM cfg_coef
constexpr double k_default_flow_cfg = 1.5;  // Flow1dVAE guidance_scale
constexpr double k_default_duration_s = 150.0;  // the LM stops early at EOS
constexpr double k_min_duration_s = 1.0;
constexpr int k_max_steps = 64;  // the estimator's precomputed timestep table
constexpr double k_max_cfg = 10.0;
constexpr double k_min_peak_dbfs = -24.0;
constexpr double k_max_peak_dbfs = -1.0;  // the hard ceiling; requests may only go stricter
constexpr double k_default_peak_dbfs = k_max_peak_dbfs;

enum class Source : std::uint8_t { text, conditions, codes };
enum class Mode : std::uint8_t { mixed, vocal, bgm, separate };

inline const char* source_name(Source s) {
  switch (s) {
    case Source::text: return "text";
    case Source::codes: return "codes";
    case Source::conditions: break;
  }
  return "conditions";
}

inline const char* mode_name(Mode m) {
  switch (m) {
    case Mode::vocal: return "vocal";
    case Mode::bgm: return "bgm";
    case Mode::separate: return "separate";
    case Mode::mixed: break;
  }
  return "mixed";
}

// What the loaded checkpoint and the server flags allow; the backend fills it from the configs at startup.
struct Limits {
  double max_duration_s = k_default_duration_s;  // min(--songgen-max-duration, lm max_dur)
  int vocal_codebook = 16384;                    // flow_septoken RVQ codebook sizes (codes lie in [0, size))
  int bgm_codebook = 16384;
  std::vector<std::string> allowed_roots;  // output and conditions paths must sit under one of these; none: no paths
  bool text_frontend_ready = true;         // false when Qwen2 tokenizer files are missing (fail-closed on text)
  std::string text_frontend_error;         // actionable message naming missing tokenizer files when !ready
};

struct Request {
  Source source = Source::conditions;
  std::string style;                     // natural-language musical style / caption / description (Source::text)
  std::string lyrics;                    // optional lyrics (Source::text; empty when instrumental)
  bool instrumental = false;             // true: lyric-free '.' conditioning (Source::text)
  std::filesystem::path conditions;      // safetensors: cond_prefix / cond_track (+ uncond_*, banned_mixed)
  std::vector<std::int32_t> vocal, bgm;  // codes [frames] for Source::codes
  Mode mode = Mode::mixed;
  int frames = 0;  // LM frames to generate (text / conditions) or the codes' length
  int steps = k_default_steps;
  double cfg = k_default_cfg;            // LeLM CFG (text / conditions only)
  double flow_cfg = k_default_flow_cfg;  // Flow1dVAE CFG
  std::optional<double> temperature, top_p;
  std::optional<int> top_k;
  std::uint64_t seed = 0;
  bool return_codes = false;
  std::filesystem::path out;  // empty: base64 only; separate adds <stem>_vocal / <stem>_bgm next to it
  std::filesystem::path out_vocal, out_bgm;  // separate + out: the stems, confined like `out` before any GPU work
  bool base64 = false;
  bool float32_wav = false;
  int mp3_kbps = 320;
  double peak_dbfs = k_default_peak_dbfs;
};

[[noreturn]] inline void reject(const std::string& why) { throw std::invalid_argument("songgen: " + why); }

// The output files of a request: mixed / vocal / bgm at `out`; separate writes mixed at `out` and the stems at
// <stem>_vocal<ext> / <stem>_bgm<ext> beside it.
inline std::filesystem::path stem_path(const std::filesystem::path& out, Mode mode, const std::string& name) {
  if (mode != Mode::separate || name == "mixed") return out;
  std::filesystem::path file = out.stem();
  file += "_" + name;
  file += out.extension();
  return out.parent_path() / file;
}

namespace detail {

namespace fs = std::filesystem;

inline std::string lower(std::string s) {
  for (char& c : s) c = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
  return s;
}

inline fs::path utf8_path(const std::string& raw) {
  return fs::path(std::u8string(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
}

inline const nlohmann::json* field(const nlohmann::json& j, const char* key) {
  const auto it = j.find(key);
  return (it == j.end() || it->is_null()) ? nullptr : &*it;
}

// The first key present among the aliases.
inline const nlohmann::json* field_any(const nlohmann::json& j, std::initializer_list<const char*> keys,
                                       const char** which = nullptr) {
  for (const char* key : keys) {
    if (const nlohmann::json* v = field(j, key)) {
      if (which) *which = key;
      return v;
    }
  }
  return nullptr;
}

// An integer JSON value as int64, saturating unsigned values past INT64_MAX.
inline std::int64_t as_int64(const nlohmann::json& v) {
  constexpr std::uint64_t k_cap = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
  return v.is_number_unsigned() ? static_cast<std::int64_t>(std::min(v.get<std::uint64_t>(), k_cap))
                                : v.get<std::int64_t>();
}

inline double number(const nlohmann::json* v, const std::string& key, double lo, double hi, double fallback) {
  if (!v) return fallback;
  if (!v->is_number()) reject("'" + key + "' must be a number");
  const double x = v->get<double>();
  if (!std::isfinite(x) || x < lo || x > hi)
    reject("'" + key + "' must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return x;
}

inline int integer(const nlohmann::json* v, const std::string& key, int lo, int hi, int fallback) {
  if (!v) return fallback;
  if (!v->is_number_integer()) reject("'" + key + "' must be an integer");
  const std::int64_t x = as_int64(*v);
  if (x < lo || x > hi) reject("'" + key + "' must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return static_cast<int>(x);
}

inline bool boolean(const nlohmann::json* v, const char* key, bool fallback) {
  if (!v) return fallback;
  if (!v->is_boolean()) reject(std::string("'") + key + "' must be a boolean");
  return v->get<bool>();
}

// The non-empty components of a canonical path, as the platform spells them.
inline std::vector<fs::path> parts(const fs::path& p) {
  std::vector<fs::path> out;
  for (const fs::path& part : p)
    if (!part.empty()) out.push_back(part);
  return out;
}

// Whether canonical `path` lies strictly inside an existing allowed root: whole-component comparison of canonical
// forms, so neither case folding nor a shared string prefix ("/out" vs "/outside") can widen a root.
inline bool under_root(const fs::path& path, const std::vector<std::string>& roots) {
  const std::vector<fs::path> target = parts(path);
  for (const std::string& raw_root : roots) {
    std::error_code ec;
    const fs::path canon = fs::canonical(utf8_path(raw_root), ec);
    if (ec || !fs::is_directory(canon, ec)) continue;
    const std::vector<fs::path> root = parts(canon);
    if (target.size() > root.size() && std::equal(root.begin(), root.end(), target.begin())) return true;
  }
  return false;
}

// The file `p` names once every symlink is followed (the missing tail kept lexically). weakly_canonical resolves
// links that exist; a dangling final link is followed to its target, since opening it for write would create that
// target. A dangling link above the final component, or a link loop, is rejected.
inline fs::path resolve(fs::path p, const std::string& name) {
  for (int hop = 0; hop < 40; ++hop) {
    std::error_code ec;
    const fs::path norm = fs::weakly_canonical(p, ec).lexically_normal();
    if (ec) reject(name + ": invalid path");
    fs::path prefix;
    const std::vector<fs::path> comps = parts(norm);
    for (std::size_t i = 0; i < comps.size(); ++i) {
      prefix /= comps[i];
      if (i + 1 < comps.size() && fs::is_symlink(fs::symlink_status(prefix, ec)))
        reject(name + ": dangling symbolic link at " + prefix.string());
    }
    if (!fs::is_symlink(fs::symlink_status(norm, ec))) return norm;
    const fs::path target = fs::read_symlink(norm, ec);
    if (ec) reject(name + ": unreadable symbolic link " + norm.string());
    p = target.is_absolute() ? target : norm.parent_path() / target;
  }
  reject(name + ": too many levels of symbolic links");
}

// One of the extensions; resolved through every symlink; strictly inside a configured allowed root. Path-based
// requests need at least one root: an empty list rejects rather than allowing everything.
inline fs::path confine(const fs::path& p, const std::string& name, std::initializer_list<const char*> exts,
                        const std::vector<std::string>& roots) {
  if (roots.empty())
    reject(name + ": path requests need at least one --songgen-allow-root (or use \"response_format\": \"base64\" "
                  "with codes)");
  const std::string ext = lower(p.extension().string());
  bool known = false;
  std::string list;
  for (const char* e : exts) {
    known = known || ext == e;
    list += (list.empty() ? "" : ", ") + std::string(e);
  }
  if (!known) reject(name + " must end in " + list);
  const fs::path norm = resolve(p, name);
  if (lower(norm.extension().string()) != ext)
    reject(name + " resolves through a symbolic link to another extension");
  if (!under_root(norm, roots)) reject(name + " is outside the allowed roots");
  return norm;
}

// No NUL, UNC, alternate data stream or '..'.
inline fs::path raw_path(const std::string& raw, const std::string& name) {
  if (raw.empty() || raw.find('\0') != std::string::npos) reject(name + " is empty or holds NUL");
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/')))
    reject(name + ": UNC paths are rejected");
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) reject(name + ": ADS/colon paths are rejected");
  const fs::path p = utf8_path(raw);
  for (const auto& part : p)
    if (part == "..") reject(name + ": parent traversal '..' is rejected");
  return p;
}

inline fs::path checked_path(const std::string& raw, const char* key, std::initializer_list<const char*> exts,
                             const std::vector<std::string>& roots) {
  const std::string name = std::string("'") + key + "'";
  return confine(raw_path(raw, name), name, exts, roots);
}

inline std::uint64_t pick_seed(const nlohmann::json* v) {
  if (v) {
    if (v->is_number_unsigned()) return v->get<std::uint64_t>();
    if (!v->is_number_integer()) reject("'seed' must be an integer (-1 = random)");
    if (v->get<std::int64_t>() >= 0) return static_cast<std::uint64_t>(v->get<std::int64_t>());
    if (v->get<std::int64_t>() != -1) reject("'seed' must be >= 0 or -1 (random)");
  }
  std::random_device rd;
  return (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
}

inline std::vector<std::int32_t> codes(const nlohmann::json& v, const char* key, int codebook, int max_frames) {
  if (!v.is_array() || v.empty()) reject(std::string("'") + key + "' must be a non-empty array of integers");
  if (v.size() > static_cast<std::size_t>(max_frames))
    reject(std::string("'") + key + "' holds " + std::to_string(v.size()) + " frames, more than " +
           std::to_string(max_frames) + " (the max duration at 25 Hz)");
  std::vector<std::int32_t> out;
  out.reserve(v.size());
  for (const nlohmann::json& c : v) {
    if (!c.is_number_integer()) reject(std::string("'") + key + "' must hold integers only");
    const std::int64_t x = as_int64(c);
    if (x < 0 || x >= codebook)
      reject(std::string("'") + key + "' code " + std::to_string(x) + " is outside [0, " + std::to_string(codebook) +
             ")");
    out.push_back(static_cast<std::int32_t>(x));
  }
  return out;
}

inline bool is_blank(std::string_view s) {
  for (char c : s)
    if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return false;
  return true;
}

inline const nlohmann::json* field_unique(const nlohmann::json& j, std::initializer_list<const char*> keys,
                                          const char** which = nullptr) {
  const nlohmann::json* hit = nullptr;
  const char* hit_key = nullptr;
  for (const char* key : keys) {
    if (const nlohmann::json* v = field(j, key)) {
      if (hit)
        reject(std::string("send only one of '") + hit_key + "' or '" + key + "', not both");
      hit = v;
      hit_key = key;
    }
  }
  if (which && hit_key) *which = hit_key;
  return hit;
}

inline Mode parse_mode(const nlohmann::json& v, const char* key) {
  if (!v.is_string()) reject(std::string("'") + key + "' must be \"mixed\", \"vocal\", \"bgm\" or \"separate\"");
  const std::string m = lower(v.get<std::string>());
  if (m == "mixed" || m == "mix") return Mode::mixed;
  if (m == "vocal" || m == "vocals") return Mode::vocal;
  if (m == "bgm" || m == "accompaniment" || m == "instrumental") return Mode::bgm;
  if (m == "separate" || m == "stems") return Mode::separate;
  reject(std::string("'") + key + "' must be \"mixed\", \"vocal\", \"bgm\" or \"separate\"");
}

}  // namespace detail

// One /generate body -> a validated request. Every failure throws std::invalid_argument (HTTP 400).
inline Request parse_request(const nlohmann::json& j, const Limits& lim) {
  using detail::field;
  using detail::field_any;
  if (!j.is_object()) reject("request body must be a JSON object");
  Request r;
  const int max_frames = static_cast<int>(std::floor(lim.max_duration_s * k_frame_rate + 1e-9));

  // Prompt-audio conditioning still requires the reference audio encoder / Demucs frontend (not wired yet).
  const char* audio_key = nullptr;
  if (field_any(j, {"prompt_audio", "prompt_audio_path", "auto_prompt", "auto_prompt_type"}, &audio_key))
    reject(std::string("'") + audio_key +
           "' requires the prompt-audio encoder frontend (encode-s12k / Demucs), which is not attached to this server: "
           "send natural-language 'style'/'caption'/'description' + optional 'lyrics', 'conditions_path', or "
           "'vocal_codes' + 'bgm_codes'");

  const char* style_key = "style";
  const nlohmann::json* style = detail::field_unique(
      j, {"style", "caption", "description", "descriptions", "prompt", "text", "style_text", "genre"}, &style_key);
  const char* lyrics_key = "lyrics";
  const nlohmann::json* lyrics = detail::field_unique(j, {"lyrics", "lyric"}, &lyrics_key);
  const nlohmann::json* instrumental = field(j, "instrumental");
  const bool has_text = style != nullptr || lyrics != nullptr || instrumental != nullptr;

  const char* cond_key = "conditions_path";
  const nlohmann::json* cond = field_any(j, {"conditions_path", "conditions", "cond_path"}, &cond_key);
  const nlohmann::json* vocal = field(j, "vocal_codes");
  const nlohmann::json* bgm = field(j, "bgm_codes");
  const bool has_codes = vocal != nullptr || bgm != nullptr;

  const int sources = (has_text ? 1 : 0) + (cond ? 1 : 0) + (has_codes ? 1 : 0);
  if (sources == 0)
    reject("provide natural-language 'style'/'caption'/'description'/'lyrics', 'conditions_path', or 'vocal_codes' + "
           "'bgm_codes'");
  if (sources > 1)
    reject("send only one source: natural-language text ('style'/'lyrics'), 'conditions_path', or 'vocal_codes' + "
           "'bgm_codes'");

  const char* mode_key = "output_mode";
  if (const nlohmann::json* mode = field_any(j, {"output_mode", "output", "mode"}, &mode_key))
    r.mode = detail::parse_mode(*mode, mode_key);

  const char* duration_key = "duration_s";
  const nlohmann::json* duration = field_any(j, {"duration_s", "duration", "seconds"}, &duration_key);
  const char* cfg_key = "cfg_scale";
  const nlohmann::json* cfg = field_any(j, {"cfg_scale", "cfg_coef", "cfg"}, &cfg_key);
  const nlohmann::json* temperature = field(j, "temperature");
  const nlohmann::json* top_k = field(j, "top_k");
  const nlohmann::json* top_p = field(j, "top_p");

  const auto parse_lm_knobs = [&] {
    const double fallback = std::min(k_default_duration_s, lim.max_duration_s);
    const double seconds = detail::number(duration, duration_key, k_min_duration_s, lim.max_duration_s, fallback);
    r.frames = static_cast<int>(std::lround(seconds * k_frame_rate));
    r.cfg = detail::number(cfg, cfg_key, 1.0, k_max_cfg, k_default_cfg);
    if (temperature) r.temperature = detail::number(temperature, "temperature", 0.0, 5.0, 0.0);
    if (top_k) r.top_k = detail::integer(top_k, "top_k", 0, 100000, 0);
    if (top_p) r.top_p = detail::number(top_p, "top_p", 0.0, 1.0, 0.0);
  };

  if (has_text) {
    if (!lim.text_frontend_ready)
      reject(lim.text_frontend_error.empty()
                 ? "natural-language text frontend unavailable: missing Qwen2 tokenizer files (expected vocab.json + "
                   "merges.txt or tokenizer.json)"
                 : lim.text_frontend_error);
    r.source = Source::text;
    if (style) {
      if (!style->is_string()) reject("'" + std::string(style_key) + "' must be a string");
      r.style = style->get<std::string>();
    }
    if (lyrics) {
      if (!lyrics->is_string()) reject("'" + std::string(lyrics_key) + "' must be a string");
      r.lyrics = lyrics->get<std::string>();
    }
    r.instrumental = detail::boolean(instrumental, "instrumental", false);
    if (r.instrumental && !detail::is_blank(r.lyrics))
      reject("'instrumental': true cannot be combined with non-empty '" + std::string(lyrics_key) + "'");
    if (r.mode == Mode::bgm && !detail::is_blank(r.lyrics))
      reject("'" + std::string(mode_key) + "': \"bgm\" cannot be combined with non-empty '" +
             std::string(lyrics_key) + "'");
    if (r.instrumental && r.mode == Mode::vocal)
      reject("'instrumental': true cannot be combined with '" + std::string(mode_key) + "': \"vocal\"");
    if (detail::is_blank(r.style) && detail::is_blank(r.lyrics))
      reject("provide a non-empty 'style'/'caption'/'description' or 'lyrics'");
    parse_lm_knobs();
  } else if (cond) {
    r.source = Source::conditions;
    if (!cond->is_string()) reject("'" + std::string(cond_key) + "' must be a path string");
    r.conditions = detail::checked_path(cond->get<std::string>(), cond_key, {".safetensors"}, lim.allowed_roots);
    parse_lm_knobs();
  } else {
    if (!vocal || !bgm) reject(std::string("'") + (vocal ? "bgm_codes" : "vocal_codes") + "' is required as well");
    r.source = Source::codes;
    r.vocal = detail::codes(*vocal, "vocal_codes", lim.vocal_codebook, max_frames);
    r.bgm = detail::codes(*bgm, "bgm_codes", lim.bgm_codebook, max_frames);
    if (r.vocal.size() != r.bgm.size())
      reject("'vocal_codes' (" + std::to_string(r.vocal.size()) + ") and 'bgm_codes' (" +
             std::to_string(r.bgm.size()) + ") must hold the same number of frames");
    r.frames = static_cast<int>(r.vocal.size());
    // The codes fix the length and the LM does not run: its knobs would be silently ignored.
    if (duration) reject("'" + std::string(duration_key) + "' follows the codes (25 per second); drop it");
    const auto lm_only = [](const nlohmann::json* v, const std::string& key) {
      if (v) reject("'" + key + "' steers the LM, which codes requests skip; use 'flow_cfg_scale' for the decoder");
    };
    lm_only(cfg, cfg_key);
    lm_only(temperature, "temperature");
    lm_only(top_k, "top_k");
    lm_only(top_p, "top_p");
  }

  r.steps = detail::integer(field(j, "steps"), "steps", 1, k_max_steps, k_default_steps);
  const char* flow_key = "flow_cfg_scale";
  r.flow_cfg = detail::number(field_any(j, {"flow_cfg_scale", "guidance_scale", "flow_guidance"}, &flow_key), flow_key,
                              1.0, k_max_cfg, k_default_flow_cfg);
  r.seed = detail::pick_seed(field(j, "seed"));
  r.return_codes = detail::boolean(field(j, "return_codes"), "return_codes", false);

  if (const nlohmann::json* fmt = field(j, "response_format")) {
    if (!fmt->is_string()) reject("'response_format' must be \"file\" or \"base64\"");
    const std::string f = detail::lower(fmt->get<std::string>());
    if (f != "file" && f != "base64" && f != "b64_json") reject("'response_format' must be \"file\" or \"base64\"");
    r.base64 = f != "file";
  }
  r.base64 = detail::boolean(field(j, "return_base64"), "return_base64", r.base64);
  const char* out_key = "output_path";
  if (const nlohmann::json* out = field_any(j, {"output_path", "out", "out_path"}, &out_key)) {
    if (!out->is_string()) reject(std::string("'") + out_key + "' must be a path string");
    const std::string name = std::string("'") + out_key + "'";
    const std::filesystem::path raw = detail::raw_path(out->get<std::string>(), name);
    const std::initializer_list<const char*> k_exts = {".wav", ".flac", ".mp3"};
    // Every destination, both stems included, is confined here, before any GPU work or the first write. The stems
    // derive from the requested name, not from where a symlink at it points.
    r.out = detail::confine(raw, name, k_exts, lim.allowed_roots);
    if (r.mode == Mode::separate) {
      r.out_vocal = detail::confine(stem_path(raw, r.mode, "vocal"), name + " vocal stem", k_exts, lim.allowed_roots);
      r.out_bgm = detail::confine(stem_path(raw, r.mode, "bgm"), name + " bgm stem", k_exts, lim.allowed_roots);
      if (r.out == r.out_vocal || r.out == r.out_bgm || r.out_vocal == r.out_bgm)
        reject(name + ": separate output destinations must resolve to three distinct files");
    }
  }
  if (r.out.empty() && !r.base64) reject("'output_path' (or 'out') is required unless \"response_format\": \"base64\"");
  r.float32_wav = detail::boolean(field(j, "float32_wav"), "float32_wav", false);
  r.mp3_kbps = detail::integer(field(j, "mp3_kbps"), "mp3_kbps", 32, 320, r.mp3_kbps);
  // -1.0 dBFS is a hard ceiling: callers may only ask for a stricter one.
  r.peak_dbfs =
      detail::number(field(j, "peak_dbfs"), "peak_dbfs", k_min_peak_dbfs, k_max_peak_dbfs, k_default_peak_dbfs);
  return r;
}

// ---- outputs ----

// One decoded output: "mixed", "vocal" or "bgm", planar [channels, frames].
struct Stem {
  std::string name;
  std::vector<float> planar;
};

// Where a decoded output goes: the confined stem paths parse_request derived for separate, else `out`.
inline const std::filesystem::path& output_for(const Request& r, const std::string& name) {
  if (r.mode == Mode::separate && name == "vocal") return r.out_vocal;
  if (r.mode == Mode::separate && name == "bgm") return r.out_bgm;
  return r.out;
}

// One linear gain over every stem so the loudest sample sits at the ceiling (never boosts), keeping the separate
// outputs' relative levels. Non-finite samples throw.
inline PeakStats limit_stems(std::vector<Stem>& stems, double ceiling_dbfs) {
  if (stems.empty()) throw std::invalid_argument("limit_stems: no audio");
  std::size_t loud = 0;
  float loud_peak = -1.0f;
  for (std::size_t i = 0; i < stems.size(); ++i) {
    float peak = 0.0f;
    for (const float s : stems[i].planar) {
      if (!std::isfinite(s)) throw std::runtime_error("decoded audio holds a non-finite sample");
      peak = std::max(peak, std::fabs(s));
    }
    if (peak > loud_peak) {
      loud_peak = peak;
      loud = i;
    }
  }
  const PeakStats stats = limit_peak(stems[loud].planar, ceiling_dbfs);
  if (stats.limited) {
    const float gain = static_cast<float>(std::pow(10.0, stats.gain_db / 20.0));
    for (std::size_t i = 0; i < stems.size(); ++i)
      if (i != loud)
        for (float& s : stems[i].planar) s *= gain;
  }
  return stats;
}

// RIFF/WAVE bytes of planar [channels, frames] audio: 16-bit PCM (lround(x * 32767) after a [-1, 1] clamp, as
// audio_codec's writer does) or 32-bit float.
inline std::vector<std::uint8_t> wav_bytes(const std::vector<float>& planar, int channels, int sample_rate,
                                           bool float32) {
  if (channels <= 0 || sample_rate <= 0 || planar.size() % static_cast<std::size_t>(channels) != 0)
    throw std::invalid_argument("wav_bytes needs whole frames of a positive channel count and rate");
  const std::size_t frames = planar.size() / static_cast<std::size_t>(channels);
  const std::uint32_t bytes_per_sample = float32 ? 4 : 2;
  const std::uint64_t data = static_cast<std::uint64_t>(planar.size()) * bytes_per_sample;
  if (data > 0xffffffffull - 36) throw std::invalid_argument("wav_bytes: audio exceeds the 4 GiB RIFF limit");
  std::vector<std::uint8_t> out;
  out.reserve(static_cast<std::size_t>(44 + data));
  auto put = [&](std::uint32_t v, int n) {
    for (int i = 0; i < n; ++i) out.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xffu));
  };
  auto tag = [&](const char* t) { out.insert(out.end(), t, t + 4); };
  tag("RIFF");
  put(static_cast<std::uint32_t>(36 + data), 4);
  tag("WAVE");
  tag("fmt ");
  put(16, 4);
  put(float32 ? 3 : 1, 2);  // WAVE_FORMAT_IEEE_FLOAT / PCM
  put(static_cast<std::uint32_t>(channels), 2);
  put(static_cast<std::uint32_t>(sample_rate), 4);
  put(static_cast<std::uint32_t>(sample_rate) * static_cast<std::uint32_t>(channels) * bytes_per_sample, 4);
  put(static_cast<std::uint32_t>(channels) * bytes_per_sample, 2);
  put(bytes_per_sample * 8, 2);
  tag("data");
  put(static_cast<std::uint32_t>(data), 4);
  for (std::size_t t = 0; t < frames; ++t) {
    for (int ch = 0; ch < channels; ++ch) {
      const float s = planar[static_cast<std::size_t>(ch) * frames + t];
      if (float32) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &s, 4);
        put(bits, 4);
      } else {
        const long q = std::lround(static_cast<double>(std::clamp(s, -1.0f, 1.0f)) * 32767.0);
        put(static_cast<std::uint32_t>(static_cast<std::uint16_t>(static_cast<std::int16_t>(
                std::clamp<long>(q, -32768L, 32767L)))),
            2);
      }
    }
  }
  return out;
}

inline std::string base64(const std::vector<std::uint8_t>& bytes) {
  static constexpr char k_alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  std::size_t i = 0;
  for (; i + 2 < bytes.size(); i += 3) {
    const std::uint32_t v = (static_cast<std::uint32_t>(bytes[i]) << 16) |
                            (static_cast<std::uint32_t>(bytes[i + 1]) << 8) | bytes[i + 2];
    for (int k = 3; k >= 0; --k) out.push_back(k_alphabet[(v >> (6 * k)) & 63u]);
  }
  if (const std::size_t rest = bytes.size() - i; rest > 0) {
    const std::uint32_t v = (static_cast<std::uint32_t>(bytes[i]) << 16) |
                            (rest == 2 ? static_cast<std::uint32_t>(bytes[i + 1]) << 8 : 0u);
    out.push_back(k_alphabet[(v >> 18) & 63u]);
    out.push_back(k_alphabet[(v >> 12) & 63u]);
    out.push_back(rest == 2 ? k_alphabet[(v >> 6) & 63u] : '=');
    out.push_back('=');
  }
  return out;
}

// ---- lifecycle ----

enum class Phase : std::uint8_t { unloaded, loading, ready, busy };

inline const char* phase_name(Phase p) {
  switch (p) {
    case Phase::loading: return "loading";
    case Phase::ready: return "ready";
    case Phase::busy: return "busy";
    case Phase::unloaded: break;
  }
  return "unloaded";
}

struct Song {
  std::vector<Stem> stems;  // mixed | vocal | bgm, or all three for Mode::separate
  int channels = k_channels;
  int sample_rate = k_sample_rate;
  int frames = 0;                        // 25 Hz token frames decoded
  std::string finish;                    // "eos" | "length" (conditions), "codes"
  std::vector<std::int32_t> vocal, bgm;  // the decoded codes (filled when return_codes)
  nlohmann::json metrics = nlohmann::json::object();
};

// The model side of the service. load() and release() must be idempotent; render() runs with the model loaded.
class Backend {
 public:
  virtual ~Backend() = default;
  virtual void load() = 0;
  virtual void release() = 0;
  virtual Song render(const Request& request) = 0;
};

// One render at a time under mu_; health() reads atomics only so it answers during a song. A yield waits for the
// song in flight, frees the GPU and leaves the service unloaded; the next render reloads it.
class Service {
 public:
  using Clock = std::chrono::steady_clock;

  explicit Service(Backend& backend) : backend_(backend), start_(Clock::now()) {}
  Service(const Service&) = delete;
  Service& operator=(const Service&) = delete;

  Phase phase() const { return phase_.load(); }
  bool resident() const {
    const Phase p = phase_.load();
    return p == Phase::ready || p == Phase::busy;
  }

  nlohmann::json health() const {
    std::string yield_reason, error;
    {
      std::lock_guard<std::mutex> lock(note_mu_);
      yield_reason = last_yield_reason_;
      error = last_error_;
    }
    return {{"state", phase_name(phase_.load())},
            {"resident", resident()},
            {"ready", resident()},
            {"busy", phase_.load() == Phase::busy},
            {"uptime_s", std::chrono::duration<double>(Clock::now() - start_).count()},
            {"renders", renders_.load()},
            {"failures", failures_.load()},
            {"loads", loads_.load()},
            {"yields", yields_.load()},
            {"last_yield_reason", yield_reason},
            {"last_error", error}};
  }

  // Loads when unloaded; returns the load time in ms (0 when already resident).
  double load() {
    std::lock_guard<std::mutex> lock(mu_);
    return ensure_loaded();
  }

  // Frees the GPU; returns whether anything was resident.
  bool yield(const std::string& reason) {
    std::lock_guard<std::mutex> lock(mu_);
    const bool was = resident();
    backend_.release();
    phase_.store(Phase::unloaded);
    yields_.fetch_add(1);
    std::lock_guard<std::mutex> note(note_mu_);
    last_yield_reason_ = reason;
    return was;
  }

  struct Result {
    Song song;
    double load_ms = 0.0;
  };

  Result render(const Request& request) {
    std::lock_guard<std::mutex> lock(mu_);
    Result result;
    result.load_ms = ensure_loaded();
    phase_.store(Phase::busy);
    try {
      result.song = backend_.render(request);
    } catch (const std::exception& e) {
      phase_.store(Phase::ready);
      failures_.fetch_add(1);
      note_error(e.what());
      throw;
    }
    phase_.store(Phase::ready);
    renders_.fetch_add(1);
    return result;
  }

 private:
  double ensure_loaded() {
    if (resident()) return 0.0;
    const auto t0 = Clock::now();
    phase_.store(Phase::loading);
    try {
      backend_.load();
    } catch (const std::exception& e) {
      backend_.release();
      phase_.store(Phase::unloaded);
      failures_.fetch_add(1);
      note_error(e.what());
      throw;
    }
    phase_.store(Phase::ready);
    loads_.fetch_add(1);
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  }

  void note_error(const std::string& what) {
    std::lock_guard<std::mutex> note(note_mu_);
    last_error_ = what;
  }

  Backend& backend_;
  const Clock::time_point start_;
  std::mutex mu_;
  std::atomic<Phase> phase_{Phase::unloaded};
  std::atomic<std::uint64_t> renders_{0}, failures_{0}, loads_{0}, yields_{0};
  mutable std::mutex note_mu_;
  std::string last_yield_reason_, last_error_;
};

}  // namespace h3::cli::sg
