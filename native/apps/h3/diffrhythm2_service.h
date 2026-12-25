// DiffRhythm 2 service core with no CUDA in it: the /generate request contract, the WAV / base64 reply encoders and the
// resident -> yielded -> lazily reloaded lifecycle over an abstract backend, so the HTTP surface is testable on a CPU.
// The GPU backend (DiT + BigVGAN) lives in diffrhythm2_serve.cpp.
#pragma once

#include "h3/diffrhythm2_text_encoder.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <cwctype>
#endif

namespace h3::cli::dr2 {

constexpr int k_port = 18710;
constexpr const char* k_model = "diffrhythm2";
constexpr int k_frame_rate = 5;  // latent frames per second: inference() passes int(duration * 5)
constexpr int k_default_steps = 16;
constexpr double k_default_cfg = 2.0;
constexpr double k_default_duration_s = 210.0;  // inference.py --max-secs; sampling stops early at the song's end
constexpr int k_min_steps = 2;                  // linspace(0, 1, steps) needs two points for one Euler step
constexpr int k_max_steps = 200;
constexpr double k_max_cfg = 20.0;
constexpr double k_min_peak_dbfs = -24.0;
constexpr double k_max_peak_dbfs = -1.0;  // the served ceiling: a caller may ask for more headroom, never less
constexpr double k_default_peak_dbfs = -1.0;
constexpr double k_max_supported_duration_s = 600.0;  // 3000 latent frames: far inside int and the DiT's frame cap
constexpr std::size_t k_max_style_bytes = 8192;
constexpr std::size_t k_max_lyrics_bytes = 65536;

enum class CondSource : std::uint8_t { arrays, cond_path, text };

inline const char* cond_source_name(CondSource s) {
  switch (s) {
    case CondSource::cond_path: return "cond_path";
    case CondSource::text: return "text";
    case CondSource::arrays: break;
  }
  return "arrays";
}

// What the loaded checkpoint and the server flags allow; the backend fills it from config.json at startup.
struct Limits {
  int style_dim = 512;      // DitConfig::cond_dim
  int max_token_id = 1000;  // DitConfig::text_num_embeds (ids index a table of text_num_embeds + 1 rows)
  int max_tokens = 8192;
  int min_frames = 20;  // one vocoder chunk
  double max_duration_s = 600.0;
  std::vector<std::string> allowed_roots;  // output and cond paths must sit under one of these when non-empty
  bool text_encoder_ready = false;         // true only when <model_dir>/text_encoder/ validated cleanly
  std::string text_encoder_error;          // fail-closed message naming HF repos + converter command
  bool lyric_g2p_ready = false;            // true only when lyric_vocab.json + lyric_lexicon.json validated
  std::string lyric_g2p_error;
};

struct Request {
  CondSource source = CondSource::arrays;
  std::vector<std::int32_t> token_ids;  // g2p phone id + 1; structure tags 500..512
  std::vector<float> style;             // MuQ-MuLan embedding [style_dim]
  std::filesystem::path cond_path;      // safetensors with text_ids + style, instead of the two arrays
  std::string style_text;               // natural-language style / caption / description
  std::string lyrics;                   // optional natural-language lyrics (empty when instrumental)
  bool instrumental = false;
  int max_frames = 0;
  int steps = k_default_steps;
  double cfg = k_default_cfg;
  std::uint64_t seed = 0;
  bool batched_cfg = true;
  bool fake_stereo = true;
  std::filesystem::path out;  // empty: base64 only
  bool base64 = false;
  bool float32_wav = false;
  int mp3_kbps = 320;
  double peak_dbfs = k_default_peak_dbfs;
};

[[noreturn]] inline void reject(const std::string& why) { throw std::invalid_argument("diffrhythm2: " + why); }

// The configured duration cap, checked at startup so int(max_duration_s * k_frame_rate) can never overflow.
inline void check_max_duration(double seconds) {
  if (!std::isfinite(seconds) || seconds <= 0.0 || seconds > k_max_supported_duration_s)
    throw std::runtime_error("diffrhythm2: max duration must be in (0, " + std::to_string(k_max_supported_duration_s) +
                             "] s, got " + std::to_string(seconds));
}

// The DiT's latent width must be what the vocoder reads, or decode indexes past the latent buffer.
inline void check_channels(int dit_mel_dim, int vocoder_in_channels) {
  if (dit_mel_dim <= 0 || dit_mel_dim != vocoder_in_channels)
    throw std::runtime_error("diffrhythm2: DiT mel_dim " + std::to_string(dit_mel_dim) + " does not match vocoder " +
                             "in_channels " + std::to_string(vocoder_in_channels));
}

// The sampler's frame-major [frames, channels] latent cut to the request's frame budget (the DiT samples whole blocks,
// so it can run past max_frames); returns the frame count left.
inline int fit_latent(std::vector<float>& latent, int channels, int max_frames) {
  if (channels <= 0 || max_frames <= 0) throw std::runtime_error("diffrhythm2: fit_latent needs positive sizes");
  const std::size_t width = static_cast<std::size_t>(channels);
  if (latent.size() % width != 0) throw std::runtime_error("diffrhythm2: the latent is not a whole number of frames");
  const std::size_t frames = std::min(latent.size() / width, static_cast<std::size_t>(max_frames));
  latent.resize(frames * width);
  return static_cast<int>(frames);
}

// The vocoder handoff: decode reads exactly frames * in_channels floats.
inline void check_handoff(const std::vector<float>& latent, int frames, int vocoder_in_channels) {
  if (frames <= 0 || vocoder_in_channels <= 0 ||
      latent.size() != static_cast<std::size_t>(frames) * static_cast<std::size_t>(vocoder_in_channels))
    throw std::runtime_error("diffrhythm2: latent holds " + std::to_string(latent.size()) + " floats, not " +
                             std::to_string(frames) + " frames x " + std::to_string(vocoder_in_channels) + " channels");
}

// Final conditioning invariant right before DiT prepare(): validates text_ids range/count and style shape/finiteness.
inline void check_conditioning(const std::vector<std::int32_t>& ids, const std::vector<float>& style,
                               const Limits& lim, bool require_nonzero_style = false) {
  if (ids.size() > static_cast<std::size_t>(lim.max_tokens))
    throw std::runtime_error("diffrhythm2: conditioning text_ids holds " + std::to_string(ids.size()) +
                             " tokens, exceeding max " + std::to_string(lim.max_tokens));
  for (const std::int32_t id : ids)
    if (id < 0 || id > lim.max_token_id)
      throw std::runtime_error("diffrhythm2: conditioning token id " + std::to_string(id) + " outside [0, " +
                               std::to_string(lim.max_token_id) + "]");
  if (style.size() != static_cast<std::size_t>(lim.style_dim))
    throw std::runtime_error("diffrhythm2: conditioning style holds " + std::to_string(style.size()) +
                             " floats, expected " + std::to_string(lim.style_dim));
  double norm_sq = 0.0;
  for (const float v : style) {
    if (!std::isfinite(v)) throw std::runtime_error("diffrhythm2: conditioning style holds a non-finite value");
    norm_sq += double(v) * double(v);
  }
  if (require_nonzero_style && !(norm_sq > 1e-12))
    throw std::runtime_error("diffrhythm2: text encoder produced a zero-norm style vector");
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
  constexpr std::uint64_t k_cap = std::uint64_t(std::numeric_limits<std::int64_t>::max());
  return v.is_number_unsigned() ? std::int64_t(std::min(v.get<std::uint64_t>(), k_cap)) : v.get<std::int64_t>();
}

inline double number(const nlohmann::json* v, const char* key, double lo, double hi, double fallback) {
  if (!v) return fallback;
  if (!v->is_number()) reject(std::string("'") + key + "' must be a number");
  const double x = v->get<double>();
  if (!std::isfinite(x) || x < lo || x > hi)
    reject(std::string("'") + key + "' must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return x;
}

inline int integer(const nlohmann::json* v, const char* key, int lo, int hi, int fallback) {
  if (!v) return fallback;
  if (!v->is_number_integer()) reject(std::string("'") + key + "' must be an integer");
  const std::int64_t x = as_int64(*v);
  if (x < lo || x > hi)
    reject(std::string("'") + key + "' must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return int(x);
}

inline bool boolean(const nlohmann::json* v, const char* key, bool fallback) {
  if (!v) return fallback;
  if (!v->is_boolean()) reject(std::string("'") + key + "' must be a boolean");
  return v->get<bool>();
}

// One canonical path's components, without the empty name a trailing separator leaves.
inline std::vector<fs::path> parts(const fs::path& p) {
  std::vector<fs::path> out;
  for (const fs::path& part : p)
    if (!part.empty()) out.push_back(part);
  return out;
}

// Exact native comparison of canonical names: both sides come from the filesystem itself (canonical resolves the
// on-disk spelling), so a per-directory case-sensitive NTFS folder cannot alias a sibling. Only a Windows drive letter
// is folded, since it carries no case on disk.
inline bool same_part(const fs::path& a, const fs::path& b, bool drive) {
#ifdef _WIN32
  if (drive) {
    std::wstring x = a.native(), y = b.native();
    for (wchar_t& c : x) c = wchar_t(std::towlower(c));
    for (wchar_t& c : y) c = wchar_t(std::towlower(c));
    return x == y;
  }
#else
  (void)drive;
#endif
  return a.native() == b.native();
}

// Whether canonical `p` names something strictly below canonical `root`, compared component by component with the
// platform's own separators (a POSIX name may hold a literal backslash).
inline bool inside(const fs::path& p, const fs::path& root) {
  const std::vector<fs::path> a = parts(p), r = parts(root);
  if (a.size() <= r.size()) return false;
  for (std::size_t i = 0; i < r.size(); ++i)
    if (!same_part(a[i], r[i], i == 0 && root.has_root_name())) return false;
  return true;
}

// weakly_canonical resolves every existing component, so a link or reparse point still present in its result is
// dangling: the WAV writer (or create_directories) would follow it wherever it points. Rejects it, and special files.
inline void no_links(const fs::path& norm, const std::string& name) {
  fs::path prefix;
  for (const fs::path& part : norm) {
    prefix /= part;
    std::error_code ec;
    const fs::file_type type = fs::symlink_status(prefix, ec).type();
    if (type == fs::file_type::not_found) return;  // nothing exists below a missing component
    if (type != fs::file_type::directory && type != fs::file_type::regular)
      reject(name + ": " + prefix.string() + " is a link, reparse point or special file");
  }
}

// `p` resolved and, when roots are given, confined under one of them with no dangling link on the way. Parsing runs it
// on the request and the backend runs it again right before each open.
inline fs::path confine(const fs::path& p, const std::string& name, const std::vector<std::string>& roots) {
  std::error_code ec;
  const fs::path norm = fs::weakly_canonical(p, ec).lexically_normal();
  if (ec) reject(name + ": invalid path " + p.string());
  if (roots.empty()) return norm;
  no_links(norm, name);
  for (const std::string& raw_root : roots) {
    const fs::path root = fs::canonical(utf8_path(raw_root), ec);
    if (!ec && inside(norm, root)) return norm;
  }
  reject(name + " is outside the allowed roots");
}

// No NUL, UNC, alternate data stream or '..'; one of the extensions; under an allowed root when roots are given.
inline fs::path checked_path(const std::string& raw, const char* key, std::initializer_list<const char*> exts,
                             const std::vector<std::string>& roots) {
  const std::string name = std::string("'") + key + "'";
  if (raw.empty() || raw.find('\0') != std::string::npos) reject(name + " is empty or holds NUL");
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/')))
    reject(name + ": UNC paths are rejected");
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) reject(name + ": ADS/colon paths are rejected");
  const fs::path p = utf8_path(raw);
  for (const auto& part : p)
    if (part == "..") reject(name + ": parent traversal '..' is rejected");
  const fs::path norm = confine(p, name, roots);
  const std::string ext = lower(norm.extension().string());
  bool known = false;
  std::string list;
  for (const char* e : exts) {
    known = known || ext == e;
    list += (list.empty() ? "" : ", ") + std::string(e);
  }
  if (!known) reject(name + " must end in " + list);
  return norm;
}

// ---- conditioning file ----

inline float f16_value(std::uint16_t h) {
  const bool negative = (h & 0x8000u) != 0;
  const std::uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
  float x = 0.0f;
  if (exp == 0x1fu) x = mant ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
  else if (exp == 0) x = std::ldexp(float(mant), -24);
  else x = std::ldexp(float(mant | 0x400u), int(exp) - 25);
  return negative ? -x : x;
}

inline float bf16_value(std::uint16_t h) {
  const std::uint32_t bits = std::uint32_t(h) << 16;
  float x = 0.0f;
  std::memcpy(&x, &bits, 4);
  return x;
}

struct CondTensor {
  std::string dtype;
  std::size_t elem = 0, count = 0;
  const char* data = nullptr;
};

// One header entry checked before anything is allocated: an allowed dtype, a shape of at most max_count elements and
// data_offsets spanning exactly count * elem bytes inside the data section.
inline CondTensor cond_tensor(const nlohmann::json& header, const std::string& key,
                              std::initializer_list<std::pair<const char*, std::size_t>> dtypes, std::size_t max_count,
                              const char* data, std::size_t data_bytes) {
  const std::string name = "'cond_path' " + key;
  const auto it = header.find(key);
  if (it == header.end() || !it->is_object()) reject("'cond_path' must hold 'text_ids' and 'style' tensors");
  const auto dt = it->find("dtype"), shape = it->find("shape"), offsets = it->find("data_offsets");
  if (dt == it->end() || !dt->is_string() || shape == it->end() || !shape->is_array() || offsets == it->end() ||
      !offsets->is_array() || offsets->size() != 2)
    reject(name + " has a malformed header entry");
  CondTensor t;
  t.dtype = dt->get<std::string>();
  std::string allowed;
  for (const auto& [dtype, size] : dtypes) {
    if (t.dtype == dtype) t.elem = size;
    allowed += (allowed.empty() ? "" : "/") + std::string(dtype);
  }
  if (t.elem == 0) reject(name + " must be " + allowed + ", not " + t.dtype);
  t.count = 1;
  for (const nlohmann::json& d : *shape) {
    if (!d.is_number_unsigned()) reject(name + " has a negative or non-integer dimension");
    const std::uint64_t n = d.get<std::uint64_t>();
    if (n != 0 && t.count > max_count / n) reject(name + " holds more than " + std::to_string(max_count) + " elements");
    t.count *= static_cast<std::size_t>(n);
  }
  const nlohmann::json& b = (*offsets)[0];
  const nlohmann::json& e = (*offsets)[1];
  if (!b.is_number_unsigned() || !e.is_number_unsigned()) reject(name + " has malformed data_offsets");
  const std::uint64_t begin = b.get<std::uint64_t>(), end = e.get<std::uint64_t>();
  if (begin > end || end > data_bytes || end - begin != std::uint64_t(t.count) * t.elem)
    reject(name + " data_offsets do not match its shape and dtype");
  t.data = data + begin;
  return t;
}

}  // namespace detail

constexpr std::uintmax_t k_max_cond_bytes = 64ull * 1024 * 1024;
constexpr std::uint64_t k_max_cond_header_bytes = 1ull << 20;

// text_ids (I32 / I64) and style (F32 / F16 / BF16) from a conditioning safetensors, checked like the JSON arrays.
// The file is size-capped before it is read, read once through one handle, and every tensor's dtype, element count and
// byte span is checked before anything is allocated; elements are copied out byte-wise, so no offset alignment is
// assumed.
inline void read_cond(const std::filesystem::path& path, const Limits& lim, std::vector<std::int32_t>& ids,
                      std::vector<float>& style) {
  const std::string name = "'cond_path' " + path.string();
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) reject(name + " is not a regular file");
  const std::uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec) reject(name + " cannot be sized");
  if (size > k_max_cond_bytes) reject(name + " is larger than the 64 MiB conditioning cap");
  if (size < 8) reject(name + " is not a safetensors file");
  std::ifstream in(path, std::ios::binary);
  if (!in) reject(name + " cannot be opened");
  std::vector<char> bytes(static_cast<std::size_t>(size));
  in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  if (in.gcount() != static_cast<std::streamsize>(bytes.size()) ||
      in.peek() != std::ifstream::traits_type::eof())
    reject(name + " changed size while it was read");

  std::uint64_t header_bytes = 0;
  std::memcpy(&header_bytes, bytes.data(), 8);
  if (header_bytes > k_max_cond_header_bytes || header_bytes > bytes.size() - 8)
    reject(name + " has a header past the file or the 1 MiB header cap");
  const char* header_begin = bytes.data() + 8;
  const char* data = header_begin + header_bytes;
  const nlohmann::json header = nlohmann::json::parse(header_begin, data, nullptr, false);
  if (header.is_discarded() || !header.is_object()) reject(name + " has an unreadable safetensors header");
  const std::size_t data_bytes = bytes.size() - 8 - static_cast<std::size_t>(header_bytes);

  const detail::CondTensor t = detail::cond_tensor(header, "text_ids", {{"I32", 4}, {"I64", 8}},
                                                   static_cast<std::size_t>(lim.max_tokens), data, data_bytes);
  const detail::CondTensor s = detail::cond_tensor(header, "style", {{"F32", 4}, {"F16", 2}, {"BF16", 2}},
                                                   static_cast<std::size_t>(lim.style_dim), data, data_bytes);
  if (s.count != static_cast<std::size_t>(lim.style_dim))
    reject("'cond_path' style must hold " + std::to_string(lim.style_dim) + " floats");

  ids.assign(t.count, 0);
  for (std::size_t i = 0; i < t.count; ++i) {
    std::int64_t id = 0;
    if (t.elem == 4) {
      std::int32_t x = 0;
      std::memcpy(&x, t.data + i * 4, 4);
      id = x;
    } else {
      std::memcpy(&id, t.data + i * 8, 8);
    }
    if (id < 0 || id > lim.max_token_id)
      reject("'cond_path' text_ids value " + std::to_string(id) + " is out of range");
    ids[i] = std::int32_t(id);
  }
  style.assign(s.count, 0.0f);
  for (std::size_t i = 0; i < s.count; ++i) {
    if (s.elem == 4) {
      std::memcpy(&style[i], s.data + i * 4, 4);
    } else {
      std::uint16_t bits = 0;
      std::memcpy(&bits, s.data + i * 2, 2);
      style[i] = s.dtype == "F16" ? detail::f16_value(bits) : detail::bf16_value(bits);
    }
    if (!std::isfinite(style[i])) reject("'cond_path' style holds a non-finite value");
  }
}

namespace detail {

inline std::uint64_t pick_seed(const nlohmann::json* v) {
  if (v) {
    if (v->is_number_unsigned()) return v->get<std::uint64_t>();
    if (!v->is_number_integer()) reject("'seed' must be an integer (-1 = random)");
    if (v->get<std::int64_t>() >= 0) return std::uint64_t(v->get<std::int64_t>());
    if (v->get<std::int64_t>() != -1) reject("'seed' must be >= 0 or -1 (random)");
  }
  std::random_device rd;
  return (std::uint64_t(rd()) << 32) ^ std::uint64_t(rd());
}

}  // namespace detail

// One /generate body -> a validated request. Every failure throws std::invalid_argument (HTTP 400).
inline Request parse_request(const nlohmann::json& j, const Limits& lim) {
  using detail::field;
  using detail::field_any;
  check_max_duration(lim.max_duration_s);
  if (!j.is_object()) reject("request body must be a JSON object");
  Request r;

  if (field_any(j, {"style_audio", "style_audio_path"}))
    reject("audio style reference ('style_audio'/'style_audio_path') is not supported on this server; send natural-language "
           "'style'/'caption'/'description', or precomputed 'cond_path' / 'token_ids'+'style_emb'");

  const nlohmann::json* tokens = field(j, "token_ids");
  const nlohmann::json* style_emb = field_any(j, {"style_emb", "style_embedding"});
  const nlohmann::json* cond = field(j, "cond_path");

  const nlohmann::json* style_text = nullptr;
  const char* style_key = nullptr;
  for (const char* key : {"style", "caption", "description", "style_text", "style_prompt", "prompt"}) {
    if (const nlohmann::json* v = field(j, key)) {
      if (style_text)
        reject(std::string("send only one style description field (got both '") + style_key + "' and '" + key + "')");
      style_text = v;
      style_key = key;
    }
  }
  const nlohmann::json* lyrics_a = field(j, "lyrics");
  const nlohmann::json* lyrics_b = field(j, "lyric");
  if (lyrics_a && lyrics_b) reject("send 'lyrics' or 'lyric', not both");
  const nlohmann::json* lyrics_field = lyrics_a ? lyrics_a : lyrics_b;
  const char* lyrics_key = lyrics_a ? "lyrics" : "lyric";
  const nlohmann::json* inst_field = field(j, "instrumental");
  const bool has_nl = style_text != nullptr || lyrics_field != nullptr || inst_field != nullptr;

  if (cond && (tokens || style_emb)) reject("'cond_path' replaces 'token_ids' + 'style_emb'; send one or the other");
  if (has_nl && (cond || tokens || style_emb))
    reject("natural-language fields ('style'/'caption'/'description'/'lyrics'/'instrumental') cannot be combined with "
           "'cond_path' or 'token_ids' + 'style_emb'");

  if (has_nl) {
    r.source = CondSource::text;
    if (!style_text)
      reject("'style' (or 'caption' / 'description') is required for natural-language generation");
    if (!style_text->is_string()) {
      if (std::string(style_key) == "style")
        reject("'style' must be a natural-language string (use 'style_emb' for a raw float vector)");
      reject(std::string("'") + style_key + "' must be a string");
    }
    r.style_text = style_text->get<std::string>();
    const auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f'; };
    const auto trim_empty = [&](const std::string& s) {
      return std::all_of(s.begin(), s.end(), [&](char c) { return is_ws(static_cast<unsigned char>(c)); });
    };
    if (trim_empty(r.style_text))
      reject(std::string("'") + style_key + "' must be a non-empty natural-language string");
    if (r.style_text.size() > k_max_style_bytes)
      reject(std::string("'") + style_key + "' exceeds the " + std::to_string(k_max_style_bytes) + "-byte limit");

    r.instrumental = detail::boolean(inst_field, "instrumental", false);
    if (lyrics_field) {
      if (!lyrics_field->is_string()) reject(std::string("'") + lyrics_key + "' must be a string");
      r.lyrics = lyrics_field->get<std::string>();
      if (r.lyrics.size() > k_max_lyrics_bytes)
        reject(std::string("'") + lyrics_key + "' exceeds the " + std::to_string(k_max_lyrics_bytes) + "-byte limit");
    }
    if (r.instrumental && !trim_empty(r.lyrics))
      reject("'lyrics' must be empty or omitted when 'instrumental' is true");

    // Fail closed when the real text encoder (or lyric G2P tables for sung lyrics) is not installed.
    if (!lim.text_encoder_ready)
      reject(lim.text_encoder_error.empty()
                 ? h3::diffrhythm2::missing_text_encoder_error({}, "text_encoder weights not configured")
                 : lim.text_encoder_error);
    if (!r.instrumental && !trim_empty(r.lyrics) && h3::diffrhythm2::lyrics_need_g2p(r.lyrics) && !lim.lyric_g2p_ready)
      reject(lim.lyric_g2p_error.empty()
                 ? h3::diffrhythm2::missing_lyric_g2p_error({}, "lyric G2P tables not configured")
                 : lim.lyric_g2p_error);
  } else if (cond) {
    r.source = CondSource::cond_path;
    if (!cond->is_string()) reject("'cond_path' must be a path string");
    r.cond_path = detail::checked_path(cond->get<std::string>(), "cond_path", {".safetensors"}, lim.allowed_roots);
  } else if (!tokens && !style_emb) {
    reject("'style' (or 'caption' / 'description'), 'cond_path', or 'token_ids' + 'style_emb' is required");
  } else if (!tokens || !style_emb) {
    reject(std::string("'") + (tokens ? "style_emb" : "token_ids") + "' is required (or 'cond_path')");
  } else {
    r.source = CondSource::arrays;
    if (!tokens->is_array()) reject("'token_ids' must be an array of integers");
    if (tokens->size() > std::size_t(lim.max_tokens))
      reject("'token_ids' holds " + std::to_string(tokens->size()) + " ids, more than " +
             std::to_string(lim.max_tokens));
    r.token_ids.reserve(tokens->size());
    for (const nlohmann::json& id : *tokens) {
      if (!id.is_number_integer()) reject("'token_ids' must hold integers only");
      const std::int64_t v = detail::as_int64(id);
      if (v < 0 || v > lim.max_token_id)
        reject("'token_ids' value " + std::to_string(v) + " is outside [0, " + std::to_string(lim.max_token_id) + "]");
      r.token_ids.push_back(std::int32_t(v));
    }
    if (!style_emb->is_array() || style_emb->size() != std::size_t(lim.style_dim))
      reject("'style_emb' must be an array of " + std::to_string(lim.style_dim) + " numbers");
    r.style.reserve(style_emb->size());
    for (const nlohmann::json& x : *style_emb) {
      if (!x.is_number()) reject("'style_emb' must hold finite numbers only");
      const double v = x.get<double>();
      if (!std::isfinite(v) || std::abs(v) > double(std::numeric_limits<float>::max()))
        reject("'style_emb' must hold finite FP32 numbers only");
      const float f = static_cast<float>(v);
      if (!std::isfinite(f)) reject("'style_emb' must hold finite FP32 numbers only");
      r.style.push_back(f);
    }
  }

  const char* duration_key = "duration_s";
  const nlohmann::json* duration = field_any(j, {"duration_s", "duration", "max_secs"}, &duration_key);
  const nlohmann::json* frames = field(j, "max_frames");
  const int frame_cap = int(lim.max_duration_s * k_frame_rate);
  if (duration && frames) reject("send '" + std::string(duration_key) + "' or 'max_frames', not both");
  if (frames) {
    r.max_frames = detail::integer(frames, "max_frames", lim.min_frames, frame_cap, 0);
  } else {
    const double fallback = std::min(k_default_duration_s, lim.max_duration_s);
    const double seconds = detail::number(duration, duration_key, 0.0, lim.max_duration_s, fallback);
    r.max_frames = int(seconds * k_frame_rate);
    if (r.max_frames < lim.min_frames)
      reject("'" + std::string(duration_key) + "' must be at least " +
             std::to_string(double(lim.min_frames) / k_frame_rate) + " s (one vocoder chunk)");
  }

  r.steps = detail::integer(field(j, "steps"), "steps", k_min_steps, k_max_steps, k_default_steps);
  const char* cfg_key = "cfg_scale";
  r.cfg = detail::number(field_any(j, {"cfg_scale", "cfg_strength", "cfg"}, &cfg_key), cfg_key, 0.0, k_max_cfg,
                         k_default_cfg);
  r.seed = detail::pick_seed(field(j, "seed"));
  r.batched_cfg = detail::boolean(field(j, "batched_cfg"), "batched_cfg", true);
  r.fake_stereo = detail::boolean(field(j, "fake_stereo"), "fake_stereo", true);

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
    r.out = detail::checked_path(out->get<std::string>(), out_key, {".wav", ".flac", ".mp3"}, lim.allowed_roots);
  }
  if (r.out.empty() && !r.base64) reject("'output_path' (or 'out') is required unless \"response_format\": \"base64\"");
  r.float32_wav = detail::boolean(field(j, "float32_wav"), "float32_wav", false);
  r.mp3_kbps = detail::integer(field(j, "mp3_kbps"), "mp3_kbps", 32, 320, r.mp3_kbps);
  r.peak_dbfs = detail::number(field(j, "peak_dbfs"), "peak_dbfs", k_min_peak_dbfs, k_max_peak_dbfs,
                               k_default_peak_dbfs);
  return r;
}

// ---- reply encoders ----

// RIFF/WAVE bytes of interleaved samples: 16-bit PCM (lround(x * 32767) after a [-1, 1] clamp, as audio_codec's
// writer does) or 32-bit float.
inline std::vector<std::uint8_t> wav_bytes(const std::vector<float>& interleaved, int channels, int sample_rate,
                                           bool float32) {
  if (channels <= 0 || sample_rate <= 0 || interleaved.size() % std::size_t(channels) != 0)
    throw std::invalid_argument("wav_bytes needs whole frames of a positive channel count and rate");
  const std::uint32_t bytes_per_sample = float32 ? 4 : 2;
  const std::uint64_t data = std::uint64_t(interleaved.size()) * bytes_per_sample;
  if (data > 0xffffffffull - 36) throw std::invalid_argument("wav_bytes: audio exceeds the 4 GiB RIFF limit");
  std::vector<std::uint8_t> out;
  out.reserve(std::size_t(44 + data));
  auto put = [&](std::uint32_t v, int n) {
    for (int i = 0; i < n; ++i) out.push_back(std::uint8_t((v >> (8 * i)) & 0xffu));
  };
  auto tag = [&](const char* t) { out.insert(out.end(), t, t + 4); };
  tag("RIFF");
  put(std::uint32_t(36 + data), 4);
  tag("WAVE");
  tag("fmt ");
  put(16, 4);
  put(float32 ? 3 : 1, 2);  // WAVE_FORMAT_IEEE_FLOAT / PCM
  put(std::uint32_t(channels), 2);
  put(std::uint32_t(sample_rate), 4);
  put(std::uint32_t(sample_rate) * std::uint32_t(channels) * bytes_per_sample, 4);
  put(std::uint32_t(channels) * bytes_per_sample, 2);
  put(bytes_per_sample * 8, 2);
  tag("data");
  put(std::uint32_t(data), 4);
  for (const float s : interleaved) {
    if (float32) {
      std::uint32_t bits = 0;
      std::memcpy(&bits, &s, 4);
      put(bits, 4);
    } else {
      const long q = std::lround(double(std::clamp(s, -1.0f, 1.0f)) * 32767.0);
      put(std::uint32_t(std::uint16_t(std::int16_t(std::clamp<long>(q, -32768L, 32767L)))), 2);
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
    const std::uint32_t v = (std::uint32_t(bytes[i]) << 16) | (std::uint32_t(bytes[i + 1]) << 8) | bytes[i + 2];
    for (int k = 3; k >= 0; --k) out.push_back(k_alphabet[(v >> (6 * k)) & 63u]);
  }
  if (const std::size_t rest = bytes.size() - i; rest > 0) {
    const std::uint32_t v = (std::uint32_t(bytes[i]) << 16) | (rest == 2 ? std::uint32_t(bytes[i + 1]) << 8 : 0u);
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

struct Clip {
  std::vector<float> interleaved;
  int channels = 2;
  int sample_rate = 48000;
  nlohmann::json metrics = nlohmann::json::object();
};

inline nlohmann::json frontend_json(const Limits& lim) {
  return {{"token_ids", true},
          {"style_emb", true},
          {"cond_path", true},
          {"style", lim.text_encoder_ready},
          {"caption", lim.text_encoder_ready},
          {"description", lim.text_encoder_ready},
          {"style_text", lim.text_encoder_ready},
          {"instrumental", lim.text_encoder_ready},
          {"lyrics_structure_tags", lim.text_encoder_ready},
          {"lyrics", lim.text_encoder_ready && lim.lyric_g2p_ready},
          {"style_audio", false},
          {"text_encoder_ready", lim.text_encoder_ready},
          {"text_encoder_error", lim.text_encoder_error},
          {"lyric_g2p_ready", lim.lyric_g2p_ready},
          {"lyric_g2p_error", lim.lyric_g2p_error}};
}

// Isolates native TextEncoder readiness and loading from DiT/vocoder so corrupt text assets never break startup or
// precomputed cond_path/array requests, and natural-language requests always fail closed with std::invalid_argument (400).
class TextFrontend {
 public:
  void probe(std::filesystem::path dir, int expected_cond_dim) {
    const h3::diffrhythm2::TextFrontendStatus tf = h3::diffrhythm2::probe_text_encoder(dir, expected_cond_dim);
    std::lock_guard<std::mutex> lock(mu_);
    dir_ = std::move(dir);
    ready_ = tf.ready;
    error_ = tf.error;
    lyric_g2p_ready_ = tf.lyric_g2p_ready;
    lyric_g2p_error_ = tf.lyric_g2p_error;
  }

  bool try_load_isolated(int expected_cond_dim, std::string* failure_detail = nullptr) {
    std::filesystem::path dir;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (!ready_) return false;
      dir = dir_;
    }
    if (encoder_.loaded()) return true;
    try {
      encoder_.load(dir, expected_cond_dim);
      weights_bytes_.store(encoder_.weights_bytes());
      return true;
    } catch (const std::exception& e) {
      encoder_.release();
      weights_bytes_.store(0);
      if (failure_detail) *failure_detail = e.what();
      std::lock_guard<std::mutex> lock(mu_);
      ready_ = false;
      error_ = h3::diffrhythm2::missing_text_encoder_error(dir_, e.what());
      lyric_g2p_ready_ = false;
      lyric_g2p_error_ = h3::diffrhythm2::missing_lyric_g2p_error(dir_, "text_encoder failed to load");
      return false;
    }
  }

  void release() {
    encoder_.release();
    weights_bytes_.store(0);
  }

  void encode(const Request& r, const Limits& lim, std::vector<std::int32_t>& ids, std::vector<float>& style) const {
    if (!encoder_.loaded()) {
      std::string err;
      {
        std::lock_guard<std::mutex> lock(mu_);
        err = error_.empty() ? h3::diffrhythm2::missing_text_encoder_error(dir_, "not loaded") : error_;
      }
      reject(err);
    }
    style = encoder_.encode_style(r.style_text);
    ids = encoder_.encode_lyrics(r.lyrics, r.instrumental, lim.max_token_id, lim.max_tokens);
  }

  void apply_to(Limits& lim) const {
    std::lock_guard<std::mutex> lock(mu_);
    lim.text_encoder_ready = ready_;
    lim.text_encoder_error = error_;
    lim.lyric_g2p_ready = lyric_g2p_ready_;
    lim.lyric_g2p_error = lyric_g2p_error_;
  }

  bool loaded() const noexcept { return encoder_.loaded(); }
  bool lyric_g2p_loaded() const noexcept { return encoder_.lyric_g2p_loaded(); }
  std::size_t weights_bytes() const noexcept { return weights_bytes_.load(); }
  const std::filesystem::path& dir() const noexcept { return dir_; }

 private:
  mutable std::mutex mu_;
  std::filesystem::path dir_;
  bool ready_ = false;
  std::string error_;
  bool lyric_g2p_ready_ = false;
  std::string lyric_g2p_error_;
  h3::diffrhythm2::TextEncoder encoder_;
  std::atomic<std::size_t> weights_bytes_{0};
};

// The model side of the service. load() and release() must be idempotent; render() runs with the model loaded.
class Backend {
 public:
  virtual ~Backend() = default;
  virtual void load() = 0;
  virtual void release() = 0;
  virtual Clip render(const Request& request) = 0;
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
    Clip clip;
    double load_ms = 0.0;
  };

  Result render(const Request& request) {
    std::lock_guard<std::mutex> lock(mu_);
    Result result;
    result.load_ms = ensure_loaded();
    phase_.store(Phase::busy);
    try {
      result.clip = backend_.render(request);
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

}  // namespace h3::cli::dr2
