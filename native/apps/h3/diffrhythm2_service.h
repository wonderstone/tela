// DiffRhythm 2 service core with no CUDA in it: the /generate request contract, the WAV / base64 reply encoders and the
// resident -> yielded -> lazily reloaded lifecycle over an abstract backend, so the HTTP surface is testable on a CPU.
// The GPU backend (DiT + BigVGAN) lives in diffrhythm2_serve.cpp.
#pragma once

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
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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
constexpr double k_default_peak_dbfs = -1.0;

// What the loaded checkpoint and the server flags allow; the backend fills it from config.json at startup.
struct Limits {
  int style_dim = 512;      // DitConfig::cond_dim
  int max_token_id = 1000;  // DitConfig::text_num_embeds (ids index a table of text_num_embeds + 1 rows)
  int max_tokens = 8192;
  int min_frames = 20;  // one vocoder chunk
  double max_duration_s = 600.0;
  std::vector<std::string> allowed_roots;  // output and cond paths must sit under one of these when non-empty
};

struct Request {
  std::vector<std::int32_t> token_ids;  // g2p phone id + 1; structure tags 500..512
  std::vector<float> style;             // MuQ-MuLan embedding [style_dim]
  std::filesystem::path cond_path;      // safetensors with text_ids + style, instead of the two arrays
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

inline bool under_root(const fs::path& norm, const std::vector<std::string>& roots) {
  if (roots.empty()) return true;
  const std::string norm_l = lower(norm.string());
  for (const std::string& raw_root : roots) {
    std::error_code ec;
    const fs::path canon = fs::weakly_canonical(utf8_path(raw_root), ec);
    if (ec) continue;
    std::string root_l = lower(canon.lexically_normal().string());
    while (!root_l.empty() && (root_l.back() == '\\' || root_l.back() == '/')) root_l.pop_back();
    if (norm_l.size() > root_l.size() && norm_l.compare(0, root_l.size(), root_l) == 0 &&
        (norm_l[root_l.size()] == '\\' || norm_l[root_l.size()] == '/'))
      return true;
  }
  return false;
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
  std::error_code ec;
  const fs::path norm = fs::weakly_canonical(p, ec).lexically_normal();
  if (ec) reject(name + ": invalid path " + raw);
  const std::string ext = lower(norm.extension().string());
  bool known = false;
  std::string list;
  for (const char* e : exts) {
    known = known || ext == e;
    list += (list.empty() ? "" : ", ") + std::string(e);
  }
  if (!known) reject(name + " must end in " + list);
  if (!under_root(norm, roots)) reject(name + " is outside the allowed roots");
  return norm;
}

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
  if (!j.is_object()) reject("request body must be a JSON object");
  Request r;

  const nlohmann::json* tokens = field(j, "token_ids");
  const nlohmann::json* style = field_any(j, {"style_emb", "style_embedding"});
  const nlohmann::json* cond = field(j, "cond_path");
  if (cond && (tokens || style)) reject("'cond_path' replaces 'token_ids' + 'style_emb'; send one or the other");
  if (cond) {
    if (!cond->is_string()) reject("'cond_path' must be a path string");
    r.cond_path = detail::checked_path(cond->get<std::string>(), "cond_path", {".safetensors"}, lim.allowed_roots);
  } else if (!tokens || !style) {
    // The lyric G2P (espeak-ng + chn_eng_g2p) and the MuQ-MuLan style encoder are Python upstream; this server has
    // neither, so it refuses rather than inventing conditioning.
    if (field_any(j, {"lyrics", "lyric", "style_text", "style_prompt", "style_audio_path", "prompt"}))
      reject("no lyrics/style frontend is configured on this server (no native G2P or MuQ-MuLan): send 'token_ids' "
             "(g2p phone id + 1, structure tags 500..512) and 'style_emb' (float[" +
             std::to_string(lim.style_dim) + "] MuQ-MuLan), or 'cond_path'");
    reject(std::string("'") + (tokens ? "style_emb" : "token_ids") + "' is required (or 'cond_path')");
  } else {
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
    if (!style->is_array() || style->size() != std::size_t(lim.style_dim))
      reject("'style_emb' must be an array of " + std::to_string(lim.style_dim) + " numbers");
    r.style.reserve(style->size());
    for (const nlohmann::json& x : *style) {
      if (!x.is_number() || !std::isfinite(x.get<double>())) reject("'style_emb' must hold finite numbers only");
      r.style.push_back(float(x.get<double>()));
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
  r.peak_dbfs = detail::number(field(j, "peak_dbfs"), "peak_dbfs", k_min_peak_dbfs, 0.0, k_default_peak_dbfs);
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
