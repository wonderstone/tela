// The CPU-only contract of the SoulX-Singer SVC service (h3 serve --soulxsinger, :18690): request parsing and
// validation, the residency state machine behind /health and /yield, peer port lists, base64 and 16-bit WAV bytes.
// No CUDA here, so tests/cpu/soulxsinger_serve.cpp exercises it without a GPU.
#pragma once

#include "peak_limit.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::cli::soulx {

constexpr int k_port = 18690;
constexpr const char* k_model = "soulxsinger-svc";
constexpr int k_sample_rate = 24000;
constexpr int k_default_steps = 32;
constexpr double k_default_cfg = 3.0;
constexpr int k_max_steps = 200;
constexpr int k_max_pitch_shift = 36;
constexpr double k_max_cfg = 20.0;
// The sibling resident Tela services a cold load asks to free their VRAM first.
constexpr int k_default_peers[] = {18620, 18630, 18640, 18650, 18660, 18670, 18680, 18700, 18710};

[[noreturn]] inline void reject(const std::string& why) { throw std::invalid_argument("soulxsinger: " + why); }

// ---- base64 (RFC 4648 standard alphabet; padding optional, ASCII whitespace skipped) ----

inline std::string base64_encode(std::string_view bytes) {
  static constexpr char k_alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve((bytes.size() + 2) / 3 * 4);
  std::size_t i = 0;
  for (; i + 2 < bytes.size(); i += 3) {
    const std::uint32_t v = (std::uint32_t(std::uint8_t(bytes[i])) << 16) |
                            (std::uint32_t(std::uint8_t(bytes[i + 1])) << 8) | std::uint32_t(std::uint8_t(bytes[i + 2]));
    out += k_alphabet[(v >> 18) & 63];
    out += k_alphabet[(v >> 12) & 63];
    out += k_alphabet[(v >> 6) & 63];
    out += k_alphabet[v & 63];
  }
  if (const std::size_t rest = bytes.size() - i; rest > 0) {
    std::uint32_t v = std::uint32_t(std::uint8_t(bytes[i])) << 16;
    if (rest == 2) v |= std::uint32_t(std::uint8_t(bytes[i + 1])) << 8;
    out += k_alphabet[(v >> 18) & 63];
    out += k_alphabet[(v >> 12) & 63];
    out += rest == 2 ? k_alphabet[(v >> 6) & 63] : '=';
    out += '=';
  }
  return out;
}

inline std::string base64_decode(std::string_view text) {
  auto value = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;  // '-' / '_': the URL-safe alphabet
    if (c == '/' || c == '_') return 63;
    return -1;
  };
  std::string out;
  out.reserve(text.size() / 4 * 3);
  std::uint32_t acc = 0;
  int bits = 0;
  bool padded = false;
  for (const char c : text) {
    if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
    if (c == '=') {
      padded = true;
      continue;
    }
    const int v = value(c);
    if (v < 0 || padded) reject("invalid base64 audio");
    acc = (acc << 6) | std::uint32_t(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out += char((acc >> bits) & 0xFFu);
    }
  }
  if (bits >= 6) reject("truncated base64 audio");
  return out;
}

// ---- 16-bit PCM WAV bytes ----

// Mono RIFF/WAVE, samples clamped to [-1, 1] and rounded lround(x * 32767) (peak_limit.h's margin assumes this).
inline std::string wav_pcm16(std::span<const float> pcm, int rate) {
  const std::uint32_t data = std::uint32_t(pcm.size() * 2);
  std::string out;
  out.reserve(44 + data);
  auto u32 = [&](std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out += char((v >> (8 * i)) & 0xFFu);
  };
  auto u16 = [&](std::uint16_t v) {
    out += char(v & 0xFFu);
    out += char((v >> 8) & 0xFFu);
  };
  out += "RIFF";
  u32(36 + data);
  out += "WAVEfmt ";
  u32(16);
  u16(1);  // PCM
  u16(1);  // mono
  u32(std::uint32_t(rate));
  u32(std::uint32_t(rate) * 2);
  u16(2);
  u16(16);
  out += "data";
  u32(data);
  for (const float s : pcm) {
    const float c = std::clamp(s, -1.0f, 1.0f);
    u16(std::uint16_t(std::int16_t(std::lround(double(c) * 32767.0))));
  }
  return out;
}

// The container a base64 payload holds, from its magic bytes: ".wav", ".flac", ".ogg", ".mp3" or "" (unknown).
inline std::string sniff_audio_ext(std::string_view bytes) {
  if (bytes.size() >= 12 && bytes.substr(0, 4) == "RIFF" && bytes.substr(8, 4) == "WAVE") return ".wav";
  if (bytes.size() >= 4 && bytes.substr(0, 4) == "fLaC") return ".flac";
  if (bytes.size() >= 4 && bytes.substr(0, 4) == "OggS") return ".ogg";
  if (bytes.size() >= 3 && bytes.substr(0, 3) == "ID3") return ".mp3";
  if (bytes.size() >= 2 && std::uint8_t(bytes[0]) == 0xFF && (std::uint8_t(bytes[1]) & 0xE0) == 0xE0) return ".mp3";
  return "";
}

// ---- paths ----

inline std::string lower_ascii(std::string s) {
  for (char& c : s) c = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
  return s;
}

inline std::filesystem::path utf8_path(const std::string& raw) {
  return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
}

inline void check_local(const std::string& raw, const char* what) {
  if (raw.empty() || raw.find('\0') != std::string::npos) reject(std::string("empty or NUL in ") + what);
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/')))
    reject(std::string("UNC ") + what + " rejected");
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) reject(std::string("ADS/colon ") + what + " rejected");
  for (const auto& part : utf8_path(raw))
    if (part == "..") reject(std::string("parent traversal '..' rejected in ") + what);
}

inline bool under_root(const std::filesystem::path& norm, const std::vector<std::string>& roots) {
  if (roots.empty()) return true;
  const std::string norm_l = lower_ascii(norm.string());
  for (const std::string& raw_root : roots) {
    std::error_code ec;
    const std::filesystem::path canon = std::filesystem::weakly_canonical(utf8_path(raw_root), ec);
    if (ec) continue;
    std::string root_l = lower_ascii(canon.lexically_normal().string());
    while (!root_l.empty() && (root_l.back() == '\\' || root_l.back() == '/')) root_l.pop_back();
    if (norm_l.size() > root_l.size() && norm_l.compare(0, root_l.size(), root_l) == 0 &&
        (norm_l[root_l.size()] == '\\' || norm_l[root_l.size()] == '/'))
      return true;
  }
  return false;
}

// A local .wav output path under one of roots (any path when roots is empty), normalized.
inline std::filesystem::path output_path(const std::string& raw, const std::vector<std::string>& roots) {
  check_local(raw, "output_path");
  std::error_code ec;
  const std::filesystem::path norm = std::filesystem::weakly_canonical(utf8_path(raw), ec).lexically_normal();
  if (ec) reject("invalid output_path: " + raw);
  if (lower_ascii(norm.extension().string()) != ".wav") reject("output_path must end in .wav");
  if (!under_root(norm, roots)) reject("output_path outside the allowed roots");
  return norm;
}

// ---- /convert request ----

struct Job {
  std::string prompt_path, target_path;    // local audio files, or
  std::string prompt_bytes, target_bytes;  // decoded base64 audio file bytes
  int pitch_shift = 0;
  bool auto_shift = true;
  int steps = k_default_steps;
  float cfg = float(k_default_cfg);
  std::uint64_t seed = 0;
  std::filesystem::path output_path;  // empty: the WAV comes back as base64 only
  bool return_base64 = false;
  double ceiling_dbfs = k_peak_ceiling_dbfs;
};

namespace detail {

inline const nlohmann::json* field(const nlohmann::json& j, const char* key) {
  const auto it = j.find(key);
  return (it == j.end() || it->is_null()) ? nullptr : &*it;
}

inline std::string text(const nlohmann::json& j, const char* key) {
  const nlohmann::json* v = field(j, key);
  if (!v) return {};
  if (!v->is_string()) reject(std::string("'") + key + "' must be a string");
  return v->get<std::string>();
}

inline long long integer(const nlohmann::json& j, const char* key, long long fallback, long long lo, long long hi) {
  const nlohmann::json* v = field(j, key);
  if (!v) return fallback;
  if (!v->is_number_integer()) reject(std::string("'") + key + "' must be an integer");
  const bool high = v->is_number_unsigned() && v->get<std::uint64_t>() > std::uint64_t(hi);
  const long long n = high ? hi + 1 : v->get<long long>();
  if (n < lo || n > hi)
    reject(std::string("'") + key + "' must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return n;
}

inline double number(const nlohmann::json& j, const char* key, double fallback, double lo, double hi) {
  const nlohmann::json* v = field(j, key);
  if (!v) return fallback;
  if (!v->is_number()) reject(std::string("'") + key + "' must be a number");
  const double x = v->get<double>();
  if (!std::isfinite(x) || x < lo || x > hi)
    reject(std::string("'") + key + "' must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return x;
}

inline bool boolean(const nlohmann::json& j, const char* key, bool fallback) {
  const nlohmann::json* v = field(j, key);
  if (!v) return fallback;
  if (!v->is_boolean()) reject(std::string("'") + key + "' must be a boolean");
  return v->get<bool>();
}

// One audio input: '<name>_wav_path' (or '<name>_path') xor '<name>_wav_base64' (or '<name>_base64').
inline void audio(const nlohmann::json& j, const std::string& name, std::string& path, std::string& bytes) {
  path = text(j, (name + "_wav_path").c_str());
  if (path.empty()) path = text(j, (name + "_path").c_str());
  std::string b64 = text(j, (name + "_wav_base64").c_str());
  if (b64.empty()) b64 = text(j, (name + "_base64").c_str());
  if (path.empty() == b64.empty()) reject("give exactly one of '" + name + "_wav_path' or '" + name + "_wav_base64'");
  if (!path.empty()) {
    check_local(path, (name + "_wav_path").c_str());
    return;
  }
  bytes = base64_decode(b64);
  if (sniff_audio_ext(bytes).empty()) reject("'" + name + "_wav_base64' is not WAV, FLAC, OGG or MP3 data");
}

}  // namespace detail

inline Job parse_job(const nlohmann::json& j, const std::vector<std::string>& allowed_roots) {
  if (!j.is_object()) reject("request body must be a JSON object");
  Job job;
  detail::audio(j, "prompt", job.prompt_path, job.prompt_bytes);
  detail::audio(j, "target", job.target_path, job.target_bytes);
  job.pitch_shift = int(detail::integer(j, "pitch_shift", 0, -k_max_pitch_shift, k_max_pitch_shift));
  job.auto_shift = detail::boolean(j, "auto_shift", true);
  job.steps = int(detail::integer(j, "steps", k_default_steps, 1, k_max_steps));
  job.cfg = float(detail::number(j, "cfg", k_default_cfg, 0.0, k_max_cfg));
  if (const nlohmann::json* v = detail::field(j, "seed")) {
    if (v->is_number_unsigned()) job.seed = v->get<std::uint64_t>();
    else if (v->is_number_integer() && v->get<long long>() >= 0) job.seed = std::uint64_t(v->get<long long>());
    else if (v->is_number_integer() && v->get<long long>() == -1) {
      std::random_device rd;
      job.seed = (std::uint64_t(rd()) << 32) ^ std::uint64_t(rd());
    } else reject("'seed' must be an integer >= 0 (or -1 for random)");
  }
  std::string out = detail::text(j, "output_path");
  if (out.empty()) out = detail::text(j, "out");
  if (!out.empty()) job.output_path = output_path(out, allowed_roots);
  job.return_base64 = detail::boolean(j, "return_wav_base64", out.empty());
  job.ceiling_dbfs = detail::number(j, "peak_dbfs", k_peak_ceiling_dbfs, -24.0, 0.0);
  return job;
}

// The pitch shift Svc::convert applies: an explicit nonzero shift wins, else auto_shift picks one, else 0.
inline bool uses_auto_shift(const Job& job) { return job.auto_shift && job.pitch_shift == 0; }

// ---- peers ----

// "default" (k_default_peers), or comma-separated "18620" / "127.0.0.1:18620" / "localhost:18620" entries -> unique
// ports in order, without self_port. Non-loopback hosts are rejected: yields only ever go to this machine.
inline std::vector<int> parse_peer_ports(std::string_view csv, int self_port) {
  std::vector<int> ports;
  auto add = [&](int port) {
    if (port != self_port && std::find(ports.begin(), ports.end(), port) == ports.end()) ports.push_back(port);
  };
  if (csv == "default") {
    for (const int p : k_default_peers) add(p);
    return ports;
  }
  if (csv.empty() || csv == "none") return ports;
  for (std::size_t pos = 0; pos <= csv.size();) {
    const std::size_t comma = std::min(csv.find(',', pos), csv.size());
    std::string_view item = csv.substr(pos, comma - pos);
    pos = comma + 1;
    while (!item.empty() && item.front() == ' ') item.remove_prefix(1);
    while (!item.empty() && item.back() == ' ') item.remove_suffix(1);
    if (item.empty()) continue;
    if (const std::size_t colon = item.rfind(':'); colon != std::string_view::npos) {
      const std::string host = lower_ascii(std::string(item.substr(0, colon)));
      if (host != "127.0.0.1" && host != "localhost") reject("peer '" + std::string(item) + "' is not loopback");
      item = item.substr(colon + 1);
    }
    if (item.empty() || item.size() > 5 || !std::all_of(item.begin(), item.end(), [](char c) { return c >= '0' && c <= '9'; }))
      reject("peer port '" + std::string(item) + "' is not a number");
    const int port = std::stoi(std::string(item));
    if (port <= 0 || port > 65535) reject("peer port " + std::string(item) + " outside 1..65535");
    add(port);
  }
  return ports;
}

// ---- residency (the /health and /yield state machine) ----

enum class Phase : int { unloaded = 0, loading, ready, yielded, failed };

inline const char* phase_name(Phase p) {
  switch (p) {
    case Phase::unloaded: return "unloaded";
    case Phase::loading: return "loading";
    case Phase::ready: return "ready";
    case Phase::yielded: return "yielded";
    case Phase::failed: return "failed";
  }
  return "unknown";
}

// Transitions happen under the server's render lock; every read is lock-free (atomics, plus a small mutex for the
// error text), so /health answers during a conversion.
class Residency {
 public:
  Phase phase() const { return Phase(phase_.load()); }
  bool ready() const { return phase() == Phase::ready; }
  bool needs_load() const { return phase() != Phase::ready; }

  void begin_load() { phase_.store(int(Phase::loading)); }
  void loaded(double ms, std::size_t weights_bytes) {
    weights_bytes_.store(weights_bytes);
    last_load_ms_.store(ms);
    loads_.fetch_add(1);
    set_error({});
    phase_.store(int(Phase::ready));
  }
  void load_failed(const std::string& error) {
    weights_bytes_.store(0);
    set_error(error);
    phase_.store(int(Phase::failed));
  }
  // Weights released (peer lease yield or /free); the next conversion reloads them.
  void yielded() {
    weights_bytes_.store(0);
    if (phase() != Phase::unloaded) yields_.fetch_add(1);
    phase_.store(int(Phase::yielded));
  }
  void rendered() { renders_.fetch_add(1); }

  std::size_t weights_bytes() const { return weights_bytes_.load(); }
  double last_load_ms() const { return last_load_ms_.load(); }
  std::uint64_t loads() const { return loads_.load(); }
  std::uint64_t yields() const { return yields_.load(); }
  std::uint64_t renders() const { return renders_.load(); }
  std::string error() const {
    std::lock_guard<std::mutex> lock(error_mu_);
    return error_;
  }

 private:
  void set_error(std::string e) {
    std::lock_guard<std::mutex> lock(error_mu_);
    error_ = std::move(e);
  }

  std::atomic<int> phase_{int(Phase::unloaded)};
  std::atomic<std::size_t> weights_bytes_{0};
  std::atomic<double> last_load_ms_{0.0};
  std::atomic<std::uint64_t> loads_{0}, yields_{0}, renders_{0};
  mutable std::mutex error_mu_;
  std::string error_;
};

struct HealthView {
  int port = k_port;
  double uptime_s = 0.0;
  bool busy = false;
  std::string dtype = "fp32";
  std::string gpu;
  std::string model_dir;
  double vram_used_mib = 0.0, vram_free_mib = 0.0, vram_total_mib = 0.0;
  std::vector<int> peers;
};

inline nlohmann::json health_json(const Residency& r, const HealthView& v) {
  const std::string error = r.error();
  return {{"ok", true},
          {"model", k_model},
          {"mode", "soulxsinger"},
          {"port", v.port},
          {"state", phase_name(r.phase())},
          {"loaded", r.ready()},
          {"ready", r.ready()},
          {"busy", v.busy},
          {"dtype", v.dtype},
          {"resident_weights_mib", double(r.weights_bytes()) / 1048576.0},
          {"vram_mib", v.vram_used_mib},
          {"vram_free_mb", v.vram_free_mib},
          {"vram_total_mb", v.vram_total_mib},
          {"uptime_s", v.uptime_s},
          {"renders", r.renders()},
          {"loads", r.loads()},
          {"yields", r.yields()},
          {"last_load_ms", r.last_load_ms()},
          {"last_error", error.empty() ? nlohmann::json() : nlohmann::json(error)},
          {"peer_yields", v.peers},
          {"sample_rate", k_sample_rate},
          {"peak_dbfs", k_peak_ceiling_dbfs},
          {"gpu", v.gpu},
          {"model_dir", v.model_dir}};
}

}  // namespace h3::cli::soulx
