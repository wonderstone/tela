// The CPU-only contract of the SoulX-Singer SVC service (h3 serve --soulxsinger, :18690): request parsing and
// validation, the residency state machine behind /health and /yield, peer port lists, base64 and 16-bit WAV bytes.
// No CUDA here, so tests/cpu/soulxsinger_serve.cpp exercises it without a GPU.
#pragma once

#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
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
  const std::string c = audio_codec::sniff_container(bytes);
  return c.empty() ? c : "." + c;
}

// ---- paths ----
// Path-based requests (prompt / target input, output_path) need at least one --soulxsinger-allow-root; base64 in and
// out never touch a caller-named path and work without roots. Inputs and the output directory are resolved by the
// filesystem (every symlink, junction and reparse point followed) and then matched to a root by file identity
// (fs::equivalent: device + inode, volume + file index), never by comparing path strings.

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
  if (!utf8_path(raw).is_absolute()) reject(std::string(what) + " must be an absolute path");
}

inline void require_roots(const std::vector<std::string>& roots, const char* what) {
  if (roots.empty())
    reject(std::string(what) + " needs a configured --soulxsinger-allow-root (or send the audio as base64)");
}

// True when canon_dir (an existing, fully resolved directory) is one of roots or lies under one.
inline bool dir_in_roots(const std::filesystem::path& canon_dir, const std::vector<std::string>& roots) {
  for (std::filesystem::path dir = canon_dir;; dir = dir.parent_path()) {
    for (const std::string& root : roots) {
      std::error_code ec;
      if (std::filesystem::equivalent(dir, utf8_path(root), ec) && !ec) return true;
    }
    if (!dir.has_relative_path() || dir.parent_path() == dir) return false;
  }
}

inline bool same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
  std::error_code ec;
  return !a.empty() && !b.empty() && std::filesystem::equivalent(a, b, ec) && !ec;
}

// A readable regular file under a root, fully resolved: the path the decoder then opens.
inline std::filesystem::path input_path(const std::string& raw, const std::vector<std::string>& roots,
                                        const char* what) {
  check_local(raw, what);
  require_roots(roots, what);
  std::error_code ec;
  const std::filesystem::path canon = std::filesystem::canonical(utf8_path(raw), ec);
  if (ec || !std::filesystem::is_regular_file(canon, ec)) reject(std::string(what) + " is not a readable file: " + raw);
  if (!dir_in_roots(canon.parent_path(), roots)) reject(std::string(what) + " resolves outside the allowed roots");
  return canon;
}

// The output entry must be absent or an existing regular file: a symlink (dangling or not), junction, other reparse
// point or directory there is refused rather than written through.
inline void check_output_entry(const std::filesystem::path& path) {
  std::error_code ec;
  const std::filesystem::file_status st = std::filesystem::symlink_status(path, ec);
  if (std::filesystem::exists(st) && !std::filesystem::is_regular_file(st))
    reject("output_path exists and is not a regular file (symlink, reparse point or directory)");
}

// A .wav output under a root: the deepest existing ancestor directory is resolved and matched to a root, the missing
// components below it are created at write time. Returns that resolved directory joined with the missing part.
inline std::filesystem::path output_path(const std::string& raw, const std::vector<std::string>& roots) {
  namespace fs = std::filesystem;
  check_local(raw, "output_path");
  require_roots(roots, "output_path");
  const fs::path norm = utf8_path(raw).lexically_normal();
  if (!norm.has_filename() || lower_ascii(norm.extension().string()) != ".wav") reject("output_path must end in .wav");
  check_output_entry(norm);
  std::error_code ec;
  fs::path dir = norm.parent_path();
  while (!fs::exists(fs::symlink_status(dir, ec))) {
    if (!dir.has_relative_path() || dir.parent_path() == dir) reject("output_path has no existing ancestor directory");
    dir = dir.parent_path();
  }
  const fs::path canon_dir = fs::canonical(dir, ec);
  if (ec || !fs::is_directory(canon_dir, ec)) reject("output_path's parent is not a directory");
  if (!dir_in_roots(canon_dir, roots)) reject("output_path resolves outside the allowed roots");
  const fs::path rest = norm.lexically_relative(dir);
  check_output_entry(canon_dir / rest);
  return canon_dir / rest;
}

// Writes bytes to out (from output_path) after re-checking it at write time: the directory is created, resolved and
// matched to a root again, the entry must still be absent or a regular file, and it must not be one of inputs. The
// bytes go to a fresh sibling temp file that is then renamed over the entry, so the write replaces whatever sits at
// out instead of following it, and never truncates an input hard-linked or swapped in there.
inline std::filesystem::path write_output(const std::filesystem::path& out, std::string_view bytes,
                                          const std::vector<std::string>& roots,
                                          std::initializer_list<std::filesystem::path> inputs) {
  namespace fs = std::filesystem;
  require_roots(roots, "output_path");
  std::error_code ec;
  fs::create_directories(out.parent_path(), ec);
  const fs::path dir = fs::canonical(out.parent_path(), ec);
  if (ec || !fs::is_directory(dir, ec)) reject("output_path's parent is not a directory");
  if (!dir_in_roots(dir, roots)) reject("output_path resolves outside the allowed roots");
  const fs::path target = dir / out.filename();
  check_output_entry(target);
  for (const fs::path& in : inputs)
    if (same_file(target, in)) reject("output_path is the same file as an input");
  std::random_device rd;
  fs::path tmp;
  for (int attempt = 0; attempt < 8 && tmp.empty(); ++attempt) {
    char name[48];
    std::snprintf(name, sizeof name, ".tela_svc_%08x%08x.tmp", rd(), rd());
    if (!fs::exists(fs::symlink_status(dir / name, ec))) tmp = dir / name;
  }
  if (tmp.empty()) throw std::runtime_error("soulxsinger: no free temp name in " + dir.string());
  {
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    f.write(bytes.data(), std::streamsize(bytes.size()));
    f.close();
    if (!f) {
      fs::remove(tmp, ec);
      throw std::runtime_error("soulxsinger: cannot write " + tmp.string());
    }
  }
  fs::rename(tmp, target, ec);
  if (ec) {
    std::error_code rm;
    fs::remove(tmp, rm);
    throw std::runtime_error("soulxsinger: cannot place " + target.string() + ": " + ec.message());
  }
  return target;
}

// ---- audio budgets ----

constexpr double k_min_clip_seconds = 0.25;
// Svc::k_max_f0_seconds: F0 stops there, so a longer target would come back with a silent tail
// (create_soulxsinger_server refuses a larger --soulxsinger-max-seconds).
constexpr double k_max_target_seconds = 300.0;
constexpr std::uintmax_t k_max_audio_file_bytes = std::uintmax_t(128) << 20;
constexpr std::size_t k_max_decoded_bytes = std::size_t(256) << 20;
constexpr int k_min_sample_rate = 8000, k_max_sample_rate = 192000, k_max_channels = 8;
constexpr int k_max_decodes = 2;
constexpr double k_min_peak_dbfs = -24.0;  // limit_peak's floor

inline audio_codec::ReadLimits audio_limits() {
  audio_codec::ReadLimits l;
  l.max_file_bytes = k_max_audio_file_bytes;
  l.max_decoded_bytes = k_max_decoded_bytes;
  l.min_rate = k_min_sample_rate;
  l.max_rate = k_max_sample_rate;
  l.max_channels = k_max_channels;
  return l;
}

// A decoded clip's length in seconds, rejected (HTTP 400) outside [k_min_clip_seconds, max_seconds].
inline double check_clip(long long frames, int rate, double max_seconds, const char* what) {
  if (frames <= 0 || rate <= 0) reject(std::string(what) + " decoded to no audio");
  const double seconds = double(frames) / double(rate);
  if (seconds < k_min_clip_seconds || seconds > max_seconds)
    reject(std::string(what) + " is " + std::to_string(seconds) + " s, must be in [" +
           std::to_string(k_min_clip_seconds) + ", " + std::to_string(max_seconds) + "]");
  return seconds;
}

// At most limit decodes (file read, ffprobe / ffmpeg, resample) run at once; the rest wait their turn.
class DecodeGate {
 public:
  explicit DecodeGate(int limit) : limit_(limit) {}
  void acquire() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [&] { return active_ < limit_; });
    ++active_;
  }
  bool try_acquire() {
    std::lock_guard<std::mutex> lock(mu_);
    if (active_ >= limit_) return false;
    ++active_;
    return true;
  }
  void release() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      --active_;
    }
    cv_.notify_one();
  }
  int active() const {
    std::lock_guard<std::mutex> lock(mu_);
    return active_;
  }

 private:
  const int limit_;
  int active_ = 0;
  mutable std::mutex mu_;
  std::condition_variable cv_;
};

struct DecodeSlot {
  DecodeGate& gate;
  explicit DecodeSlot(DecodeGate& g) : gate(g) { gate.acquire(); }
  ~DecodeSlot() { gate.release(); }
  DecodeSlot(const DecodeSlot&) = delete;
  DecodeSlot& operator=(const DecodeSlot&) = delete;
};

// The HTTP status of a /convert failure: request errors (JSON, validation, path policy, audio limits) are 400.
inline int error_status(const std::exception& e) {
  if (dynamic_cast<const std::invalid_argument*>(&e) || dynamic_cast<const nlohmann::json::exception*>(&e)) return 400;
  return 500;
}

// ---- /convert request ----

struct Job {
  std::filesystem::path prompt_path, target_path;  // resolved local audio files under a root, or
  std::string prompt_bytes, target_bytes;          // decoded base64 audio file bytes
  int pitch_shift = 0;
  bool auto_shift = true;
  int steps = k_default_steps;
  float cfg = float(k_default_cfg);
  std::uint64_t seed = 0;
  std::filesystem::path output_path;  // under a root (write_output re-checks it); empty: base64 only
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
inline void audio(const nlohmann::json& j, const std::string& name, const std::vector<std::string>& roots,
                  std::filesystem::path& path, std::string& bytes) {
  std::string raw = text(j, (name + "_wav_path").c_str());
  if (raw.empty()) raw = text(j, (name + "_path").c_str());
  std::string b64 = text(j, (name + "_wav_base64").c_str());
  if (b64.empty()) b64 = text(j, (name + "_base64").c_str());
  if (raw.empty() == b64.empty()) reject("give exactly one of '" + name + "_wav_path' or '" + name + "_wav_base64'");
  if (!raw.empty()) {
    path = input_path(raw, roots, (name + "_wav_path").c_str());
    return;
  }
  bytes = base64_decode(b64);
  if (sniff_audio_ext(bytes).empty()) reject("'" + name + "_wav_base64' is not WAV, FLAC, OGG or MP3 data");
}

}  // namespace detail

inline Job parse_job(const nlohmann::json& j, const std::vector<std::string>& allowed_roots) {
  if (!j.is_object()) reject("request body must be a JSON object");
  Job job;
  detail::audio(j, "prompt", allowed_roots, job.prompt_path, job.prompt_bytes);
  detail::audio(j, "target", allowed_roots, job.target_path, job.target_bytes);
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
  if (!out.empty()) {
    job.output_path = output_path(out, allowed_roots);
    if (same_file(job.output_path, job.prompt_path) || same_file(job.output_path, job.target_path))
      reject("output_path is the same file as an input");
  }
  job.return_base64 = detail::boolean(j, "return_wav_base64", out.empty());
  // A caller may ask for a lower ceiling, never a hotter one than the service's -1 dBFS.
  job.ceiling_dbfs = detail::number(j, "peak_dbfs", k_peak_ceiling_dbfs, k_min_peak_dbfs, k_peak_ceiling_dbfs);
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
