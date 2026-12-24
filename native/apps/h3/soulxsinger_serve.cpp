// SoulX-Singer SVC resident HTTP service: RMVPE, Whisper, the flow DiT and the Vocos vocoder load once (FP32, or BF16
// DiT / vocoder weights with --dtype bf16) and every /convert runs hot: decode -> mono 24 kHz -> Svc::convert -> peak
// ceiling -> 16-bit WAV (file and/or base64). /yield releases the weights for a peer's GPU lease; the next request
// reloads them after asking the configured peers to free theirs.
#include "soulxsinger_serve.h"

#include "core/check.h"
#include "h3/soulxsinger_svc.h"
#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"
#include "peer_yield.h"
#include "soulxsinger_http.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;
namespace sx = h3::soulxsinger;
using Clock = std::chrono::steady_clock;

constexpr int k_peer_connect_ms = 1000;
constexpr int k_peer_reply_ms = 30000;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Vram {
  double free_mb = 0.0, total_mb = 0.0;
  double used_mb() const { return total_mb - free_mb; }
};

Vram query_vram(int device) {
  CUDA_CHECK(cudaSetDevice(device));
  std::size_t free_bytes = 0, total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  constexpr double mb = 1024.0 * 1024.0;
  return {double(free_bytes) / mb, double(total_bytes) / mb};
}

struct BusyGuard {
  std::atomic<bool>& flag;
  explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true); }
  ~BusyGuard() { flag.store(false); }
  BusyGuard(const BusyGuard&) = delete;
  BusyGuard& operator=(const BusyGuard&) = delete;
};

// A base64 payload goes through a temp file so FLAC / OGG / MP3 reach read_audio's ffmpeg path like a local file.
struct TempFile {
  fs::path path;
  explicit TempFile(const std::string& ext) {
    std::random_device rd;
    char name[48];
    std::snprintf(name, sizeof name, "tela_svc_%08x%08x", rd(), rd());
    path = fs::temp_directory_path() / (std::string(name) + ext);
  }
  ~TempFile() {
    std::error_code ec;
    fs::remove(path, ec);
  }
  TempFile(const TempFile&) = delete;
  TempFile& operator=(const TempFile&) = delete;
};

// path is parse_job's resolved file under a root. Both forms decode through the bounded reader: file size, container
// magic (ffmpeg only sees a forced -f flac / ogg / mp3 and the file protocol), format and decoded-byte budgets.
audio_codec::AudioBuffer read_input(const fs::path& path, const std::string& bytes) {
  if (!path.empty()) return audio_codec::read_audio(path, soulx::audio_limits());
  if (bytes.size() > soulx::k_max_audio_file_bytes) soulx::reject("base64 audio above the file size limit");
  const TempFile tmp(soulx::sniff_audio_ext(bytes));
  {
    std::ofstream out(tmp.path, std::ios::binary);
    if (!out) throw std::runtime_error("soulxsinger: cannot write temp audio " + tmp.path.string());
    out.write(bytes.data(), std::streamsize(bytes.size()));
    if (!out) throw std::runtime_error("soulxsinger: cannot write temp audio " + tmp.path.string());
  }
  return audio_codec::read_audio(tmp.path, soulx::audio_limits());
}

// Channel mean, then the torchaudio sinc resampler to 24 kHz. Duration and the resampler's kernel budget are checked
// before the mono buffer or the kernel is allocated.
std::vector<float> mono_24k(const audio_codec::AudioBuffer& a, const char* what, double max_seconds) {
  if (a.channels <= 0 || a.channels > soulx::k_max_channels)
    soulx::reject(std::string(what) + " has " + std::to_string(a.channels) + " channels");
  soulx::check_clip(a.frames, a.sample_rate, max_seconds, what);
  if (!sx::resample_fits(a.sample_rate, soulx::k_sample_rate))
    soulx::reject(std::string(what) + " sample rate " + std::to_string(a.sample_rate) +
                  " Hz needs a resampler kernel above the work budget");
  const std::size_t frames = static_cast<std::size_t>(a.frames);
  std::vector<float> mono(frames, 0.0f);
  const float scale = 1.0f / float(a.channels);
  for (int c = 0; c < a.channels; ++c) {
    const float* ch = a.planar.data() + static_cast<std::size_t>(c) * frames;
    for (std::size_t i = 0; i < frames; ++i) mono[i] += ch[i] * scale;
  }
  for (const float s : mono)
    if (!std::isfinite(s)) soulx::reject(std::string(what) + " holds a non-finite sample");
  return sx::resample(mono, a.sample_rate, soulx::k_sample_rate);
}

}  // namespace

struct SoulXSingerServer {
  SoulXSingerServeConfig cfg;
  int device = 0;
  Clock::time_point started = Clock::now();
  std::mutex mu;  // one conversion / load / yield at a time; health reads only atomics
  std::atomic<bool> busy{false};
  soulx::DecodeGate decodes{soulx::k_max_decodes};  // bounds decode CPU / RAM ahead of the GPU lock
  soulx::Residency residency;
  sx::Svc svc;
};

void SoulXSingerServerDeleter::operator()(SoulXSingerServer* p) const { delete p; }

namespace {

struct Loaded {
  double ms = 0.0;  // 0 when already resident
  nlohmann::json peers = nlohmann::json::array();
};

// Caller holds srv.mu. Peers free their weights first, then everything loads; a failure leaves nothing resident.
Loaded ensure_loaded(SoulXSingerServer& srv) {
  Loaded out;
  if (!srv.residency.needs_load()) return out;
  const auto t0 = Clock::now();
  if (!srv.cfg.peer_ports.empty()) {
    const std::vector<PeerYield> peers =
        yield_peers(srv.cfg.peer_ports, srv.cfg.peer_yield_path, k_peer_connect_ms, k_peer_reply_ms);
    out.peers = peer_yield_json(peers);
    int reached = 0;
    for (const PeerYield& p : peers) reached += p.reached ? 1 : 0;
    std::fprintf(stderr, "[soulxsinger] peer yield: %d/%zu peers answered in %.0f ms\n", reached, peers.size(),
                 ms_since(t0));
  }
  srv.residency.begin_load();
  try {
    CUDA_CHECK(cudaSetDevice(srv.device));
    srv.svc.load(soulx::utf8_path(srv.cfg.model_dir), srv.cfg.storage);
  } catch (const std::exception& e) {
    srv.svc.release();
    srv.residency.load_failed(e.what());
    throw;
  }
  out.ms = ms_since(t0);
  srv.residency.loaded(out.ms, srv.svc.weights_bytes());
  std::fprintf(stderr, "[soulxsinger] loaded (%s) in %.0f ms, weights_mib=%.1f\n", sx::storage_name(srv.cfg.storage),
               out.ms, double(srv.svc.weights_bytes()) / 1048576.0);
  std::fflush(stderr);
  return out;
}

nlohmann::json vram_json(int device) {
  const Vram v = query_vram(device);
  return {{"vram_mib", v.used_mb()}, {"vram_free_mb", v.free_mb}, {"vram_total_mb", v.total_mb}};
}

}  // namespace

std::unique_ptr<SoulXSingerServer, SoulXSingerServerDeleter> create_soulxsinger_server(
    const SoulXSingerServeConfig& cfg, int device) {
  if (cfg.model_dir.empty()) throw std::runtime_error("serve --soulxsinger: --model-dir is required");
  const fs::path root = soulx::utf8_path(cfg.model_dir);
  for (const char* sub : {"svc", "rmvpe", "whisper", "dit", "vocoder"}) {
    std::error_code ec;
    if (!fs::is_directory(root / sub, ec))
      throw std::runtime_error("serve --soulxsinger: missing " + (root / sub).string());
  }
  if (!(cfg.max_prompt_seconds > 0.0) || !(cfg.max_target_seconds > 0.0))
    throw std::runtime_error("serve --soulxsinger: clip limits must be > 0");
  if (cfg.max_target_seconds > sx::Svc::k_max_f0_seconds || cfg.max_target_seconds > soulx::k_max_target_seconds)
    throw std::runtime_error("serve --soulxsinger: --soulxsinger-max-seconds above the engine's 300 s F0 limit");
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<SoulXSingerServer, SoulXSingerServerDeleter>(new SoulXSingerServer());
  srv->cfg = cfg;
  srv->device = device;
  if (cfg.preload) {
    std::lock_guard<std::mutex> lock(srv->mu);
    const Loaded l = ensure_loaded(*srv);
    std::fprintf(stderr, "[soulxsinger] resident: dtype=%s cold_load_ms=%.0f vram_used_mib=%.0f\n",
                 sx::storage_name(cfg.storage), l.ms, query_vram(device).used_mb());
    std::fflush(stderr);
  }
  return srv;
}

nlohmann::json soulxsinger_health(SoulXSingerServer& srv, int device, const std::string& gpu_name) {
  const Vram v = query_vram(device);
  soulx::HealthView view;
  view.port = srv.cfg.port;
  view.uptime_s = ms_since(srv.started) / 1000.0;
  view.busy = srv.busy.load();
  view.dtype = sx::storage_name(srv.cfg.storage);
  view.gpu = gpu_name;
  view.model_dir = srv.cfg.model_dir;
  view.vram_used_mib = v.used_mb();
  view.vram_free_mib = v.free_mb;
  view.vram_total_mib = v.total_mb;
  view.peers = srv.cfg.peer_ports;
  return soulx::health_json(srv.residency, view);
}

nlohmann::json soulxsinger_yield(SoulXSingerServer& srv, int device) {
  const auto t0 = Clock::now();
  std::lock_guard<std::mutex> lock(srv.mu);
  const bool was_ready = srv.residency.ready();
  CUDA_CHECK(cudaSetDevice(device));
  srv.svc.release();
  srv.residency.yielded();
  nlohmann::json out = {{"ok", true},
                        {"model", soulx::k_model},
                        {"yielded", true},
                        {"was_loaded", was_ready},
                        {"state", soulx::phase_name(srv.residency.phase())},
                        {"ms", ms_since(t0)}};
  out.update(vram_json(device));
  return out;
}

nlohmann::json soulxsinger_load(SoulXSingerServer& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  BusyGuard busy(srv.busy);
  const Loaded l = ensure_loaded(srv);
  nlohmann::json out = {{"ok", true},
                        {"model", soulx::k_model},
                        {"state", soulx::phase_name(srv.residency.phase())},
                        {"load_ms", l.ms},
                        {"peer_yields", l.peers},
                        {"resident_weights_mib", double(srv.residency.weights_bytes()) / 1048576.0}};
  out.update(vram_json(device));
  return out;
}

nlohmann::json soulxsinger_convert(SoulXSingerServer& srv, const std::string& body_json, int device) {
  const auto wall_t0 = Clock::now();
  const soulx::Job job = soulx::parse_job(nlohmann::json::parse(body_json), srv.cfg.allowed_roots);

  auto t0 = Clock::now();
  std::vector<float> prompt, target;
  {
    const soulx::DecodeSlot slot(srv.decodes);
    prompt = mono_24k(read_input(job.prompt_path, job.prompt_bytes), "prompt audio", srv.cfg.max_prompt_seconds);
    target = mono_24k(read_input(job.target_path, job.target_bytes), "target audio", srv.cfg.max_target_seconds);
  }
  const double decode_ms = ms_since(t0);

  sx::SvcOptions options;
  options.steps = job.steps;
  options.cfg = job.cfg;
  options.pitch_shift = job.pitch_shift;
  options.auto_shift = soulx::uses_auto_shift(job);
  options.seed = job.seed;

  sx::SvcResult result;
  Loaded load;
  double convert_ms = 0.0;
  {
    std::lock_guard<std::mutex> lock(srv.mu);
    BusyGuard busy(srv.busy);
    CUDA_CHECK(cudaSetDevice(device));
    load = ensure_loaded(srv);
    t0 = Clock::now();
    result = srv.svc.convert(prompt, target, options);
    convert_ms = ms_since(t0);
    srv.residency.rendered();
  }

  const PeakStats peak = limit_peak(result.audio, job.ceiling_dbfs);
  t0 = Clock::now();
  const std::string wav = soulx::wav_pcm16(result.audio, soulx::k_sample_rate);
  fs::path written;
  if (!job.output_path.empty())
    written = soulx::write_output(job.output_path, wav, srv.cfg.allowed_roots, {job.prompt_path, job.target_path});
  const double write_ms = ms_since(t0);

  const double audio_s = double(result.audio.size()) / double(soulx::k_sample_rate);
  const double wall_ms = ms_since(wall_t0);
  nlohmann::json resp = {{"ok", true},
                         {"model", soulx::k_model},
                         {"dtype", sx::storage_name(srv.cfg.storage)},
                         {"sample_rate", soulx::k_sample_rate},
                         {"duration_s", audio_s},
                         {"ms", wall_ms},
                         {"rtf", audio_s > 0.0 ? convert_ms / 1000.0 / audio_s : 0.0},
                         {"wall_rtf", audio_s > 0.0 ? wall_ms / 1000.0 / audio_s : 0.0},
                         {"shift_used", result.pitch_shift},
                         {"auto_shift", options.auto_shift},
                         {"steps", job.steps},
                         {"cfg", job.cfg},
                         {"seed", job.seed},
                         {"peak_dbfs", peak.peak_out_dbfs},
                         {"limiter",
                          {{"ceiling_dbfs", job.ceiling_dbfs},
                           {"peak_in_dbfs", peak.peak_in_dbfs},
                           {"peak_out_dbfs", peak.peak_out_dbfs},
                           {"gain_db", peak.gain_db},
                           {"limited", peak.limited}}},
                         {"timing",
                          {{"decode_ms", decode_ms},
                           {"load_ms", load.ms},
                           {"convert_ms", convert_ms},
                           {"write_ms", write_ms}}},
                         {"format", "pcm16"}};
  if (!load.peers.empty()) resp["peer_yields"] = load.peers;
  if (!written.empty()) resp["output_path"] = written.string();
  if (job.return_base64) resp["wav_base64"] = soulx::base64_encode(wav);
  resp.update(vram_json(device));
  return resp;
}

int soulxsinger_error_status(const std::exception& e) { return soulx::error_status(e); }

}  // namespace h3::cli
