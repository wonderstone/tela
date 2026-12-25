// DiffRhythm 2 resident HTTP service (:18710): the block flow-matching DiT and the BigVGAN vocoder load once and every
// /generate runs hot: lyric ids + MuQ-MuLan style -> sample_block_cache -> decode_audio -> fake stereo -> peak ceiling.
// /yield frees the GPU for a peer and the next request reloads lazily. Request parsing and the lifecycle live in
// diffrhythm2_service.h.
#include "diffrhythm2_serve.h"

#include "core/check.h"
#include "diffrhythm2_service.h"
#include "h3/diffrhythm2_dit.h"
#include "h3/diffrhythm2_text_encoder.h"
#include "h3/diffrhythm2_vocoder.h"
#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;
namespace model = h3::diffrhythm2;
using Clock = std::chrono::steady_clock;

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
  Vram v;
  v.free_mb = double(free_bytes) / mb;
  v.total_mb = double(total_bytes) / mb;
  return v;
}

fs::path utf8_to_path(const std::string& raw) {
  return fs::path(std::u8string(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
}

class GpuBackend final : public dr2::Backend {
 public:
  GpuBackend(const Diffrhythm2ServeConfig& cfg, int device, fs::path dit_dir, fs::path vocoder_dir,
             fs::path text_encoder_dir)
      : device_(device),
        dit_dir_(std::move(dit_dir)),
        vocoder_dir_(std::move(vocoder_dir)),
        text_encoder_dir_(std::move(text_encoder_dir)) {
    options_.storage = model::parse_storage(cfg.dtype);
    const model::DitConfig dc = model::load_dit_config(dit_dir_ / "config.json");
    const model::VocoderConfig vc = model::load_vocoder_config(vocoder_dir_ / "config.json");
    dr2::check_channels(dc.mel_dim, vc.in_channels);  // before readiness: a mismatched pair never serves
    dr2::check_max_duration(cfg.max_duration);
    limits_.style_dim = dc.cond_dim;
    limits_.max_token_id = dc.text_num_embeds;
    limits_.min_frames = vc.chunk_frames;
    limits_.max_duration_s = cfg.max_duration;
    limits_.allowed_roots = cfg.allowed_roots;
    const model::TextFrontendStatus tf = model::probe_text_encoder(text_encoder_dir_, dc.cond_dim);
    limits_.text_encoder_ready = tf.ready;
    limits_.text_encoder_error = tf.error;
    limits_.lyric_g2p_ready = tf.lyric_g2p_ready;
    limits_.lyric_g2p_error = tf.lyric_g2p_error;
  }

  void load() override {
    CUDA_CHECK(cudaSetDevice(device_));
    if (!dit_.loaded()) {
      const auto t = Clock::now();
      dit_.load(dit_dir_, options_);
      std::fprintf(stderr, "[diffrhythm2] dit loaded (%s, %.0f MiB) in %.0f ms\n",
                   model::storage_name(options_.storage), double(dit_.weights_bytes()) / 1048576.0, ms_since(t));
    }
    if (!vocoder_.loaded()) {
      const auto t = Clock::now();
      vocoder_.load(vocoder_dir_);
      std::fprintf(stderr, "[diffrhythm2] vocoder loaded (%.0f MiB) in %.0f ms\n",
                   double(vocoder_.weights_bytes()) / 1048576.0, ms_since(t));
    }
    if (limits_.text_encoder_ready && !text_encoder_.loaded()) {
      const auto t = Clock::now();
      text_encoder_.load(text_encoder_dir_, limits_.style_dim);
      std::fprintf(stderr, "[diffrhythm2] text_encoder loaded (cpu, %.0f MiB, lyric_g2p=%s) in %.0f ms\n",
                   double(text_encoder_.weights_bytes()) / 1048576.0,
                   text_encoder_.lyric_g2p_loaded() ? "on" : "off", ms_since(t));
    }
    weights_bytes_.store(dit_.weights_bytes() + vocoder_.weights_bytes());
    text_encoder_bytes_.store(text_encoder_.weights_bytes());
    std::fflush(stderr);
  }

  void release() override {
    CUDA_CHECK(cudaSetDevice(device_));
    dit_.release();
    vocoder_.release();
    text_encoder_.release();
    weights_bytes_.store(0);
    text_encoder_bytes_.store(0);
  }

  dr2::Clip render(const dr2::Request& r) override {
    CUDA_CHECK(cudaSetDevice(device_));
    double peak_used_mb = 0.0;
    const auto sample_vram = [&] { peak_used_mb = std::max(peak_used_mb, query_vram(device_).used_mb()); };
    std::vector<std::int32_t> ids = r.token_ids;
    std::vector<float> style = r.style;
    double text_encode_ms = 0.0;
    if (r.source == dr2::CondSource::cond_path) {
      dr2::read_cond(dr2::detail::confine(r.cond_path, "'cond_path'", limits_.allowed_roots), limits_, ids, style);
    } else if (r.source == dr2::CondSource::text) {
      if (!text_encoder_.loaded())
        throw std::invalid_argument("diffrhythm2: " + (limits_.text_encoder_error.empty()
                                                           ? model::missing_text_encoder_error(text_encoder_dir_, "not loaded")
                                                           : limits_.text_encoder_error));
      const auto te0 = Clock::now();
      style = text_encoder_.encode_style(r.style_text);
      ids = text_encoder_.encode_lyrics(r.lyrics, r.instrumental, limits_.max_token_id, limits_.max_tokens);
      text_encode_ms = ms_since(te0);
    }
    dr2::check_conditioning(ids, style, limits_, r.source == dr2::CondSource::text);

    auto t0 = Clock::now();
    model::Song song;
    song.text = ids;
    song.style = style;
    song.max_frames = r.max_frames;
    dit_.prepare(song);
    const double prepare_ms = ms_since(t0);

    t0 = Clock::now();
    model::Sampling sampling;
    sampling.steps = r.steps;
    sampling.cfg_strength = float(r.cfg);
    sampling.seed = r.seed;
    sampling.batched_cfg = r.batched_cfg;
    std::vector<float> latent = dit_.sample(sampling);
    const double dit_ms = ms_since(t0);
    sample_vram();

    const int frames = dr2::fit_latent(latent, dit_.config().mel_dim, r.max_frames);  // drop the block round-up
    if (frames < vocoder_.config().chunk_frames)
      throw std::runtime_error("diffrhythm2: the song ended after " + std::to_string(frames) +
                               " latent frames, shorter than one vocoder chunk (" +
                               std::to_string(vocoder_.config().chunk_frames) + ")");
    dr2::check_handoff(latent, frames, vocoder_.config().in_channels);
    t0 = Clock::now();
    const std::vector<float> mono = vocoder_.decode(latent.data(), frames);
    const double vocoder_ms = ms_since(t0);
    sample_vram();

    dr2::Clip clip;
    clip.sample_rate = vocoder_.config().sample_rate;
    clip.channels = r.fake_stereo ? 2 : 1;
    clip.interleaved = r.fake_stereo ? model::fake_stereo(mono, clip.sample_rate) : mono;
    const double audio_s = double(mono.size()) / double(clip.sample_rate);
    const double total_ms = text_encode_ms + prepare_ms + dit_ms + vocoder_ms;
    clip.metrics = {{"cond_source", dr2::cond_source_name(r.source)},
                    {"text_encode_ms", text_encode_ms},
                    {"prepare_ms", prepare_ms},
                    {"dit_ms", dit_ms},
                    {"vocoder_ms", vocoder_ms},
                    {"total_ms", total_ms},
                    {"rtf", audio_s > 0.0 ? total_ms / 1000.0 / audio_s : 0.0},
                    {"latent_frames", frames},
                    {"max_frames", r.max_frames},
                    {"ended_early", frames < r.max_frames},
                    {"text_tokens", ids.size()},
                    {"instrumental", r.instrumental},
                    {"peak_vram_used_mib", peak_used_mb}};
    return clip;
  }

  const dr2::Limits& limits() const { return limits_; }
  const char* storage() const { return model::storage_name(options_.storage); }
  std::size_t weights_bytes() const { return weights_bytes_.load(); }
  std::size_t text_encoder_bytes() const { return text_encoder_bytes_.load(); }
  const fs::path& dit_dir() const { return dit_dir_; }
  const fs::path& vocoder_dir() const { return vocoder_dir_; }
  const fs::path& text_encoder_dir() const { return text_encoder_dir_; }

 private:
  int device_ = 0;
  fs::path dit_dir_, vocoder_dir_, text_encoder_dir_;
  model::LoadOptions options_;
  dr2::Limits limits_;
  model::Dit dit_;
  model::Vocoder vocoder_;
  model::TextEncoder text_encoder_;
  std::atomic<std::size_t> weights_bytes_{0};
  std::atomic<std::size_t> text_encoder_bytes_{0};
};

// Re-confines the output right before creating its folders and again before the open, so a link planted between
// parsing and writing is refused.
void write_clip(const dr2::Request& r, const dr2::Clip& clip, const std::vector<std::string>& roots) {
  audio_codec::AudioBuffer audio;
  audio.channels = clip.channels;
  audio.frames = int(clip.interleaved.size() / std::size_t(clip.channels));
  audio.sample_rate = clip.sample_rate;
  audio.planar.resize(clip.interleaved.size());
  for (int i = 0; i < audio.frames; ++i)
    for (int ch = 0; ch < clip.channels; ++ch)
      audio.planar[std::size_t(ch) * audio.frames + i] = clip.interleaved[std::size_t(i) * clip.channels + ch];
  fs::path out = dr2::detail::confine(r.out, "'output_path'", roots);
  if (out.has_parent_path()) fs::create_directories(out.parent_path());
  out = dr2::detail::confine(out, "'output_path'", roots);
  audio_codec::write_audio(out, audio, r.float32_wav, r.mp3_kbps);
}

}  // namespace

struct Diffrhythm2Server {
  Diffrhythm2ServeConfig cfg;
  int device = 0;
  int port = k_diffrhythm2_port;
  std::unique_ptr<GpuBackend> backend;
  std::unique_ptr<dr2::Service> service;
};

void Diffrhythm2ServerDeleter::operator()(Diffrhythm2Server* p) const { delete p; }

std::unique_ptr<Diffrhythm2Server, Diffrhythm2ServerDeleter> create_diffrhythm2_server(
    const Diffrhythm2ServeConfig& cfg, int device, int port) {
  const fs::path root = utf8_to_path(cfg.model_dir);
  const fs::path dit_dir = cfg.dit_dir.empty() ? root / "dit" : utf8_to_path(cfg.dit_dir);
  const fs::path vocoder_dir = cfg.vocoder_dir.empty() ? root / "vocoder" : utf8_to_path(cfg.vocoder_dir);
  const fs::path text_encoder_dir =
      cfg.text_encoder_dir.empty() ? (root.empty() ? fs::path{} : root / "text_encoder") : utf8_to_path(cfg.text_encoder_dir);
  if (cfg.model_dir.empty() && (cfg.dit_dir.empty() || cfg.vocoder_dir.empty()))
    throw std::runtime_error("serve --diffrhythm2: --diffrhythm2-model-dir (or both --diffrhythm2-dit and "
                             "--diffrhythm2-vocoder) is required");
  for (const fs::path& dir : {dit_dir, vocoder_dir}) {
    std::error_code ec;
    if (!fs::is_regular_file(dir / "config.json", ec) || !fs::is_regular_file(dir / "weights.safetensors", ec))
      throw std::runtime_error("serve --diffrhythm2: " + dir.string() + " needs config.json and weights.safetensors");
  }
  dr2::check_max_duration(cfg.max_duration);  // --diffrhythm2-max-duration: finite, in (0, 600] s
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<Diffrhythm2Server, Diffrhythm2ServerDeleter>(new Diffrhythm2Server());
  srv->cfg = cfg;
  srv->device = device;
  srv->port = port;
  srv->backend = std::make_unique<GpuBackend>(cfg, device, dit_dir, vocoder_dir, text_encoder_dir);
  srv->service = std::make_unique<dr2::Service>(*srv->backend);
  if (!srv->backend->limits().text_encoder_ready) {
    std::fprintf(stderr, "[diffrhythm2] text_encoder not ready (natural-language /generate will fail closed): %s\n",
                 srv->backend->limits().text_encoder_error.c_str());
    std::fflush(stderr);
  }
  if (cfg.preload) {
    const double load_ms = srv->service->load();
    std::fprintf(stderr, "[diffrhythm2] resident: dit=%s cold_load_ms=%.0f vram_used_mib=%.0f port=%d\n",
                 srv->backend->storage(), load_ms, query_vram(device).used_mb(), port);
    std::fflush(stderr);
  }
  return srv;
}

nlohmann::json diffrhythm2_health(Diffrhythm2Server& srv, const std::string& gpu_name) {
  const Vram v = query_vram(srv.device);
  const dr2::Limits& lim = srv.backend->limits();
  nlohmann::json j = srv.service->health();
  j["ok"] = true;
  j["model"] = dr2::k_model;
  j["mode"] = "diffrhythm2";
  j["port"] = srv.port;
  j["gpu"] = gpu_name;
  j["vram_mib"] = v.used_mb();
  j["vram_free_mb"] = v.free_mb;
  j["vram_total_mb"] = v.total_mb;
  j["storage"] = srv.backend->storage();
  j["weights_mib"] = double(srv.backend->weights_bytes()) / 1048576.0;
  j["text_encoder_mib"] = double(srv.backend->text_encoder_bytes()) / 1048576.0;
  j["dit_dir"] = srv.backend->dit_dir().string();
  j["vocoder_dir"] = srv.backend->vocoder_dir().string();
  j["text_encoder_dir"] = srv.backend->text_encoder_dir().string();
  j["peak_dbfs"] = dr2::k_default_peak_dbfs;
  j["defaults"] = {{"steps", dr2::k_default_steps},
                   {"cfg_scale", dr2::k_default_cfg},
                   {"duration_s", std::min(dr2::k_default_duration_s, lim.max_duration_s)},
                   {"max_duration_s", lim.max_duration_s},
                   {"sample_rate", 48000},
                   {"fake_stereo", true},
                   {"batched_cfg", true}};
  j["frontend"] = {{"token_ids", true},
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
  return j;
}

nlohmann::json diffrhythm2_yield(Diffrhythm2Server& srv, const std::string& body_json) {
  std::string reason = "yield";
  if (!body_json.empty()) {
    const nlohmann::json body = nlohmann::json::parse(body_json);
    if (body.is_object()) {
      if (const auto it = body.find("reason"); it != body.end() && it->is_string()) reason = it->get<std::string>();
      else if (const auto peer = body.find("peer"); peer != body.end() && peer->is_string())
        reason = "peer " + peer->get<std::string>();
    }
  }
  const auto t0 = Clock::now();
  const bool was_resident = srv.service->yield(reason.substr(0, 200));
  const Vram v = query_vram(srv.device);
  std::fprintf(stderr, "[diffrhythm2] yielded (%s) in %.0f ms, vram_used_mib=%.0f\n", reason.c_str(), ms_since(t0),
               v.used_mb());
  std::fflush(stderr);
  return {{"ok", true},           {"yielded", true},    {"was_resident", was_resident}, {"state", "unloaded"},
          {"yield_ms", ms_since(t0)}, {"vram_mib", v.used_mb()}, {"vram_free_mb", v.free_mb},
          {"vram_total_mb", v.total_mb}};
}

nlohmann::json diffrhythm2_load(Diffrhythm2Server& srv) {
  const double load_ms = srv.service->load();
  const Vram v = query_vram(srv.device);
  return {{"ok", true}, {"load_ms", load_ms}, {"state", dr2::phase_name(srv.service->phase())},
          {"vram_mib", v.used_mb()}, {"vram_free_mb", v.free_mb}, {"vram_total_mb", v.total_mb}};
}

nlohmann::json diffrhythm2_generate(Diffrhythm2Server& srv, const std::string& body_json) {
  const auto wall_t0 = Clock::now();
  const dr2::Request request = dr2::parse_request(nlohmann::json::parse(body_json), srv.backend->limits());
  dr2::Service::Result result = srv.service->render(request);
  dr2::Clip& clip = result.clip;

  const PeakStats peak = limit_peak(clip.interleaved, request.peak_dbfs);
  const auto write_t0 = Clock::now();
  nlohmann::json reply = {{"ok", true}, {"model", dr2::k_model}};
  if (!request.out.empty()) {
    write_clip(request, clip, srv.backend->limits().allowed_roots);
    reply["out"] = request.out.string();
    reply["output_path"] = request.out.string();
  }
  if (request.base64) {
    reply["audio_base64"] = dr2::base64(dr2::wav_bytes(clip.interleaved, clip.channels, clip.sample_rate,
                                                       request.float32_wav));
    reply["audio_mime"] = "audio/wav";
  }
  const double write_ms = ms_since(write_t0);
  const double audio_s = double(clip.interleaved.size() / std::size_t(clip.channels)) / double(clip.sample_rate);
  nlohmann::json metrics = clip.metrics;
  metrics["load_ms"] = result.load_ms;
  metrics["write_ms"] = write_ms;
  metrics["wall_ms"] = ms_since(wall_t0);
  const Vram v = query_vram(srv.device);
  reply["format"] = request.float32_wav ? "f32" : "pcm16";
  reply["seed"] = request.seed;
  reply["sample_rate"] = clip.sample_rate;
  reply["channels"] = clip.channels;
  reply["duration_s"] = audio_s;
  reply["steps"] = request.steps;
  reply["cfg_scale"] = request.cfg;
  reply["batched_cfg"] = request.batched_cfg;
  reply["storage"] = srv.backend->storage();
  reply["reloaded"] = result.load_ms > 0.0;
  reply["limiter"] = {{"ceiling_dbfs", request.peak_dbfs},
                      {"peak_in_dbfs", peak.peak_in_dbfs},
                      {"peak_out_dbfs", peak.peak_out_dbfs},
                      {"gain_db", peak.gain_db},
                      {"limited", peak.limited}};
  reply["metrics"] = metrics;
  reply["vram_mib"] = v.used_mb();
  reply["vram_free_mb"] = v.free_mb;
  reply["vram_total_mb"] = v.total_mb;
  return reply;
}

}  // namespace h3::cli
