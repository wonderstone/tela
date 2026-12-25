// SongGeneration (LeVo) resident HTTP service (:18700): the LeLM, native Qwen2 text conditioner, Flow1dVAESeparate
// decoder and Stable Audio VAE load once (16-bit LM / estimator storage by default) and every /generate runs hot:
// text prompt / condition rows -> LeLM tokens -> vocal + bgm codes -> flow latents -> 48 kHz stereo -> peak ceiling.
// Between songs the LM's K/V caches are freed, so an idle service holds the weights only. /yield frees the GPU for a
// peer and the next request reloads lazily. Request parsing and the lifecycle live in songgen_service.h.
#include "songgen_serve.h"

#include "core/check.h"
#include "h3/songgen_conditioner.h"
#include "h3/songgen_e2e.h"
#include "h3/songgen_flow_vae.h"
#include "h3/songgen_lm.h"
#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"
#include "songgen_service.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;
namespace songgen = h3::songgen;
using Clock = std::chrono::steady_clock;

constexpr int k_prefix_reserve = 1024;  // condition rows (the release pads them to 300 + 252 + 50)
constexpr double k_mib = 1024.0 * 1024.0;

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Vram {
  double free_mb = 0.0, total_mb = 0.0;
  double used_mb() const { return total_mb - free_mb; }
};

Vram query_vram(int device) {
  CUDA_CHECK(cudaSetDevice(device));
  std::size_t free_bytes = 0, total_bytes = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
  Vram v;
  v.free_mb = double(free_bytes) / k_mib;
  v.total_mb = double(total_bytes) / k_mib;
  return v;
}

fs::path utf8_to_path(const std::string& raw) {
  return fs::path(std::u8string(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
}

// Row k of codes [depth, frames].
std::vector<std::int32_t> codebook_row(const songgen::lm::Result& r, int k) {
  const auto first = r.codes.begin() + std::ptrdiff_t(std::size_t(k) * std::size_t(r.frames));
  return std::vector<std::int32_t>(first, first + r.frames);
}

class GpuBackend final : public sg::Backend {
 public:
  GpuBackend(const SonggenServeConfig& cfg, int device, fs::path root)
      : device_(device), root_(std::move(root)), storage_(songgen::parse_storage(cfg.dtype)) {
    const songgen::lm::Config lc = songgen::lm::read_config(root_ / "lm");
    const songgen::flow_vae::FlowConfig fc = songgen::flow_vae::read_flow_config(root_ / "flow_septoken");
    if (!fc.has_estimator)
      throw std::runtime_error("serve --songgen: " + (root_ / "flow_septoken").string() +
                               " has no estimator config (re-run tools/convert_songgen_weights.py)");
    if (lc.frame_rate != sg::k_frame_rate)
      throw std::runtime_error("serve --songgen: lm frame_rate " + std::to_string(lc.frame_rate) + " != 25");
    limits_.max_duration_s = std::min(cfg.max_duration, lc.max_dur);
    limits_.allowed_roots = cfg.allowed_roots;
    for (const songgen::flow_vae::RvqGroup& g : fc.rvq) {
      if (g.prefix == fc.vocal_prefix) limits_.vocal_codebook = g.codebook_size;
      if (g.prefix == fc.bgm_prefix) limits_.bgm_codebook = g.codebook_size;
    }
    options_.lm.storage = storage_;
    options_.flow_storage = storage_;
    options_.lm.capacity =
        int(std::ceil(limits_.max_duration_s * lc.frame_rate)) + lc.max_delay() + 1 + k_prefix_reserve;
    const fs::path explicit_tok = cfg.tokenizer_dir.empty() ? fs::path{} : utf8_to_path(cfg.tokenizer_dir);
    if (!explicit_tok.empty()) {
      tokenizer_dir_ = songgen::find_tokenizer_dir(root_, explicit_tok);
      limits_.text_frontend_ready = true;
      options_.load_conditioner = true;
      options_.tokenizer_dir = tokenizer_dir_;
    } else {
      try {
        tokenizer_dir_ = songgen::find_tokenizer_dir(root_);
        limits_.text_frontend_ready = true;
        options_.load_conditioner = true;
        options_.tokenizer_dir = tokenizer_dir_;
      } catch (const std::exception& e) {
        limits_.text_frontend_ready = false;
        limits_.text_frontend_error = e.what();
        options_.load_conditioner = false;
      }
    }
  }

  void load() override {
    CUDA_CHECK(cudaSetDevice(device_));
    if (loaded()) return;
    const auto t = Clock::now();
    pipeline_.load(root_, options_);
    pipeline_.lm().trim();  // the caches are planned per song
    lm_bytes_.store(pipeline_.lm().weights_bytes());
    flow_bytes_.store(pipeline_.flow().weights_bytes());
    vae_bytes_.store(pipeline_.vae().weights_bytes());
    std::fprintf(stderr,
                 "[songgen] loaded (lm %s %.0f MiB, flow %s %.0f MiB, vae f32 %.0f MiB, text=%s) in %.0f ms\n",
                 songgen::storage_name(storage_), double(lm_bytes_.load()) / k_mib, songgen::storage_name(storage_),
                 double(flow_bytes_.load()) / k_mib, double(vae_bytes_.load()) / k_mib,
                 pipeline_.conditioner().loaded() ? tokenizer_dir_.string().c_str() : "unavailable", ms_since(t));
    std::fflush(stderr);
  }

  void release() override {
    CUDA_CHECK(cudaSetDevice(device_));
    pipeline_.release();
    lm_bytes_.store(0);
    flow_bytes_.store(0);
    vae_bytes_.store(0);
  }

  sg::Song render(const sg::Request& r) override {
    CUDA_CHECK(cudaSetDevice(device_));
    double peak_used_mb = 0.0;
    const auto sample_vram = [&] { peak_used_mb = std::max(peak_used_mb, query_vram(device_).used_mb()); };
    sg::Song song;
    std::vector<std::int32_t> vocal, bgm;
    nlohmann::json metrics = nlohmann::json::object();

    if (r.source == sg::Source::text || r.source == sg::Source::conditions) {
      songgen::lm::Model& lm = pipeline_.lm();
      const songgen::lm::Config& lc = lm.config();
      songgen::lm::Request lr = r.source == sg::Source::text ? build_text_request(r, lc, metrics) : read_request(r, lc);
      const auto t0 = Clock::now();
      songgen::lm::Result tokens;
      try {
        tokens = songgen::lm::generate(lm, lr);
        sample_vram();
      } catch (...) {
        lm.trim();
        throw;
      }
      lm.trim();
      metrics["lm_ms"] = ms_since(t0);
      metrics["lm_prefill_ms"] = tokens.prefill_ms;
      metrics["lm_decode_ms"] = tokens.decode_ms;
      metrics["lm_steps"] = tokens.steps;
      metrics["lm_ms_per_step"] = tokens.decode_ms / double(std::max(1, tokens.steps));
      if (tokens.code_depth < 3 || tokens.frames <= 0)
        throw std::runtime_error("songgen: the LM returned no vocal / bgm tokens");
      vocal = codebook_row(tokens, 1);
      bgm = codebook_row(tokens, 2);
      song.finish = tokens.finish;
    } else {
      vocal = r.vocal;
      bgm = r.bgm;
      song.finish = "codes";
    }
    song.frames = int(vocal.size());

    songgen::flow_vae::DecodeOptions decode;
    decode.steps = r.steps;
    decode.guidance = r.flow_cfg;
    decode.seed = r.seed;
    double flow_ms = 0.0, vae_ms = 0.0;
    int windows = 0, samples = 0;
    const auto run = [&](songgen::Output output, const char* name) {
      songgen::flow_vae::DecodeResult d = pipeline_.decode_tracks(vocal, bgm, output, decode);
      sample_vram();
      flow_ms += d.flow_ms;
      vae_ms += d.vae_ms;
      windows += d.windows;
      samples = d.samples;
      song.stems.push_back(sg::Stem{name, std::move(d.audio)});
    };
    switch (r.mode) {
      case sg::Mode::mixed: run(songgen::Output::mixed, "mixed"); break;
      case sg::Mode::vocal: run(songgen::Output::vocal, "vocal"); break;
      case sg::Mode::bgm: run(songgen::Output::bgm, "bgm"); break;
      case sg::Mode::separate:
        run(songgen::Output::mixed, "mixed");
        run(songgen::Output::vocal, "vocal");
        run(songgen::Output::bgm, "bgm");
        break;
    }
    song.channels = pipeline_.vae().audio_channels();
    song.sample_rate = pipeline_.vae().sample_rate();
    if (r.return_codes) {
      song.vocal = std::move(vocal);
      song.bgm = std::move(bgm);
    }
    const double audio_s = double(samples) / double(song.sample_rate);
    const double cond_ms = metrics.value("cond_ms", 0.0);
    const double lm_ms = metrics.value("lm_ms", 0.0);
    const double total_ms = cond_ms + lm_ms + flow_ms + vae_ms;
    metrics["flow_ms"] = flow_ms;
    metrics["vae_ms"] = vae_ms;
    metrics["windows"] = windows;
    metrics["decodes"] = int(song.stems.size());
    metrics["total_ms"] = total_ms;
    metrics["audio_s"] = audio_s;
    metrics["rtf"] = audio_s > 0.0 ? total_ms / 1000.0 / audio_s : 0.0;
    metrics["peak_vram_used_mib"] = peak_used_mb;
    song.metrics = std::move(metrics);
    return song;
  }

  bool loaded() {
    return pipeline_.lm().loaded() && pipeline_.flow().loaded() && pipeline_.vae().loaded() &&
           (!options_.load_conditioner || pipeline_.conditioner().loaded());
  }
  const sg::Limits& limits() const { return limits_; }
  const char* storage() const { return songgen::storage_name(storage_); }
  std::size_t lm_bytes() const { return lm_bytes_.load(); }
  std::size_t flow_bytes() const { return flow_bytes_.load(); }
  std::size_t vae_bytes() const { return vae_bytes_.load(); }
  const fs::path& root() const { return root_; }
  const fs::path& tokenizer_dir() const { return tokenizer_dir_; }

 private:
  void apply_sampling(const sg::Request& r, const songgen::lm::Config& lc, songgen::lm::Request& lr) {
    lr.frames = r.frames;
    lr.seed = r.seed;
    lr.sampling = songgen::lm::default_sampling(lc);
    lr.sampling.cfg_coef = r.cfg;
    if (r.temperature) lr.sampling.temperature = *r.temperature;
    if (r.top_k) lr.sampling.top_k = *r.top_k;
    if (r.top_p) lr.sampling.top_p = *r.top_p;
    const std::size_t dim = std::size_t(lc.dim);
    const int prefix_rows = int(std::max(lr.cond_prefix.size(), lr.uncond_prefix.size()) / dim);
    const int rows = prefix_rows + 1 + lr.frames + lc.max_delay();
    if (rows > pipeline_.lm().capacity())
      sg::reject("the conditions (" + std::to_string(prefix_rows) + " rows) plus " + std::to_string(lr.frames) +
                 " frames need " + std::to_string(rows) + " LM rows, more than the " +
                 std::to_string(pipeline_.lm().capacity()) + " this server planned (--songgen-max-duration)");
  }

  songgen::lm::Request build_text_request(const sg::Request& r, const songgen::lm::Config& lc,
                                          nlohmann::json& metrics) {
    if (!pipeline_.conditioner().loaded())
      sg::reject(limits_.text_frontend_error.empty() ? "songgen text conditioner is not loaded"
                                                     : limits_.text_frontend_error);
    const auto t0 = Clock::now();
    songgen::TextPrompt tp{r.style, r.lyrics, r.instrumental, r.mode == sg::Mode::bgm};
    songgen::ConditionRows rows = pipeline_.conditioner().encode(tp, r.cfg != 1.0);
    metrics["cond_ms"] = ms_since(t0);
    metrics["cond_rows"] = rows.rows;
    metrics["desc_tokens"] = rows.desc_tokens;
    metrics["type_tokens"] = rows.type_tokens;
    songgen::lm::Request lr;
    lr.cond_prefix = std::move(rows.cond_prefix);
    lr.cond_track = std::move(rows.cond_track);
    lr.uncond_prefix = std::move(rows.uncond_prefix);
    lr.uncond_track = std::move(rows.uncond_track);
    lr.banned_mixed = std::move(rows.banned_mixed);
    apply_sampling(r, lc, lr);
    return lr;
  }

  // The conditions file -> an LM request; a file the LM cannot take is the client's error (HTTP 400).
  songgen::lm::Request read_request(const sg::Request& r, const songgen::lm::Config& lc) {
    std::error_code ec;
    if (!fs::is_regular_file(r.conditions, ec))
      sg::reject("'conditions_path' " + r.conditions.string() + " is not a file");
    songgen::lm::Request lr;
    try {
      songgen::read_conditions(r.conditions, lc.dim, lr);
    } catch (const std::exception& e) {
      sg::reject(std::string("'conditions_path': ") + e.what());
    }
    if (r.cfg != 1.0 && lr.uncond_prefix.empty() && !lr.cond_prefix.empty())
      sg::reject("'cfg_scale' != 1 needs uncond_prefix / uncond_track rows in the conditions file (or send "
                 "\"cfg_scale\": 1)");
    apply_sampling(r, lc, lr);
    return lr;
  }

  int device_ = 0;
  fs::path root_;
  fs::path tokenizer_dir_;
  songgen::Storage storage_ = songgen::Storage::bf16;
  songgen::PipelineOptions options_;
  sg::Limits limits_;
  songgen::Pipeline pipeline_;
  std::atomic<std::size_t> lm_bytes_{0}, flow_bytes_{0}, vae_bytes_{0};
};

void write_stem(const fs::path& path, std::vector<float>&& planar, const sg::Song& song, const sg::Request& r) {
  audio_codec::AudioBuffer audio;
  audio.channels = song.channels;
  audio.sample_rate = song.sample_rate;
  audio.frames = int(planar.size() / std::size_t(song.channels));
  audio.planar = std::move(planar);
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  audio_codec::write_audio(path, audio, r.float32_wav, r.mp3_kbps);
}

}  // namespace

struct SonggenServer {
  SonggenServeConfig cfg;
  int device = 0;
  int port = k_songgen_port;
  std::unique_ptr<GpuBackend> backend;
  std::unique_ptr<sg::Service> service;
};

void SonggenServerDeleter::operator()(SonggenServer* p) const { delete p; }

std::unique_ptr<SonggenServer, SonggenServerDeleter> create_songgen_server(const SonggenServeConfig& cfg, int device,
                                                                           int port) {
  if (cfg.model_dir.empty()) throw std::runtime_error("serve --songgen: --songgen-model-dir is required");
  const fs::path root = utf8_to_path(cfg.model_dir);
  const std::pair<const char*, const char*> files[] = {{"lm", "config.json"},
                                                       {"lm", "model.safetensors"},
                                                       {"flow_septoken", "config.json"},
                                                       {"flow_septoken", "model.safetensors"},
                                                       {"vae", "config.json"},
                                                       {"vae", "diffusion_pytorch_model.safetensors"}};
  for (const auto& [dir, file] : files) {
    std::error_code ec;
    if (!fs::is_regular_file(root / dir / file, ec))
      throw std::runtime_error("serve --songgen: " + (root / dir / file).string() +
                               " is missing (convert with tools/convert_songgen_weights.py)");
  }
  if (!(cfg.max_duration >= sg::k_min_duration_s))
    throw std::runtime_error("serve --songgen: --songgen-max-duration must be >= 1 second");
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<SonggenServer, SonggenServerDeleter>(new SonggenServer());
  srv->cfg = cfg;
  srv->device = device;
  srv->port = port;
  srv->backend = std::make_unique<GpuBackend>(cfg, device, root);
  srv->service = std::make_unique<sg::Service>(*srv->backend);
  if (cfg.preload) {
    const double load_ms = srv->service->load();
    std::fprintf(stderr, "[songgen] resident: storage=%s cold_load_ms=%.0f vram_used_mib=%.0f port=%d\n",
                 srv->backend->storage(), load_ms, query_vram(device).used_mb(), port);
    std::fflush(stderr);
  }
  return srv;
}

nlohmann::json songgen_health(SonggenServer& srv, const std::string& gpu_name) {
  const Vram v = query_vram(srv.device);
  const sg::Limits& lim = srv.backend->limits();
  const double lm_mib = double(srv.backend->lm_bytes()) / k_mib, flow_mib = double(srv.backend->flow_bytes()) / k_mib;
  const double vae_mib = double(srv.backend->vae_bytes()) / k_mib;
  nlohmann::json j = srv.service->health();
  j["ok"] = true;
  j["model"] = sg::k_model;
  j["mode"] = "songgen";
  j["port"] = srv.port;
  j["gpu"] = gpu_name;
  j["vram_mib"] = v.used_mb();
  j["vram_free_mb"] = v.free_mb;
  j["vram_total_mb"] = v.total_mb;
  j["storage"] = {{"lm", srv.backend->storage()}, {"flow", srv.backend->storage()}, {"vae", "f32"}};
  j["weights_mib"] = lm_mib + flow_mib + vae_mib;
  j["weights"] = {{"lm_mib", lm_mib}, {"flow_mib", flow_mib}, {"vae_mib", vae_mib}};
  j["model_dir"] = srv.backend->root().string();
  j["peak_dbfs"] = sg::k_default_peak_dbfs;
  j["defaults"] = {{"steps", sg::k_default_steps},
                   {"cfg_scale", sg::k_default_cfg},
                   {"flow_cfg_scale", sg::k_default_flow_cfg},
                   {"duration_s", std::min(sg::k_default_duration_s, lim.max_duration_s)},
                   {"max_duration_s", lim.max_duration_s},
                   {"output_mode", "mixed"},
                   {"sample_rate", sg::k_sample_rate}};
  j["outputs"] = {"mixed", "vocal", "bgm", "separate"};
  const bool text_ready = lim.text_frontend_ready;
  j["frontend"] = {{"conditions_path", true}, {"codes", true},       {"text", text_ready},
                   {"style", text_ready},     {"lyrics", text_ready}, {"description", text_ready},
                   {"prompt_audio", false}};
  if (text_ready) {
    j["tokenizer_dir"] = srv.backend->tokenizer_dir().string();
  } else {
    j["frontend"]["text_error"] = lim.text_frontend_error;
  }
  return j;
}

nlohmann::json songgen_yield(SonggenServer& srv, const std::string& body_json) {
  std::string reason = "yield";
  if (!body_json.empty()) {
    const nlohmann::json body = nlohmann::json::parse(body_json);
    if (body.is_object()) {
      if (const auto it = body.find("reason"); it != body.end() && it->is_string()) reason = it->get<std::string>();
      else if (const auto peer = body.find("peer"); peer != body.end() && (peer->is_string() || peer->is_number()))
        reason = "peer " + (peer->is_string() ? peer->get<std::string>() : peer->dump());
    }
  }
  const auto t0 = Clock::now();
  const bool was_resident = srv.service->yield(reason.substr(0, 200));
  const Vram v = query_vram(srv.device);
  std::fprintf(stderr, "[songgen] yielded (%s) in %.0f ms, vram_used_mib=%.0f\n", reason.c_str(), ms_since(t0),
               v.used_mb());
  std::fflush(stderr);
  return {{"ok", true},           {"yielded", true},         {"was_resident", was_resident}, {"state", "unloaded"},
          {"yield_ms", ms_since(t0)}, {"vram_mib", v.used_mb()}, {"vram_free_mb", v.free_mb},
          {"vram_total_mb", v.total_mb}};
}

nlohmann::json songgen_load(SonggenServer& srv) {
  const double load_ms = srv.service->load();
  const Vram v = query_vram(srv.device);
  return {{"ok", true},           {"load_ms", load_ms},      {"state", sg::phase_name(srv.service->phase())},
          {"vram_mib", v.used_mb()}, {"vram_free_mb", v.free_mb}, {"vram_total_mb", v.total_mb}};
}

nlohmann::json songgen_generate(SonggenServer& srv, const std::string& body_json) {
  const auto wall_t0 = Clock::now();
  const sg::Request request = sg::parse_request(nlohmann::json::parse(body_json), srv.backend->limits());
  sg::Service::Result result = srv.service->render(request);
  sg::Song& song = result.song;

  const PeakStats peak = sg::limit_stems(song.stems, request.peak_dbfs);
  const auto write_t0 = Clock::now();
  nlohmann::json reply = {{"ok", true}, {"model", sg::k_model}};
  nlohmann::json outputs = nlohmann::json::object();
  for (std::size_t i = 0; i < song.stems.size(); ++i) {
    sg::Stem& stem = song.stems[i];
    if (request.base64)
      reply[i == 0 ? std::string("audio_base64") : stem.name + "_base64"] =
          sg::base64(sg::wav_bytes(stem.planar, song.channels, song.sample_rate, request.float32_wav));
    if (!request.out.empty()) {
      const fs::path& path = sg::output_for(request, stem.name);
      write_stem(path, std::move(stem.planar), song, request);
      outputs[stem.name] = path.string();
    }
  }
  if (!request.out.empty()) {
    reply["out"] = request.out.string();
    reply["output_path"] = request.out.string();
    reply["outputs"] = outputs;
  }
  if (request.base64) reply["audio_mime"] = "audio/wav";
  if (request.return_codes) {
    reply["vocal_codes"] = song.vocal;
    reply["bgm_codes"] = song.bgm;
  }
  const double write_ms = ms_since(write_t0);
  nlohmann::json metrics = song.metrics;
  metrics["load_ms"] = result.load_ms;
  metrics["write_ms"] = write_ms;
  metrics["wall_ms"] = ms_since(wall_t0);
  const Vram v = query_vram(srv.device);
  reply["source"] = sg::source_name(request.source);
  reply["output_mode"] = sg::mode_name(request.mode);
  reply["format"] = request.float32_wav ? "f32" : "pcm16";
  reply["seed"] = request.seed;
  reply["sample_rate"] = song.sample_rate;
  reply["channels"] = song.channels;
  reply["duration_s"] = metrics.value("audio_s", 0.0);
  reply["frames"] = song.frames;
  reply["finish"] = song.finish;
  reply["steps"] = request.steps;
  if (request.source != sg::Source::codes) reply["cfg_scale"] = request.cfg;
  if (request.source == sg::Source::text) reply["instrumental"] = request.instrumental;
  reply["flow_cfg_scale"] = request.flow_cfg;
  reply["storage"] = srv.backend->storage();
  reply["reloaded"] = result.load_ms > 0.0;
  reply["limiter"] = {{"ceiling_dbfs", request.peak_dbfs},
                      {"peak_in_dbfs", peak.peak_in_dbfs},
                      {"peak_out_dbfs", peak.peak_out_dbfs},
                      {"gain_db", peak.gain_db},
                      {"limited", peak.limited},
                      {"shared_across_outputs", song.stems.size() > 1}};
  reply["metrics"] = metrics;
  reply["vram_mib"] = v.used_mb();
  reply["vram_free_mb"] = v.free_mb;
  reply["vram_total_mb"] = v.total_mb;
  return reply;
}

}  // namespace h3::cli
