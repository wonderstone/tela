// ACE Music v1 Flash resident HTTP service: the looped LM, the DiT and the audio decoder load once (BF16 resident by
// default) and every /generate runs hot: plan -> music tokens -> flow sampling -> 48 kHz stereo -> peak ceiling -> file.
#include "acemusic_serve.h"

#include "core/check.h"
#include "h3/acemusic_decoder.h"
#include "h3/acemusic_dit.h"
#include "h3/acemusic_lm.h"
#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::cli {
namespace {

namespace fs = std::filesystem;
namespace ace = h3::acemusic;
namespace lm = h3::acemusic::lm;
using Clock = std::chrono::steady_clock;

constexpr const char* k_model_name = "acemusic-v1-flash";
constexpr int k_prompt_tokens = 512;  // dit.py _conditions: truncation max_length per text
constexpr int k_lyric_tokens = 2048;
constexpr int k_max_steps = 200;
constexpr double k_default_duration = 30.0;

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

// The release's options.py SAMPLING_DEFAULTS for the two stages this port runs.
lm::Recipes release_recipes() {
  lm::Recipes r = lm::default_recipes();
  r.plan = {.temperature = 1.0, .top_k = 30, .top_p = 0.9, .penalty = 1.0, .window = 0};
  r.music = {.temperature = 1.0, .top_k = 100, .top_p = 0.95, .penalty = 1.2, .window = 50};
  return r;
}

nlohmann::json recipe_json(const lm::Recipe& r) {
  return {{"temperature", r.temperature}, {"top_k", r.top_k}, {"top_p", r.top_p}, {"penalty", r.penalty},
          {"window", r.window}};
}

nlohmann::json stage_json(const lm::StageStats& s) {
  return {{"passes", s.passes},         {"prompt_tokens", s.prompt_tokens}, {"tokens", s.tokens},
          {"prefill_ms", s.prefill_ms}, {"decode_ms", s.decode_ms},
          {"decode_tok_s", s.decode_ms > 0 ? s.tokens / (s.decode_ms / 1000.0) : 0.0}};
}

[[noreturn]] void reject(const std::string& why) { throw std::invalid_argument("acemusic: " + why); }

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

fs::path utf8_to_path(const std::string& raw) {
  return fs::path(std::u8string(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
}

bool under_root(const fs::path& norm, const std::vector<std::string>& roots) {
  if (roots.empty()) return true;
  const std::string norm_l = to_lower_ascii(norm.string());
  for (const std::string& raw_root : roots) {
    std::error_code ec;
    const fs::path canon = fs::weakly_canonical(utf8_to_path(raw_root), ec);
    if (ec) continue;
    std::string root_l = to_lower_ascii(canon.lexically_normal().string());
    while (!root_l.empty() && (root_l.back() == '\\' || root_l.back() == '/')) root_l.pop_back();
    if (norm_l.size() > root_l.size() && norm_l.compare(0, root_l.size(), root_l) == 0 &&
        (norm_l[root_l.size()] == '\\' || norm_l[root_l.size()] == '/'))
      return true;
  }
  return false;
}

fs::path output_path(const std::string& raw, const std::vector<std::string>& roots) {
  if (raw.empty() || raw.find('\0') != std::string::npos) reject("empty or NUL in out path");
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/')))
    reject("UNC out path rejected");
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) reject("ADS/colon out path rejected");
  const fs::path p = utf8_to_path(raw);
  for (const auto& part : p)
    if (part == "..") reject("parent traversal '..' rejected in out path");
  std::error_code ec;
  const fs::path norm = fs::weakly_canonical(p, ec).lexically_normal();
  if (ec) reject("invalid out path: " + raw);
  const std::string ext = to_lower_ascii(norm.extension().string());
  if (ext != ".wav" && ext != ".flac" && ext != ".mp3") reject("out must end in .wav, .flac or .mp3");
  if (!under_root(norm, roots)) reject("out path outside allowed_roots");
  return norm;
}

// A string field that callers may also send as a number (bpm 120, timesignature 4).
std::string text_field(const nlohmann::json& j, const char* key) {
  const auto it = j.find(key);
  if (it == j.end() || it->is_null()) return {};
  if (it->is_string()) return it->get<std::string>();
  if (it->is_number_integer()) return std::to_string(it->get<std::int64_t>());
  if (it->is_number()) return it->dump();
  reject(std::string("'") + key + "' must be a string or a number");
}

void read_recipe(const nlohmann::json& j, const char* stage, lm::Recipe& r) {
  if (!j.is_object()) reject(std::string("sampling.") + stage + " must be an object");
  r.temperature = j.value("temperature", r.temperature);
  r.top_k = j.value("top_k", r.top_k);
  r.top_p = j.value("top_p", r.top_p);
  r.penalty = j.value("penalty", r.penalty);
  r.window = j.value("window", r.window);
  if (!(r.temperature > 0.0) || r.top_k < 0 || !(r.top_p > 0.0 && r.top_p <= 1.0) || !(r.penalty > 0.0) || r.window < 0)
    reject(std::string("sampling.") + stage + " out of range (temperature>0, top_k>=0, 0<top_p<=1, penalty>0, window>=0)");
}

std::uint64_t pick_seed(const nlohmann::json& j) {
  const auto it = j.find("seed");
  if (it != j.end() && !it->is_null()) {
    if (it->is_number_unsigned()) return it->get<std::uint64_t>();
    if (!it->is_number_integer()) reject("'seed' must be an integer (-1 = random)");
    if (it->get<std::int64_t>() >= 0) return std::uint64_t(it->get<std::int64_t>());
  }
  std::random_device rd;
  return (std::uint64_t(rd()) << 32) ^ std::uint64_t(rd());
}

struct Job {
  lm::Request request;
  fs::path out;
  std::string flow = "euler";
  int steps = 8;
  double shift = 0.0;  // 0 takes the DiT config's sampler shift
  bool float32_wav = false;
  int mp3_kbps = 320;
  double ceiling_dbfs = k_peak_ceiling_dbfs;
};

Job parse_job(const AceMusicServeConfig& cfg, const nlohmann::json& j) {
  if (!j.is_object()) reject("request body must be a JSON object");
  Job job;
  const std::string out_raw = j.value("out", j.value("out_path", std::string()));
  if (out_raw.empty()) reject("'out' (or 'out_path') is required");
  job.out = output_path(out_raw, cfg.allowed_roots);

  lm::Request& r = job.request;
  r.caption = j.value("prompt", j.value("caption", std::string()));
  if (r.caption.empty()) reject("'prompt' is required");
  r.lyrics = j.value("lyrics", std::string());
  r.duration = j.value("duration", j.value("duration_seconds", k_default_duration));
  r.max_duration = std::min(j.value("max_duration", cfg.max_duration), cfg.max_duration);
  if (!(r.duration >= 0.0 && r.duration <= r.max_duration))
    reject("'duration' must be in [0, " + std::to_string(r.max_duration) + "] seconds (0 = the plan chooses)");
  r.bpm = text_field(j, "bpm");
  r.keyscale = text_field(j, "keyscale");
  r.timesignature = text_field(j, "timesignature");
  r.language = text_field(j, "language");
  r.seed = pick_seed(j);
  r.sampling = release_recipes();
  if (const auto it = j.find("sampling"); it != j.end() && !it->is_null()) {
    if (!it->is_object()) reject("'sampling' must be an object");
    for (const auto& [stage, recipe] : it->items()) {
      if (stage == "plan") read_recipe(recipe, "plan", r.sampling.plan);
      else if (stage == "music") read_recipe(recipe, "music", r.sampling.music);
      else reject("unknown sampling stage '" + stage + "' (plan, music)");
    }
  }

  job.steps = j.value("steps", job.steps);
  if (job.steps <= 0 || job.steps > k_max_steps) reject("'steps' must be in [1, " + std::to_string(k_max_steps) + "]");
  job.flow = j.value("flow", job.flow);
  if (job.flow != "euler" && job.flow != "ab3" && job.flow != "midpoint") reject("'flow' must be euler, ab3 or midpoint");
  job.shift = j.value("shift", 0.0);
  if (!(job.shift >= 0.0)) reject("'shift' must be >= 0 (0 = the DiT config)");
  job.float32_wav = j.value("float32_wav", false);
  job.mp3_kbps = j.value("mp3_kbps", job.mp3_kbps);
  job.ceiling_dbfs = j.value("peak_dbfs", job.ceiling_dbfs);
  if (!(job.ceiling_dbfs <= 0.0 && job.ceiling_dbfs >= -24.0)) reject("'peak_dbfs' must be in [-24, 0]");
  return job;
}

int forwards_of(const std::string& flow, int steps) {
  if (flow == "midpoint") return 2 * steps;
  if (flow == "ab3") return steps + 1;
  return steps;
}

ace::Flow flow_of(const std::string& flow) {
  return flow == "midpoint" ? ace::Flow::midpoint : flow == "ab3" ? ace::Flow::ab3 : ace::Flow::euler;
}

std::vector<std::int32_t> truncated(std::vector<std::int32_t> ids, int limit) {
  if (int(ids.size()) > limit) ids.resize(std::size_t(limit));
  return ids;
}

}  // namespace

struct AceMusicServer {
  AceMusicServeConfig cfg;
  int device = 0;
  std::mutex mu;  // one song at a time; health reads only the atomics below
  std::atomic<bool> lm_loaded{false}, dit_loaded{false}, decoder_loaded{false}, busy{false};
  std::atomic<std::uint64_t> renders{0};
  lm::Engine engine;
  ace::Dit dit;
  ace::Decoder decoder;
  lm::Vocab dit_vocab;
};

void AceMusicServerDeleter::operator()(AceMusicServer* p) const { delete p; }

namespace {

// Loads whatever is missing (all three at startup, again after /unload). Caller holds srv.mu.
double ensure_loaded(AceMusicServer& srv) {
  const auto t0 = Clock::now();
  const fs::path root = utf8_to_path(srv.cfg.model_dir);
  if (!srv.engine.loaded()) {
    const auto t = Clock::now();
    srv.engine.load(root / "lm", {.resident_f32 = srv.cfg.lm_f32});
    std::fprintf(stderr, "[acemusic] lm loaded (%s) in %.0f ms\n", srv.cfg.lm_f32 ? "f32" : "bf16", ms_since(t));
  }
  srv.lm_loaded.store(true);
  if (!srv.dit.loaded()) {
    const auto t = Clock::now();
    srv.dit.load(root / "dit", {.resident_f32 = srv.cfg.dit_f32});
    if (!srv.dit_vocab.loaded()) srv.dit_vocab.load(root / "dit" / "tokenizer" / "tokenizer.json");
    std::fprintf(stderr, "[acemusic] dit loaded (%s) in %.0f ms\n", srv.cfg.dit_f32 ? "f32" : "bf16", ms_since(t));
  }
  srv.dit_loaded.store(true);
  if (!srv.decoder.loaded()) {
    const auto t = Clock::now();
    srv.decoder.load(root / "decoder");
    std::fprintf(stderr, "[acemusic] decoder loaded in %.0f ms\n", ms_since(t));
  }
  srv.decoder_loaded.store(true);
  std::fflush(stderr);
  return ms_since(t0);
}

struct Song {
  lm::Result lm;
  std::vector<float> pcm;  // interleaved stereo
  int sample_rate = 0;
  double shift = 0.0, lm_ms = 0.0, dit_encode_ms = 0.0, dit_ms = 0.0, decode_ms = 0.0, peak_used_mb = 0.0;
  std::size_t prompt_tokens = 0, lyric_tokens = 0;
};

// plan -> music tokens -> DiT text towers + flow sampling -> decoder PCM. Caller holds srv.mu.
Song compose(AceMusicServer& srv, const Job& job) {
  Song song;
  const auto sample_vram = [&] { song.peak_used_mb = std::max(song.peak_used_mb, query_vram(srv.device).used_mb()); };
  auto t0 = Clock::now();
  song.lm = srv.engine.run(job.request);
  song.lm_ms = ms_since(t0);
  sample_vram();
  const int frames = int(song.lm.music_tokens.size());
  if (frames <= 0) throw std::runtime_error("acemusic: the LM produced no music tokens (" + song.lm.music_finish + ")");

  t0 = Clock::now();
  const auto [prompt_text, lyric_text] = lm::format_condition(song.lm.condition);
  const std::vector<std::int32_t> prompt_ids = truncated(srv.dit_vocab.encode(prompt_text), k_prompt_tokens);
  const std::vector<std::int32_t> lyric_ids = truncated(srv.dit_vocab.encode(lyric_text), k_lyric_tokens);
  const std::vector<float> prompt = srv.dit.encode(ace::Text::prompt, prompt_ids);
  const std::vector<float> lyric = srv.dit.encode(ace::Text::lyric, lyric_ids);
  song.dit_encode_ms = ms_since(t0);
  song.prompt_tokens = prompt_ids.size();
  song.lyric_tokens = lyric_ids.size();
  srv.dit.prepare({.prompt = prompt, .lyric = lyric, .music_tokens = song.lm.music_tokens, .full_context = true});
  const std::vector<float> noise = ace::seeded_noise(frames, job.request.seed);
  song.shift = job.shift > 0.0 ? job.shift : double(srv.dit.sampler().shift);
  const std::vector<float> latent = srv.dit.sample(
      noise, {.flow = flow_of(job.flow), .forwards = forwards_of(job.flow, job.steps), .shift = float(song.shift)});
  song.dit_ms = ms_since(t0);
  sample_vram();

  t0 = Clock::now();
  song.pcm = srv.decoder.decode_pcm(latent.data(), frames);
  song.decode_ms = ms_since(t0);
  sample_vram();
  song.sample_rate = srv.decoder.config().sample_rate;
  return song;
}

void write_song(const Job& job, const std::vector<float>& pcm, int sample_rate) {
  audio_codec::AudioBuffer audio;
  audio.channels = 2;
  audio.frames = int(pcm.size() / 2);
  audio.sample_rate = sample_rate;
  audio.planar.resize(std::size_t(audio.frames) * 2);
  for (int i = 0; i < audio.frames; ++i) {
    audio.planar[std::size_t(i)] = pcm[std::size_t(i) * 2];
    audio.planar[std::size_t(audio.frames) + std::size_t(i)] = pcm[std::size_t(i) * 2 + 1];
  }
  if (job.out.has_parent_path()) fs::create_directories(job.out.parent_path());
  audio_codec::write_audio(job.out, audio, job.float32_wav, job.mp3_kbps);
}

nlohmann::json song_metrics(const Song& song, double load_ms, double write_ms, double wall_ms, double audio_sec) {
  const double total_ms = song.lm_ms + song.dit_ms + song.decode_ms;
  return {{"load_ms", load_ms},
          {"lm_ms", song.lm_ms},
          {"dit_encode_ms", song.dit_encode_ms},
          {"dit_ms", song.dit_ms},
          {"decode_ms", song.decode_ms},
          {"write_ms", write_ms},
          {"total_ms", total_ms},
          {"wall_ms", wall_ms},
          {"rtf", audio_sec > 0 ? total_ms / 1000.0 / audio_sec : 0.0},
          {"music_tokens", song.lm.music_tokens.size()},
          {"music_finish", song.lm.music_finish},
          {"plan_attempts", song.lm.plan_attempts},
          {"plan_corrections", song.lm.plan_corrections},
          {"repeat_recoveries", song.lm.repeat_recoveries},
          {"plan_stage", stage_json(song.lm.plan_stats)},
          {"music_stage", stage_json(song.lm.music_stats)},
          {"dit_prompt_tokens", song.prompt_tokens},
          {"dit_lyric_tokens", song.lyric_tokens},
          {"peak_vram_used_mib", song.peak_used_mb}};
}

nlohmann::json condition_json(const lm::Condition& c) {
  return {{"caption", c.caption},
          {"duration_seconds", c.duration_seconds},
          {"bpm", c.bpm},
          {"timesignature", c.timesignature},
          {"keyscale", c.keyscale},
          {"vocal_language", c.vocal_language},
          {"caption_source", c.caption_source}};
}

struct BusyGuard {
  std::atomic<bool>& flag;
  explicit BusyGuard(std::atomic<bool>& f) : flag(f) { flag.store(true); }
  ~BusyGuard() { flag.store(false); }
  BusyGuard(const BusyGuard&) = delete;
  BusyGuard& operator=(const BusyGuard&) = delete;
};

}  // namespace

std::unique_ptr<AceMusicServer, AceMusicServerDeleter> create_acemusic_server(const AceMusicServeConfig& cfg,
                                                                              int device) {
  if (cfg.model_dir.empty()) throw std::runtime_error("serve --acemusic-flash: --acemusic-model-dir is required");
  const fs::path root = utf8_to_path(cfg.model_dir);
  for (const char* sub : {"lm", "dit", "decoder"}) {
    std::error_code ec;
    if (!fs::is_directory(root / sub, ec))
      throw std::runtime_error("serve --acemusic-flash: missing " + (root / sub).string());
  }
  if (!(cfg.max_duration > 0.0)) throw std::runtime_error("serve --acemusic-flash: --acemusic-max-duration must be > 0");
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<AceMusicServer, AceMusicServerDeleter>(new AceMusicServer());
  srv->cfg = cfg;
  srv->device = device;
  if (cfg.preload) {
    const double load_ms = ensure_loaded(*srv);
    std::fprintf(stderr, "[acemusic] resident: lm=%s dit=%s cold_load_ms=%.0f vram_used_mib=%.0f\n",
                 cfg.lm_f32 ? "f32" : "bf16", cfg.dit_f32 ? "f32" : "bf16", load_ms, query_vram(device).used_mb());
    std::fflush(stderr);
  }
  return srv;
}

nlohmann::json acemusic_health(AceMusicServer& srv, int device, const std::string& gpu_name) {
  const Vram v = query_vram(device);
  const bool lm_ok = srv.lm_loaded.load(), dit_ok = srv.dit_loaded.load(), dec_ok = srv.decoder_loaded.load();
  const lm::Recipes r = release_recipes();
  return {{"ok", true},
          {"model", k_model_name},
          {"mode", "acemusic-flash"},
          {"ready", lm_ok && dit_ok && dec_ok},
          {"busy", srv.busy.load()},
          {"gpu", gpu_name},
          {"vram_mib", v.used_mb()},
          {"vram_free_mb", v.free_mb},
          {"vram_total_mb", v.total_mb},
          {"lm_loaded", lm_ok},
          {"dit_loaded", dit_ok},
          {"decoder_loaded", dec_ok},
          {"lm_storage", srv.cfg.lm_f32 ? "f32" : "bf16"},
          {"dit_storage", srv.cfg.dit_f32 ? "f32" : "bf16"},
          {"model_dir", srv.cfg.model_dir},
          {"peak_dbfs", k_peak_ceiling_dbfs},
          {"sampling", {{"plan", recipe_json(r.plan)}, {"music", recipe_json(r.music)}}},
          {"renders", srv.renders.load(std::memory_order_relaxed)}};
}

nlohmann::json acemusic_unload(AceMusicServer& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  srv.lm_loaded.store(false);
  srv.dit_loaded.store(false);
  srv.decoder_loaded.store(false);
  srv.engine.release();
  srv.dit.release();
  srv.decoder.release();
  const Vram v = query_vram(device);
  return {{"ok", true}, {"unloaded", true}, {"vram_mib", v.used_mb()}, {"vram_free_mb", v.free_mb},
          {"vram_total_mb", v.total_mb}};
}

nlohmann::json acemusic_load(AceMusicServer& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  const double load_ms = ensure_loaded(srv);
  const Vram v = query_vram(device);
  return {{"ok", true}, {"load_ms", load_ms}, {"vram_mib", v.used_mb()}, {"vram_free_mb", v.free_mb},
          {"vram_total_mb", v.total_mb}};
}

nlohmann::json acemusic_generate(AceMusicServer& srv, const std::string& body_json, int device) {
  const auto wall_t0 = Clock::now();
  const Job job = parse_job(srv.cfg, nlohmann::json::parse(body_json));

  Song song;
  double load_ms = 0.0;
  {
    std::lock_guard<std::mutex> lock(srv.mu);
    BusyGuard busy(srv.busy);
    CUDA_CHECK(cudaSetDevice(device));
    load_ms = ensure_loaded(srv);
    song = compose(srv, job);
    srv.renders.fetch_add(1, std::memory_order_relaxed);
  }

  const PeakStats peak = limit_peak(song.pcm, job.ceiling_dbfs);
  const auto write_t0 = Clock::now();
  write_song(job, song.pcm, song.sample_rate);
  const double write_ms = ms_since(write_t0);
  const double audio_sec = double(song.pcm.size() / 2) / double(song.sample_rate);
  const Vram v = query_vram(device);
  const lm::Recipes& sampling = job.request.sampling;
  return {{"ok", true},
          {"model", k_model_name},
          {"out", job.out.string()},
          {"format", job.float32_wav ? "f32" : "pcm16"},
          {"seed", job.request.seed},
          {"sample_rate", song.sample_rate},
          {"duration_s", audio_sec},
          {"steps", job.steps},
          {"flow", job.flow},
          {"shift", song.shift},
          {"lm_storage", srv.cfg.lm_f32 ? "f32" : "bf16"},
          {"dit_storage", srv.cfg.dit_f32 ? "f32" : "bf16"},
          {"limiter",
           {{"ceiling_dbfs", job.ceiling_dbfs},
            {"peak_in_dbfs", peak.peak_in_dbfs},
            {"peak_out_dbfs", peak.peak_out_dbfs},
            {"gain_db", peak.gain_db},
            {"limited", peak.limited}}},
          {"metrics", song_metrics(song, load_ms, write_ms, ms_since(wall_t0), audio_sec)},
          {"condition", condition_json(song.lm.condition)},
          {"plan", song.lm.plan},
          {"sampling", {{"plan", recipe_json(sampling.plan)}, {"music", recipe_json(sampling.music)}}},
          {"vram_mib", v.used_mb()},
          {"vram_free_mb", v.free_mb},
          {"vram_total_mb", v.total_mb}};
}

}  // namespace h3::cli
