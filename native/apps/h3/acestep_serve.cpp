#include "acestep_serve.h"

#include "core/check.h"
#include "models/acestep/pipeline.h"
#include "models/audio_codec/audio_io.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::cli {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::pair<double, double> query_vram_mb(int device) {
  CUDA_CHECK(cudaSetDevice(device));
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  constexpr double mb = 1024.0 * 1024.0;
  return {static_cast<double>(free_b) / mb, static_cast<double>(total_b) / mb};
}

std::string to_lower_ascii(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

std::filesystem::path utf8_to_path(const std::string& raw) {
  return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
}

std::filesystem::path validate_allowed_path(const std::string& raw,
                                            const std::vector<std::filesystem::path>& allowed_roots,
                                            const char* label, bool must_exist,
                                            bool require_audio_ext = false) {
  if (raw.empty() || raw.find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string("acestep: empty or NUL in ") + label + " path");
  }
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/'))) {
    throw std::invalid_argument(std::string("acestep: UNC path rejected for ") + label);
  }
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) {
    throw std::invalid_argument(std::string("acestep: ADS/colon path rejected for ") + label);
  }
  const std::filesystem::path p = utf8_to_path(raw);
  for (const auto& part : p) {
    if (part == "..") {
      throw std::invalid_argument(std::string("acestep: parent traversal '..' rejected for ") + label);
    }
  }
  std::error_code ec;
  if (must_exist && !std::filesystem::exists(p, ec)) {
    throw std::invalid_argument(std::string("acestep: missing ") + label + " path: " + raw);
  }
  const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
  if (ec) throw std::invalid_argument(std::string("acestep: invalid ") + label + " path: " + raw);
  const std::filesystem::path norm = canon.lexically_normal();
  if (require_audio_ext) {
    const std::string ext = to_lower_ascii(norm.extension().string());
    if (ext != ".wav" && ext != ".mp3" && ext != ".flac") {
      throw std::invalid_argument(std::string("acestep: ") + label + " must end in .wav, .mp3, or .flac");
    }
  }
  if (!allowed_roots.empty()) {
    const std::string norm_l = to_lower_ascii(norm.string());
    bool ok = false;
    for (const auto& r : allowed_roots) {
      std::error_code rec;
      const auto r_canon = std::filesystem::weakly_canonical(r, rec);
      if (rec) continue;
      std::string r_l = to_lower_ascii(r_canon.lexically_normal().string());
      while (!r_l.empty() && (r_l.back() == '\\' || r_l.back() == '/')) r_l.pop_back();
      if (norm_l == r_l ||
          (norm_l.size() > r_l.size() && norm_l.compare(0, r_l.size(), r_l) == 0 &&
           (norm_l[r_l.size()] == '\\' || norm_l[r_l.size()] == '/'))) {
        ok = true;
        break;
      }
    }
    if (!ok) throw std::invalid_argument(std::string("acestep: path outside allowed_roots for ") + label);
  }
  return norm;
}

std::filesystem::path resolve_opt_model(const std::string& raw, const std::filesystem::path& base,
                                        const std::vector<std::filesystem::path>& roots, const char* label) {
  std::filesystem::path p = utf8_to_path(raw);
  std::error_code ec;
  if (!base.empty() && p.is_relative() && std::filesystem::exists(base / p, ec)) {
    p = base / p;
  }
  return validate_allowed_path(p.string(), roots, label, true);
}

h3::acestep::PipelineLoadConfig build_load_cfg(const AceStepServeConfig& base_cfg, const nlohmann::json& j,
                                               int device) {
  h3::acestep::PipelineLoadConfig lc;
  lc.checkpoints_dir = base_cfg.checkpoints_dir;
  lc.dit_dir = base_cfg.dit_dir;
  lc.lm_dir = base_cfg.lm_dir;
  lc.text_encoder_dir = base_cfg.text_encoder_dir;
  lc.vae_dir = base_cfg.vae_dir;
  lc.device = device;
  lc.preload_dit = base_cfg.preload;

  if (j.contains("checkpoints_dir") && j["checkpoints_dir"].is_string() && !j["checkpoints_dir"].get<std::string>().empty()) {
    lc.checkpoints_dir = validate_allowed_path(j["checkpoints_dir"].get<std::string>(),
                                               base_cfg.allowed_roots, "checkpoints_dir", true);
  }
  if (j.contains("dit_dir") && j["dit_dir"].is_string() && !j["dit_dir"].get<std::string>().empty()) {
    lc.dit_dir = resolve_opt_model(j["dit_dir"].get<std::string>(), lc.checkpoints_dir,
                                   base_cfg.allowed_roots, "dit_dir");
  }
  if (j.contains("lm_dir") && j["lm_dir"].is_string()) {
    const std::string lm = j["lm_dir"].get<std::string>();
    if (lm.empty()) lc.lm_dir.clear();
    else lc.lm_dir = resolve_opt_model(lm, lc.checkpoints_dir, base_cfg.allowed_roots, "lm_dir");
  }
  if (j.contains("text_encoder_dir") && j["text_encoder_dir"].is_string() && !j["text_encoder_dir"].get<std::string>().empty()) {
    lc.text_encoder_dir = resolve_opt_model(j["text_encoder_dir"].get<std::string>(), lc.checkpoints_dir,
                                            base_cfg.allowed_roots, "text_encoder_dir");
  }
  if (j.contains("vae_dir") && j["vae_dir"].is_string() && !j["vae_dir"].get<std::string>().empty()) {
    lc.vae_dir = resolve_opt_model(j["vae_dir"].get<std::string>(), lc.checkpoints_dir,
                                   base_cfg.allowed_roots, "vae_dir");
  }
  return lc;
}

}  // namespace

struct AceStepServer {
  AceStepServeConfig cfg;
  int device = 0;
  std::mutex mu;
  std::atomic<std::uint64_t> renders{0};
  h3::acestep::AceStepPipeline pipe;
};

void AceStepServerDeleter::operator()(AceStepServer* p) const { delete p; }

std::unique_ptr<AceStepServer, AceStepServerDeleter> create_acestep_server(
    const AceStepServeConfig& cfg, int device) {
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<AceStepServer, AceStepServerDeleter>(new AceStepServer());
  srv->cfg = cfg;
  srv->device = device;
  const auto lc = build_load_cfg(cfg, nlohmann::json::object(), device);
  if (!lc.checkpoints_dir.empty() || !lc.dit_dir.empty()) {
    srv->pipe.configure(lc);
    if (cfg.preload) srv->pipe.preload();
  }
  return srv;
}

nlohmann::json acestep_health(AceStepServer& srv, int device, const std::string& gpu_name) {
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  const auto& pc = srv.pipe.config();
  return {
      {"ok", true},
      {"ready", true},
      {"mode", "acestep"},
      {"gpu", gpu_name},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
      {"configured", srv.pipe.configured()},
      {"dit_loaded", srv.pipe.dit_loaded()},
      {"lm_loaded", srv.pipe.lm_loaded()},
      {"vae_loaded", srv.pipe.vae_loaded()},
      {"text_encoder_loaded", srv.pipe.text_encoder_loaded()},
      {"dit_dir", pc.dit_dir.string()},
      {"lm_dir", pc.lm_dir.string()},
      {"renders", srv.renders.load(std::memory_order_relaxed)},
  };
}

nlohmann::json acestep_unload(AceStepServer& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  srv.pipe.unload();
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {{"ok", true}, {"unloaded", true}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}};
}

nlohmann::json acestep_load(AceStepServer& srv, const std::string& body_json, int device) {
  const auto j = nlohmann::json::parse(body_json);
  const auto lc = build_load_cfg(srv.cfg, j, device);
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto t0 = Clock::now();
  srv.pipe.configure(lc);
  srv.pipe.preload();
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {
      {"ok", true},
      {"dit_dir", srv.pipe.config().dit_dir.string()},
      {"lm_dir", srv.pipe.config().lm_dir.string()},
      {"load_ms", ms_since(t0)},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
}

nlohmann::json acestep_generate(AceStepServer& srv, const std::string& body_json, int device) {
  const auto wall_t0 = Clock::now();
  const auto j = nlohmann::json::parse(body_json);

  if (!j.contains("out") || !j["out"].is_string() || j["out"].get<std::string>().empty()) {
    throw std::invalid_argument("acestep: 'out' path is required");
  }
  const auto out_path = validate_allowed_path(j["out"].get<std::string>(), srv.cfg.allowed_roots, "out", false, true);

  h3::acestep::MusicRequest req;
  req.task_type = j.value("task_type", std::string("text2music"));
  req.caption = j.value("caption", std::string(""));
  req.lyrics = j.value("lyrics", std::string(""));
  req.instruction = j.value("instruction", std::string(""));
  if (j.contains("bpm") && !j["bpm"].is_null()) req.bpm = j["bpm"].get<int>();
  req.keyscale = j.value("keyscale", std::string(""));
  req.timesignature = j.value("timesignature", std::string(""));
  req.vocal_language = j.value("vocal_language", j.value("language", std::string("en")));
  req.duration_seconds = j.value("duration", j.value("duration_seconds", 0.0));
  req.use_lm = j.value("use_lm", j.value("thinking", true));
  req.use_cot_metas = j.value("use_cot_metas", req.use_lm);

  if (j.contains("audio_codes") && j["audio_codes"].is_array()) {
    req.audio_codes = j["audio_codes"].get<std::vector<std::int32_t>>();
  }
  if (j.contains("reference_audio") && j["reference_audio"].is_string() && !j["reference_audio"].get<std::string>().empty()) {
    req.reference_audio_paths.push_back(validate_allowed_path(j["reference_audio"].get<std::string>(),
                                                              srv.cfg.allowed_roots, "reference_audio", true));
  } else if (j.contains("reference_audios") && j["reference_audios"].is_array()) {
    for (const auto& r : j["reference_audios"]) {
      if (r.is_string() && !r.get<std::string>().empty()) {
        req.reference_audio_paths.push_back(validate_allowed_path(r.get<std::string>(),
                                                                  srv.cfg.allowed_roots, "reference_audios", true));
      }
    }
  }
  if (j.contains("src_audio") && j["src_audio"].is_string() && !j["src_audio"].get<std::string>().empty()) {
    req.src_audio_path = validate_allowed_path(j["src_audio"].get<std::string>(),
                                               srv.cfg.allowed_roots, "src_audio", true);
  }
  req.repaint_start = j.value("repaint_start", 0.0);
  if (j.contains("repaint_end") && !j["repaint_end"].is_null()) req.repaint_end = j["repaint_end"].get<double>();
  req.repaint_crossfade_frames = j.value("repaint_crossfade_frames", 10);
  req.repaint_injection_ratio = j.value("repaint_injection_ratio", 0.5f);

  req.infer_steps = j.value("infer_steps", j.value("steps", 8));
  req.shift = j.value("shift", 3.0f);
  req.guidance_scale = j.value("guidance_scale", j.value("cfg", 1.0f));
  req.cfg_interval_start = j.value("cfg_interval_start", 0.0f);
  req.cfg_interval_end = j.value("cfg_interval_end", 1.0f);
  req.audio_cover_strength = j.value("audio_cover_strength", 1.0f);
  req.cover_noise_strength = j.value("cover_noise_strength", 0.0f);

  const std::string sm = j.value("sampler", std::string("euler"));
  if (sm == "euler") req.sampler = h3::acestep::DiffusionSampler::ode_euler;
  else if (sm == "heun") req.sampler = h3::acestep::DiffusionSampler::ode_heun;
  else if (sm == "sde") req.sampler = h3::acestep::DiffusionSampler::sde;
  else throw std::invalid_argument("acestep: unknown sampler: " + sm);

  req.lm_sample.temperature = j.value("lm_temperature", 0.85f);
  req.lm_sample.cfg_scale = j.value("lm_cfg_scale", 2.0f);
  req.lm_sample.top_k = j.value("lm_top_k", 0);
  req.lm_sample.top_p = j.value("lm_top_p", 0.9f);
  req.lm_sample.repetition_penalty = j.value("lm_repetition_penalty", 1.0f);

  if (j.contains("seed")) {
    if (j["seed"].is_number_integer() && j["seed"].get<std::int64_t>() < 0) {
      std::random_device rd;
      req.seed = (std::uint64_t(rd()) << 32) ^ rd();
    } else {
      req.seed = j["seed"].get<std::uint64_t>();
    }
  } else {
    std::random_device rd;
    req.seed = (std::uint64_t(rd()) << 32) ^ rd();
  }
  req.lm_sample.seed = req.seed;

  const bool float32_wav = j.value("float32_wav", false);
  const int mp3_kbps = j.value("mp3_kbps", 320);

  const auto req_lcfg = build_load_cfg(srv.cfg, j, device);
  h3::acestep::MusicResult res;
  double config_ms = 0.0;
  {
    std::lock_guard<std::mutex> lock(srv.mu);
    {
      const auto tc0 = Clock::now();
      srv.pipe.configure(req_lcfg);
      if (srv.cfg.preload) srv.pipe.preload();
      config_ms = ms_since(tc0);
    }
    res = srv.pipe.generate(req);
    srv.renders.fetch_add(1, std::memory_order_relaxed);
  }

  h3::audio_codec::write_audio(out_path, res.audio, float32_wav, mp3_kbps);
  const double wall_ms = ms_since(wall_t0);
  const auto [free_mb, total_mb] = query_vram_mb(device);

  return {
      {"ok", true},
      {"out", out_path.string()},
      {"task_type", req.task_type},
      {"seed", req.seed},
      {"duration_s", res.duration_seconds},
      {"sample_rate", res.audio.sample_rate},
      {"config_ms", config_ms},
      {"lm_ms", res.lm_ms},
      {"text_encode_ms", res.text_encode_ms},
      {"vae_encode_ms", res.vae_encode_ms},
      {"dit_ms", res.dit_ms},
      {"vae_decode_ms", res.vae_decode_ms},
      {"total_ms", res.total_ms},
      {"wall_ms", wall_ms},
      {"peak_vram_mb", res.peak_vram_mb},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
      {"audio_codes_count", res.audio_codes.size()},
      {"metas", {
          {"bpm", res.metas.bpm ? nlohmann::json(*res.metas.bpm) : nlohmann::json(nullptr)},
          {"caption", res.metas.caption},
          {"duration", res.metas.duration ? nlohmann::json(*res.metas.duration) : nlohmann::json(nullptr)},
          {"keyscale", res.metas.keyscale},
          {"language", res.metas.language},
          {"timesignature", res.metas.timesignature},
      }},
  };
}

}  // namespace h3::cli
