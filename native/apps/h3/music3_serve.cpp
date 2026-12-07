#include "music3_serve.h"

#include "core/check.h"
#include "models/audio_codec/audio_io.h"
#include "models/music3/pipeline.h"

#include <cuda_runtime.h>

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
                                            const std::vector<std::string>& allowed_roots,
                                            const char* label, bool must_exist,
                                            bool require_audio_ext = false) {
  if (raw.empty() || raw.find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string("music3: empty or NUL in ") + label + " path");
  }
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/'))) {
    throw std::invalid_argument(std::string("music3: UNC path rejected for ") + label);
  }
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) {
    throw std::invalid_argument(std::string("music3: ADS/colon path rejected for ") + label);
  }
  const std::filesystem::path p = utf8_to_path(raw);
  for (const auto& part : p) {
    if (part == "..") {
      throw std::invalid_argument(std::string("music3: parent traversal '..' rejected for ") + label);
    }
  }
  std::error_code ec;
  if (must_exist && !std::filesystem::exists(p, ec)) {
    throw std::invalid_argument(std::string("music3: missing ") + label + " path: " + raw);
  }
  const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
  if (ec) throw std::invalid_argument(std::string("music3: invalid ") + label + " path: " + raw);
  const std::filesystem::path norm = canon.lexically_normal();
  if (require_audio_ext) {
    const std::string ext = to_lower_ascii(norm.extension().string());
    if (ext != ".wav" && ext != ".mp3" && ext != ".flac") {
      throw std::invalid_argument(std::string("music3: ") + label + " must end in .wav, .mp3, or .flac");
    }
  }
  if (!allowed_roots.empty()) {
    const std::string norm_l = to_lower_ascii(norm.string());
    bool ok = false;
    for (const auto& raw_root : allowed_roots) {
      std::error_code rec;
      const auto r_canon = std::filesystem::weakly_canonical(utf8_to_path(raw_root), rec);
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
    if (!ok) throw std::invalid_argument(std::string("music3: path outside allowed_roots for ") + label);
  }
  return norm;
}

h3::music3::ModelPaths build_paths(const Music3ServeConfig& cfg, const nlohmann::json& j, int device) {
  h3::music3::ModelPaths mp;
  mp.device = device;
  mp.max_ar_seq = j.value("max_ar_seq", cfg.max_ar_seq);
  mp.preload_all = cfg.preload;

  auto pick = [&](const char* key, const std::string& def) -> std::filesystem::path {
    const std::string raw = (j.contains(key) && j[key].is_string() && !j[key].get<std::string>().empty())
                                ? j[key].get<std::string>()
                                : def;
    if (raw.empty()) return {};
    return validate_allowed_path(raw, cfg.allowed_roots, key, true);
  };
  mp.text_encoder = pick("text_encoder", cfg.text_encoder);
  mp.dit = pick("dit", cfg.dit);
  mp.vocoder = pick("vocoder", cfg.vocoder);
  return mp;
}

}  // namespace

struct Music3Server {
  Music3ServeConfig cfg;
  int device = 0;
  std::mutex mu;
  std::atomic<std::uint64_t> renders{0};
  h3::music3::Music3Pipeline pipe;
};

void Music3ServerDeleter::operator()(Music3Server* p) const { delete p; }

std::unique_ptr<Music3Server, Music3ServerDeleter> create_music3_server(
    const Music3ServeConfig& cfg, int device) {
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<Music3Server, Music3ServerDeleter>(new Music3Server());
  srv->cfg = cfg;
  srv->device = device;
  const auto mp = build_paths(cfg, nlohmann::json::object(), device);
  if (!mp.text_encoder.empty() && !mp.dit.empty() && !mp.vocoder.empty()) {
    srv->pipe.configure(mp);
    if (cfg.preload) srv->pipe.preload();
  }
  return srv;
}

nlohmann::json music3_health(Music3Server& srv, int device, const std::string& gpu_name) {
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  const auto& mc = srv.pipe.config();
  return {
      {"ok", true},
      {"ready", true},
      {"mode", "music3"},
      {"gpu", gpu_name},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
      {"configured", srv.pipe.configured()},
      {"ar_loaded", srv.pipe.ar_loaded()},
      {"dit_loaded", srv.pipe.dit_loaded()},
      {"dav_loaded", srv.pipe.dav_loaded()},
      {"text_encoder", mc.text_encoder.string()},
      {"dit", mc.dit.string()},
      {"vocoder", mc.vocoder.string()},
      {"renders", srv.renders.load(std::memory_order_relaxed)},
  };
}

nlohmann::json music3_unload(Music3Server& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  srv.pipe.unload();
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {{"ok", true}, {"unloaded", true}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}};
}

nlohmann::json music3_load(Music3Server& srv, const std::string& body_json, int device) {
  const auto j = nlohmann::json::parse(body_json);
  const auto mp = build_paths(srv.cfg, j, device);
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto t0 = Clock::now();
  srv.pipe.configure(mp);
  srv.pipe.preload();
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {
      {"ok", true},
      {"load_ms", ms_since(t0)},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
}

nlohmann::json music3_generate(Music3Server& srv, const std::string& body_json, int device) {
  const auto wall_t0 = Clock::now();
  const auto j = nlohmann::json::parse(body_json);

  if (!j.contains("out") || !j["out"].is_string() || j["out"].get<std::string>().empty()) {
    throw std::invalid_argument("music3: 'out' path is required");
  }
  const auto out_path = validate_allowed_path(j["out"].get<std::string>(), srv.cfg.allowed_roots, "out", false, true);

  h3::music3::Music3Request req;
  req.caption = j.value("caption", j.value("prompt", std::string("")));
  if (req.caption.empty()) throw std::invalid_argument("music3: 'caption' is required");
  req.lyrics = j.value("lyrics", std::string("[Instrumental]"));
  req.max_duration = j.value("max_duration", j.value("duration_seconds", j.value("duration", 15.0)));
  req.steps = j.value("steps", h3::music3::kDefaultSteps);
  req.cfg_scale = j.value("cfg", j.value("guidance_scale", h3::music3::kDefaultDitCfgScale));
  req.ar_cfg_scale = j.value("ar_cfg", h3::music3::kDefaultArCfgScale);
  req.ar_top_k = j.value("ar_top_k", h3::music3::kDefaultArTopK);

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

  const bool float32_wav = j.value("float32_wav", false);
  const int mp3_kbps = j.value("mp3_kbps", 320);

  const auto req_mp = build_paths(srv.cfg, j, device);
  h3::music3::Music3Result res;
  double config_ms = 0.0;
  {
    std::lock_guard<std::mutex> lock(srv.mu);
    const auto tc0 = Clock::now();
    srv.pipe.configure(req_mp);
    if (srv.cfg.preload) srv.pipe.preload();
    config_ms = ms_since(tc0);
    res = srv.pipe.generate(req);
    srv.renders.fetch_add(1, std::memory_order_relaxed);
  }

  h3::audio_codec::write_audio(out_path, res.audio, float32_wav, mp3_kbps);
  const double wall_ms = ms_since(wall_t0);
  const auto [free_mb, total_mb] = query_vram_mb(device);

  return {
      {"ok", true},
      {"out", out_path.string()},
      {"seed", req.seed},
      {"sample_rate", res.audio.sample_rate},
      {"duration_s", res.duration_seconds},
      {"ar_frames", res.ar_frames},
      {"dit_chunks", res.dit_chunks},
      {"config_ms", config_ms},
      {"tokenize_ms", res.tokenize_ms},
      {"prefill_ms", res.prefill_ms},
      {"ar_decode_ms", res.ar_decode_ms},
      {"cond_ms", res.cond_ms},
      {"dit_ms", res.dit_ms},
      {"vocoder_ms", res.vocoder_ms},
      {"total_ms", res.total_ms},
      {"wall_ms", wall_ms},
      {"peak_vram_mb", res.peak_vram_mb},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
}

}  // namespace h3::cli
