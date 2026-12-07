#include "yue2_serve.h"

#include "core/check.h"
#include "models/audio_codec/audio_io.h"
#include "models/yue2/pipeline.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <fstream>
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

bool root_allows(const std::filesystem::path& norm, const std::vector<std::string>& allowed_roots) {
  if (allowed_roots.empty()) return true;
  const std::string norm_l = to_lower_ascii(norm.string());
  for (const auto& raw_root : allowed_roots) {
    std::error_code rec;
    const auto r_canon = std::filesystem::weakly_canonical(utf8_to_path(raw_root), rec);
    std::string r_l = to_lower_ascii((rec ? utf8_to_path(raw_root) : r_canon).lexically_normal().string());
    while (!r_l.empty() && (r_l.back() == '\\' || r_l.back() == '/')) r_l.pop_back();
    if (norm_l == r_l ||
        (norm_l.size() > r_l.size() && norm_l.compare(0, r_l.size(), r_l) == 0 &&
         (norm_l[r_l.size()] == '\\' || norm_l[r_l.size()] == '/'))) {
      return true;
    }
  }
  return false;
}

std::filesystem::path validate_output_path(const std::string& raw,
                                           const std::vector<std::string>& allowed_roots,
                                           const char* label, bool require_audio_ext) {
  if (raw.empty() || raw.find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string("yue2: empty or NUL in ") + label + " path");
  }
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/'))) {
    throw std::invalid_argument(std::string("yue2: UNC path rejected for ") + label);
  }
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) {
    throw std::invalid_argument(std::string("yue2: ADS/colon path rejected for ") + label);
  }
  const std::filesystem::path p = utf8_to_path(raw);
  for (const auto& part : p) {
    if (part == "..") throw std::invalid_argument(std::string("yue2: '..' rejected for ") + label);
  }
  std::error_code ec;
  const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
  if (ec) throw std::invalid_argument(std::string("yue2: invalid ") + label + " path: " + raw);
  const std::filesystem::path norm = canon.lexically_normal();
  if (require_audio_ext) {
    const std::string ext = to_lower_ascii(norm.extension().string());
    if (ext != ".wav" && ext != ".mp3" && ext != ".flac") {
      throw std::invalid_argument(std::string("yue2: ") + label + " must end in .wav, .mp3, or .flac");
    }
  }
  if (!root_allows(norm, allowed_roots)) {
    throw std::invalid_argument(std::string("yue2: path outside allowed_roots for ") + label);
  }
  return norm;
}

std::filesystem::path validate_model_path(const std::string& raw, const std::string& startup_default,
                                          const std::vector<std::string>& allowed_roots, const char* label) {
  if (raw.empty() || raw.find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string("yue2: empty or NUL in ") + label);
  }
  const std::filesystem::path p = utf8_to_path(raw);
  for (const auto& part : p) {
    if (part == "..") throw std::invalid_argument(std::string("yue2: '..' rejected for ") + label);
  }
  std::error_code ec;
  if (!std::filesystem::exists(p, ec)) {
    throw std::invalid_argument(std::string("yue2: missing ") + label + " path: " + raw);
  }
  const std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
  const std::filesystem::path norm = (ec ? p : canon).lexically_normal();
  if (raw != startup_default) {
    const bool is_unc = raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/'));
    if (is_unc && allowed_roots.empty()) {
      throw std::invalid_argument(std::string("yue2: UNC override requires explicit allowed_roots for ") + label);
    }
    if (!root_allows(norm, allowed_roots)) {
      throw std::invalid_argument(std::string("yue2: override outside allowed_roots for ") + label);
    }
  }
  return norm;
}

h3::yue2::YuE2ModelPaths build_paths(const YuE2ServeConfig& cfg, const nlohmann::json& j, int device) {
  h3::yue2::YuE2ModelPaths mp;
  mp.device = device;
  mp.max_seq = j.value("max_seq", cfg.max_seq);
  mp.preload_all = cfg.preload;

  auto pick = [&](const char* key, const std::string& def) -> std::filesystem::path {
    const std::string raw = (j.contains(key) && j[key].is_string() && !j[key].get<std::string>().empty())
                                ? j[key].get<std::string>()
                                : def;
    if (raw.empty()) throw std::invalid_argument(std::string("yue2: missing required path ") + key);
    return validate_model_path(raw, def, cfg.allowed_roots, key);
  };
  mp.model_dir = pick("model", cfg.model_dir);
  mp.vae_dir = pick("vae", cfg.vae_dir);
  return mp;
}

void write_text_file(const std::filesystem::path& p, const std::string& txt) {
  if (p.has_parent_path()) std::filesystem::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  if (!out) throw std::runtime_error("yue2: failed writing " + p.string());
  out.write(txt.data(), static_cast<std::streamsize>(txt.size()));
}

}  // namespace

struct YuE2Server {
  YuE2ServeConfig cfg;
  h3::yue2::YuE2Pipeline pipe;
  std::mutex mu;
  std::atomic<std::uint64_t> renders{0};
};

void YuE2ServerDeleter::operator()(YuE2Server* p) const { delete p; }

std::unique_ptr<YuE2Server, YuE2ServerDeleter> create_yue2_server(
    const YuE2ServeConfig& cfg, int device) {
  std::unique_ptr<YuE2Server, YuE2ServerDeleter> srv(new YuE2Server);
  srv->cfg = cfg;
  if (cfg.preload && !cfg.model_dir.empty() && !cfg.vae_dir.empty()) {
    const nlohmann::json empty = nlohmann::json::object();
    const auto mp = build_paths(cfg, empty, device);
    srv->pipe.configure(mp);
  }
  return srv;
}

nlohmann::json yue2_health(YuE2Server& srv, int device, const std::string& gpu_name) {
  const auto [free_mb, total_mb] = query_vram_mb(device);
  const auto& yc = srv.pipe.paths();
  return {
      {"ok", true},
      {"ready", true},
      {"mode", "yue2"},
      {"gpu", gpu_name},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
      {"configured", srv.pipe.configured()},
      {"loaded", srv.pipe.is_loaded()},
      {"model", yc.model_dir.string()},
      {"vae", yc.vae_dir.string()},
      {"renders", srv.renders.load(std::memory_order_relaxed)},
  };
}

nlohmann::json yue2_unload(YuE2Server& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  srv.pipe.unload();
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {{"ok", true}, {"unloaded", true}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}};
}

nlohmann::json yue2_load(YuE2Server& srv, const std::string& body_json, int device) {
  const auto j = nlohmann::json::parse(body_json);
  auto mp = build_paths(srv.cfg, j, device);
  mp.preload_all = true;
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto t0 = Clock::now();
  srv.pipe.configure(mp);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {
      {"ok", true},
      {"load_ms", ms_since(t0)},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
}

nlohmann::json yue2_generate(YuE2Server& srv, const std::string& body_json,
                             const std::string& force_op, int device) {
  const auto wall_t0 = Clock::now();
  const auto j = nlohmann::json::parse(body_json);

  if (!j.contains("out") || !j["out"].is_string() || j["out"].get<std::string>().empty()) {
    throw std::invalid_argument("yue2: 'out' path is required");
  }
  const auto out_path = validate_output_path(j["out"].get<std::string>(), srv.cfg.allowed_roots, "out", true);

  std::filesystem::path abc_out_path;
  if (j.contains("abc_out") && j["abc_out"].is_string() && !j["abc_out"].get<std::string>().empty()) {
    abc_out_path = validate_output_path(j["abc_out"].get<std::string>(), srv.cfg.allowed_roots, "abc_out", false);
  }

  std::string op = force_op.empty() ? j.value("operation", std::string("song")) : force_op;
  const std::string style = j.value("style", j.value("tags", std::string("")));
  if (style.empty()) throw std::invalid_argument("yue2: 'style' is required");

  std::uint64_t seed = 0;
  if (j.contains("seed")) {
    if (j["seed"].is_number_integer() && j["seed"].get<std::int64_t>() < 0) {
      std::random_device rd;
      seed = (std::uint64_t(rd()) << 32) ^ rd();
    } else {
      seed = j["seed"].get<std::uint64_t>();
    }
  } else {
    std::random_device rd;
    seed = (std::uint64_t(rd()) << 32) ^ rd();
  }

  const bool float32_wav = j.value("float32_wav", false);
  const int mp3_kbps = j.value("mp3_kbps", 320);

  auto mp = build_paths(srv.cfg, j, device);
  mp.preload_all = true;

  h3::yue2::RenderResult res;
  {
    std::lock_guard<std::mutex> lock(srv.mu);
    srv.pipe.configure(mp);
    if (op == "render_song" || op == "song") {
      h3::yue2::RenderSongParams p;
      p.style = style;
      p.lyrics = j.value("lyrics", std::string(""));
      p.cot = j.value("cot", std::string("full"));
      p.seed = seed;
      p.abc = j.value("abc", std::string(""));
      if (j.contains("cfg_scale") && j["cfg_scale"].is_number()) {
        p.has_cfg_scale = true;
        p.cfg_scale = j["cfg_scale"].get<float>();
      }
      p.ode_steps = j.value("ode_steps", 32);
      if (j.contains("abc_max_tokens") && j["abc_max_tokens"].is_number_integer()) {
        p.abc_sampling.max_tokens = j["abc_max_tokens"].get<int>();
      }
      if (j.contains("semantic_max_tokens") && j["semantic_max_tokens"].is_number_integer()) {
        p.semantic_sampling.max_tokens = j["semantic_max_tokens"].get<int>();
      }
      res = srv.pipe.render_song(p);
    } else if (op == "render_instrumental" || op == "instrumental") {
      h3::yue2::RenderInstrumentalParams p;
      p.style = style;
      p.seed = seed;
      p.plan_mode = j.value("plan_mode", std::string("full"));
      p.abc = j.value("abc", std::string(""));
      if (j.contains("target_seconds") && j["target_seconds"].is_number()) {
        p.has_target_seconds = true;
        p.target_seconds = j["target_seconds"].get<double>();
      }
      p.max_plan_attempts = j.value("max_plan_attempts", 4);
      p.overlap_vocal = j.value("overlap_vocal", true);
      p.keep_harmony = j.value("keep_harmony", true);
      if (j.contains("cfg_scale") && j["cfg_scale"].is_number()) {
        p.has_cfg_scale = true;
        p.cfg_scale = j["cfg_scale"].get<float>();
      }
      p.ode_steps = j.value("ode_steps", 32);
      res = srv.pipe.render_instrumental(p);
    } else {
      throw std::invalid_argument("yue2: unknown operation '" + op + "'");
    }
    srv.renders.fetch_add(1, std::memory_order_relaxed);
  }

  h3::audio_codec::AudioBuffer buf;
  buf.planar = std::move(res.audio_planar);
  buf.channels = res.channels;
  buf.frames = res.num_samples;
  buf.sample_rate = res.sample_rate;
  h3::audio_codec::write_audio(out_path, buf, float32_wav, mp3_kbps);
  if (!abc_out_path.empty() && !res.score_abc.empty()) {
    write_text_file(abc_out_path, res.score_abc);
  }

  const double wall_ms = ms_since(wall_t0);
  const double dur_s = double(res.num_samples) / double(res.sample_rate);
  const auto [free_mb, total_mb] = query_vram_mb(device);

  nlohmann::json resp = {
      {"ok", true},
      {"operation", op},
      {"out", out_path.string()},
      {"seed", res.used_seed},
      {"cot", res.used_cot},
      {"sample_rate", res.sample_rate},
      {"duration_s", dur_s},
      {"abc_tokens", res.abc_tokens},
      {"semantic_tokens", res.semantic_tokens},
      {"latent_frames", res.latent_frames},
      {"abc_truncated", res.abc_truncated},
      {"semantic_truncated", res.semantic_truncated},
      {"vocal_notes_moved", res.vocal_notes_moved},
      {"ins_notes_after", res.ins_notes_after},
      {"nominal_seconds", res.nominal_seconds},
      {"configure_ms", res.timings.configure_ms},
      {"plan_ms", res.timings.plan_ms},
      {"semantic_ms", res.timings.semantic_ms},
      {"nar_ms", res.timings.nar_ms},
      {"vae_ms", res.timings.vae_ms},
      {"total_ms", res.timings.total_ms},
      {"wall_ms", wall_ms},
      {"peak_vram_mb", res.timings.peak_vram_mb},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
  if (!abc_out_path.empty() && !res.score_abc.empty()) resp["abc_out"] = abc_out_path.string();
  if (!res.score_abc.empty()) resp["score_abc"] = res.score_abc;
  return resp;
}

}  // namespace h3::cli
