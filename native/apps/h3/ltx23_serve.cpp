#include "ltx23_serve.h"

#include "core/check.h"
#include "models/ltx23/ltx23_pipeline.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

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

fs::path utf8_to_path(const std::string& raw) {
  return fs::path(std::u8string(reinterpret_cast<const char8_t*>(raw.data()), raw.size()));
}

fs::path validate_path_in_roots(const std::string& raw, const std::vector<std::string>& roots, const char* label,
                                bool must_exist, const std::vector<std::string>& allowed_exts = {}) {
  if (raw.empty() || raw.find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string("ltx23: empty or NUL in ") + label + " path");
  }
  if (raw.size() >= 2 && ((raw[0] == '\\' && raw[1] == '\\') || (raw[0] == '/' && raw[1] == '/'))) {
    throw std::invalid_argument(std::string("ltx23: UNC path rejected for ") + label);
  }
  if (raw.size() > 2 && raw.find(':', 2) != std::string::npos) {
    throw std::invalid_argument(std::string("ltx23: ADS/colon path rejected for ") + label);
  }
  const fs::path p = utf8_to_path(raw);
  for (const auto& part : p) {
    if (part == "..") {
      throw std::invalid_argument(std::string("ltx23: parent traversal '..' rejected for ") + label);
    }
  }
  std::error_code ec;
  if (must_exist && !fs::exists(p, ec)) {
    throw std::invalid_argument(std::string("ltx23: missing ") + label + " path: " + raw);
  }
  const fs::path canon = fs::weakly_canonical(p, ec);
  if (ec) throw std::invalid_argument(std::string("ltx23: invalid ") + label + " path: " + raw);
  const fs::path norm = canon.lexically_normal();

  if (!allowed_exts.empty()) {
    const std::string ext = to_lower_ascii(norm.extension().string());
    bool ok_ext = false;
    for (const auto& ae : allowed_exts) {
      if (ext == ae) {
        ok_ext = true;
        break;
      }
    }
    if (!ok_ext) throw std::invalid_argument(std::string("ltx23: unsupported extension for ") + label);
  }

  if (!roots.empty()) {
    const std::string norm_l = to_lower_ascii(norm.string());
    bool ok = false;
    for (const auto& raw_root : roots) {
      std::error_code rec;
      const auto r_canon = fs::weakly_canonical(utf8_to_path(raw_root), rec);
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
    if (!ok) throw std::invalid_argument(std::string("ltx23: path outside allowed roots for ") + label);
  }
  return norm;
}

ltx23::DitPrecision parse_precision(const std::string& p) {
  const std::string l = to_lower_ascii(p);
  if (l.empty() || l == "auto") return ltx23::DitPrecision::auto_detect;
  if (l == "fp8" || l == "f8") return ltx23::DitPrecision::fp8;
  if (l == "bf16") return ltx23::DitPrecision::bf16;
  if (l == "int8" || l == "convrot") return ltx23::DitPrecision::int8_convrot;
  if (l == "gguf") return ltx23::DitPrecision::gguf_native;
  throw std::invalid_argument("ltx23: invalid precision '" + p + "'");
}

ltx23::PipelineLoadOptions build_load_options(const Ltx23ServeConfig& cfg, const nlohmann::json& j) {
  ltx23::PipelineLoadOptions opt;
  auto pick = [&](const char* key, const std::string& def, bool req) -> fs::path {
    const std::string raw =
        (j.contains(key) && j[key].is_string() && !j[key].get<std::string>().empty()) ? j[key].get<std::string>()
                                                                                      : def;
    if (raw.empty()) {
      if (req) throw std::invalid_argument(std::string("ltx23: missing required model path '") + key + "'");
      return {};
    }
    return validate_path_in_roots(raw, cfg.allowed_roots, key, true);
  };
  opt.dit_path = pick("dit", cfg.dit, false);
  opt.aux_safetensors_path = pick("aux_safetensors", cfg.aux_safetensors, false);
  opt.gemma_path = pick("gemma", cfg.gemma, false);
  opt.tokenizer_path = pick("tokenizer", cfg.tokenizer, false);
  opt.spatial_upscaler_path = pick("spatial_upscaler", cfg.spatial_upscaler, false);
  opt.temporal_upscaler_path = pick("temporal_upscaler", cfg.temporal_upscaler, false);
  opt.precision = parse_precision(j.value("precision", cfg.precision));
  opt.vram_budget_bytes = j.value("vram_budget_bytes", cfg.vram_budget_bytes);
  return opt;
}

bool load_options_equal(const ltx23::PipelineLoadOptions& a, const ltx23::PipelineLoadOptions& b) {
  return a.dit_path == b.dit_path && a.aux_safetensors_path == b.aux_safetensors_path &&
         a.gemma_path == b.gemma_path && a.tokenizer_path == b.tokenizer_path &&
         a.spatial_upscaler_path == b.spatial_upscaler_path &&
         a.temporal_upscaler_path == b.temporal_upscaler_path && a.precision == b.precision &&
         a.vram_budget_bytes == b.vram_budget_bytes;
}

const char* precision_name(ltx23::DitPrecision p) {
  switch (p) {
    case ltx23::DitPrecision::fp8: return "fp8";
    case ltx23::DitPrecision::bf16: return "bf16";
    case ltx23::DitPrecision::int8_convrot: return "int8_convrot";
    case ltx23::DitPrecision::gguf_native: return "gguf_native";
    case ltx23::DitPrecision::auto_detect: return "auto";
  }
  return "unknown";
}

}  // namespace

struct Ltx23Server {
  Ltx23ServeConfig cfg;
  int device = 0;
  std::mutex mu;
  std::atomic<std::uint64_t> renders{0};
  ltx23::PipelineLoadOptions loaded_opt;
  ltx23::Ltx23Pipeline pipe;
};

void Ltx23ServerDeleter::operator()(Ltx23Server* p) const { delete p; }

std::unique_ptr<Ltx23Server, Ltx23ServerDeleter> create_ltx23_server(const Ltx23ServeConfig& cfg, int device) {
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<Ltx23Server, Ltx23ServerDeleter>(new Ltx23Server());
  srv->cfg = cfg;
  srv->device = device;
  const auto opt = build_load_options(cfg, nlohmann::json::object());
  if (!opt.dit_path.empty() && !opt.gemma_path.empty() && cfg.preload) {
    srv->pipe.load(opt);
    srv->loaded_opt = opt;
  }
  return srv;
}

nlohmann::json ltx23_health(Ltx23Server& srv, int device, const std::string& gpu_name) {
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  const auto st = srv.pipe.stats();
  return {
      {"ok", true},
      {"ready", true},
      {"mode", "ltx23"},
      {"gpu", gpu_name},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
      {"loaded", st.loaded},
      {"precision", precision_name(st.precision)},
      {"resident_blocks", st.resident_blocks},
      {"streamed_blocks", st.streamed_blocks},
      {"resident_vram_mb", static_cast<double>(st.resident_vram_bytes) / (1024.0 * 1024.0)},
      {"has_spatial_upscaler", st.has_spatial_upscaler},
      {"has_temporal_upscaler", st.has_temporal_upscaler},
      {"dit", srv.loaded_opt.dit_path.string()},
      {"gemma", srv.loaded_opt.gemma_path.string()},
      {"renders", srv.renders.load(std::memory_order_relaxed)},
  };
}

nlohmann::json ltx23_unload(Ltx23Server& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  srv.pipe.unload();
  srv.loaded_opt = {};
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {{"ok", true}, {"unloaded", true}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}};
}

nlohmann::json ltx23_load(Ltx23Server& srv, const std::string& body_json, int device) {
  const auto j = nlohmann::json::parse(body_json);
  const auto opt = build_load_options(srv.cfg, j);
  if (opt.dit_path.empty() || opt.gemma_path.empty()) {
    throw std::invalid_argument("ltx23 load: both 'dit' and 'gemma' paths must be configured or supplied");
  }
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto t0 = Clock::now();
  if (!srv.pipe.is_loaded() || !load_options_equal(srv.loaded_opt, opt)) {
    srv.pipe.unload();
    srv.pipe.load(opt);
    srv.loaded_opt = opt;
  }
  const auto st = srv.pipe.stats();
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {
      {"ok", true},
      {"load_ms", ms_since(t0)},
      {"precision", precision_name(st.precision)},
      {"resident_blocks", st.resident_blocks},
      {"streamed_blocks", st.streamed_blocks},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
}

nlohmann::json ltx23_generate(Ltx23Server& srv, const std::string& body_json, int device) {
  const auto wall_t0 = Clock::now();
  const auto j = nlohmann::json::parse(body_json);
  const auto& write_roots =
      srv.cfg.writable_output_roots.empty() ? srv.cfg.allowed_roots : srv.cfg.writable_output_roots;

  if (!j.contains("out") || !j["out"].is_string() || j["out"].get<std::string>().empty()) {
    throw std::invalid_argument("ltx23: 'out' path is required");
  }
  const fs::path out_path =
      validate_path_in_roots(j["out"].get<std::string>(), write_roots, "out", false, {".mp4", ".png", ".jpg", ".webp"});

  fs::path out_wav_path;
  if (j.contains("out_wav") && j["out_wav"].is_string() && !j["out_wav"].get<std::string>().empty()) {
    out_wav_path = validate_path_in_roots(j["out_wav"].get<std::string>(), write_roots, "out_wav", false,
                                          {".wav", ".mp3", ".flac"});
  }

  ltx23::Ltx23GenerateRequest req;
  req.prompt = j.value("prompt", std::string(""));
  if (req.prompt.empty()) throw std::invalid_argument("ltx23: 'prompt' is required");
  if (j.contains("negative_prompt") && j["negative_prompt"].is_string()) {
    req.negative_prompt = j["negative_prompt"].get<std::string>();
  } else if (j.contains("prompt_neg") && j["prompt_neg"].is_string()) {
    req.negative_prompt = j["prompt_neg"].get<std::string>();
  }

  req.width = j.value("width", 768);
  req.height = j.value("height", 512);
  req.frames = j.value("frames", 121);
  req.fps = j.value("fps", 24.0f);
  req.two_stage_upsample = j.value("two_stage_upsample", false);
  req.upsample_spatial = j.value("upsample_spatial", true);
  req.upsample_temporal = j.value("upsample_temporal", false);
  req.generate_audio = j.value("generate_audio", true);

  req.sampler.steps = j.value("steps", 20);
  req.sampler.distilled = j.value("distilled", false);
  if (j.contains("manual_sigmas") && j["manual_sigmas"].is_array()) {
    req.sampler.manual_sigmas = j["manual_sigmas"].get<std::vector<float>>();
  }
  req.sampler.video_cfg = j.value("video_cfg", j.value("cfg", 3.0f));
  req.sampler.audio_cfg = j.value("audio_cfg", 7.0f);
  req.sampler.stg_scale = j.value("stg_scale", 0.0f);
  if (j.contains("stg_blocks") && j["stg_blocks"].is_array()) {
    req.sampler.stg_blocks = j["stg_blocks"].get<std::vector<int>>();
  }
  req.sampler.modality_scale = j.value("modality_scale", 1.0f);
  req.sampler.eta = j.value("eta", 0.0f);
  req.sampler.max_shift = j.value("max_shift", 2.05f);
  req.sampler.base_shift = j.value("base_shift", 0.95f);
  req.sampler.stretch = j.value("stretch", true);
  req.sampler.terminal = j.value("terminal", 0.1f);
  if (j.contains("seed") && !(j["seed"].is_number_integer() && j["seed"].get<std::int64_t>() < 0)) {
    req.sampler.seed = j["seed"].get<std::uint64_t>();
  } else {
    std::random_device rd;
    req.sampler.seed = (std::uint64_t(rd()) << 32) ^ rd();
  }

  auto val_in = [&](const std::string& raw, const char* lbl) {
    return validate_path_in_roots(raw, srv.cfg.allowed_roots, lbl, true);
  };
  if (j.contains("first_frame") && j["first_frame"].is_string() && !j["first_frame"].get<std::string>().empty()) {
    req.guides.push_back(
        ltx23::GuideSpec{val_in(j["first_frame"], "first_frame"), {}, 0, j.value("first_frame_strength", 1.0f), true,
                         false, 1, j.value("guide_crf", 0), 0});
  }
  if (j.contains("last_frame") && j["last_frame"].is_string() && !j["last_frame"].get<std::string>().empty()) {
    req.guides.push_back(
        ltx23::GuideSpec{val_in(j["last_frame"], "last_frame"), {}, -1, j.value("last_frame_strength", 1.0f), true,
                         false, 1, j.value("guide_crf", 0), 0});
  }
  if (j.contains("cond_video") && j["cond_video"].is_string() && !j["cond_video"].get<std::string>().empty()) {
    req.guides.push_back(ltx23::GuideSpec{
        val_in(j["cond_video"], "cond_video"),
        {},
        j.value("cond_frame_idx", 0),
        j.value("cond_video_strength", 1.0f),
        j.value("cond_video_inplace", false),
        j.value("cond_tail", false),
        j.value("cond_frames", 0),
        j.value("guide_crf", 0),
        j.value("guide_downscale", 0),
    });
  }
  if (j.contains("guides") && j["guides"].is_array()) {
    for (const auto& gj : j["guides"]) {
      ltx23::GuideSpec gs;
      gs.media_path = val_in(gj.at("path").get<std::string>(), "guide");
      if (gj.contains("mask") && gj["mask"].is_string() && !gj["mask"].get<std::string>().empty()) {
        gs.mask_path = val_in(gj["mask"].get<std::string>(), "guide_mask");
      }
      gs.frame_idx = gj.value("frame_idx", 0);
      gs.strength = gj.value("strength", 1.0f);
      gs.inplace = gj.value("inplace", false);
      gs.from_tail = gj.value("from_tail", false);
      gs.max_frames = gj.value("max_frames", 0);
      gs.crf = gj.value("crf", 0);
      gs.downscale_factor = gj.value("downscale_factor", 0);
      req.guides.push_back(std::move(gs));
    }
  }
  if (j.contains("cond_audio") && j["cond_audio"].is_string() && !j["cond_audio"].get<std::string>().empty()) {
    req.cond_audio_path = val_in(j["cond_audio"], "cond_audio");
    req.cond_audio_strength = j.value("cond_audio_strength", 1.0f);
  }
  if (j.contains("ref_audio") && j["ref_audio"].is_string() && !j["ref_audio"].get<std::string>().empty()) {
    req.ref_audio_path = val_in(j["ref_audio"], "ref_audio");
    req.ref_audio_strength = j.value("ref_audio_strength", 1.0f);
  }

  auto parse_lora_list = [&](const char* key, std::vector<ltx23::LoraSpec>& dst) {
    if (!j.contains(key) || !j[key].is_array()) return;
    for (const auto& lj : j[key]) {
      ltx23::LoraSpec ls;
      ls.path = val_in(lj.at("path").get<std::string>(), key);
      ls.strength = lj.value("strength", 1.0f);
      dst.push_back(std::move(ls));
    }
  };
  parse_lora_list("loras", req.loras);
  parse_lora_list("stage2_loras", req.stage2_loras);

  const auto load_opt = build_load_options(srv.cfg, j);
  if (load_opt.dit_path.empty() || load_opt.gemma_path.empty()) {
    throw std::invalid_argument("ltx23 generate: 'dit' and 'gemma' must be set");
  }

  ltx23::Ltx23Result res;
  double load_ms = 0.0;
  ltx23::PipelineRuntimeStats st;
  {
    std::lock_guard<std::mutex> lock(srv.mu);
    const auto tl0 = Clock::now();
    if (!srv.pipe.is_loaded() || !load_options_equal(srv.loaded_opt, load_opt)) {
      srv.pipe.unload();
      srv.pipe.load(load_opt);
      srv.loaded_opt = load_opt;
    }
    load_ms = ms_since(tl0);
    res = srv.pipe.generate(req);
    st = srv.pipe.stats();
    srv.renders.fetch_add(1, std::memory_order_relaxed);
  }

  if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path());
  if (!out_wav_path.empty() && out_wav_path.has_parent_path()) fs::create_directories(out_wav_path.parent_path());
  ltx23::Ltx23Pipeline::write_result_media(res, out_path, out_wav_path);

  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {
      {"ok", true},
      {"out", out_path.string()},
      {"out_wav", out_wav_path.string()},
      {"seed", req.sampler.seed},
      {"frames", res.frames},
      {"width", res.width},
      {"height", res.height},
      {"fps", res.fps},
      {"audio_samples", res.audio.frames},
      {"audio_rate", res.audio.sample_rate},
      {"precision", precision_name(st.precision)},
      {"resident_blocks", st.resident_blocks},
      {"streamed_blocks", st.streamed_blocks},
      {"load_ms", load_ms},
      {"text_encode_ms", res.timing.text_encode_ms},
      {"dit_stage1_ms", res.timing.dit_stage1_ms},
      {"upsample_ms", res.timing.upsample_ms},
      {"dit_stage2_ms", res.timing.dit_stage2_ms},
      {"video_vae_ms", res.timing.video_vae_ms},
      {"audio_vae_vocoder_ms", res.timing.audio_vae_vocoder_ms},
      {"total_ms", res.timing.total_ms},
      {"wall_ms", ms_since(wall_t0)},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
}

}  // namespace h3::cli
