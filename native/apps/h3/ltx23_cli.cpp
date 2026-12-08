#include "ltx23_cli.h"

#include "models/ltx23/ltx23_pipeline.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace fs = std::filesystem;

namespace h3::cli {
namespace {

std::string read_text_or_literal(const std::string& v) {
  if (v.size() > 1 && v[0] == '@') {
    const fs::path p(v.substr(1));
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("ltx23 cli: cannot read prompt file " + p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
  }
  return v;
}

std::vector<std::string> split_char(std::string_view s, char delim) {
  std::vector<std::string> out;
  std::size_t start = 0;
  while (start <= s.size()) {
    const std::size_t pos = s.find(delim, start);
    if (pos == std::string_view::npos) {
      out.emplace_back(s.substr(start));
      break;
    }
    out.emplace_back(s.substr(start, pos - start));
    start = pos + 1;
  }
  return out;
}

std::pair<fs::path, float> parse_path_strength(std::string_view spec, float def_strength = 1.0f) {
  // Handle Windows drive letter e.g. C:\... or E:\... cleanly by scanning ':' only after index 2.
  const std::size_t search_from = (spec.size() >= 2 && spec[1] == ':') ? 2u : 0u;
  const std::size_t col = spec.find(':', search_from);
  if (col == std::string_view::npos) return {fs::path(spec), def_strength};
  const fs::path p(spec.substr(0, col));
  const float s = std::strtof(std::string(spec.substr(col + 1)).c_str(), nullptr);
  return {p, s};
}

ltx23::GuideSpec parse_keyframe_spec(std::string_view spec, bool inplace_default) {
  ltx23::GuideSpec g;
  g.inplace = inplace_default;
  const std::size_t search_from = (spec.size() >= 2 && spec[1] == ':') ? 2u : 0u;
  const std::size_t c1 = spec.find(':', search_from);
  if (c1 == std::string_view::npos) {
    g.media_path = fs::path(spec);
    return g;
  }
  g.media_path = fs::path(spec.substr(0, c1));
  const auto rest = split_char(spec.substr(c1 + 1), ':');
  if (!rest.empty() && !rest[0].empty()) g.frame_idx = std::atoi(rest[0].c_str());
  if (rest.size() > 1 && !rest[1].empty()) g.strength = std::strtof(rest[1].c_str(), nullptr);
  if (rest.size() > 2 && !rest[2].empty()) g.mask_path = fs::path(rest[2]);
  return g;
}

ltx23::DitPrecision parse_precision_word(std::string_view v) {
  if (v == "auto" || v.empty()) return ltx23::DitPrecision::auto_detect;
  if (v == "fp8" || v == "f8") return ltx23::DitPrecision::fp8;
  if (v == "bf16") return ltx23::DitPrecision::bf16;
  if (v == "int8" || v == "convrot") return ltx23::DitPrecision::int8_convrot;
  if (v == "gguf") return ltx23::DitPrecision::gguf_native;
  throw std::invalid_argument("ltx23 cli: unknown precision '" + std::string(v) + "'");
}

}  // namespace

int run_ltx23(const std::vector<std::string>& args) {
  ltx23::PipelineLoadOptions load_opt;
  ltx23::Ltx23GenerateRequest req;
  fs::path out_path = "ltx23_out.mp4";
  fs::path out_wav_path;
  bool has_seed = false;
  std::optional<ltx23::GuideSpec> pending_cond_video;
  int cond_frames = 0, cond_frame_idx = 0, guide_crf = 0, guide_downscale = 0;
  bool cond_tail = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    auto eq = a.find('=');
    const std::string k = (eq == std::string::npos) ? a : a.substr(0, eq);
    auto val = [&]() -> std::string {
      if (eq != std::string::npos) return a.substr(eq + 1);
      if (i + 1 >= args.size()) throw std::invalid_argument("ltx23 cli: missing value for " + k);
      return args[++i];
    };

    if (k == "--dit") load_opt.dit_path = val();
    else if (k == "--aux" || k == "--vae") load_opt.aux_safetensors_path = val();
    else if (k == "--gemma" || k == "--te") load_opt.gemma_path = val();
    else if (k == "--tokenizer") load_opt.tokenizer_path = val();
    else if (k == "--spatial-up" || k == "--spatial-upscaler") load_opt.spatial_upscaler_path = val();
    else if (k == "--temporal-up" || k == "--temporal-upscaler") load_opt.temporal_upscaler_path = val();
    else if (k == "--precision") load_opt.precision = parse_precision_word(val());
    else if (k == "--vram-budget") load_opt.vram_budget_bytes = std::strtoull(val().c_str(), nullptr, 10);
    else if (k == "--prompt" || k == "-p") req.prompt = read_text_or_literal(val());
    else if (k == "--prompt-neg" || k == "--neg") req.negative_prompt = read_text_or_literal(val());
    else if (k == "--width" || k == "-W") req.width = std::stoi(val());
    else if (k == "--height" || k == "-H") req.height = std::stoi(val());
    else if (k == "--frames" || k == "-F") req.frames = std::stoi(val());
    else if (k == "--fps") req.fps = std::stof(val());
    else if (k == "--steps") req.sampler.steps = std::stoi(val());
    else if (k == "--distilled") req.sampler.distilled = true;
    else if (k == "--manual-sigmas") {
      for (const std::string& s : split_char(val(), ',')) {
        if (!s.empty()) req.sampler.manual_sigmas.push_back(std::stof(s));
      }
    } else if (k == "--video-cfg" || k == "--cfg") req.sampler.video_cfg = std::stof(val());
    else if (k == "--audio-cfg") req.sampler.audio_cfg = std::stof(val());
    else if (k == "--stg-scale" || k == "--stg") req.sampler.stg_scale = std::stof(val());
    else if (k == "--stg-blocks") {
      req.sampler.stg_blocks.clear();
      for (const std::string& s : split_char(val(), ',')) {
        if (!s.empty()) req.sampler.stg_blocks.push_back(std::stoi(s));
      }
    } else if (k == "--modality-scale") req.sampler.modality_scale = std::stof(val());
    else if (k == "--eta") req.sampler.eta = std::stof(val());
    else if (k == "--seed") {
      const long long sv = std::stoll(val());
      if (sv < 0) {
        std::random_device rd;
        req.sampler.seed = (std::uint64_t(rd()) << 32) ^ rd();
      } else {
        req.sampler.seed = static_cast<std::uint64_t>(sv);
      }
      has_seed = true;
    } else if (k == "--first-frame") {
      auto [p, s] = parse_path_strength(val(), 1.0f);
      req.guides.push_back(ltx23::GuideSpec{p, {}, 0, s, true, false, 1, 0, 0});
    } else if (k == "--last-frame") {
      auto [p, s] = parse_path_strength(val(), 1.0f);
      req.guides.push_back(ltx23::GuideSpec{p, {}, -1, s, true, false, 1, 0, 0});
    } else if (k == "--keyframe") {
      req.guides.push_back(parse_keyframe_spec(val(), true));
    } else if (k == "--guide") {
      req.guides.push_back(parse_keyframe_spec(val(), false));
    } else if (k == "--cond-video") {
      auto [p, s] = parse_path_strength(val(), 1.0f);
      pending_cond_video = ltx23::GuideSpec{p, {}, 0, s, false, false, 0, 0, 0};
    } else if (k == "--cond-frames") cond_frames = std::stoi(val());
    else if (k == "--cond-frame-idx") cond_frame_idx = std::stoi(val());
    else if (k == "--cond-tail") cond_tail = true;
    else if (k == "--guide-crf") guide_crf = std::stoi(val());
    else if (k == "--guide-downscale") guide_downscale = std::stoi(val());
    else if (k == "--cond-audio") {
      auto [p, s] = parse_path_strength(val(), 1.0f);
      req.cond_audio_path = p;
      req.cond_audio_strength = s;
    } else if (k == "--ref-audio") {
      auto [p, s] = parse_path_strength(val(), 1.0f);
      req.ref_audio_path = p;
      req.ref_audio_strength = s;
    } else if (k == "--lora") {
      auto [p, s] = parse_path_strength(val(), 1.0f);
      req.loras.push_back(ltx23::LoraSpec{p, s});
    } else if (k == "--stage2-lora") {
      req.has_stage2_loras = true;
      auto [p, s] = parse_path_strength(val(), 1.0f);
      req.stage2_loras.push_back(ltx23::LoraSpec{p, s});
    } else if (k == "--stage2-clear-loras") {
      req.has_stage2_loras = true;
      req.stage2_loras.clear();
    } else if (k == "--two-stage") req.two_stage_upsample = true;
    else if (k == "--spatial-upsample") {
      req.two_stage_upsample = true;
      req.upsample_spatial = true;
    } else if (k == "--temporal-upsample") {
      req.two_stage_upsample = true;
      req.upsample_temporal = true;
    } else if (k == "--no-audio") req.generate_audio = false;
    else if (k == "-o" || k == "--out" || k == "--output") out_path = val();
    else if (k == "--out-wav") out_wav_path = val();
    else {
      throw std::invalid_argument("ltx23 cli: unknown flag '" + a + "'");
    }
  }

  if (load_opt.dit_path.empty() || load_opt.gemma_path.empty()) {
    throw std::invalid_argument("ltx23 cli: --dit and --gemma are required");
  }
  if (req.prompt.empty()) {
    throw std::invalid_argument("ltx23 cli: --prompt is required");
  }
  if (!has_seed) {
    std::random_device rd;
    req.sampler.seed = (std::uint64_t(rd()) << 32) ^ rd();
  }
  if (pending_cond_video.has_value()) {
    pending_cond_video->frame_idx = cond_frame_idx;
    pending_cond_video->max_frames = cond_frames;
    pending_cond_video->from_tail = cond_tail;
    req.guides.push_back(*pending_cond_video);
  }
  for (auto& g : req.guides) {
    if (g.crf == 0) g.crf = guide_crf;
    if (g.downscale_factor == 0) g.downscale_factor = guide_downscale;
  }

  if (!out_path.empty() && !out_path.is_absolute()) out_path = fs::absolute(out_path);
  if (!out_wav_path.empty() && !out_wav_path.is_absolute()) out_wav_path = fs::absolute(out_wav_path);
  ltx23::Ltx23Pipeline::validate_request(req, out_path);
  ltx23::Ltx23Pipeline pipe;
  pipe.load(load_opt);
  const auto res = pipe.generate(req);
  if (out_path.has_parent_path()) fs::create_directories(out_path.parent_path());
  if (!out_wav_path.empty() && out_wav_path.has_parent_path()) fs::create_directories(out_wav_path.parent_path());
  ltx23::Ltx23Pipeline::write_result_media(res, out_path, out_wav_path);

  const auto st = pipe.stats();
  const nlohmann::json summary = {
      {"ok", true},
      {"out", out_path.string()},
      {"frames", res.frames},
      {"width", res.width},
      {"height", res.height},
      {"fps", res.fps},
      {"audio_samples", res.audio.frames},
      {"audio_rate", res.audio.sample_rate},
      {"resident_blocks", st.resident_blocks},
      {"streamed_blocks", st.streamed_blocks},
      {"resident_vram_mb", static_cast<double>(st.resident_vram_bytes) / (1024.0 * 1024.0)},
      {"text_encode_ms", res.timing.text_encode_ms},
      {"dit_stage1_ms", res.timing.dit_stage1_ms},
      {"upsample_ms", res.timing.upsample_ms},
      {"dit_stage2_ms", res.timing.dit_stage2_ms},
      {"video_vae_ms", res.timing.video_vae_ms},
      {"audio_vae_vocoder_ms", res.timing.audio_vae_vocoder_ms},
      {"total_ms", res.timing.total_ms},
  };
  std::printf("%s\n", summary.dump(2).c_str());
  return 0;
}

}  // namespace h3::cli
