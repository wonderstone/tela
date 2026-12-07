#include "acestep_cli.h"

#include "models/acestep/pipeline.h"
#include "models/audio_codec/audio_io.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace h3::cli {
namespace {

std::vector<std::int32_t> parse_csv_codes(const std::string& raw) {
  std::vector<std::int32_t> out;
  std::stringstream ss(raw);
  std::string item;
  while (std::getline(ss, item, ',')) {
    std::size_t a = 0, b = item.size();
    while (a < b && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
    if (a < b) out.push_back(std::stoi(item.substr(a, b - a)));
  }
  return out;
}

std::string read_text_file(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open file: " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

int run_acestep(const std::vector<std::string>& args) {
  h3::acestep::PipelineLoadConfig lcfg;
  h3::acestep::MusicRequest req;
  std::string out_path = "acestep_out.wav";
  bool no_lm = false;
  bool float32_wav = false;
  int mp3_kbps = 320;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    auto next_val = [&](const char* flag) -> std::string {
      if (i + 1 >= args.size()) throw std::invalid_argument(std::string("missing value for ") + flag);
      return args[++i];
    };
    if (a == "--checkpoints") lcfg.checkpoints_dir = fs::path(next_val("--checkpoints"));
    else if (a == "--dit" || a == "--model") lcfg.dit_dir = fs::path(next_val(a.c_str()));
    else if (a == "--lm") lcfg.lm_dir = fs::path(next_val("--lm"));
    else if (a == "--no-lm") { no_lm = true; req.use_lm = false; req.use_cot_metas = false; }
    else if (a == "--text-encoder") lcfg.text_encoder_dir = fs::path(next_val("--text-encoder"));
    else if (a == "--vae") lcfg.vae_dir = fs::path(next_val("--vae"));
    else if (a == "--device") lcfg.device = std::stoi(next_val("--device"));
    else if (a == "--task") req.task_type = next_val("--task");
    else if (a == "--caption") req.caption = next_val("--caption");
    else if (a == "--lyrics") req.lyrics = next_val("--lyrics");
    else if (a == "--lyrics-file") req.lyrics = read_text_file(fs::path(next_val("--lyrics-file")));
    else if (a == "--instruction") req.instruction = next_val("--instruction");
    else if (a == "--bpm") req.bpm = std::stoi(next_val("--bpm"));
    else if (a == "--keyscale") req.keyscale = next_val("--keyscale");
    else if (a == "--timesig") req.timesignature = next_val("--timesig");
    else if (a == "--language") req.vocal_language = next_val("--language");
    else if (a == "--duration") req.duration_seconds = std::stod(next_val("--duration"));
    else if (a == "--ref-audio") req.reference_audio_paths.emplace_back(next_val("--ref-audio"));
    else if (a == "--src-audio") req.src_audio_path = fs::path(next_val("--src-audio"));
    else if (a == "--audio-codes") req.audio_codes = parse_csv_codes(next_val("--audio-codes"));
    else if (a == "--repaint-start") req.repaint_start = std::stod(next_val("--repaint-start"));
    else if (a == "--repaint-end") req.repaint_end = std::stod(next_val("--repaint-end"));
    else if (a == "--repaint-crossfade") req.repaint_crossfade_frames = std::stoi(next_val("--repaint-crossfade"));
    else if (a == "--steps") req.infer_steps = std::stoi(next_val("--steps"));
    else if (a == "--shift") req.shift = std::stof(next_val("--shift"));
    else if (a == "--cfg") req.guidance_scale = std::stof(next_val("--cfg"));
    else if (a == "--cover-strength") req.audio_cover_strength = std::stof(next_val("--cover-strength"));
    else if (a == "--cover-noise") req.cover_noise_strength = std::stof(next_val("--cover-noise"));
    else if (a == "--sampler") {
      const std::string sm = next_val("--sampler");
      if (sm == "euler") req.sampler = h3::acestep::DiffusionSampler::ode_euler;
      else if (sm == "heun") req.sampler = h3::acestep::DiffusionSampler::ode_heun;
      else if (sm == "sde") req.sampler = h3::acestep::DiffusionSampler::sde;
      else throw std::invalid_argument("unknown --sampler: " + sm);
    }
    else if (a == "--lm-temp") req.lm_sample.temperature = std::stof(next_val("--lm-temp"));
    else if (a == "--lm-cfg") req.lm_sample.cfg_scale = std::stof(next_val("--lm-cfg"));
    else if (a == "--lm-top-k") req.lm_sample.top_k = std::stoi(next_val("--lm-top-k"));
    else if (a == "--lm-top-p") req.lm_sample.top_p = std::stof(next_val("--lm-top-p"));
    else if (a == "--lm-rep-penalty") req.lm_sample.repetition_penalty = std::stof(next_val("--lm-rep-penalty"));
    else if (a == "--no-cot") req.use_cot_metas = false;
    else if (a == "--seed") {
      const std::int64_t s = std::stoll(next_val("--seed"));
      if (s < 0) {
        std::random_device rd;
        req.seed = (std::uint64_t(rd()) << 32) ^ rd();
      } else {
        req.seed = static_cast<std::uint64_t>(s);
      }
      req.lm_sample.seed = req.seed;
    }
    else if (a == "--out" || a == "-o") out_path = next_val(a.c_str());
    else if (a == "--float32") float32_wav = true;
    else if (a == "--mp3-kbps") mp3_kbps = std::stoi(next_val("--mp3-kbps"));
    else throw std::invalid_argument("unknown acestep flag: " + a);
  }

  if (no_lm) lcfg.lm_dir.clear();
  if (lcfg.checkpoints_dir.empty() && lcfg.dit_dir.empty()) {
    throw std::invalid_argument("--checkpoints or --dit is required");
  }

  h3::acestep::AceStepPipeline pipe;
  pipe.configure(lcfg);
  const auto res = pipe.generate(req);
  h3::audio_codec::write_audio(fs::path(out_path), res.audio, float32_wav, mp3_kbps);

  nlohmann::json out{
      {"ok", true},
      {"out", out_path},
      {"task_type", req.task_type},
      {"duration_s", res.duration_seconds},
      {"sample_rate", res.audio.sample_rate},
      {"lm_ms", res.lm_ms},
      {"text_encode_ms", res.text_encode_ms},
      {"vae_encode_ms", res.vae_encode_ms},
      {"dit_ms", res.dit_ms},
      {"vae_decode_ms", res.vae_decode_ms},
      {"total_ms", res.total_ms},
      {"peak_vram_mb", res.peak_vram_mb},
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
  std::printf("%s\n", out.dump(2).c_str());
  return 0;
}

}  // namespace h3::cli
