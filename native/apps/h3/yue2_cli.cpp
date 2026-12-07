#include "yue2_cli.h"

#include "models/audio_codec/audio_io.h"
#include "models/yue2/pipeline.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace h3::cli {
namespace {

std::string read_text(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  if (!in) throw std::runtime_error("yue2 cli: cannot open " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

void write_text(const fs::path& p, const std::string& txt) {
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  if (!out) throw std::runtime_error("yue2 cli: cannot write " + p.string());
  out.write(txt.data(), static_cast<std::streamsize>(txt.size()));
}

}  // namespace

int run_yue2(const std::vector<std::string>& args) {
  h3::yue2::YuE2ModelPaths paths;
  std::string op = "song";
  std::string style;
  std::string lyrics;
  std::string cot = "full";
  std::string plan_mode = "full";
  std::string abc_in;
  std::uint64_t seed = 831001;
  bool has_seed = false;
  bool has_cfg = false;
  float cfg_scale = 1.0f;
  int ode_steps = 32;
  bool has_target = false;
  double target_seconds = 0.0;
  int max_plan_attempts = 4;
  bool overlap_vocal = true;
  bool keep_harmony = true;

  fs::path out_path = "yue2_out.flac";
  fs::path abc_out_path;
  bool float32_wav = false;
  int mp3_kbps = 320;
  int abc_max_tokens = -1;
  int sem_max_tokens = -1;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= args.size()) throw std::invalid_argument(std::string("yue2: missing value for ") + flag);
      return args[++i];
    };
    const auto eq = a.find('=');
    const std::string k = (eq == std::string::npos) ? a : a.substr(0, eq);
    auto val = [&]() -> std::string {
      if (eq != std::string::npos) return a.substr(eq + 1);
      return need(k.c_str());
    };

    if (k == "--model") paths.model_dir = val();
    else if (k == "--vae") paths.vae_dir = val();
    else if (k == "--device") paths.device = std::stoi(val());
    else if (k == "--max-seq") paths.max_seq = std::stoi(val());
    else if (k == "--op" || k == "--operation") op = val();
    else if (k == "--instrumental") op = "instrumental";
    else if (k == "--style" || k == "--tags") style = val();
    else if (k == "--lyrics") lyrics = val();
    else if (k == "--lyrics-file") lyrics = read_text(val());
    else if (k == "--cot") cot = val();
    else if (k == "--plan-mode") plan_mode = val();
    else if (k == "--abc") abc_in = val();
    else if (k == "--abc-file") abc_in = read_text(val());
    else if (k == "--target-seconds") { target_seconds = std::stod(val()); has_target = true; }
    else if (k == "--max-plan-attempts") max_plan_attempts = std::stoi(val());
    else if (k == "--ode-steps" || k == "--steps") ode_steps = std::stoi(val());
    else if (k == "--cfg" || k == "--cfg-scale") { cfg_scale = std::stof(val()); has_cfg = true; }
    else if (k == "--abc-max-tokens") abc_max_tokens = std::stoi(val());
    else if (k == "--max-tokens" || k == "--semantic-max-tokens") sem_max_tokens = std::stoi(val());
    else if (k == "--no-harmony") keep_harmony = false;
    else if (k == "--seed") {
      const long long sv = std::stoll(val());
      if (sv < 0) {
        std::random_device rd;
        seed = (std::uint64_t(rd()) << 32) ^ rd();
      } else {
        seed = static_cast<std::uint64_t>(sv);
      }
      has_seed = true;
    } else if (k == "-o" || k == "--out" || k == "--output") out_path = val();
    else if (k == "--abc-out") abc_out_path = val();
    else if (k == "--float32-wav") float32_wav = true;
    else if (k == "--mp3-kbps") mp3_kbps = std::stoi(val());
    else throw std::invalid_argument("yue2: unknown flag: " + a);
  }

  if (paths.model_dir.empty() || paths.vae_dir.empty()) {
    throw std::invalid_argument("yue2: --model and --vae directories are required");
  }
  if (style.empty()) throw std::invalid_argument("yue2: --style is required");
  if (!has_seed) {
    std::random_device rd;
    seed = (std::uint64_t(rd()) << 32) ^ rd();
  }

  h3::yue2::YuE2Pipeline pipe;
  pipe.configure(paths);

  h3::yue2::RenderResult res;
  if (op == "render_song" || op == "song") {
    h3::yue2::RenderSongParams p;
    p.style = style;
    p.lyrics = lyrics;
    p.cot = cot;
    p.seed = seed;
    p.abc = abc_in;
    p.has_cfg_scale = has_cfg;
    p.cfg_scale = cfg_scale;
    p.ode_steps = ode_steps;
    if (abc_max_tokens > 0) p.abc_sampling.max_tokens = abc_max_tokens;
    if (sem_max_tokens > 0) p.semantic_sampling.max_tokens = sem_max_tokens;
    res = pipe.render_song(p);
  } else if (op == "render_instrumental" || op == "instrumental") {
    h3::yue2::RenderInstrumentalParams p;
    p.style = style;
    p.seed = seed;
    p.plan_mode = plan_mode;
    p.abc = abc_in;
    p.has_target_seconds = has_target;
    p.target_seconds = target_seconds;
    p.max_plan_attempts = max_plan_attempts;
    p.overlap_vocal = overlap_vocal;
    p.keep_harmony = keep_harmony;
    p.has_cfg_scale = has_cfg;
    p.cfg_scale = cfg_scale;
    p.ode_steps = ode_steps;
    res = pipe.render_instrumental(p);
  } else {
    throw std::invalid_argument("yue2: unknown --operation: " + op);
  }

  h3::audio_codec::AudioBuffer buf;
  buf.planar = std::move(res.audio_planar);
  buf.channels = res.channels;
  buf.frames = res.num_samples;
  buf.sample_rate = res.sample_rate;
  h3::audio_codec::write_audio(out_path, buf, float32_wav, mp3_kbps);
  if (!abc_out_path.empty() && !res.score_abc.empty()) {
    write_text(abc_out_path, res.score_abc);
  }

  const double dur_s = double(res.num_samples) / double(res.sample_rate);
  const nlohmann::json summary = {
      {"ok", true},
      {"operation", op},
      {"out", out_path.string()},
      {"sample_rate", res.sample_rate},
      {"duration_s", dur_s},
      {"seed", res.used_seed},
      {"cot", res.used_cot},
      {"abc_tokens", res.abc_tokens},
      {"semantic_tokens", res.semantic_tokens},
      {"latent_frames", res.latent_frames},
      {"vocal_notes_moved", res.vocal_notes_moved},
      {"ins_notes_after", res.ins_notes_after},
      {"nominal_seconds", res.nominal_seconds},
      {"configure_ms", res.timings.configure_ms},
      {"plan_ms", res.timings.plan_ms},
      {"semantic_ms", res.timings.semantic_ms},
      {"nar_ms", res.timings.nar_ms},
      {"vae_ms", res.timings.vae_ms},
      {"total_ms", res.timings.total_ms},
      {"peak_vram_mb", res.timings.peak_vram_mb},
  };
  std::printf("%s\n", summary.dump(2).c_str());
  return 0;
}

}  // namespace h3::cli
