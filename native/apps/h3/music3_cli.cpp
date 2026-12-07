#include "music3_cli.h"

#include "models/audio_codec/audio_io.h"
#include "models/music3/pipeline.h"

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
  if (!in) throw std::runtime_error("music3 cli: cannot open " + p.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

}  // namespace

int run_music3(const std::vector<std::string>& args) {
  h3::music3::ModelPaths paths;
  h3::music3::Music3Request req;
  fs::path out_path = "music3_out.flac";
  bool float32_wav = false;
  int mp3_kbps = 320;
  bool has_seed = false;

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= args.size()) throw std::invalid_argument(std::string("music3: missing value for ") + flag);
      return args[++i];
    };
    auto eq = a.find('=');
    const std::string k = (eq == std::string::npos) ? a : a.substr(0, eq);
    auto val = [&]() -> std::string {
      if (eq != std::string::npos) return a.substr(eq + 1);
      return need(k.c_str());
    };

    if (k == "--te" || k == "--text-encoder") paths.text_encoder = val();
    else if (k == "--dit") paths.dit = val();
    else if (k == "--dav" || k == "--vocoder") paths.vocoder = val();
    else if (k == "--device") paths.device = std::stoi(val());
    else if (k == "--max-seq") paths.max_ar_seq = std::stoi(val());
    else if (k == "--caption" || k == "--prompt" || k == "-p") req.caption = val();
    else if (k == "--lyrics") req.lyrics = val();
    else if (k == "--lyrics-file") req.lyrics = read_text(val());
    else if (k == "--duration" || k == "--max-duration") req.max_duration = std::stod(val());
    else if (k == "--steps") req.steps = std::stoi(val());
    else if (k == "--cfg" || k == "--guidance-scale") req.cfg_scale = std::stof(val());
    else if (k == "--ar-cfg") req.ar_cfg_scale = std::stof(val());
    else if (k == "--ar-top-k") req.ar_top_k = std::stoi(val());
    else if (k == "--seed") {
      const long long sv = std::stoll(val());
      if (sv < 0) {
        std::random_device rd;
        req.seed = (std::uint64_t(rd()) << 32) ^ rd();
      } else {
        req.seed = static_cast<std::uint64_t>(sv);
      }
      has_seed = true;
    } else if (k == "-o" || k == "--out" || k == "--output") {
      out_path = val();
    } else if (k == "--float32-wav") {
      float32_wav = true;
    } else if (k == "--mp3-kbps") {
      mp3_kbps = std::stoi(val());
    } else {
      throw std::invalid_argument("music3: unknown flag: " + a);
    }
  }

  if (req.caption.empty()) throw std::invalid_argument("music3: --caption is required");
  if (!has_seed) {
    std::random_device rd;
    req.seed = (std::uint64_t(rd()) << 32) ^ rd();
  }

  h3::music3::Music3Pipeline pipe;
  pipe.configure(paths);
  const auto res = pipe.generate(req);
  h3::audio_codec::write_audio(out_path, res.audio, float32_wav, mp3_kbps);

  const nlohmann::json summary = {
      {"ok", true},
      {"out", out_path.string()},
      {"sample_rate", res.audio.sample_rate},
      {"duration_s", res.duration_seconds},
      {"ar_frames", res.ar_frames},
      {"dit_chunks", res.dit_chunks},
      {"seed", req.seed},
      {"tokenize_ms", res.tokenize_ms},
      {"prefill_ms", res.prefill_ms},
      {"ar_decode_ms", res.ar_decode_ms},
      {"cond_ms", res.cond_ms},
      {"dit_ms", res.dit_ms},
      {"vocoder_ms", res.vocoder_ms},
      {"total_ms", res.total_ms},
      {"peak_vram_mb", res.peak_vram_mb},
  };
  std::printf("%s\n", summary.dump(2).c_str());
  return 0;
}

}  // namespace h3::cli
