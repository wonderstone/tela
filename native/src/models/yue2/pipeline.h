#pragma once

#include "models/yue2/abc_tools.h"
#include "models/yue2/config.h"
#include "models/yue2/mot_model.h"
#include "models/yue2/tiktoken.h"
#include "models/yue2/vae.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace h3::yue2 {

struct YuE2ModelPaths {
  std::filesystem::path model_dir;  // contains config.json, model.safetensors, qwen.tiktoken
  std::filesystem::path vae_dir;    // contains config.json, model.safetensors
  int device = 0;
  int max_seq = kContext;
  bool preload_all = true;
};

struct RenderSongParams {
  std::string style;
  std::string lyrics;
  std::string cot = "full";  // "off", "melody", "full"
  std::uint64_t seed = 831001;
  std::string abc;           // optional external ABC score
  bool has_cfg_scale = false;
  float cfg_scale = 1.0f;
  int ode_steps = 32;
  bool has_abc_sampling = false;
  SamplingConfig abc_sampling = SamplingConfig::abc_defaults();
  bool has_semantic_sampling = false;
  SamplingConfig semantic_sampling = SamplingConfig::semantic_defaults();
};

struct RenderInstrumentalParams {
  std::string style;
  std::uint64_t seed = 831001;
  std::string plan_mode = "full";  // "full", "melody"
  std::string abc;                 // optional ABC to convert Vocal->Ins and render
  bool has_target_seconds = false;
  double target_seconds = 0.0;     // optional [20, 330]
  int max_plan_attempts = 4;
  bool overlap_vocal = true;
  bool keep_harmony = true;
  bool has_cfg_scale = false;
  float cfg_scale = 1.0f;
  int ode_steps = 32;
};

struct RenderTimings {
  double configure_ms = 0.0;
  double plan_ms = 0.0;
  double semantic_ms = 0.0;
  double nar_ms = 0.0;
  double vae_ms = 0.0;
  double total_ms = 0.0;
  double peak_vram_mb = 0.0;
};

struct RenderResult {
  std::vector<float> audio_planar;  // [2, num_samples] 48 kHz FP32 in [-1, 1]
  int sample_rate = 48000;
  int channels = 2;
  int num_samples = 0;
  std::string score_abc;
  std::string original_abc;
  std::string used_cot;
  std::uint64_t used_seed = 0;
  bool abc_truncated = false;
  bool semantic_truncated = false;
  int abc_tokens = 0;
  int semantic_tokens = 0;
  int latent_frames = 0;
  int vocal_notes_moved = 0;
  int ins_notes_after = 0;
  double nominal_seconds = 0.0;
  RenderTimings timings;
};

class YuE2Pipeline {
 public:
  YuE2Pipeline() = default;
  ~YuE2Pipeline() { unload(); }
  YuE2Pipeline(const YuE2Pipeline&) = delete;
  YuE2Pipeline& operator=(const YuE2Pipeline&) = delete;

  void configure(const YuE2ModelPaths& paths);
  void unload();

  bool configured() const noexcept { return configured_; }
  const YuE2ModelPaths& paths() const noexcept { return paths_; }
  bool is_loaded() const noexcept { return mot_.loaded() && vae_.loaded(); }

  RenderResult render_song(const RenderSongParams& params);
  RenderResult render_instrumental(const RenderInstrumentalParams& params);

 private:
  void ensure_mot();
  void ensure_vae();
  RenderResult synthesize_and_decode(const SongRequest& req, std::span<const std::int32_t> prefix,
                                     std::span<const std::int32_t> abc_ids, const std::string& abc_text,
                                     bool abc_truncated, double plan_ms, double cfg_ms, int ode_steps,
                                     const SamplingConfig& sem_cfg, double vram_start_free_mb);

  YuE2ModelPaths paths_;
  bool configured_ = false;
  YuE2Tokenizer tokenizer_;
  YuE2MotModel mot_;
  YuE2VaeDecoder vae_;
};

}  // namespace h3::yue2
