#pragma once

#include "models/acestep/config.h"
#include "models/acestep/dit.h"
#include "models/acestep/fsm.h"
#include "models/acestep/qwen3_lm.h"
#include "models/audio_codec/audio_io.h"
#include "models/audio_codec/oobleck.h"
#include "models/text/tokenizer.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <memory>
#include <vector>

namespace h3::acestep {

struct PipelineLoadConfig {
  std::filesystem::path checkpoints_dir;  // Optional root containing Qwen3-Embedding-0.6B, vae, etc.
  std::filesystem::path dit_dir;          // Required: acestep-v15-xl-turbo / turbo / base
  std::filesystem::path lm_dir;           // Optional: acestep-5Hz-lm-0.6B / 1.7B / 4B (empty = DiT only)
  std::filesystem::path text_encoder_dir; // Optional: defaults to checkpoints_dir / "Qwen3-Embedding-0.6B"
  std::filesystem::path vae_dir;          // Optional: defaults to checkpoints_dir / "vae"
  int device = 0;
  int lm_max_seq = 4096;
  bool preload_dit = true;
};

struct MusicRequest {
  std::string task_type = "text2music";  // text2music | cover | repaint
  std::string caption;
  std::string lyrics;
  std::string instruction;
  std::optional<int> bpm;
  std::string keyscale;
  std::string timesignature;
  std::string vocal_language = "en";
  double duration_seconds = 0.0;  // <= 0 lets LM pick or defaults to 30s

  // LM synthesis
  bool use_lm = true;
  bool use_cot_metas = true;
  LmSampleParams lm_sample;
  std::vector<std::int32_t> audio_codes;  // Optional explicit 5Hz codes overriding LM audio code generation

  // Audio inputs for timbre / cover / repaint
  std::vector<std::filesystem::path> reference_audio_paths;
  std::filesystem::path src_audio_path;
  double repaint_start = 0.0;
  std::optional<double> repaint_end;

  // DiT diffusion settings
  int infer_steps = 8;
  float shift = 3.0f;
  float guidance_scale = 1.0f;
  float cfg_interval_start = 0.0f;
  float cfg_interval_end = 1.0f;
  float audio_cover_strength = 1.0f;
  float cover_noise_strength = 0.0f;
  int repaint_crossfade_frames = 10;
  float repaint_injection_ratio = 0.5f;
  DiffusionSampler sampler = DiffusionSampler::ode_euler;
  std::uint64_t seed = 42;
};

struct MusicResult {
  h3::audio_codec::AudioBuffer audio;  // stereo 48 kHz
  GeneratedMetadata metas;
  std::vector<std::int32_t> audio_codes;
  double duration_seconds = 0.0;
  double lm_ms = 0.0;
  double text_encode_ms = 0.0;
  double vae_encode_ms = 0.0;
  double dit_ms = 0.0;
  double vae_decode_ms = 0.0;
  double total_ms = 0.0;
  double peak_vram_mb = 0.0;
};

class AceStepPipeline {
 public:
  AceStepPipeline() = default;
  ~AceStepPipeline();
  AceStepPipeline(const AceStepPipeline&) = delete;
  AceStepPipeline& operator=(const AceStepPipeline&) = delete;

  void configure(const PipelineLoadConfig& cfg);
  void preload();
  void unload();

  bool configured() const noexcept { return configured_; }
  bool dit_loaded() const noexcept { return dit_.loaded(); }
  bool lm_loaded() const noexcept { return lm_.loaded(); }
  bool vae_loaded() const noexcept { return vae_.loaded(); }
  bool text_encoder_loaded() const noexcept { return text_emb_.loaded(); }
  const PipelineLoadConfig& config() const noexcept { return cfg_; }

  MusicResult generate(const MusicRequest& req);

 private:
  void ensure_stream();
  void ensure_free_vram(std::size_t needed_bytes, const char* for_component);
  void ensure_lm();
  void ensure_text_emb();
  void ensure_vae();
  void ensure_dit();

  std::vector<std::int32_t> run_lm(const MusicRequest& req, GeneratedMetadata& out_meta,
                                   const std::string& src_codes_hint, double* out_ms);

  PipelineLoadConfig cfg_;
  bool configured_ = false;
  cudaStream_t stream_ = nullptr;

  std::unique_ptr<h3::text_encoder::Tokenizer> lm_tok_;
  std::unique_ptr<h3::text_encoder::Tokenizer> emb_tok_;

  Qwen3Model lm_;
  Qwen3Model text_emb_;
  h3::audio_codec::AutoencoderOobleck vae_;
  AceStepDiTModel dit_;
};

}  // namespace h3::acestep
