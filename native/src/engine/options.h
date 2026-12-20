#pragma once

#include "engine/codecopsd.h"
#include "engine/stages.h"
#include "gpu/profile.h"
#include "lora/lora.h"
#include "models/lms_upscaler/geometry.h"
#include "plan/plan.h"

#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {

inline constexpr std::string_view vae_fp16_file = "minimax_h3_video_vae_fp16.safetensors";
inline constexpr std::string_view vae_int8_file = "minimax_h3_video_vae_int8_convrot.safetensors";
inline constexpr std::string_view ostris_image_vae_file = "ostris_h3_image_vae_fp16.safetensors";
inline constexpr std::string_view minimax_image_vae_file = "minimax_h3_image_vae_fp16.safetensors";

enum class PreviewMode : std::uint8_t { auto_, on, off };
enum class WindowBlend : std::uint8_t { auto_, average, pin };

struct Stage2Options {
  int steps = 0;
  float denoise = 0.20f;
  model::Sampler sampler = model::Sampler::euler;
  Scheduler scheduler = Scheduler::beta;
  int width = 0;
  int height = 0;
  double megapixels = 0.0;
  std::optional<std::uint64_t> seed;
  std::optional<float> shift_video;
  std::optional<float> shift_audio;
  std::optional<float> cfg_scale;
  std::optional<float> spark_warmup;
  double cooldown_s = 0.0;
  std::vector<float> knots;
  bool has_explicit_knots = false;
  ExtendSigmas extend_sigmas;
};

struct SteppeOptions {
  bool upscale = false;
  bool spatial = true;
  bool temporal = false;
  std::filesystem::path model;
  int steps = 0;               // 0 = model default (4 for 4step, 30 for base)
  float hff = -1.0f;           // < 0 selects null HFF embedding
  float guidance = 1.0f;
  float negative_hff = -1.0f;
  float shift = 0.0f;          // <= 0 = model default
  float noise_scale = -1.0f;   // < 0 = default (1.0 spatial, 0.8 temporal)
  std::optional<std::uint64_t> seed;
  int temporal_window = 0;     // 0 = whole clip at once
  int temporal_context = 2;
};

struct Options {
  std::filesystem::path checkpoint;
  std::filesystem::path models;
  std::filesystem::path text_encoder = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors";
  std::filesystem::path video_vae = vae_fp16_file;
  std::filesystem::path video_vae_decode = vae_int8_file;
  std::filesystem::path image_vae = "auto";
  std::filesystem::path audio_vae = "minimax_h3_audio_vae_fp32.safetensors";
  std::filesystem::path tokenizer;
  std::filesystem::path w4a4_weights;
  std::vector<lora::File> loras;
  int device = 0;
  bool is_cache = true;
  bool is_vae_encode_int8 = true;
  bool is_vae_decode_int4 = true;
  bool is_text_int4 = false;
  bool is_preload_codecs = false;
  std::size_t vram_budget = 0;
  int window_frames = 0;
  int window_overlap = 0;
  bool is_window_rope_global = false;
  WindowBlend window_blend = WindowBlend::auto_;
  PreviewMode preview = PreviewMode::auto_;
  float cfg_scale = 0.0f;
  std::string prompt_neg;
  std::string sampler_name = "lcm";
  int steps = 0;
  std::filesystem::path dwd_adapter;
  bool dwd_decode = true;
  bool has_explicit_audio_mode = false;
  bool has_explicit_knots = false;
  bool has_explicit_sampler = false;
  bool has_explicit_cfg = false;
  bool has_explicit_image_vae = false;
  bool has_explicit_megapixels = false;
  bool has_explicit_vram_budget = false;
  bool has_explicit_preload_codecs = false;
  gpu::Overrides overrides;
  plan::Settings attention;
  PackSettings pack;
  Stage2Options stage2;
  CodecOpsdSettings codec_opsd;
  SteppeOptions steppe;
  std::filesystem::path latent_upscaler;
  bool latent_upscaler_chunking = true;
  lms_upscaler::Precision latent_upscaler_precision = lms_upscaler::Precision::fp16;
  double fps = 24.0;
};

std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir = {});

std::filesystem::path find_default_checkpoint(const std::filesystem::path& models_dir);

std::filesystem::path find_default_image_vae(const std::filesystem::path& models_dir);

void apply_env_defaults(Options& options);

Options parse(std::span<const std::string_view> pairs, Options options = {});

Options parse_options_with_default_preset(std::span<const std::string_view> pairs,
                                          const std::filesystem::path& exe_dir = {},
                                          const Options& base = {});

void apply_pdd_defaults(Options& options, int pdd_steps, std::span<const float> pdd_sigmas, bool has_audio);

}
