#pragma once

#include "core/arena.h"
#include "core/config.h"
#include "engine/codecopsd.h"
#include "h3/engine.h"
#include "models/dit/model.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace h3::engine {

struct Prompt {
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> tags;

  std::vector<float> attn_l24;
  std::vector<float> attn_l40;
  std::vector<std::int32_t> vision_rows;
  int sheet_vision_count = 0;
  int guide_blocks = 0;
};
struct Sheet {
  std::vector<float> latent;
  int h = 0, w = 0;
  std::vector<std::uint8_t> keep;
};
struct Guide {
  std::vector<float> latent;
  int t = 0, h = 0, w = 0;
  std::vector<std::uint8_t> keep;
  std::vector<std::uint8_t> cache;
};
struct GazeSet {
  std::vector<Gaze> sheets;
  Gaze guide;
};
struct Sound {
  std::vector<float> reference;
  std::vector<float> target;
  int reference_t = 0, target_t = 0;
};
struct CondFrame {
  std::vector<float> latent;
  int t = 0, h = 0, w = 0;
  int frame_idx = 0;
};
struct CondVideoEncoded {
  std::optional<CondFrame> first_frame;
  std::optional<CondFrame> cond_video;
  std::optional<CondFrame> last_frame;
};
struct CondAudioEncoded {
  std::vector<float> latent;
  int t = 0;
};
struct Encoded {
  Prompt prompt;
  Prompt prompt_neg;
  Sheet sheet;
  std::vector<Sheet> sheets;
  Guide guide;
  Sound sound;
  std::optional<CondFrame> first_frame;
  std::optional<CondFrame> cond_video;
  std::optional<CondFrame> last_frame;
  std::vector<float> cond_audio;
  int cond_audio_t = 0;
};

enum class AudioMode : std::uint8_t { forced, generate, none };

enum class Scheduler : std::uint8_t { native_flow, beta, beta57 };

inline constexpr std::pair<std::string_view, Scheduler> scheduler_names[] = {
    {"native_flow", Scheduler::native_flow},
    {"beta", Scheduler::beta},
    {"beta57", Scheduler::beta57},
};

enum class ExtendSpacing : std::uint8_t { linear, cosine, sine };

inline constexpr std::pair<std::string_view, ExtendSpacing> extend_spacing_names[] = {
    {"linear", ExtendSpacing::linear},
    {"cosine", ExtendSpacing::cosine},
    {"sine", ExtendSpacing::sine},
};

struct ExtendSigmas {
  int steps = 1;
  float start_at_sigma = -1.f;
  float end_at_sigma = 0.f;
  ExtendSpacing spacing = ExtendSpacing::cosine;
};

struct LatentInit {
  std::span<const float> clean_video;
  std::span<const float> clean_audio;
};

struct PackSettings {
  model::Sampler sampler = model::Sampler::lcm;
  Scheduler scheduler = Scheduler::native_flow;
  std::vector<float> knots;
  float denoise = 1.0f;
  ExtendSigmas extend_sigmas;
  float shift_video = model::shift_video, shift_audio = model::shift_audio;
  double megapixels = 0.92;
  double guide_megapixels = 0.23;
  std::optional<double> sheet_megapixels;
  float visual_aug = 0.999f, audio_aug = 1.f;
  AudioMode audio_mode = AudioMode::forced;
  bool is_image_model = false;
};

struct SheetGeometry {
  int width = 0, height = 0;
  int vision_width = 0, vision_height = 0;
};

struct Geometry {
  int width = 0, height = 0, frames = 0;
  int video_t = 0, audio_t = 0;
  int guide_frames = 0, guide_width = 0, guide_height = 0;
  int guide_feed_width = 0, guide_feed_height = 0;
  int sheet_width = 0, sheet_height = 0;
  std::vector<SheetGeometry> sheets;
  int sound_cut = 0, sound_samples = 0;
  int reference_t = 0, reference_offset = 0;
  int cond_video_frames = 0, cond_video_frame_idx = 0, cond_keyframe_count = 0;
  int cond_audio_cut = 0, cond_audio_samples = 0, cond_audio_t = 0;
};

inline bool is_partial_forced_cond_audio(const h3_inputs& in, const Geometry& g, AudioMode audio_mode) {
  return audio_mode == AudioMode::forced && !in.audio && in.cond_audio && g.cond_audio_t > 0 &&
         g.cond_audio_t < g.audio_t;
}

std::vector<h3_picture> input_sheets(const h3_inputs& inputs);

Geometry geometry(const h3_inputs& inputs, const PackSettings& settings);

std::pair<int, int> fit_megapixels(int width, int height, double megapixels, int multiple = 32);

std::pair<int, int> size_short_edge(int width, int height, int low, int high);

int latent_frames(int frames);

struct Decoded {
  std::vector<std::uint8_t> frames;
  int frame_count = 0, width = 0, height = 0;
  double fps = 24.0;
  std::vector<float> audio;
  int audio_rate = 0;
  std::string vae_label;
};

struct CodecPaths {
  std::filesystem::path text_encoder;
  std::filesystem::path video_vae;
  std::filesystem::path video_vae_decode;
  std::filesystem::path image_vae;
  std::filesystem::path audio_vae;
  std::filesystem::path tokenizer;
  std::filesystem::path models;
  bool is_vae_encode_int8 = true;
  bool is_vae_decode_int4 = true;
  bool is_text_int4 = false;
  std::optional<std::size_t> vram_budget;
  std::optional<bool> is_preload_codecs;
};

class Codecs {
 public:
  explicit Codecs(const CodecPaths& paths);
  ~Codecs();
  Codecs(const Codecs&) = delete;
  Codecs& operator=(const Codecs&) = delete;

  void configure(std::size_t vram_budget, bool is_preload_codecs);

  GazeSet gaze(const h3_inputs& inputs, const Geometry& geometry, const CodecOpsdSettings& settings) const;

  void start_prep(const h3_inputs& inputs, const Geometry& geometry, bool need_guide, bool need_sound);
  void clear_prep();
  void finish_encode();
  Prompt encode_prompt(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream,
                       bool use_prefix_cache = true, const GazeSet* gazes = nullptr, bool capture_saliency = false,
                       std::string_view picture_label = "<Picture %d>: ");
  std::vector<Sheet> encode_sheets(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  Sheet encode_sheet(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  Guide encode_guide(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  Sound encode_sound(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  CondVideoEncoded encode_cond_video(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);
  CondAudioEncoded encode_cond_audio(const h3_inputs& inputs, const Geometry& geometry, Arena& arena, cudaStream_t stream);

  std::size_t encode_scratch_bytes(const Geometry& geometry, bool need_prompt, bool need_sheet, bool need_guide,
                                   bool need_sound, bool need_cond_video = false, bool need_cond_audio = false) const;
  std::size_t stage2_encode_scratch_bytes(int frames, int height, int width, int audio_t) const;
  std::size_t guide_scratch_bytes(const Geometry& geometry) const;
  std::size_t decode_scratch_bytes(int t, int h, int w, int audio_t = 0, AudioMode audio_mode = AudioMode::forced,
                                   bool force_audio_decode = false) const;
  std::size_t audio_decode_scratch_bytes(int audio_t, AudioMode mode, bool force_audio_decode) const;
  Guide encode_video_frames(std::span<const std::uint8_t> rgb, int frames, int height, int width, Arena& arena,
                            cudaStream_t stream);
  Sound encode_pcm_audio(std::span<const float> stereo_pcm, int sample_rate, int audio_t, Arena& arena,
                         cudaStream_t stream);
  Decoded decode(const model::Result& result, const model::Request& request, const h3_inputs& inputs,
                 const Geometry& geometry, Arena& arena, cudaStream_t stream,
                 AudioMode audio_mode = AudioMode::forced, double output_fps = 24.0, bool decode_video = true) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

model::Request pack(const Encoded& encoded, const h3_inputs& inputs, const PackSettings& settings);

model::Request pack_with_geometry(const Encoded& encoded, const Geometry& geometry, const h3_inputs& inputs,
                                  const PackSettings& settings, const LatentInit& init = {});

std::vector<float> extend_intermediate_sigmas(std::span<const float> sigmas, const ExtendSigmas& spec);

std::vector<float> build_sigmas(model::Sampler sampler, Scheduler scheduler, int steps, float shift_video,
                                float denoise = 1.0f, const ExtendSigmas& extend = {});

std::vector<float> piflow_sigmas(int steps, float shift_video, float max_raw_t = 0.f,
                                 float final_step_size_scale = 0.6f, float min_raw_t = 0.f);

}
