#pragma once

#include "models/audio_codec/audio_io.h"
#include "models/ltx23/ltx23_config.h"
#include "models/ltx23/ltx23_dit.h"
#include "models/ltx23/ltx23_gemma3.h"
#include "models/ltx23/ltx23_lora.h"
#include "models/ltx23/ltx23_vae.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace h3::ltx23 {

int normalize_frame_index(int frame_idx, int total_frames);
int pixel_frame_to_causal_latent_index(int frame_idx, int total_frames);
int map_frame_index_to_stage1(int frame_idx, int full_frames, int stage1_frames);
int compute_inplace_guide_start_latent(int frame_idx, bool end_anchored, bool from_tail, int guide_lat_t,
                                       int total_pix_frames, int target_lat_t);
int compute_add_guide_frame_offset(int frame_idx, bool end_anchored, int total_pix_frames, int span_pix);
void build_video_coords(int t_lat, int h_lat, int w_lat, int t_offset_pix, int downscale_factor, float fps,
                        bool first_is_single_causal_frame, std::vector<double>& cs_t, std::vector<double>& cs_h,
                        std::vector<double>& cs_w, std::vector<double>& ce_t, std::vector<double>& ce_h,
                        std::vector<double>& ce_w);
std::vector<float> conform_and_interleave_pcm(const audio_codec::AudioBuffer& audio, std::size_t target_audio_frames);

struct PipelineLoadOptions {
  std::filesystem::path dit_path;                // Safetensors (FP8/BF16) or GGUF (Q4_K_M/Q5_K/Q6_K/Q8_0)
  std::filesystem::path aux_safetensors_path;    // Safetensors holding VAE, AudioVAE, Vocoder, Connectors (often same as dit_path)
  std::filesystem::path gemma_path;              // gemma_3_12B_it_fp8_e4m3fn.safetensors
  std::filesystem::path tokenizer_path;          // Optional tokenizer.model (auto-detected if spiece_model embedded)
  std::filesystem::path spatial_upscaler_path;   // Optional ltx-2.3-spatial-upscaler-x2-1.1.safetensors
  std::filesystem::path temporal_upscaler_path;  // Optional ltx-2.3-temporal-upscaler-x2-1.0.safetensors
  DitPrecision precision = DitPrecision::auto_detect;
  std::size_t vram_budget_bytes = 0;
};

struct Ltx23GenerateRequest {
  std::string prompt;
  std::string negative_prompt =
      "blurry, out of focus, overexposed, underexposed, low contrast, washed out colors, excessive noise, "
      "grainy texture, poor lighting, flickering, motion blur, distorted proportions, unnatural skin tones, "
      "deformed facial features, asymmetrical face, missing facial features, extra limbs, disfigured hands, "
      "wrong hand count, artifacts around text, inconsistent perspective, camera shake, low resolution, "
      "pixelated texture, compression artifacts";
  int width = 768;
  int height = 512;
  int frames = 121;
  float fps = 24.0f;
  SamplerSpec sampler;

  std::vector<GuideSpec> guides;            // I2VA / FL2VA / Multi-Keyframe / cond_video / IC-LoRA guides
  std::filesystem::path cond_audio_path;    // Optional external audio conditioning clip
  float cond_audio_strength = 1.0f;
  std::filesystem::path ref_audio_path;     // Optional speaker identity reference audio (ID-LoRA negative-time tokens)
  float ref_audio_strength = 1.0f;

  std::vector<LoraSpec> loras;              // Runtime hot-swapped LoRAs / IC-LoRAs
  std::vector<LoraSpec> stage2_loras;       // Optional Stage-2 LoRAs (e.g. Distilled 1.1 LoRA if Stage 1 used full Dev)
  bool has_stage2_loras = false;          // Distinguishes explicit empty [] stage2_loras from absent (inherit Stage 1)
  bool two_stage_upsample = false;          // If true: Stage 1 @ half-res/frames -> Upsampler -> Stage 2 refine
  bool upsample_spatial = true;
  bool upsample_temporal = false;
  bool generate_audio = true;
  std::vector<std::filesystem::path> allowed_read_roots;  // Server-enforced handle-bound read roots (empty in CLI mode)
};

struct Ltx23StageTiming {
  double text_encode_ms = 0.0;
  double dit_stage1_ms = 0.0;
  double upsample_ms = 0.0;
  double dit_stage2_ms = 0.0;
  double video_vae_ms = 0.0;
  double audio_vae_vocoder_ms = 0.0;
  double total_ms = 0.0;
};

struct Ltx23Result {
  std::vector<std::uint8_t> rgb24;  // [frames_out, height_out, width_out, 3]
  int frames = 0;
  int width = 0;
  int height = 0;
  float fps = 24.0f;
  audio_codec::AudioBuffer audio;   // Empty if !generate_audio, otherwise 48 kHz stereo PCM
  Ltx23StageTiming timing;
};

struct PipelineRuntimeStats {
  bool loaded = false;
  DitPrecision precision = DitPrecision::bf16;
  int resident_blocks = 0;
  int streamed_blocks = 0;
  std::size_t resident_vram_bytes = 0;
  bool has_spatial_upscaler = false;
  bool has_temporal_upscaler = false;
};

// Complete native C++20/CUDA LTX-2.3 Audio-Video Inference Pipeline.
class Ltx23Pipeline {
 public:
  Ltx23Pipeline();
  ~Ltx23Pipeline();
  Ltx23Pipeline(const Ltx23Pipeline&) = delete;
  Ltx23Pipeline& operator=(const Ltx23Pipeline&) = delete;

  void load(const PipelineLoadOptions& opt);
  void unload();

  bool is_loaded() const noexcept;
  PipelineRuntimeStats stats() const noexcept;
  const Ltx23ModelConfig& config() const;

  static void validate_request(const Ltx23GenerateRequest& req, const std::filesystem::path& output_path = {});

  Ltx23Result generate(const Ltx23GenerateRequest& req,
                       std::function<void(int step, int total_steps, std::string_view stage)> progress = {});

  // Encodes RGB/audio + saves MP4 (with 48 kHz AAC stereo audio muxed via ffmpeg) or PNG if single frame.
  static void write_result_media(const Ltx23Result& res, const std::filesystem::path& output_path,
                                 const std::filesystem::path& optional_wav_path = {},
                                 const std::vector<std::filesystem::path>& writable_roots = {});

  // Exposed subsystems for granular numerical parity verification tests.
  Gemma3TextEncoder& text_encoder();
  VideoVae& video_vae();
  AudioVaeVocoder& audio_vae();
  AvDitModel& dit();
  LatentUpsampler* spatial_upsampler();
  LatentUpsampler* temporal_upsampler();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::ltx23
