#pragma once

#include "models/audio_codec/audio_io.h"
#include "models/ltx23/ltx23_config.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::ltx23 {

struct VideoLatent {
  std::vector<float> data;  // Host [128, T_lat, H_lat, W_lat] normalized
  int channels = 128;
  int t = 0;
  int h = 0;
  int w = 0;
};

struct AudioLatent {
  std::vector<float> data;  // Host [128, T_audio_lat] normalized (packed [8, 16] per step -> 128 channels)
  int channels = 128;
  int t = 0;
};

// Causal 3D Video VAE (encoding RGB frames -> normalized 128ch latents, decoding latents -> RGB24 frames).
// Keeps weights mapped on host and streams ephemeral GPU workspace so persistent VRAM is 0 bytes.
class VideoVae {
 public:
  VideoVae();
  ~VideoVae();
  VideoVae(const VideoVae&) = delete;
  VideoVae& operator=(const VideoVae&) = delete;

  void load(const std::filesystem::path& safetensors_path, const VideoVaeConfig& cfg);
  bool is_loaded() const noexcept;
  void release() noexcept;

  const std::vector<float>& mean() const;
  const std::vector<float>& std_dev() const;

  // Encodes RGB24 frames [T_pix, H_pix, W_pix, 3] (T_pix = 1 + 8*k) into normalized VideoLatent.
  VideoLatent encode(const std::uint8_t* rgb24, int t_pix, int h_pix, int w_pix, cudaStream_t stream = nullptr);

  // Decodes normalized VideoLatent into packed RGB24 frames [T_pix, H_pix, W_pix, 3].
  std::vector<std::uint8_t> decode(const VideoLatent& lat, cudaStream_t stream = nullptr);

  // Low-level FP32 normalization helpers exposed for LatentUpsampler & diagnostics.
  std::vector<float> denormalize_host(const VideoLatent& lat) const;
  VideoLatent normalize_host(const std::vector<float>& raw, int t, int h, int w) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Causal 2D Audio VAE + VocoderWithBWE (16 kHz internal mel VAE + 48 kHz bandwidth-extended stereo synthesis).
class AudioVaeVocoder {
 public:
  AudioVaeVocoder();
  ~AudioVaeVocoder();
  AudioVaeVocoder(const AudioVaeVocoder&) = delete;
  AudioVaeVocoder& operator=(const AudioVaeVocoder&) = delete;

  void load(const std::filesystem::path& safetensors_path, const AudioVaeConfig& av_cfg, const VocoderConfig& voc_cfg);
  bool is_loaded() const noexcept;
  void release() noexcept;

  // Encodes arbitrary-rate PCM audio (resampled to 16 kHz stereo internally) into normalized AudioLatent [128, T].
  AudioLatent encode(const audio_codec::AudioBuffer& audio, int target_latent_frames = 0,
                     cudaStream_t stream = nullptr);

  // Decodes normalized AudioLatent [128, T] through AudioDecoder + Vocoder + BWE to 48 kHz stereo PCM.
  audio_codec::AudioBuffer decode(const AudioLatent& lat, cudaStream_t stream = nullptr);

  // Diagnostic sub-stage: runs vocoder (including BWE) directly from mel [2, 64, T_mel] (or [128, T_mel]).
  audio_codec::AudioBuffer decode_mel_to_pcm(const float* mel_128_t, int t_mel, cudaStream_t stream = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

enum class UpsamplerKind { any, spatial, temporal };

// Spatial (x2) and Temporal (x2) 3D LatentUpsamplers operating in unnormalized latent space.
class LatentUpsampler {
 public:
  LatentUpsampler();
  ~LatentUpsampler();
  LatentUpsampler(const LatentUpsampler&) = delete;
  LatentUpsampler& operator=(const LatentUpsampler&) = delete;

  void load(const std::filesystem::path& safetensors_path, UpsamplerKind expected_kind = UpsamplerKind::any);
  bool is_loaded() const noexcept;
  void release() noexcept;
  const LatentUpsamplerConfig& config() const noexcept { return cfg_; }

  // Takes normalized VideoLatent + VideoVae per-channel stats, unnormalizes, upsamples, and re-normalizes.
  VideoLatent upsample(const VideoLatent& lat, const std::vector<float>& vae_mean,
                       const std::vector<float>& vae_std, cudaStream_t stream = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  LatentUpsamplerConfig cfg_{};
};

}  // namespace h3::ltx23
