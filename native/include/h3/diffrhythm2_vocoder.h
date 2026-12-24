// DiffRhythm 2 decoder: BigVGAN (AMPBlock1, anti-aliased SnakeBeta, weight norm folded at load) from 64-d latents at
// 5 Hz to 48 kHz mono, exact FP32 (no TF32) on CUDA, with Generator.decode_audio's chunked overlap trimming.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::diffrhythm2 {

// decoder.json; chunk_frames / chunk_overlap are decode_audio(chunk_size=20, overlap=5) as inference() calls it.
struct VocoderConfig {
  std::vector<int> upsample_rates{10, 10, 8, 3, 2, 2};
  std::vector<int> upsample_kernel_sizes{20, 20, 16, 7, 4, 4};
  int upsample_initial_channel = 1536;
  std::vector<int> resblock_kernel_sizes{3, 7, 11};
  std::vector<std::vector<int>> resblock_dilation_sizes{{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
  int in_channels = 64;
  int sample_rate = 48000;
  bool snake_logscale = true;
  bool use_tanh_at_final = false;
  bool use_bias_at_final = false;
  int chunk_frames = 20;
  int chunk_overlap = 5;

  int samples_per_latent() const;
  int final_channels() const;
};

VocoderConfig load_vocoder_config(const std::filesystem::path& config_json);

class Vocoder {
 public:
  Vocoder();
  ~Vocoder();
  Vocoder(const Vocoder&) = delete;
  Vocoder& operator=(const Vocoder&) = delete;
  Vocoder(Vocoder&&) noexcept;
  Vocoder& operator=(Vocoder&&) noexcept;

  // A vocoder directory (weights.safetensors + config.json) or the weights file next to its config.json; names are
  // the generator's (weight_g / weight_v pairs), with or without the "generator." prefix.
  void load(const std::filesystem::path& path);
  void release();

  bool loaded() const noexcept;
  const VocoderConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // One BigVGAN forward over frame-major [frames, in_channels], frames <= chunk_frames -> mono
  // [frames * samples_per_latent] in [-1, 1].
  std::vector<float> forward(const float* latent, int frames);

  // Generator.decode_audio: chunk_frames windows every chunk_frames - chunk_overlap frames plus a final window flush
  // with the end, each pasted without its overlap / 2 edge frames -> mono [frames * samples_per_latent];
  // frames >= chunk_frames.
  std::vector<float> decode(const float* latent, int frames);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// inference.make_fake_stereo: right = 0.8 * left delayed int(0.01 * sample_rate) samples -> interleaved [n, 2].
std::vector<float> fake_stereo(const std::vector<float>& mono, int sample_rate);

// Interleaved samples through audio_codec::write_audio (float WAV for .wav, else its encoder by extension).
void write_audio(const std::filesystem::path& path, const std::vector<float>& interleaved, int channels, int sample_rate);

}  // namespace h3::diffrhythm2
