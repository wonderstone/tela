// ACE Music v1 Flash audio decoder: 128-d latents at 25 Hz -> 48 kHz stereo PCM, exact FP32 (no TF32) on CUDA.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::acemusic {

struct DecoderConfig {
  int width = 128;
  int latent_dim = 128;
  int fft_size = 4096;
  int hop = 480;
  int chunk_frames = 128;
  int chunk_overlap = 32;
  int samples_per_latent = 1920;
  int sample_rate = 48000;
};

DecoderConfig load_config(const std::filesystem::path& config_json);

class Decoder {
 public:
  Decoder();
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;
  Decoder(Decoder&&) noexcept;
  Decoder& operator=(Decoder&&) noexcept;

  // A decoder directory (weights.safetensors, optional config.json) or the weights file itself.
  void load(const std::filesystem::path& path);
  void release();

  bool loaded() const noexcept;
  const DecoderConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // Frame-major latent [frames, latent_dim] -> interleaved stereo [samples, 2] from start_sample to the end, with the
  // streaming player's chunk ownership (chunk_frames, chunk_overlap; each chunk owns up to end - overlap / 2).
  std::vector<float> decode_pcm(const float* latent, int frames, std::int64_t start_sample = 0);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

void write_wav(const std::filesystem::path& path, const std::vector<float>& interleaved_stereo, int sample_rate);

}  // namespace h3::acemusic
