#pragma once

#include "core/arena.h"
#include "models/audio_codec/ops.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

namespace h3::audio_codec {

struct OobleckConfig {
  int audio_channels = 2;
  int encoder_hidden_size = 128;
  int decoder_channels = 128;
  int decoder_input_channels = 64;
  int sampling_rate = 48000;
  std::vector<int> downsampling_ratios{2, 4, 4, 6, 10};
  std::vector<int> channel_multiples{1, 2, 4, 8, 16};

  int hop_length() const;
  int latent_channels() const { return decoder_input_channels; }
};

OobleckConfig load_oobleck_config(const std::filesystem::path& config_json);

class AutoencoderOobleck {
 public:
  AutoencoderOobleck() = default;
  ~AutoencoderOobleck();
  AutoencoderOobleck(const AutoencoderOobleck&) = delete;
  AutoencoderOobleck& operator=(const AutoencoderOobleck&) = delete;

  void load(const std::filesystem::path& vae_dir, cudaStream_t stream = nullptr);
  void release();
  void release_workspace();

  bool loaded() const noexcept { return loaded_; }
  const OobleckConfig& config() const noexcept { return cfg_; }
  int hop_length() const { return hop_length_; }
  int sample_rate() const { return cfg_.sampling_rate; }
  int latent_channels() const { return cfg_.latent_channels(); }
  std::size_t weights_bytes() const noexcept { return weights_arena_.capacity(); }

  // Planar [audio_channels, samples] -> planar [latent_channels (64), out_frames].
  std::vector<float> encode(const float* audio_ct, int channels, int samples,
                            bool sample_posterior = false, std::uint64_t seed = 0,
                            int* out_frames = nullptr, cudaStream_t stream = nullptr,
                            int chunk_samples = 48000 * 20, int overlap_samples = 48000 * 2);

  // Planar [latent_channels (64), frames] -> planar [audio_channels (2), out_samples].
  std::vector<float> decode(const float* latents_ct, int latent_channels, int frames,
                            int* out_samples = nullptr, cudaStream_t stream = nullptr,
                            int chunk_frames = 512, int overlap_frames = 64);

 private:
  struct ResidualUnit {
    ops::Snake1dF32 snake1;
    ops::Conv1dF32 conv1;
    ops::Snake1dF32 snake2;
    ops::Conv1dF32 conv2;
  };
  struct EncoderBlock {
    ResidualUnit res[3];
    ops::Snake1dF32 snake1;
    ops::Conv1dF32 conv1;
  };
  struct DecoderBlock {
    ops::Snake1dF32 snake1;
    ops::TransConv1dF32 conv_t1;
    ResidualUnit res[3];
  };

  void ensure_workspace(std::size_t max_ct_elems);
  int encode_chunk_gpu(const float* audio_ct, int samples, bool sample_posterior, std::uint64_t seed,
                       float* out_latents_host_ct, cudaStream_t stream);
  int decode_chunk_gpu(const float* latents_ct, int frames, float* out_audio_host_ct, cudaStream_t stream);

  OobleckConfig cfg_;
  int hop_length_ = 1920;
  bool loaded_ = false;
  bool use_tf32_ = false;

  Arena weights_arena_;
  Arena work_arena_;

  ops::Conv1dF32 enc_conv1_;
  std::vector<EncoderBlock> enc_blocks_;
  ops::Snake1dF32 enc_snake1_;
  ops::Conv1dF32 enc_conv2_;

  ops::Conv1dF32 dec_conv1_;
  std::vector<DecoderBlock> dec_blocks_;
  ops::Snake1dF32 dec_snake1_;
  ops::Conv1dF32 dec_conv2_;

  std::size_t ws_ct_cap_ = 0;
  float* ct_a_ = nullptr;
  float* ct_b_ = nullptr;
  float* ct_res_ = nullptr;
  float* col_buf_ = nullptr;
  void* blas_ws_ = nullptr;

  static constexpr std::size_t k_col_floats = 16ull * 1024ull * 1024ull;  // 64 MB
  static constexpr std::size_t k_blas_ws_bytes = 32ull * 1024ull * 1024ull;
};

}  // namespace h3::audio_codec
