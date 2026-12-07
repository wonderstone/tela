#pragma once

#include "core/arena.h"
#include "models/audio_codec/ops.h"
#include "models/yue2/config.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

namespace h3::yue2 {

class YuE2VaeDecoder {
 public:
  YuE2VaeDecoder() = default;
  ~YuE2VaeDecoder();
  YuE2VaeDecoder(const YuE2VaeDecoder&) = delete;
  YuE2VaeDecoder& operator=(const YuE2VaeDecoder&) = delete;

  void load(const std::filesystem::path& vae_dir, cudaStream_t stream = nullptr);
  void release();
  void release_workspace();

  bool loaded() const noexcept { return loaded_; }
  const YuE2VaeConfig& config() const noexcept { return cfg_; }
  std::size_t weights_bytes() const noexcept { return weights_arena_.capacity(); }

  int natural_output_length(int frames) const;

  // Input latents: [frames, 64] row-major FP32 (matching NAR output); output planar stereo [2, total_samples].
  std::vector<float> decode_full_planar(std::span<const float> latents_td, int frames,
                                        cudaStream_t stream = nullptr);
  std::vector<float> decode_tiled_planar(std::span<const float> latents_td, int frames,
                                         int core_frames = -1, int halo_frames = -1,
                                         cudaStream_t stream = nullptr);

 private:
  struct ResidualUnit {
    audio_codec::ops::Snake1dF32 snake1;
    audio_codec::ops::Conv1dF32 conv1;
    audio_codec::ops::Snake1dF32 snake2;
    audio_codec::ops::Conv1dF32 conv2;
  };
  struct DecoderBlock {
    audio_codec::ops::Snake1dF32 snake1;
    audio_codec::ops::TransConv1dF32 conv_t1;
    std::array<ResidualUnit, 3> res;
  };

  void ensure_scratch(int max_tile_frames);
  std::vector<float> decode_tile_1ct_planar(const float* latents_ct_host, int tile_frames, cudaStream_t stream);

  YuE2VaeConfig cfg_;
  bool loaded_ = false;
  Arena weights_arena_;
  Arena work_arena_;

  audio_codec::ops::Conv1dF32 dec_conv1_;
  std::vector<DecoderBlock> dec_blocks_;
  audio_codec::ops::Snake1dF32 dec_snake_out_;
  audio_codec::ops::Conv1dF32 dec_conv_out_;

  int ws_frames_cap_ = 0;
  float* ct_a_ = nullptr;
  float* ct_b_ = nullptr;
  float* ct_res_ = nullptr;
  float* col_buf_ = nullptr;
  void* blas_ws_ = nullptr;
  std::size_t col_cap_floats_ = 0;
  std::size_t blas_ws_bytes_ = 0;
};

}  // namespace h3::yue2
