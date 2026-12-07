#pragma once

#include "core/arena.h"
#include "models/audio_codec/audio_io.h"
#include "models/audio_codec/ops.h"
#include "models/music3/config.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <filesystem>
#include <span>
#include <vector>

namespace h3::music3 {

class Music3DavModel {
 public:
  Music3DavModel() = default;
  ~Music3DavModel();
  Music3DavModel(const Music3DavModel&) = delete;
  Music3DavModel& operator=(const Music3DavModel&) = delete;

  void load(const std::filesystem::path& checkpoint, cudaStream_t stream = nullptr);
  void release();

  bool loaded() const noexcept { return loaded_; }
  std::size_t weights_bytes() const noexcept { return weights_arena_.capacity(); }

  // Decode a single chunk [128, latent_len] FP32 device or host planar latent -> [2, latent_len * 512] FP32 host.
  std::vector<float> decode_chunk_planar(const float* d_latent_128_by_l, int latent_len,
                                         cudaStream_t stream = nullptr);

  // Decode and crop+stitch multi-chunk latents (each [128, L_k]) -> 44.1 kHz stereo AudioBuffer.
  h3::audio_codec::AudioBuffer decode_chunks(const std::vector<std::vector<float>>& chunks_planar,
                                             const std::vector<int>& chunk_lens,
                                             cudaStream_t stream = nullptr);

 private:
  struct ResUnit {
    h3::audio_codec::ops::Snake1dF32 snake1;
    h3::audio_codec::ops::Conv1dF32 conv1;
    h3::audio_codec::ops::Snake1dF32 snake2;
    h3::audio_codec::ops::Conv1dF32 conv2;
  };

  struct UpBlock {
    h3::audio_codec::ops::Snake1dF32 snake1;
    h3::audio_codec::ops::TransConv1dF32 conv_t1;
    ResUnit res[3];
  };

  void ensure_decode_scratch(int max_latent_len);

  bool loaded_ = false;
  Arena weights_arena_;
  Arena work_arena_;
  int scratch_lat_cap_ = 0;

  h3::audio_codec::ops::Conv1dF32 dec_in_proj_;
  h3::audio_codec::ops::Conv1dF32 conv_in_;
  UpBlock blocks_[4];
  h3::audio_codec::ops::Snake1dF32 snake_out_;
  h3::audio_codec::ops::Conv1dF32 conv_out_;

  float* buf_folded_ = nullptr;   // [64, L]
  float* buf_a_ = nullptr;        // [1536, max_t]
  float* buf_b_ = nullptr;        // [1536, max_t]
  float* buf_res_ = nullptr;      // [1536, max_t]
  float* buf_col_ = nullptr;
  std::byte* blas_ws_ = nullptr;
  std::size_t col_cap_floats_ = 0;
  std::size_t blas_ws_bytes_ = 0;
};

}  // namespace h3::music3
