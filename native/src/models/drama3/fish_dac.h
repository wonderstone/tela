#pragma once

#include "models/drama3/codec_contract.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

#if defined(__CUDACC__) || defined(H3_ENABLE_CUDA)
#include <cuda_runtime.h>
#endif

namespace h3::drama3 {

inline constexpr int k_fish_dac_sample_rate_hz = k_drama3_sample_rate_hz;
inline constexpr int k_fish_dac_num_codebooks = k_drama3_num_codebooks;
inline constexpr int k_fish_dac_default_codebook_size = k_drama3_default_codebook_size;
inline constexpr int k_fish_dac_default_codebook_dim = 8;
inline constexpr int k_fish_dac_default_latent_dim = 1024;
inline constexpr int k_fish_dac_default_decoder_dim = 1536;
inline constexpr int k_fish_dac_res_dilations[3] = {1, 3, 9};

struct FishDacConfig {
  int sample_rate_hz = k_fish_dac_sample_rate_hz;
  int num_codebooks = k_fish_dac_num_codebooks;
  int codebook_size = k_fish_dac_default_codebook_size;
  int semantic_codebook_size = 0;  // 0 => same as codebook_size; >0 => override codebook 0 size
  int codebook_dim = k_fish_dac_default_codebook_dim;
  int latent_dim = k_fish_dac_default_latent_dim;
  int decoder_dim = k_fish_dac_default_decoder_dim;
  int out_channels = 1;
  std::vector<int> upsample_rates = {8, 8, 4, 2};
  std::vector<int> residual_dilations = {1, 3, 9};

  int codebook_size_for(int codebook_idx) const noexcept {
    return (codebook_idx == 0 && semantic_codebook_size > 0) ? semantic_codebook_size : codebook_size;
  }
  void apply_contract(const Drama3CodecContract& contract);
  int hop_length() const;
  void validate() const;
};

struct Conv1dLayer {
  int in_channels = 0;
  int out_channels = 0;
  int kernel_size = 1;
  int stride = 1;
  int dilation = 1;
  int left_pad = 0;
  int right_pad = 0;
  std::vector<float> weight;  // [out_channels, in_channels, kernel_size]
  std::vector<float> bias;    // [out_channels] or empty
};

struct ConvTranspose1dLayer {
  int in_channels = 0;
  int out_channels = 0;
  int kernel_size = 1;
  int stride = 1;
  int left_pad = 0;
  int right_pad = 0;
  int out_pad = 0;
  std::vector<float> weight;  // [in_channels, out_channels, kernel_size]
  std::vector<float> bias;    // [out_channels] or empty
};

struct Snake1dLayer {
  int channels = 0;
  std::vector<float> alpha;  // [channels]
};

struct RvqCodebook {
  int codebook_size = 0;
  int codebook_dim = 0;
  int latent_dim = 0;
  std::vector<float> embeddings;       // [codebook_size, codebook_dim]
  std::vector<float> out_proj_weight;  // optional [latent_dim, codebook_dim]
  std::vector<float> out_proj_bias;    // optional [latent_dim]
};

struct ResidualUnit {
  Snake1dLayer snake1;
  Conv1dLayer conv1;
  Snake1dLayer snake2;
  Conv1dLayer conv2;
};

struct DecoderBlock {
  Snake1dLayer snake;
  ConvTranspose1dLayer up_conv;
  std::vector<ResidualUnit> res_units;
};

struct FishDacWeights {
  FishDacConfig config;
  std::vector<RvqCodebook> codebooks;
  Conv1dLayer in_conv;
  std::vector<DecoderBlock> blocks;
  Snake1dLayer final_snake;
  Conv1dLayer final_conv;

  void validate() const;
};

struct ChunkDecodeConfig {
  int chunk_frames = 256;
  int overlap_frames = 32;

  void validate() const;
};

std::vector<float> fold_weight_norm(const float* weight_g, const float* weight_v, int d0, int d1, int d2);
void set_weight_norm(Conv1dLayer& layer, const float* weight_g, const float* weight_v);
void set_weight_norm(ConvTranspose1dLayer& layer, const float* weight_g, const float* weight_v);

int conv1d_out_frames(int in_frames, const Conv1dLayer& layer);
int conv_transpose1d_out_frames(int in_frames, const ConvTranspose1dLayer& layer);

void rvq_lookup_sum_cpu(const std::vector<RvqCodebook>& codebooks, const std::int32_t* codes_qt,
                        int num_codebooks, int frames, float* out_ct);

void snake1d_inplace_cpu(float* x_ct, const Snake1dLayer& layer, int frames);

void conv1d_cpu(const float* x_ct, int in_frames, const Conv1dLayer& layer, float* out_ct);

void conv_transpose1d_cpu(const float* x_ct, int in_frames, const ConvTranspose1dLayer& layer, float* out_ct);

void add_residual_inplace_cpu(float* dst, const float* src, std::size_t count);

void tanh_inplace_cpu(float* x, std::size_t count);

FishDacWeights make_initialized_weights(const FishDacConfig& config, std::uint64_t seed = 0,
                                        float weight_scale = 0.5f);

class FishDacDecoder {
 public:
  explicit FishDacDecoder(FishDacWeights weights);

  const FishDacConfig& config() const noexcept { return weights_.config; }
  const FishDacWeights& weights() const noexcept { return weights_; }
  int hop_length() const noexcept { return hop_length_; }

  std::vector<float> decode_latents_cpu(const float* latents_ct, int frames) const;
  std::vector<float> decode_cpu(const std::int32_t* codes_qt, int frames) const;
  std::vector<float> decode_chunked_cpu(const std::int32_t* codes_qt, int frames,
                                        const ChunkDecodeConfig& chunk_cfg = ChunkDecodeConfig{}) const;

 private:
  FishDacWeights weights_;
  int hop_length_ = 512;
};

class OverlapAddStream {
 public:
  // Borrows `decoder` without taking ownership; caller must keep `decoder` alive
  // for the entire lifetime of this OverlapAddStream instance.
  OverlapAddStream(const FishDacDecoder& decoder, const ChunkDecodeConfig& chunk_cfg = ChunkDecodeConfig{});
  OverlapAddStream(const FishDacDecoder&&, const ChunkDecodeConfig& = ChunkDecodeConfig{}) = delete;

  std::vector<float> push_codes(const std::int32_t* codes_qt, int frames);
  std::vector<float> flush();
  void reset();
  int buffered_frames() const noexcept { return buffered_frames_; }

 private:
  void append_codes(const std::int32_t* codes_qt, int frames);
  void drop_front_frames(int count);

  const FishDacDecoder* decoder_ = nullptr;
  ChunkDecodeConfig chunk_cfg_{};
  int num_codebooks_ = 0;
  int hop_length_ = 0;
  int buffered_frames_ = 0;
  bool has_prev_tail_ = false;
  std::vector<std::int32_t> pending_codes_qt_;
  std::vector<float> prev_tail_pcm_;
};

std::vector<std::uint8_t> encode_wav_pcm16(const float* samples, std::size_t num_samples,
                                           int sample_rate_hz = k_fish_dac_sample_rate_hz, int channels = 1);

void write_wav_pcm16(const std::filesystem::path& path, const float* samples, std::size_t num_samples,
                     int sample_rate_hz = k_fish_dac_sample_rate_hz, int channels = 1);

#if defined(__CUDACC__) || defined(H3_ENABLE_CUDA)
namespace cuda {

void rvq_lookup_sum_f32(const std::int32_t* d_codes_qt, const float* const* d_embeddings,
                        int num_codebooks, int codebook_size, int codebook_dim, int frames,
                        float* d_out_ct, cudaStream_t stream);

void snake1d_inplace_f32(float* d_x_ct, const float* d_alpha_c, int channels, int frames,
                         cudaStream_t stream);

void conv1d_f32(const float* d_x_ct, const float* d_weight_oik, const float* d_bias_o,
                int in_channels, int out_channels, int in_frames, int kernel_size, int stride,
                int dilation, int left_pad, int right_pad, float* d_out_ct, cudaStream_t stream);

void conv_transpose1d_f32(const float* d_x_ct, const float* d_weight_iok, const float* d_bias_o,
                          int in_channels, int out_channels, int in_frames, int kernel_size,
                          int stride, int left_pad, int right_pad, int out_pad,
                          float* d_out_ct, cudaStream_t stream);

void add_residual_inplace_f32(float* d_dst, const float* d_src, std::size_t count,
                              cudaStream_t stream);

void tanh_inplace_f32(float* d_x, std::size_t count, cudaStream_t stream);

}  // namespace cuda
#endif

}  // namespace h3::drama3
