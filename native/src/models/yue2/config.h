#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::yue2 {

inline constexpr std::int32_t kEod = 151643;
inline constexpr std::int32_t kAbcStart = 151847;
inline constexpr std::int32_t kAbcEnd = 151848;
inline constexpr std::int32_t kMusicStart = 151851;
inline constexpr std::int32_t kMusicEnd = 151852;
inline constexpr std::int32_t kCodecOffset = 151853;
inline constexpr std::int32_t kCodecSize = 32768;
inline constexpr std::int32_t kLatentStart = 184621;
inline constexpr std::int32_t kLatentEnd = 184622;
inline constexpr std::int32_t kLatentPad = 184623;
inline constexpr std::int32_t kVocabSize = 184704;
inline constexpr int kContext = 24576;

struct SamplingConfig {
  float temperature = 1.0f;
  float top_p = 0.95f;
  int top_k = 100;
  float repetition_penalty = 1.2f;
  int penalty_window = 50;
  int min_tokens = 200;
  int max_tokens = 9000;

  static SamplingConfig abc_defaults() {
    SamplingConfig s;
    s.temperature = 0.7f;
    s.top_p = 0.9f;
    s.top_k = 30;
    s.repetition_penalty = 1.005f;
    s.penalty_window = 100;
    s.min_tokens = 32;
    s.max_tokens = 4096;
    return s;
  }

  static SamplingConfig semantic_defaults() { return SamplingConfig{}; }
  void validate(const char* name) const;
};

struct YuE2Config {
  int hidden_size = 2048;
  int num_hidden_layers = 28;
  int num_attention_heads = 16;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int intermediate_size = 6144;
  int vocab_size = kVocabSize;
  float rms_norm_eps = 1e-6f;
  double rope_theta = 1000000.0;
  int max_position_embeddings = kContext;
  int latent_dim = 64;
  int max_latent_frames = kContext;
  float timestep_shift = 1.0f;
};

struct YuE2VaeConfig {
  int out_channels = 2;
  int channels = 64;
  int latent_dim = 64;
  std::vector<int> c_mults{1, 2, 4, 8, 16, 32};
  std::vector<int> strides{2, 2, 4, 4, 5, 6};
  bool use_snake = true;
  bool final_tanh = false;
  int sample_rate = 48000;
  int downsampling_ratio = 1920;
  int decode_core_frames = 1024;
  int decode_halo_frames = 16;
};

struct SongRequest {
  std::string style;
  std::string lyrics;
  std::string cot = "full";  // "off", "melody", "full"
  std::uint64_t seed = 831001;
  std::string abc;           // optional pre-supplied ABC
  bool has_cfg_scale = false;
  float cfg_scale = 1.0f;

  void validate() const;
  float guidance() const;
  std::string text() const;
};

std::string_view instruction_for_cot(std::string_view cot);
YuE2Config load_yue2_config(const std::filesystem::path& config_json);
YuE2VaeConfig load_yue2_vae_config(const std::filesystem::path& config_json);
std::vector<std::pair<int, int>> chunk_ranges(int frames, int prefix_tokens, int context = kContext);

}  // namespace h3::yue2
