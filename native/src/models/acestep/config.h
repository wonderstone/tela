#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace h3::acestep {

inline constexpr std::string_view k_default_dit_instruction =
    "Fill the audio semantic mask based on the given conditions:";
inline constexpr std::string_view k_default_lm_instruction =
    "Generate audio semantic tokens based on the given conditions:";
inline constexpr int k_bpm_min = 30;
inline constexpr int k_bpm_max = 300;
inline constexpr int k_duration_min = 10;
inline constexpr int k_duration_max = 600;
inline constexpr int k_max_audio_code = 63999;
inline constexpr std::array<int, 4> k_valid_time_signatures{2, 3, 4, 6};

const std::vector<std::string>& valid_languages();
const std::vector<std::string>& valid_keyscales();

std::string format_sft_prompt(std::string_view instruction, std::string_view caption, std::string_view metas);
std::string format_lyrics_prompt(std::string_view lyrics, std::string_view language);

struct Qwen3Config {
  int vocab_size = 217204;
  int hidden_size = 2048;
  int intermediate_size = 6144;
  int num_hidden_layers = 28;
  int num_attention_heads = 16;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int max_position_embeddings = 40960;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  bool tie_word_embeddings = true;
  bool attention_bias = false;
  int bos_token_id = 151643;
  int eos_token_id = 151645;
  int pad_token_id = 151643;
};

struct AceStepDiTConfig {
  int hidden_size = 2560;
  int intermediate_size = 9728;
  int num_hidden_layers = 32;
  int num_attention_heads = 32;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int in_channels = 192;
  int audio_acoustic_hidden_dim = 64;
  int patch_size = 2;
  int pool_window_size = 5;

  int encoder_hidden_size = 2048;
  int encoder_intermediate_size = 6144;
  int encoder_num_attention_heads = 16;
  int encoder_num_key_value_heads = 8;
  int num_lyric_encoder_hidden_layers = 8;
  int num_timbre_encoder_hidden_layers = 4;
  int num_attention_pooler_hidden_layers = 2;
  int text_hidden_dim = 1024;
  int timbre_hidden_dim = 64;
  int timbre_fix_frame = 750;

  int fsq_dim = 2048;
  std::vector<int> fsq_input_levels{8, 8, 8, 5, 5, 5};
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
  int max_position_embeddings = 32768;
  int sliding_window = 128;
  bool use_sliding_window = true;
  bool is_turbo = true;
  bool prepend_timbre_special_token = false;
  std::vector<bool> layer_is_sliding;
};

Qwen3Config load_qwen3_config(const std::filesystem::path& config_json);
AceStepDiTConfig load_acestep_dit_config(const std::filesystem::path& config_json);

}  // namespace h3::acestep
