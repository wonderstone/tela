#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3::qwen3_tts {

enum class ModelSize : std::uint8_t { b0_6, b1_7 };
enum class ModelType : std::uint8_t { custom_voice, base, voice_design };

struct CodePredictorConfig {
  int vocab_size = 2048;
  int hidden_size = 1024;
  int intermediate_size = 3072;
  int num_hidden_layers = 5;
  int num_attention_heads = 16;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int num_code_groups = 16;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;
};

struct TalkerConfig {
  int vocab_size = 3072;
  int text_vocab_size = 151936;
  int hidden_size = 2048;
  int text_hidden_size = 2048;
  int intermediate_size = 6144;
  int num_hidden_layers = 28;
  int num_attention_heads = 16;
  int num_key_value_heads = 8;
  int head_dim = 128;
  int num_code_groups = 16;
  int max_position_embeddings = 32768;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 1000000.0f;

  int codec_pad_id = 2148;
  int codec_bos_id = 2149;
  int codec_eos_token_id = 2150;
  int codec_think_id = 2154;
  int codec_nothink_id = 2155;
  int codec_think_bos_id = 2156;
  int codec_think_eos_id = 2157;

  CodePredictorConfig code_predictor;
  std::unordered_map<std::string, int> spk_id;
  std::unordered_map<std::string, std::string> spk_dialect;
  std::unordered_map<std::string, int> codec_language_id;
};

struct VocoderConfig {
  int latent_dim = 1024;
  int codebook_dim = 512;
  int codebook_size = 2048;
  int decoder_dim = 1536;
  int hidden_size = 512;
  int intermediate_size = 1024;
  int head_dim = 64;
  int num_attention_heads = 16;
  int num_key_value_heads = 16;
  int num_hidden_layers = 8;
  int num_quantizers = 16;
  int num_semantic_quantizers = 1;
  int sliding_window = 72;
  int decode_upsample_rate = 1920;
  int output_sample_rate = 24000;
  float rms_norm_eps = 1e-5f;
  float rope_theta = 10000.0f;
  std::vector<int> upsample_rates{8, 5, 4, 3};
  std::vector<int> upsampling_ratios{2, 2};
};

struct SpeakerEncoderConfig {
  int mel_dim = 128;
  int enc_dim = 2048;
  int sample_rate = 24000;
  int res2net_scale = 8;
  int se_channels = 128;
  int attention_channels = 128;
  std::vector<int> channels{512, 512, 512, 512, 1536};
  std::vector<int> kernel_sizes{5, 3, 3, 3, 1};
  std::vector<int> dilations{1, 2, 3, 4, 1};
};

struct GenerationDefaults {
  bool do_sample = true;
  int top_k = 50;
  float top_p = 1.0f;
  float temperature = 0.9f;
  float repetition_penalty = 1.05f;
  bool subtalker_dosample = true;
  int subtalker_top_k = 50;
  float subtalker_top_p = 1.0f;
  float subtalker_temperature = 0.9f;
  int max_new_tokens = 2048;
};

struct ModelConfig {
  ModelSize size = ModelSize::b1_7;
  ModelType type = ModelType::custom_voice;
  int assistant_token_id = 77091;
  int im_start_token_id = 151644;
  int im_end_token_id = 151645;
  int tts_pad_token_id = 151671;
  int tts_bos_token_id = 151672;
  int tts_eos_token_id = 151673;
  TalkerConfig talker;
  VocoderConfig vocoder;
  SpeakerEncoderConfig speaker_encoder;
  GenerationDefaults gen;
};

ModelConfig load_config(const std::filesystem::path& model_dir);
std::string ascii_lower(std::string s);
int resolve_speaker_id(const ModelConfig& cfg, const std::string& speaker);
int resolve_language_id(const ModelConfig& cfg, const std::string& language, const std::string& speaker);

}  // namespace h3::qwen3_tts
