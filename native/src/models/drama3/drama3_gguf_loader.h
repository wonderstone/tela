#pragma once

#include "models/drama3/gguf_q4km.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace h3::drama3 {

inline constexpr const char* k_drama3_main_arch = "qwen35moe";
inline constexpr const char* k_drama3_mmproj_type = "drama3_gen";
inline constexpr const char* k_drama3_license_policy =
    "text-only (fish-audio-community-license, voice cloning disabled)";

struct Drama3MainConfig {
  std::string architecture;
  int block_count = 0;
  int embedding_length = 0;
  int feed_forward_length = 0;
  int expert_count = 0;
  int expert_used_count = 0;
  int expert_feed_forward_length = 0;
  int expert_shared_feed_forward_length = 0;

  int full_attention_interval = 4;
  int head_count = 0;
  int head_count_kv = 0;
  int key_length = 0;
  int value_length = 0;
  int rope_dimension_count = 0;
  double rope_freq_base = 10000000.0;
  float rms_norm_eps = 1e-6f;

  int ssm_conv_kernel = 0;
  int ssm_state_size = 0;
  int ssm_group_count = 0;
  int ssm_time_step_rank = 0;
  int ssm_inner_size = 0;

  std::string tokenizer_model;
  std::string tokenizer_pre;
  int vocab_size = 0;
  std::uint32_t eos_token_id = 0;
  std::uint32_t padding_token_id = 0;
  bool has_padding_token_id = false;
};

struct Drama3MainBlockTensors {
  int block_index = 0;
  bool is_full_attention = false;
  bool attn_q_gated = false;

  const TensorDesc* attn_norm = nullptr;
  const TensorDesc* post_attention_norm = nullptr;

  // Full attention tensors (non-null iff is_full_attention == true)
  const TensorDesc* attn_q = nullptr;
  const TensorDesc* attn_k = nullptr;
  const TensorDesc* attn_v = nullptr;
  const TensorDesc* attn_output = nullptr;
  const TensorDesc* attn_q_norm = nullptr;
  const TensorDesc* attn_k_norm = nullptr;

  // Gated DeltaNet SSM tensors (non-null iff is_full_attention == false)
  const TensorDesc* attn_qkv = nullptr;
  const TensorDesc* attn_gate = nullptr;
  const TensorDesc* ssm_a = nullptr;
  const TensorDesc* ssm_alpha = nullptr;
  const TensorDesc* ssm_beta = nullptr;
  const TensorDesc* ssm_conv1d = nullptr;
  const TensorDesc* ssm_dt = nullptr;
  const TensorDesc* ssm_norm = nullptr;
  const TensorDesc* ssm_out = nullptr;

  // MoE + shared expert FFN tensors (always non-null)
  const TensorDesc* ffn_gate_inp = nullptr;
  const TensorDesc* ffn_gate_exps = nullptr;
  const TensorDesc* ffn_up_exps = nullptr;
  const TensorDesc* ffn_down_exps = nullptr;
  const TensorDesc* ffn_gate_shexp = nullptr;
  const TensorDesc* ffn_up_shexp = nullptr;
  const TensorDesc* ffn_down_shexp = nullptr;
  const TensorDesc* ffn_gate_inp_shexp = nullptr;
};

struct Drama3MainSchema {
  Drama3MainConfig config{};
  int ssm_block_count = 0;
  int full_attn_block_count = 0;
  const TensorDesc* token_embd = nullptr;
  const TensorDesc* output_norm = nullptr;
  const TensorDesc* output = nullptr;
  std::vector<Drama3MainBlockTensors> blocks;
  std::map<std::string, std::size_t> dtype_counts;
};

struct Drama3CodeBlockTensors {
  int block_index = 0;
  int q_dim = 0;
  int kv_dim = 0;
  int head_dim = 0;
  int ffn_dim = 0;
  bool eh_proj_concat = false;

  const TensorDesc* embd = nullptr;
  const TensorDesc* eh_proj = nullptr;
  const TensorDesc* enorm = nullptr;
  const TensorDesc* hnorm = nullptr;
  const TensorDesc* out_norm = nullptr;
  const TensorDesc* ln1 = nullptr;
  const TensorDesc* ln2 = nullptr;
  const TensorDesc* attn_q = nullptr;
  const TensorDesc* attn_k = nullptr;
  const TensorDesc* attn_v = nullptr;
  const TensorDesc* attn_out = nullptr;
  const TensorDesc* attn_gate = nullptr;
  const TensorDesc* attn_q_norm = nullptr;
  const TensorDesc* attn_k_norm = nullptr;
  const TensorDesc* ffn_gate = nullptr;
  const TensorDesc* ffn_up = nullptr;
  const TensorDesc* ffn_down = nullptr;
};

struct Drama3WavTfmBlockTensors {
  int block_index = 0;
  int q_dim = 0;
  int kv_dim = 0;
  int ffn_dim = 0;

  const TensorDesc* ln1 = nullptr;
  const TensorDesc* ls1 = nullptr;
  const TensorDesc* attn_q = nullptr;
  const TensorDesc* attn_k = nullptr;
  const TensorDesc* attn_v = nullptr;
  const TensorDesc* attn_out = nullptr;
  const TensorDesc* ln2 = nullptr;
  const TensorDesc* ls2 = nullptr;
  const TensorDesc* ffn_gate = nullptr;
  const TensorDesc* ffn_up = nullptr;
  const TensorDesc* ffn_down = nullptr;
};

struct Drama3WavUpBlockTensors {
  int block_index = 0;
  int in_channels = 0;
  int out_channels = 0;
  int conv_kernel = 0;
  bool conv_is_transpose = true;
  int dwconv_kernel = 0;
  int pw_dim = 0;

  const TensorDesc* conv_weight = nullptr;
  const TensorDesc* conv_bias = nullptr;
  const TensorDesc* dwconv_weight = nullptr;
  const TensorDesc* dwconv_bias = nullptr;
  const TensorDesc* norm_weight = nullptr;
  const TensorDesc* norm_bias = nullptr;
  const TensorDesc* pw1_weight = nullptr;
  const TensorDesc* pw1_bias = nullptr;
  const TensorDesc* pw2_weight = nullptr;
  const TensorDesc* pw2_bias = nullptr;
  const TensorDesc* gamma = nullptr;
};

struct Drama3WavDacResTensors {
  const TensorDesc* act1_alpha = nullptr;
  const TensorDesc* act1_beta = nullptr;  // optional
  const TensorDesc* conv1_weight = nullptr;
  const TensorDesc* conv1_bias = nullptr;
  const TensorDesc* act2_alpha = nullptr;
  const TensorDesc* act2_beta = nullptr;  // optional
  const TensorDesc* conv2_weight = nullptr;
  const TensorDesc* conv2_bias = nullptr;
};

struct Drama3WavDacBlockTensors {
  int block_index = 0;
  int in_channels = 0;
  int out_channels = 0;
  int up_kernel = 0;
  int up_stride = 1;

  const TensorDesc* snake_alpha = nullptr;
  const TensorDesc* snake_beta = nullptr;  // optional
  const TensorDesc* conv_weight = nullptr;
  const TensorDesc* conv_bias = nullptr;
  std::vector<Drama3WavDacResTensors> res_units;
};

struct Drama3MmprojConfig {
  std::string projector_type;
  int code_hidden_size = 0;
  int code_vocab_size = 0;
  int num_codebooks = 0;
  int num_residual_codebooks = 0;
  int code_block_count = 0;

  int wav_latent_dim = 0;
  int wav_first_codebook_size = 0;
  int wav_rest_codebook_size = 0;
  int wav_num_rest_codebooks = 0;
  int wav_tfm_block_count = 0;
  int wav_tfm_head_dim = 64;
  int wav_up_block_count = 0;
  int wav_dac_block_count = 0;
  int wav_dac_res_count = 0;
  int wav_dac_decoder_dim = 0;
  int wav_out_channels = 1;
  int sample_rate_hz = 44100;
  float rms_norm_eps = 1e-6f;
  float wav_tfm_rms_norm_eps = 1e-5f;
  int wav_tfm_swa = 128;
  int code_rope_dim = 64;
  double code_rope_freq_base = 10000000.0;
  double rope_freq_base = 10000.0;
};

struct Drama3MmprojSchema {
  Drama3MmprojConfig config{};

  // Codebook-MTP (a.gen.code.*)
  const TensorDesc* code_embd = nullptr;
  const TensorDesc* code_out_embd = nullptr;
  const TensorDesc* code_head = nullptr;
  std::vector<Drama3CodeBlockTensors> code_blocks;

  // Fish DAC Quantizer (a.gen.wav.quant.*)
  const TensorDesc* wav_first_codebook = nullptr;
  const TensorDesc* wav_rest_codebook = nullptr;

  // Pre-DAC Transformer (a.gen.wav.tfm.*)
  std::vector<Drama3WavTfmBlockTensors> wav_tfm_blocks;
  const TensorDesc* wav_tfm_output_norm = nullptr;

  // ConvNeXt Upsampler (a.gen.wav.up.*)
  std::vector<Drama3WavUpBlockTensors> wav_up_blocks;

  // Snake/ConvT DAC Decoder (a.gen.wav.dac.*)
  const TensorDesc* wav_dac_entry_weight = nullptr;
  const TensorDesc* wav_dac_entry_bias = nullptr;
  std::vector<Drama3WavDacBlockTensors> wav_dac_blocks;
  const TensorDesc* wav_dac_post_snake_alpha = nullptr;
  const TensorDesc* wav_dac_post_snake_beta = nullptr;  // optional
  const TensorDesc* wav_dac_post_conv_weight = nullptr;
  const TensorDesc* wav_dac_post_conv_bias = nullptr;

  std::map<std::string, std::size_t> dtype_counts;
};

struct Drama3CheckpointAudit {
  std::string main_path;
  std::size_t main_file_size_bytes = 0;
  std::uint32_t main_gguf_version = 0;
  std::size_t main_kv_count = 0;
  std::size_t main_tensor_count = 0;
  Drama3MainConfig main_config{};
  int main_ssm_blocks = 0;
  int main_full_attn_blocks = 0;
  std::map<std::string, std::size_t> main_dtype_counts;

  std::string mmproj_path;
  std::size_t mmproj_file_size_bytes = 0;
  std::uint32_t mmproj_gguf_version = 0;
  std::size_t mmproj_kv_count = 0;
  std::size_t mmproj_tensor_count = 0;
  Drama3MmprojConfig mmproj_config{};
  std::map<std::string, std::size_t> mmproj_dtype_counts;

  std::string license_policy = k_drama3_license_policy;
  bool valid = false;
};

Drama3MainSchema parse_and_validate_main_gguf(const Drama3WeightStore& store);
Drama3MmprojSchema parse_and_validate_mmproj_gguf(const Drama3WeightStore& store);
void validate_checkpoint_pair(const Drama3MainSchema& main_schema,
                              const Drama3MmprojSchema& mmproj_schema);

Drama3CheckpointAudit inspect_drama3_checkpoints(const std::filesystem::path& main_gguf_path,
                                                 const std::filesystem::path& mmproj_gguf_path);
std::string audit_to_json(const Drama3CheckpointAudit& audit);

}  // namespace h3::drama3
