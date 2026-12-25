#pragma once

#include "models/drama3/codec_contract.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

namespace h3::drama3 {

constexpr int k_num_codebooks = k_drama3_num_codebooks;
constexpr int k_num_residual_codebooks = k_drama3_num_residual_codebooks;
constexpr std::uint32_t k_invalid_token_id = std::numeric_limits<std::uint32_t>::max();

struct MtpFrame {
  std::uint32_t codes[k_num_codebooks]{};
  bool is_eos = false;
  int frame_index = 0;
};

struct SamplingParams {
  std::uint64_t seed = 42;
  float temperature = 0.7f;
  float top_p = 0.8f;
  int top_k = 50;
  float repetition_penalty = 1.1f;
  int repetition_window = 64;
};

struct SamplingConfig {
  SamplingParams semantic{};
  SamplingParams residual{};
  bool use_separate_residual = false;
  int min_eos_frame = 0;

  const SamplingParams& residual_params() const noexcept {
    return use_separate_residual ? residual : semantic;
  }
};

struct MtpConfig {
  int num_codebooks = k_num_codebooks;
  int max_codebooks = k_num_codebooks;
  int semantic_vocab_size = k_drama3_default_semantic_vocab_size;
  std::uint32_t semantic_token_offset = 0;
  int semantic_codebook_size = k_drama3_default_semantic_codebook_size;
  int codebook_vocab_size = k_drama3_default_codebook_size;
  int slow_hidden_size = 2048;
  int hidden_size = 1024;
  int intermediate_size = 2816;
  int num_layers = 4;
  int num_attention_heads = 16;
  int num_key_value_heads = 8;
  int head_dim = 64;
  float rms_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  std::uint32_t eos_token_id = k_drama3_default_eos_token_id;
  std::uint32_t semantic_stop_token_id = k_invalid_token_id;

  void apply_contract(const Drama3CodecContract& contract) {
    contract.validate();
    num_codebooks = contract.num_codebooks;
    max_codebooks = contract.num_codebooks;
    semantic_vocab_size = contract.semantic_vocab_size();
    semantic_token_offset = contract.semantic_token_offset;
    semantic_codebook_size = contract.semantic_codebook_size;
    codebook_vocab_size = contract.residual_codebook_size;
    eos_token_id = contract.eos_token_id;
  }

  bool is_valid_semantic_token(std::uint32_t token_id) const noexcept {
    if (semantic_codebook_size <= 0) return false;
    const std::uint64_t begin = static_cast<std::uint64_t>(semantic_token_offset);
    const std::uint64_t end = begin + static_cast<std::uint64_t>(semantic_codebook_size);
    const std::uint64_t id = static_cast<std::uint64_t>(token_id);
    return id >= begin && id < end;
  }

  bool is_stop_token(std::uint32_t token_id) const noexcept {
    if (token_id == eos_token_id) return true;
    return semantic_stop_token_id != k_invalid_token_id && token_id == semantic_stop_token_id;
  }
};

struct MtpLayerWeights {
  const float* input_norm = nullptr;      // [hidden_size]
  const float* wq = nullptr;              // [num_attention_heads * head_dim, hidden_size]
  const float* wk = nullptr;              // [num_key_value_heads * head_dim, hidden_size]
  const float* wv = nullptr;              // [num_key_value_heads * head_dim, hidden_size]
  const float* wo = nullptr;              // [hidden_size, num_attention_heads * head_dim]
  const float* q_norm = nullptr;          // optional [head_dim]
  const float* k_norm = nullptr;          // optional [head_dim]
  const float* post_attn_norm = nullptr;  // [hidden_size]
  const float* w_gate = nullptr;          // [intermediate_size, hidden_size]
  const float* w_up = nullptr;            // [intermediate_size, hidden_size]
  const float* w_down = nullptr;          // [hidden_size, intermediate_size]
};

struct MtpWeights {
  const float* input_proj_w = nullptr;      // optional [hidden_size, slow_hidden_size]
  const float* input_proj_b = nullptr;      // optional [hidden_size]
  const float* semantic_lm_head = nullptr;  // optional [semantic_vocab_size, slow_hidden_size]
  const float* final_norm = nullptr;        // [hidden_size]
  std::array<const float*, k_num_residual_codebooks> codebook_emb{};  // [0]: [semantic_vocab, H], [1..8]: [codebook_vocab, H]
  std::array<const float*, k_num_residual_codebooks> lm_head{};       // [0..8]: [codebook_vocab, H]
  std::vector<MtpLayerWeights> layers;
};

struct SamplerWorkspace {
  std::vector<float> logits;
  std::vector<int> candidates;
  std::vector<float> probs;
  std::vector<std::uint8_t> seen_mask;
  std::vector<std::uint32_t> touched_ids;

  void reserve(int max_vocab_size);
};

class MtpKvCache {
 public:
  MtpKvCache() = default;

  void init(int num_layers, int num_kv_heads, int head_dim, int max_codebooks = k_num_codebooks);
  void reset() noexcept { seq_len_ = 0; }
  void advance();

  float* key_slot(int layer, int pos);
  const float* key_slot(int layer, int pos) const;
  float* value_slot(int layer, int pos);
  const float* value_slot(int layer, int pos) const;

  int num_layers() const noexcept { return num_layers_; }
  int num_kv_heads() const noexcept { return num_kv_heads_; }
  int head_dim() const noexcept { return head_dim_; }
  int seq_len() const noexcept { return seq_len_; }
  int max_len() const noexcept { return max_codebooks_; }
  bool is_full() const noexcept { return seq_len_ >= max_codebooks_; }
  std::size_t bytes_allocated() const noexcept {
    return (k_data_.size() + v_data_.size()) * sizeof(float);
  }

 private:
  std::size_t slot_offset(int layer, int pos) const;

  int num_layers_ = 0;
  int num_kv_heads_ = 0;
  int head_dim_ = 0;
  int max_codebooks_ = 0;
  int seq_len_ = 0;
  std::vector<float> k_data_;
  std::vector<float> v_data_;
};

struct FrameInputs {
  const float* backbone_hidden = nullptr;
  const float* semantic_logits = nullptr;
};

struct DecodeResult {
  std::vector<MtpFrame> frames;
  bool stopped_by_eos = false;
  std::uint32_t stop_token_id = k_invalid_token_id;
};

float uniform_f32(std::uint64_t seed, std::uint64_t stream_id, std::uint64_t step) noexcept;

void apply_repetition_penalty(float* logits, int vocab_size, const std::uint32_t* history,
                              std::size_t history_len, float penalty,
                              SamplerWorkspace* workspace = nullptr);

std::uint32_t sample_logits(const float* logits, int vocab_size, const SamplingParams& params,
                            const std::uint32_t* history, std::size_t history_len,
                            std::uint64_t stream_id, std::uint64_t step,
                            SamplerWorkspace* workspace = nullptr,
                            const std::uint32_t* suppress_tokens = nullptr,
                            std::size_t suppress_count = 0);

std::uint32_t sample_logits_top_p_then_k(const float* logits, int vocab_size,
                                         const SamplingParams& params,
                                         const std::uint32_t* history, std::size_t history_len,
                                         std::uint64_t stream_id, std::uint64_t step,
                                         SamplerWorkspace* workspace = nullptr,
                                         const std::uint32_t* suppress_tokens = nullptr,
                                         std::size_t suppress_count = 0);

std::vector<std::uint32_t> pack_frames_codebook_major(const std::vector<MtpFrame>& frames);

// Packs non-EOS M3 frames into Fish DAC [num_codebooks, T] int32 RVQ codes after applying
// semantic_token_offset and verifying every emitted code fits the shared codec contract.
std::vector<std::int32_t> pack_frames_for_fish_dac(
    const std::vector<MtpFrame>& frames,
    const Drama3CodecContract& contract = Drama3CodecContract{});

class CodebookMtpDecoder {
 public:
  CodebookMtpDecoder() = default;

  void init(const MtpConfig& cfg, const MtpWeights& weights);
  void reset_sequence() noexcept;

  MtpFrame step_frame(const float* backbone_hidden, const float* semantic_logits,
                      const SamplingConfig& sampling);
  MtpFrame step_frame_from_hidden(const float* backbone_hidden, const SamplingConfig& sampling);
  MtpFrame step_frame_with_semantic(const float* backbone_hidden, std::uint32_t semantic_token,
                                    const SamplingConfig& sampling);

  DecodeResult decode_sequence(int max_frames, const SamplingConfig& sampling,
                               const std::function<FrameInputs(int frame_idx)>& provider);

  bool is_initialized() const noexcept { return initialized_; }
  const MtpConfig& config() const noexcept { return cfg_; }
  const MtpKvCache& kv_cache() const noexcept { return kv_cache_; }
  int frames_emitted() const noexcept { return frame_count_; }
  bool eos_reached() const noexcept { return eos_reached_; }
  const std::vector<std::uint32_t>& semantic_history() const noexcept { return semantic_history_; }
  const std::vector<float>& last_residual_logits() const noexcept { return residual_logits_; }

 private:
  void validate_config_and_weights(const MtpConfig& cfg, const MtpWeights& weights) const;
  void build_rope_table();
  void run_fast_transformer_step(int pos);

  bool initialized_ = false;
  MtpConfig cfg_{};
  MtpWeights weights_{};
  MtpKvCache kv_cache_;
  SamplerWorkspace sampler_ws_;

  std::vector<float> rope_cos_;
  std::vector<float> rope_sin_;

  std::vector<float> h_;
  std::vector<float> normed_;
  std::vector<float> q_;
  std::vector<float> k_;
  std::vector<float> v_;
  std::vector<float> attn_out_;
  std::vector<float> proj_out_;
  std::vector<float> gate_;
  std::vector<float> up_;
  std::vector<float> mlp_act_;
  std::vector<float> attn_scores_;
  std::vector<float> semantic_logits_buf_;
  std::vector<float> residual_logits_;

  std::vector<std::uint32_t> semantic_history_;
  int frame_count_ = 0;
  bool eos_reached_ = false;
};

}  // namespace h3::drama3
