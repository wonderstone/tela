#pragma once

#include "models/drama3/drama3_gguf_loader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3::drama3 {

// Strict text-only synthesis options per fish-audio-community-license (no voice cloning).
struct Drama3SynthOptions {
  std::uint64_t seed = 42;
  int max_frames = 64;
  int min_frames = 1;
  float temperature = 0.7f;
  float top_p = 0.8f;
  int top_k = 50;
  float repetition_penalty = 1.1f;
  int repetition_window = 64;
};

struct Drama3SynthResult {
  int prompt_tokens = 0;
  int frames_generated = 0;
  bool stopped_by_eos = false;
  int sample_rate_hz = 44100;
  int channels = 1;
  std::size_t pcm_samples = 0;
  double rms_level = 0.0;
  std::string out_wav_path;
};

// GPT-2 / Qwen3.5 byte-level BPE tokenizer backed by GGUF tokenizer.ggml.{tokens,merges}.
class Drama3BpeTokenizer {
 public:
  Drama3BpeTokenizer() = default;

  void init(std::vector<std::string> vocab_tokens, const std::vector<std::string>& merges);

  bool is_loaded() const noexcept { return !vocab_tokens_.empty(); }
  std::size_t vocab_size() const noexcept { return vocab_tokens_.size(); }
  bool has_token(std::string_view token) const;
  std::optional<std::uint32_t> token_id(std::string_view token) const;
  const std::vector<std::string>& vocab_tokens() const noexcept { return vocab_tokens_; }

  std::string format_text_only_speech_prompt(std::string_view prompt_text) const;
  std::vector<std::uint32_t> encode(std::string_view text, bool parse_special = true) const;

 private:
  void encode_plain_span(std::string_view span, std::vector<std::uint32_t>& out) const;
  void encode_chunk_bpe(std::string_view chunk, std::vector<std::uint32_t>& out) const;

  std::vector<std::string> vocab_tokens_;
  std::unordered_map<std::string, std::uint32_t> token_to_id_;
  std::unordered_map<std::string, std::uint32_t> bpe_ranks_;
  std::array<std::string, 256> byte_to_unicode_{};
};

// GGUF stores pre-converted negative ssm_a = -exp(A_log); decay = exp(dt * ssm_a).
float ssm_decay_from_gguf_a(float dt, float ssm_a) noexcept;

void ssm_gated_delta_step_cpu(const float* q, const float* k, const float* v, float dt,
                              float ssm_a, float beta, int state_size, int head_v_dim,
                              float* state, float* out_y);

void causal_depthwise_conv1d_cpu(const float* x_ct, int channels, int frames, const float* w_ck,
                                 const float* bias_c, int kernel_size, int dilation,
                                 float* out_ct);

bool paths_refer_to_same_file(const std::filesystem::path& a, const std::filesystem::path& b);

void reject_output_overwriting_inputs(const std::filesystem::path& out_path,
                                      const std::vector<std::filesystem::path>& input_paths);

class Drama3Engine {
 public:
  Drama3Engine() = default;
  Drama3Engine(const std::filesystem::path& main_gguf,
               const std::filesystem::path& mmproj_gguf);
  Drama3Engine(const Drama3Engine&) = delete;
  Drama3Engine& operator=(const Drama3Engine&) = delete;
  Drama3Engine(Drama3Engine&&) = delete;
  Drama3Engine& operator=(Drama3Engine&&) = delete;

  static Drama3CheckpointAudit inspect_checkpoints(
      const std::filesystem::path& main_gguf,
      const std::filesystem::path& mmproj_gguf);

  void load(const std::filesystem::path& main_gguf,
            const std::filesystem::path& mmproj_gguf);

  bool is_loaded() const noexcept { return loaded_; }
  const Drama3CheckpointAudit& audit() const;
  const Drama3BpeTokenizer& tokenizer() const;
  std::uint32_t semantic_token_offset() const noexcept { return semantic_token_offset_; }

  std::vector<std::uint32_t> tokenize_prompt(std::string_view prompt_text) const;
  std::vector<float> decode_codes_to_pcm(const std::int32_t* codes_qt, int frames) const;

  Drama3SynthResult synthesize_wav(std::string_view prompt_text,
                                   const std::filesystem::path& out_wav_path,
                                   const Drama3SynthOptions& options = {}) const;

 private:
  bool loaded_ = false;
  std::filesystem::path main_path_;
  std::filesystem::path mmproj_path_;
  Drama3WeightStore main_store_;
  Drama3WeightStore mmproj_store_;
  Drama3MainSchema main_schema_{};
  Drama3MmprojSchema mmproj_schema_{};
  Drama3CheckpointAudit audit_{};
  Drama3BpeTokenizer tokenizer_;
  std::uint32_t semantic_token_offset_ = 0;
};

}  // namespace h3::drama3
