#pragma once

#include "models/text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace h3::acestep {

struct UserMetadata {
  std::optional<int> bpm;
  std::optional<std::string> caption;
  std::optional<int> duration;
  std::optional<std::string> keyscale;
  std::optional<std::string> language;
  std::optional<std::string> timesignature;
};

struct GeneratedMetadata {
  std::optional<int> bpm;
  std::string caption;
  std::optional<int> duration;
  std::string keyscale;
  std::string language;
  std::string timesignature;
};

struct LmSampleParams {
  float temperature = 0.85f;
  float cfg_scale = 2.0f;
  int top_k = 0;         // <= 0 disables
  float top_p = 0.9f;    // <= 0 or >= 1 disables
  float repetition_penalty = 1.0f;
  std::uint64_t seed = 42;
};

enum class FsmState {
  THINK_TAG,
  NEWLINE_AFTER_THINK,
  BPM_NAME,
  BPM_VALUE,
  CAPTION_NAME,
  CAPTION_VALUE,
  DURATION_NAME,
  DURATION_VALUE,
  KEYSCALE_NAME,
  KEYSCALE_VALUE,
  LANGUAGE_NAME,
  LANGUAGE_VALUE,
  TIMESIG_NAME,
  TIMESIG_VALUE,
  THINK_END_TAG,
  CODES_GENERATION,
  COMPLETED,
};

struct SeqHash {
  std::size_t operator()(const std::vector<std::int32_t>& v) const noexcept;
};

using PrefixTree = std::map<std::vector<std::int32_t>, std::vector<std::int32_t>>;

class MetadataConstrainedFsm {
 public:
  explicit MetadataConstrainedFsm(const h3::text_encoder::Tokenizer& tokenizer, int max_duration = 600);

  void reset();
  void configure(std::string_view phase, bool stop_at_reasoning, bool skip_caption, bool skip_language,
                 std::optional<double> target_duration, const UserMetadata& user_meta);
  void notify_prompt_ids(const std::vector<std::int32_t>& prompt_ids);

  // Masks logits in-place to only allowed token IDs for current FSM state.
  void mask_logits(std::vector<float>& scores) const;
  // Must be called immediately before mask_logits / sampling when CAPTION_VALUE needs argmax end check.
  void mask_logits_mutable(std::vector<float>& scores);
  void update_state(std::int32_t generated_token_id);

  FsmState state() const noexcept { return state_; }
  int codes_count() const noexcept { return codes_count_; }
  std::optional<int> target_codes() const noexcept { return target_codes_; }
  std::int32_t eos_token_id() const noexcept { return eos_token_id_; }
  bool is_audio_code_token(std::int32_t id, int* out_code = nullptr) const;
  const std::vector<int>& code_of_token() const noexcept { return token_to_audio_code_; }

 private:
  const h3::text_encoder::Tokenizer& tok_;
  int max_duration_ = 600;
  std::size_t vocab_size_ = 0;

  std::int32_t eos_token_id_ = 151645;
  std::int32_t newline_token_ = -1;
  std::int32_t backtick_token_ = -1;
  std::vector<std::int32_t> think_end_tokens_;
  std::vector<std::int32_t> audio_code_token_ids_;
  std::vector<int> token_to_audio_code_;  // size vocab_size_, -1 if not audio code [0..63999]
  std::vector<std::uint8_t> is_audio_code_mask_;

  PrefixTree bpm_tree_;
  PrefixTree duration_tree_;
  PrefixTree keyscale_tree_;
  PrefixTree language_tree_;
  PrefixTree timesig_tree_;

  // Per-run config
  std::string phase_ = "cot";
  bool stop_at_reasoning_ = false;
  bool skip_caption_ = false;
  bool skip_language_ = false;
  std::optional<double> target_duration_;
  std::optional<int> target_codes_;
  UserMetadata user_meta_;

  // Mutable state
  FsmState state_ = FsmState::THINK_TAG;
  std::size_t position_in_state_ = 0;
  std::vector<std::int32_t> accumulated_ids_;
  std::vector<std::int32_t> user_queue_;
  std::string current_user_field_;
  bool caption_after_newline_ = false;
  bool caption_ending_ = false;
  std::string pending_field_name_;
  int caption_token_count_ = 0;
  int codes_count_ = 0;

  void transition_to(FsmState next);
  FsmState next_field_state(std::string_view current_field) const;
  FsmState natural_next_state(FsmState s) const;
  std::vector<std::int32_t> allowed_for_fixed(std::string_view fixed_str) const;
  std::optional<std::string> user_field_value(std::string_view field) const;
  std::vector<std::int32_t> encode_user_field(std::string_view field, std::string_view value) const;
  void apply_whitelist(std::vector<float>& scores, const std::vector<std::int32_t>& allowed) const;
  PrefixTree build_prefix_tree(const std::vector<std::string>& values,
                               std::string_view match_prefix, std::string_view tok_prefix) const;
};

std::string build_lm_prompt(std::string_view caption, std::string_view lyrics, bool is_negative,
                            std::string_view phase, std::string_view cot_text = "",
                            std::string_view negative_prompt = "NO USER INPUT");
std::string format_metadata_as_cot(const GeneratedMetadata& meta);
void parse_lm_output(std::string_view text, GeneratedMetadata& out_meta, std::vector<int>& out_codes);

std::int32_t sample_logits(std::vector<float>& logits, const std::vector<std::int32_t>& history_ids,
                           const LmSampleParams& params, std::mt19937_64& rng);

}  // namespace h3::acestep
