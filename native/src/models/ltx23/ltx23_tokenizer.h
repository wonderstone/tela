#pragma once

#include "models/ltx23/ltx23_config.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3 {
class Safetensors;
}

namespace h3::ltx23 {

struct TokenizedPrompt {
  std::vector<std::int32_t> ids;
  std::vector<std::int32_t> attention_mask;
  int valid_tokens = 0;
};

// Zero-dependency Gemma-3 SentencePiece BPE tokenizer.
// Loads directly from `spiece_model` inside a Gemma-3 safetensors file or `tokenizer.model`.
class Gemma3Tokenizer {
 public:
  Gemma3Tokenizer() = default;

  static Gemma3Tokenizer from_safetensors(const Safetensors& file, const Gemma3Config& cfg = {});
  static Gemma3Tokenizer from_model_file(const std::filesystem::path& model_path, const Gemma3Config& cfg = {});
  static Gemma3Tokenizer from_model_bytes(std::span<const std::byte> proto_bytes, const Gemma3Config& cfg = {});

  std::vector<std::int32_t> encode_raw(std::string_view text, bool add_bos = true) const;
  TokenizedPrompt encode_prompt(std::string_view prompt, bool apply_chat_template = true,
                                std::string_view system_prompt = {}, int pad_to_min_len = -1) const;

  std::size_t vocab_size() const noexcept { return id_to_piece_.size(); }
  std::optional<std::int32_t> piece_to_id(std::string_view piece) const;
  std::optional<std::string_view> id_to_piece(std::int32_t id) const;

 private:
  struct Entry {
    std::int32_t id = -1;
    float score = 0.0f;
  };
  struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
  };
  struct StringEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
  };

  void encode_segment(std::string_view norm_segment, std::vector<std::int32_t>& out) const;

  Gemma3Config cfg_;
  std::vector<std::string> id_to_piece_;
  std::unordered_map<std::string, Entry, StringHash, StringEq> vocab_;
  std::unordered_map<std::string, std::int32_t, StringHash, StringEq> special_map_;
  std::vector<std::vector<std::pair<std::string, std::int32_t>>> special_by_first_;  // indexed by first byte
  std::int32_t byte_ids_[256]{};
  bool loaded_ = false;
};

}  // namespace h3::ltx23
