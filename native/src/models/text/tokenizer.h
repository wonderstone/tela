#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3::text_encoder {

class Tokenizer {
 public:
  struct StringHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
  };

  struct StringEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
  };

  struct AddedToken {
    std::int32_t id = -1;
    bool special = false;
  };

  Tokenizer() = default;
  explicit Tokenizer(const std::filesystem::path& dir, bool add_h3_extras = true);
  static Tokenizer from_json_str(std::string_view json_text, bool add_h3_extras = false);
  // Loads base Qwen2 BPE (vocab.json + merges.txt, or tokenizer.json) with only explicit added tokens.
  static Tokenizer from_base_bpe(const std::filesystem::path& dir,
                                 std::span<const std::pair<std::string_view, std::int32_t>> added_tokens);

  std::vector<std::int32_t> encode(std::string_view text) const;
  std::string decode(std::span<const std::int32_t> ids, bool skip_special_tokens = false) const;

  std::optional<std::int32_t> token_to_id(std::string_view token) const;
  std::optional<std::string_view> id_to_token(std::int32_t id) const;
  std::size_t vocab_size() const noexcept { return decode_table_.size(); }
  // tokenizer.json's pre_tokenizer regex keeps combining marks in letter runs (\p{M}, the Qwen3.5 regex).
  bool letter_marks() const noexcept { return marks_; }

 private:
  void finalize(bool add_h3_extras, std::string_view label);

  struct DecodeEntry {
    std::string raw;
    std::string bytes;
    bool special = false;
    bool valid = false;
  };

  std::unordered_map<std::string, std::int32_t, StringHash, StringEq> vocab_;
  std::unordered_map<std::string, int> ranks_;
  std::unordered_map<std::string, AddedToken, StringHash, StringEq> added_map_;
  std::array<bool, 256> starts_added_{};
  std::array<std::vector<std::size_t>, 256> added_lens_{};
  std::vector<DecodeEntry> decode_table_;
  bool marks_ = false;
};

std::vector<std::string> qwen2_pretokenize_nfc(std::string_view text);

}
