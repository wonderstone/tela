#pragma once

#include "models/yue2/config.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3::yue2 {

class YuE2Tokenizer {
 public:
  YuE2Tokenizer() = default;
  explicit YuE2Tokenizer(const std::filesystem::path& tiktoken_file);

  void load(const std::filesystem::path& tiktoken_file);
  bool loaded() const noexcept { return !id_to_bytes_.empty(); }

  std::vector<std::int32_t> encode(std::string_view text) const;
  std::string decode(std::span<const std::int32_t> ids) const;

  std::vector<std::int32_t> token_prefixes(const SongRequest& req,
                                           std::span<const std::int32_t> abc_ids = {}) const;
  std::vector<std::int32_t> negative_prefix(const SongRequest& req,
                                            std::span<const std::int32_t> abc_ids = {}) const;

 private:
  struct StrHash {
    using is_transparent = void;
    std::size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
  };
  struct StrEq {
    using is_transparent = void;
    bool operator()(std::string_view a, std::string_view b) const noexcept { return a == b; }
  };

  void bpe_encode_piece(std::string_view raw_bytes, std::vector<std::int32_t>& out) const;

  std::unordered_map<std::string, std::int32_t, StrHash, StrEq> ranks_;
  std::vector<std::string> id_to_bytes_;
};

}  // namespace h3::yue2
