// Native CPU text-to-condition frontend for Tencent SongGeneration (LeVo): Qwen2-7B BPE tokenization + mmap-backed
// lookup into lm/model.safetensors (cond.description, cond.prompt_audio, cond.type_info) producing exact prepend rows
// in fuser order [description, prompt_audio, type_info] for both conditional and CFG-unconditional LeLM slots.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace h3::songgen {

struct TextPrompt {
  std::string style;          // natural-language musical style / caption / description (type_info)
  std::string lyrics;         // optional structured lyrics (description); empty when instrumental
  bool instrumental = false;  // true forces lyric-free '.' conditioning (and [Pure-Music] on v2)
  bool bgm_mode = false;      // output_mode == bgm (also enables [Pure-Music] on v2)
};

struct ConditionRows {
  std::vector<float> cond_prefix, cond_track;      // [rows, dim]
  std::vector<float> uncond_prefix, uncond_track;  // [rows, dim] (populated when with_uncond == true)
  std::vector<std::int32_t> banned_mixed;          // empty for text-only (no reference audio)
  int rows = 0;
  int dim = 0;
  int desc_tokens = 0;  // tokenized description (lyrics) length before pad/truncate
  int type_tokens = 0;  // tokenized type_info (style) length before pad/truncate
};

struct ConditionerInfo {
  int dim = 0;
  int desc_max_len = 300;
  int prompt_max_len = 252;
  int type_max_len = 50;
  int desc_vocab = 0;
  int type_vocab = 0;
  bool is_v2 = false;
  std::filesystem::path tokenizer_dir;

  int total_rows() const noexcept { return desc_max_len + prompt_max_len + type_max_len; }
};

// True when `dir` holds vocab.json + merges.txt OR tokenizer.json.
bool has_tokenizer_files(const std::filesystem::path& dir);

// Validates that `dir` holds a valid Qwen2-7B base BPE tokenizer (vocab.json + merges.txt or tokenizer.json)
// matching base vocab size 151,643, merge count 151,387, and Qwen2-7B anchor token IDs / merge ranks.
// Throws std::runtime_error if files are missing, malformed, or do not match Qwen2-7B.
void validate_tokenizer_dir(const std::filesystem::path& dir);

// Resolves and validates a Qwen2-7B BPE tokenizer directory from an explicit ordered candidate list.
// Throws std::runtime_error naming expected files and every searched location when absent or invalid.
std::filesystem::path find_tokenizer_dir(std::span<const std::filesystem::path> candidates);

// Resolves and validates a Qwen2-7B BPE tokenizer directory:
//   1) explicit_dir (if non-empty; throws naming missing/invalid files and searched path)
//   2) <model_root>/{tokenizer, qwen2-tokenizer, lm/tokenizer, prompt_encoder}
//   3) <exe_dir>/{,../,../../,../../../}assets/qwen2-tokenizer
//   4) H3_ASSETS_DIR/qwen2-tokenizer (when built with H3_ASSETS_DIR)
// Throws std::runtime_error naming exact expected files and searched locations when absent or invalid.
std::filesystem::path find_tokenizer_dir(const std::filesystem::path& model_root,
                                         const std::filesystem::path& explicit_dir = {});

class TextConditioner {
 public:
  TextConditioner();
  ~TextConditioner();
  TextConditioner(const TextConditioner&) = delete;
  TextConditioner& operator=(const TextConditioner&) = delete;
  TextConditioner(TextConditioner&&) noexcept;
  TextConditioner& operator=(TextConditioner&&) noexcept;

  // Validates lm/config.json, memory-maps lm/model.safetensors conditioner tables, and loads Qwen2 base BPE.
  void load(const std::filesystem::path& lm_dir, const std::filesystem::path& tokenizer_dir);
  void release();
  bool loaded() const noexcept;
  const ConditionerInfo& info() const;

  ConditionRows encode(const TextPrompt& prompt, bool with_uncond = true) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::songgen
