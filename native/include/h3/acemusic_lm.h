// ACE Music v1 Flash language model: the looped Qwen3.5-2B (layers 0-7, the shared core 8-15 visited `depth` times
// behind the learned orthogonal injection, then 16-23) in exact FP32 (no TF32) on CUDA, with the release's plan and
// music-token stages (lm/stages.py), sampling recipe (window penalty, top-k ties by id, top-p), prompt contract
// (lm/contract.py) and the DiT text conditions (lm/conditions.py).
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::acemusic::lm {

struct Options {
  bool resident_f32 = false;  // false: layers stay BF16 on the GPU and each visit widens its layer to FP32 (same math)
  int depth = 0;              // core visits; 0 takes lm/loop/config.json's depth
  int prefill_rows = 512;     // rows per prefill call: the layer workspace's size
};

// Rows [begin, end) of the tied output head; the logits outside are -inf and never computed. end < 0 = vocab.
struct Rows {
  int begin = 0;
  int end = -1;
};

class Model {
 public:
  Model();
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  Model(Model&&) noexcept;
  Model& operator=(Model&&) noexcept;

  // An lm directory: config.json, model.safetensors, loop/{config.json, weights.safetensors, initial_state.safetensors}.
  void load(const std::filesystem::path& lm_dir, const Options& options = {});
  void release();

  bool loaded() const noexcept;
  int vocab() const noexcept;
  int hidden() const noexcept;
  int depth() const noexcept;
  int visits() const noexcept;    // logical layer visits: 16 + 8 * depth
  int capacity() const noexcept;  // tokens the reserved caches hold
  int max_capacity() const noexcept;  // rows of the loop's position table
  int length() const noexcept;    // tokens of the current sequence
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // Sizes the per-visit caches (GDN conv tail + recurrent state, K/V rows) for sequences of up to `tokens`. Grows
  // only; growing forgets the current sequence.
  void reserve(int tokens);
  // Forgets the sequence: the next forward starts at position 0.
  void reset();
  // Appends ids to the sequence (chunked prefill, or one cached decode step) and returns the logits of its last
  // `keep` rows, [keep, vocab] row-major.
  std::vector<float> forward(std::span<const std::int32_t> ids, int keep = 1, Rows head = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// A HuggingFace tokenizer.json (byte-level BPE, Qwen2 / Qwen3.5 pre-tokenizer): the lm's and the DiT's tokenizer.
class Vocab {
 public:
  Vocab();
  ~Vocab();
  Vocab(Vocab&&) noexcept;
  Vocab& operator=(Vocab&&) noexcept;

  void load(const std::filesystem::path& tokenizer_json);
  bool loaded() const noexcept;
  std::vector<std::int32_t> encode(std::string_view text) const;  // add_special_tokens=False
  std::string decode(std::span<const std::int32_t> ids) const;     // skip_special_tokens=False
  std::optional<std::int32_t> id(std::string_view token) const;
  bool letter_marks() const noexcept;  // the Qwen3.5 regex ([\p{L}\p{M}]+ letter runs)

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// One stage's sampling: window repetition penalty, temperature, top-k (ties by lowest id), top-p over the whole mass.
struct Recipe {
  double temperature = 1.0;
  int top_k = 0;
  double top_p = 1.0;
  double penalty = 1.0;
  int window = 0;
};

struct Recipes {
  Recipe plan, abc, music;
};

// Defaults of this port, not the release's options.SAMPLING_DEFAULTS (absent from the reference copy): pass the
// release's values with read_recipes for a comparison.
Recipes default_recipes();
// {"plan": {...}, "music": {...}, "abc": {...}} with any of temperature, top_k, top_p, penalty, window over base.
Recipes read_recipes(const std::filesystem::path& json, Recipes base);

// Deterministic draws: mt19937_64 seeded per stage, 53-bit uniform doubles (not torch's generator).
class Rng {
 public:
  explicit Rng(std::uint64_t seed) : engine_(seed) {}
  double uniform() { return double(engine_() >> 11) * 0x1.0p-53; }

 private:
  std::mt19937_64 engine_;
};

// One token from one row of logits (changed in place): forbidden ids (forbid[id] != 0) -inf, the window penalty over
// the stage's own tokens, temperature, softmax, top-k then top-p, one multinomial draw.
std::int32_t pick(std::vector<float>& logits, std::span<const std::uint8_t> forbid, const Recipe& recipe,
                  std::span<const std::int32_t> history, Rng& rng);

// The DiT's text condition (conditions.Condition); empty strings are absent values.
struct Condition {
  std::string caption, lyrics;
  double duration_seconds = 0.0;
  std::string bpm, timesignature, keyscale, vocal_language;
  std::string caption_source = "cot";
};

// contract.prepare_user_prompt / build_chat_prompt and conditions.format_condition -> (prompt_text, lyric_text).
std::string prepare_user_prompt(std::string_view caption, std::string_view lyrics);
std::string build_chat_prompt(std::string_view user);
std::pair<std::string, std::string> format_condition(const Condition& condition);
// The DiT language line: "zxx" for lyrics without words, else the plan's first code; without one a script heuristic
// stands in for py3langid (and warns).
std::string dit_language(std::string_view planned, std::string_view lyrics);

struct Request {
  std::string caption, lyrics;
  double duration = 0.0;  // seconds; 0 lets the plan choose (30 s floor, max_duration ceiling)
  double max_duration = 600.0;
  std::string bpm, keyscale, timesignature, language;  // values the plan must state, "" = the model chooses
  std::uint64_t seed = 42;
  Recipes sampling = default_recipes();
};

struct StageStats {
  int prompt_tokens = 0;  // prefilled tokens, summed over the stage's passes
  int tokens = 0;         // sampled tokens, summed over the stage's passes
  int passes = 0;
  double prefill_ms = 0.0, decode_ms = 0.0;
};

struct Result {
  std::string plan;  // "<think>...</think>" as the music stage reads it
  Condition condition;
  std::vector<std::int32_t> music_tokens;  // raw codes 0..32767, one per 25 Hz latent frame
  std::string music_finish;               // "stop" (end token) or "length" (the duration's budget)
  int plan_attempts = 1, plan_corrections = 0, repeat_recoveries = 0;
  StageStats plan_stats, music_stats;
};

// The tokenizer and the model of one lm directory, driving plan -> music tokens as stages.py does (no ABC score).
class Engine {
 public:
  Engine();
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  void load(const std::filesystem::path& lm_dir, const Options& options = {});
  void release();
  bool loaded() const noexcept;
  Model& model() noexcept;
  const Vocab& vocab() const noexcept;

  Result run(const Request& request);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::acemusic::lm
