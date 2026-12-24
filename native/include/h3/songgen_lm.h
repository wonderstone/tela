// SongGeneration (LeVo) LeLM in exact FP32 (no TF32) on CUDA: the primary Llama over the mixed-token codebook, a
// bridge MLP over [summed dual-track embeddings, primary normed hidden], the secondary Llama over the dual-track
// (vocal, bgm) codebooks, one head per codebook, classifier-free guidance, the delay pattern and top-k / top-p
// sampling. Conditions (lyrics, description, prompt audio) enter as prepended embedding rows.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace h3::songgen::lm {

// lm/config.json as tools/convert_songgen_weights.py writes it (format tela.songgen.lm/1).
struct Config {
  int dim = 0, heads = 0, code_depth = 0;
  int vocab_in = 0, vocab_out = 0, special_token = 0, eos_token = 0;
  double rope_theta = 10000.0, rope_theta_sub = 10000.0;
  float eps = 1e-6f;
  std::vector<int> delays;           // per codebook (audiocraft DelayedPatternProvider)
  std::vector<int> track_codebooks;  // codebooks summed into the secondary stack's input
  bool track_first = true;           // bridge input order: [track, hidden] (else [hidden, track])
  bool hidden_normed = true;         // bridge reads the primary's final-normed hidden state
  bool secondary_prefix_bridge = true;  // condition rows reach the secondary stack through the bridge
  double cfg_coef = 1.5;
  double temperature = 0.9, top_p = 0.0;
  int top_k = 50;
  int frame_rate = 25, sample_rate = 48000;
  double max_dur = 150.0;

  int max_delay() const;
};

Config read_config(const std::filesystem::path& lm_dir);

struct Options {
  int capacity = 0;      // rows per sequence (conditions + pattern columns); 0 = max_dur * frame_rate + delays + 1024
  int chunk_rows = 256;  // rows per stack call: the workspace's size
};

constexpr int k_slots = 2;  // 0 = conditional, 1 = unconditional (CFG)

// Host copies of the last append()/step() call's rows, recorded only while enabled (parity diagnosis).
struct Taps {
  bool enabled = false;
  std::vector<float> primary_in, secondary_in;  // [rows, dim]
};

class Model {
 public:
  Model();
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;
  Model(Model&&) noexcept;
  Model& operator=(Model&&) noexcept;

  // lm/{config.json, model.safetensors}.
  void load(const std::filesystem::path& lm_dir, const Options& options = {});
  void release();

  bool loaded() const noexcept;
  const Config& config() const;
  int capacity() const noexcept;
  int length(int slot) const;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;
  Taps& taps();

  void reset(int slot);
  // Appends raw rows [rows, dim]: primary input, and the secondary input or empty to derive it (bridge). valid
  // (optional, one byte per row) hides rows as attention keys. Returns logits of the last `keep` rows,
  // [keep, code_depth, vocab_out] row-major.
  std::vector<float> append(int slot, std::span<const float> primary, std::span<const float> secondary,
                            std::span<const unsigned char> valid, int keep);
  // Appends pattern columns [steps, code_depth] (row-major codes, special_token allowed) and returns the logits of
  // the last `keep` steps, [keep, code_depth, vocab_out].
  std::vector<float> step(int slot, std::span<const std::int32_t> columns, int keep = 1);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct Sampling {
  double temperature = 0.9;
  int top_k = 50;
  double top_p = 0.0;  // > 0 selects nucleus sampling over top-k (audiocraft)
  double cfg_coef = 1.5;
};

Sampling default_sampling(const Config& cfg);

// One token from one row of logits (modified in place): temperature, softmax, top-p (when > 0) else top-k with ties
// at the k-th probability kept, one draw (53-bit uniform from mt19937_64; not torch's generator).
std::int32_t pick(std::span<float> logits, const Sampling& sampling, std::mt19937_64& rng);

struct Request {
  std::vector<float> cond_prefix;    // [rows, dim] condition rows (description, prompt audio, type info)
  std::vector<float> uncond_prefix;  // [rows, dim] null-condition rows; required when cfg_coef != 1
  std::vector<unsigned char> cond_valid, uncond_valid;  // optional key masks over the prefix rows
  int frames = 0;  // 25 Hz frames to generate (duration * frame_rate)
  std::uint64_t seed = 0;
  Sampling sampling;
  bool stop_at_eos = true;
};

struct Result {
  std::vector<std::int32_t> codes;  // [code_depth, frames] row-major (pattern reverted)
  int frames = 0, code_depth = 0;
  std::string finish;  // "eos" or "length"
  int steps = 0;
  double prefill_ms = 0.0, decode_ms = 0.0;
};

// Delay-pattern generation (audiocraft generate with DelayedPatternProvider): column 0 is all special_token, column
// c holds frame c - 1 - delays[k] of codebook k; CFG mixes uncond + (cond - uncond) * cfg_coef per codebook.
Result generate(Model& model, const Request& request);

}  // namespace h3::songgen::lm
