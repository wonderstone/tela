// SongGeneration (LeVo) LeLM in exact FP32 (no TF32) on CUDA: the primary Llama over the mixed-token codebook, a
// bridge MLP over [summed dual-track embeddings, primary normed hidden], the secondary Llama over the dual-track
// (vocal, bgm) codebooks, one head per codebook, classifier-free guidance, the delay pattern and LeVo's sampling
// (repetition penalty, top-k on codebook 0, top-1 on the others). Conditions (lyrics, description, prompt audio)
// enter as prepended embedding rows.
#pragma once

#include "h3/songgen_storage.h"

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
  float eps = 1e-5f;
  std::vector<int> delays;           // per codebook (audiocraft DelayedPatternProvider)
  std::vector<int> track_codebooks;  // codebooks summed into the secondary stack's input
  bool track_first = true;           // bridge input order: [track, hidden] (else [hidden, track])
  bool hidden_normed = true;         // bridge reads the primary's final-normed hidden state
  double cfg_coef = 1.5;
  double temperature = 0.9, top_p = 0.0, repetition_penalty = 1.1;
  int top_k = 50, residual_top_k = 1, record_window = 50;
  int frame_rate = 25, sample_rate = 48000;
  double max_dur = 150.0;

  int max_delay() const;
};

Config read_config(const std::filesystem::path& lm_dir);

struct Options {
  int capacity = 0;      // rows per sequence (conditions + pattern columns); 0 = max_dur * frame_rate + delays + 1024
  int chunk_rows = 256;  // rows per stack call: the workspace's size
  Storage storage = Storage::f32;  // the Llama layers' matrices (h3/songgen_storage.h); tables and heads stay FP32
};

constexpr int k_slots = 2;  // 0 = conditional, 1 = unconditional (CFG)

// Host copies of the last append()/step() call's rows, recorded only while enabled (parity diagnosis).
struct Taps {
  bool enabled = false;
  std::vector<float> primary_in, track_in, secondary_in;  // [rows, dim]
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
  // Frees the K/V caches and the chunk workspace and keeps the weights; the next reset / append / step plans them
  // again (a resident service trims between songs so the flow decoder and the VAE run without the LM's caches).
  void trim();

  bool loaded() const noexcept;
  Storage storage() const noexcept;
  const Config& config() const;
  int capacity() const noexcept;
  int length(int slot) const;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;
  Taps& taps();

  void reset(int slot);
  // Appends raw rows [rows, dim]: the primary stack's input and the bridge's track part (the secondary stack's input
  // is mlp([track, normed primary hidden]) for every row, condition rows included). Returns logits of the last `keep`
  // rows, [keep, code_depth, vocab_out] row-major.
  std::vector<float> append(int slot, std::span<const float> primary, std::span<const float> track, int keep);
  // Appends pattern columns [steps, code_depth] (row-major codes, special_token allowed) and returns the logits of
  // the last `keep` steps, [keep, code_depth, vocab_out].
  std::vector<float> step(int slot, std::span<const std::int32_t> columns, int keep = 1);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct Sampling {
  double temperature = 0.9;
  int top_k = 50;          // codebook 0
  int residual_top_k = 1;  // codebooks >= 1 (LeVo samples them top-1)
  double top_p = 0.0;      // > 0 selects nucleus sampling on every codebook instead (audiocraft)
  double cfg_coef = 1.5;
  double repetition_penalty = 1.1;  // logits /= penalty for tokens drawn in the last record_window steps
  int record_window = 50;           // 0 disables the penalty
};

Sampling default_sampling(const Config& cfg);

// One token from one row of logits (modified in place): temperature, softmax, top-p (when > 0) else top-k with ties
// at the k-th probability kept, one draw (53-bit uniform from mt19937_64; not torch's generator).
std::int32_t pick(std::span<float> logits, double temperature, int top_k, double top_p, std::mt19937_64& rng);

// Condition rows as LmModel.forward prepends them (fuser order description, prompt_audio, type_info; the release pads
// them to 300 + 252 + 50 rows and attends every row): primary rows are each conditioner's first output, track rows its
// second (the bridge's track part for transformer2).
struct Request {
  std::vector<float> cond_prefix, cond_track;      // [rows, dim]
  std::vector<float> uncond_prefix, uncond_track;  // [rows, dim] null conditions; required when cfg_coef != 1
  std::vector<std::int32_t> banned_mixed;          // codebook-0 tokens masked out (the prompt's own mixed tokens)
  int frames = 0;                                  // 25 Hz frames to generate (duration * frame_rate)
  std::uint64_t seed = 0;
  Sampling sampling;
  bool stop_at_eos = true;
};

struct Result {
  std::vector<std::int32_t> codes;  // [code_depth, frames] row-major (pattern reverted, cut at the first EOS)
  int frames = 0, code_depth = 0;
  std::string finish;  // "eos" or "length"
  int steps = 0;
  double prefill_ms = 0.0, decode_ms = 0.0;
};

// Delay-pattern generation (LmModel.generate with DelayedPatternProvider): column 0 is all special_token, column c
// holds frame c - 1 - delays[k] of codebook k; CFG mixes uncond + (cond - uncond) * cfg_coef per codebook, then the
// repetition penalty, the banned codebook-0 tokens and temperature apply. Every codebook may emit EOS (its later
// tokens become special_token); the codes are cut at the earliest EOS frame of any codebook (CodecLM.generate).
Result generate(Model& model, const Request& request);

}  // namespace h3::songgen::lm
