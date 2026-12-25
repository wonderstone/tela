#pragma once

#include "models/drama3/codebook_mtp.h"
#include "models/drama3/drama3_cuda_backend.h"
#include "models/drama3/drama3_gguf_loader.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3::drama3 {

enum class Drama3Device : std::uint8_t {
  auto_select = 0,
  cuda = 1,
  cpu = 2,
};

Drama3Device parse_drama3_device(std::string_view value);
const char* drama3_device_name(Drama3Device device) noexcept;

struct Drama3EngineOptions {
  Drama3Device device = Drama3Device::auto_select;
  int threads = 0;  // 0 = auto hardware concurrency
  std::size_t expert_cache_budget_bytes = 0;  // 0 = auto (up to 10 GiB within free VRAM)
  int max_expert_slots_override = 0;
};

// Strict text-only synthesis options per fish-audio-community-license (no voice cloning).
struct Drama3SynthOptions {
  std::uint64_t seed = 42;
  int max_frames = 64;
  int min_frames = 1;
  float temperature = 1.0f;
  float top_p = 0.9f;
  int top_k = 0;  // 0 = full candidate vocab before top_p (matches llama.cpp Drama 3)
  float repetition_penalty = 1.0f;
  int repetition_window = 16;
  bool ras_enabled = true;  // repetition-aware resampling over last repetition_window frames
  Drama3Device device = Drama3Device::auto_select;  // auto = engine's loaded backend
  int threads = 0;  // 0 = engine default / auto hardware concurrency
  std::filesystem::path dump_diagnostics_path;  // optional JSON diagnostics path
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

  std::string backend = "cpu";
  int threads_used = 1;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double dac_ms = 0.0;
  double total_ms = 0.0;
  double tok_per_s = 0.0;
  double vram_used_mb = 0.0;
  double expert_cache_hit_rate = 0.0;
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
  std::vector<std::string> build_text_only_prompt_segments(std::string_view prompt_text) const;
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

// GGUF reorders V heads from HF grouped order to GGML tiled broadcast order (v_head % num_k_heads).
int ssm_qk_head_for_v_head(int v_head, int num_k_heads) noexcept;

// Interleaved (GGML_ROPE_TYPE_NORMAL) partial RoPE over the first min(rope_dim, head_dim) dims.
void apply_rope_interleaved_partial(float* data, int num_heads, int head_dim, int rope_dim,
                                    int pos, double freq_base);

void ssm_gated_delta_step_cpu(const float* q, const float* k, const float* v, float dt,
                              float ssm_a, float beta, int state_size, int head_v_dim,
                              float* state, float* out_y);

void causal_depthwise_conv1d_cpu(const float* x_ct, int channels, int frames, const float* w_ck,
                                 const float* bias_c, int kernel_size, int dilation,
                                 float* out_ct);

bool paths_refer_to_same_file(const std::filesystem::path& a, const std::filesystem::path& b);

void reject_output_overwriting_inputs(const std::filesystem::path& out_path,
                                      const std::vector<std::filesystem::path>& input_paths);

struct MainSampleResult {
  std::uint32_t token = 0;
  bool ras_triggered = false;
};

MainSampleResult sample_main_token(
    const float* logits, int vocab_size, std::uint32_t eos_local_idx,
    const SamplingParams& primary_params, const SamplingParams& ras_params,
    bool ras_enabled, const std::uint32_t* history, std::size_t history_len,
    std::uint64_t step, SamplerWorkspace* workspace = nullptr,
    const std::uint32_t* suppress_tokens = nullptr, std::size_t suppress_count = 0);

// Strict weak ordering for diagnostics top-K ranking: finite descending, non-finite last,
// tie-break by token_id ascending.
bool logit_rank_before(float la, std::uint32_t token_a, float lb, std::uint32_t token_b) noexcept;

// RFC 8259 + RFC 3629 JSON string escaper; invalid UTF-8 bytes become \uFFFD.
std::string json_escape_utf8(std::string_view s);

class Drama3Engine {
 public:
  Drama3Engine();
  Drama3Engine(const std::filesystem::path& main_gguf,
               const std::filesystem::path& mmproj_gguf,
               const Drama3EngineOptions& engine_opts = {});
  ~Drama3Engine();
  Drama3Engine(const Drama3Engine&) = delete;
  Drama3Engine& operator=(const Drama3Engine&) = delete;
  Drama3Engine(Drama3Engine&&) = delete;
  Drama3Engine& operator=(Drama3Engine&&) = delete;

  static Drama3CheckpointAudit inspect_checkpoints(
      const std::filesystem::path& main_gguf,
      const std::filesystem::path& mmproj_gguf);

  void load(const std::filesystem::path& main_gguf,
            const std::filesystem::path& mmproj_gguf,
            const Drama3EngineOptions& engine_opts = {});

  bool is_loaded() const noexcept { return loaded_; }
  const Drama3CheckpointAudit& audit() const;
  const Drama3BpeTokenizer& tokenizer() const;
  std::uint32_t semantic_token_offset() const noexcept { return semantic_token_offset_; }
  std::string active_backend_name() const noexcept;
  Drama3BackendStats backend_stats() const noexcept;

  std::vector<std::uint32_t> tokenize_prompt(std::string_view prompt_text) const;
  std::vector<float> decode_codes_to_pcm(const std::int32_t* codes_qt, int frames) const;

  Drama3SynthResult synthesize_wav(std::string_view prompt_text,
                                   const std::filesystem::path& out_wav_path,
                                   const Drama3SynthOptions& options = {}) const;

 private:
  struct CachedSmallWeights;

  Drama3Backend& resolve_backend(Drama3Device requested_device, int requested_threads) const;
  std::vector<float> decode_codes_to_pcm_impl(const std::int32_t* codes_qt, int frames,
                                              Drama3Backend& backend) const;

  bool loaded_ = false;
  Drama3EngineOptions engine_opts_{};
  std::filesystem::path main_path_;
  std::filesystem::path mmproj_path_;
  Drama3WeightStore main_store_;
  Drama3WeightStore mmproj_store_;
  Drama3MainSchema main_schema_{};
  Drama3MmprojSchema mmproj_schema_{};
  Drama3CheckpointAudit audit_{};
  Drama3BpeTokenizer tokenizer_;
  std::uint32_t semantic_token_offset_ = 0;
  std::unique_ptr<CachedSmallWeights> small_weights_;
  mutable std::unique_ptr<Drama3Backend> cuda_backend_;
  mutable std::unique_ptr<Drama3Backend> cpu_backend_;
  mutable int cpu_backend_threads_ = 0;
};

}  // namespace h3::drama3
