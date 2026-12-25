#pragma once

#include "models/drama3/drama3_gguf_loader.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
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
  int sample_rate_hz = 44100;
  int channels = 1;
  std::size_t pcm_samples = 0;
  double rms_level = 0.0;
  std::string out_wav_path;
};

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

  Drama3SynthResult synthesize_wav(std::string_view prompt_text,
                                   const std::filesystem::path& out_wav_path,
                                   const Drama3SynthOptions& options = {}) const;

 private:
  std::vector<std::uint32_t> tokenize_prompt(std::string_view prompt_text) const;
  std::vector<float> decode_codes_to_pcm(const std::int32_t* codes_qt, int frames) const;

  bool loaded_ = false;
  Drama3WeightStore main_store_;
  Drama3WeightStore mmproj_store_;
  Drama3MainSchema main_schema_{};
  Drama3MmprojSchema mmproj_schema_{};
  Drama3CheckpointAudit audit_{};
  std::vector<std::string> vocab_tokens_;
};

}  // namespace h3::drama3
