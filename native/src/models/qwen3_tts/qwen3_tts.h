#pragma once

#include "core/arena.h"
#include "models/qwen3_tts/talker.h"
#include "models/qwen3_tts/vocoder.h"
#include "models/text/tokenizer.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace h3::qwen3_tts {

struct LoadOptions {
  int max_seq = 2048;
  int vocoder_max_window = 325;
  bool vocoder_tf32 = false;
};

struct GenerateRequest {
  std::string text;
  std::string speaker = "Vivian";
  std::string language = "Auto";
  std::string instruct;
  bool non_streaming_mode = true;
  bool greedy = false;
  SamplingOptions sampling{};

  // VoiceClone extension hooks (M2)
  const float* speaker_embedding = nullptr;  // [talker.hidden_size] host ptr if precomputed
  const std::int32_t* ref_codes = nullptr;   // [ref_frames, 16]
  int ref_frames = 0;
  std::string ref_text;
  bool x_vector_only_mode = false;
};

struct GenerateResult {
  std::vector<float> wav;
  int sample_rate = 24000;
  std::vector<std::int32_t> codes;  // [frames, 16]
  int frames = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  double vocoder_ms = 0.0;
  double total_ms = 0.0;
};

class Qwen3TTS {
 public:
  Qwen3TTS() = default;
  ~Qwen3TTS();
  Qwen3TTS(const Qwen3TTS&) = delete;
  Qwen3TTS& operator=(const Qwen3TTS&) = delete;

  void load(const std::filesystem::path& model_dir, const LoadOptions& opts = {});
  void unload();

  bool is_loaded() const { return loaded_; }
  const ModelConfig& config() const { return weights_.cfg; }
  std::size_t vram_used_bytes() const { return weights_.heap.mapped(); }

  GenerateResult synthesize(const GenerateRequest& req,
                            std::vector<float>* out_first_logits = nullptr,
                            std::vector<float>* out_first_cp_logits = nullptr);

  // Stream incremental 24 kHz mono FP32 chunks while Talker generates frames.
  GenerateResult synthesize_streaming(
      const GenerateRequest& req,
      const std::function<void(const float* samples, int count, bool is_final)>& on_chunk,
      int first_chunk_frames = 12,
      int step_chunk_frames = 24);

  const Weights& weights() const { return weights_; }
  TalkerRunner& talker() { return talker_; }
  VocoderRunner& vocoder() { return vocoder_; }
  const h3::text_encoder::Tokenizer& tokenizer() const { return *tokenizer_; }

 private:
  void init_buffers();
  void prepare_prefill(const GenerateRequest& req, int& out_prefill_len, int& out_trailing_len);

  bool loaded_ = false;
  LoadOptions opts_{};
  cudaStream_t stream_ = nullptr;
  std::filesystem::path model_dir_;

  Weights weights_;
  std::unique_ptr<h3::text_encoder::Tokenizer> tokenizer_;
  TalkerRunner talker_;
  VocoderRunner vocoder_;

  Arena prompt_arena_;
  __nv_bfloat16* prefill_dev_ = nullptr;
  __nv_bfloat16* trailing_dev_ = nullptr;
  __nv_bfloat16* tts_special_dev_ = nullptr;  // [3, H]: bos, eos, pad
  __nv_bfloat16* tmp_proj_dev_ = nullptr;
  __nv_bfloat16* ext_spk_dev_ = nullptr;
};

void write_wav_pcm16(const std::filesystem::path& path, const float* samples, std::size_t count, int sample_rate);

}  // namespace h3::qwen3_tts
