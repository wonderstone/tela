#pragma once

#include "core/arena.h"
#include "models/qwen3_tts/speaker_encoder.h"
#include "models/qwen3_tts/speech_encoder.h"
#include "models/qwen3_tts/talker.h"
#include "models/qwen3_tts/vocoder.h"
#include "models/text/tokenizer.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3::qwen3_tts {

struct LoadOptions {
  int max_seq = 2048;
  int vocoder_max_window = 325;
  bool vocoder_tf32 = false;
  bool load_encoders = true;
};

struct GenerateRequest {
  std::string text;
  std::string speaker;  // Empty uses Vivian on CustomVoice; none on VoiceDesign/Base.
  std::string language = "Auto";
  std::string instruct;
  bool non_streaming_mode = true;
  bool greedy = false;
  SamplingOptions sampling{};

  // VoiceClone inputs (Base models)
  std::filesystem::path ref_audio_path;
  std::string ref_text;
  bool x_vector_only_mode = false;
  int icl_min_trailing_silence_ms = 550;  // Pad ICL ref_audio trailing silence to avoid Mimi boundary bleed (0=off).
  const float* ref_wav_24k = nullptr;
  int ref_wav_samples = 0;

  // Precomputed/bypass VoiceClone tensors (optional)
  const float* speaker_embedding = nullptr;  // [talker.hidden_size]
  const std::int32_t* ref_codes = nullptr;   // [ref_frames, 16]
  int ref_frames = 0;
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

struct ClonePromptCacheEntry {
  std::vector<float> spk_emb;
  std::vector<std::int32_t> ref_codes;
  int ref_frames = 0;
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
  // Callback returns true to continue decoding, or false to abort early (e.g. client disconnect).
  GenerateResult synthesize_streaming(
      const GenerateRequest& req,
      const std::function<bool(const float* samples, int count, bool is_final)>& on_chunk,
      int first_chunk_frames = 12,
      int step_chunk_frames = 24);

  const Weights& weights() const { return weights_; }
  TalkerRunner& talker() { return talker_; }
  VocoderRunner& vocoder() { return vocoder_; }
  SpeakerEncoderRunner& speaker_encoder() { return speaker_enc_; }
  SpeechEncoderRunner& speech_encoder() { return speech_enc_; }
  const h3::text_encoder::Tokenizer& tokenizer() const { return *tokenizer_; }

 private:
  void init_buffers();
  const ClonePromptCacheEntry* prepare_prefill(const GenerateRequest& req, ClonePromptCacheEntry& clone_scratch,
                                               int& out_prefill_len, int& out_trailing_len);
  const ClonePromptCacheEntry* resolve_clone_features(
      const GenerateRequest& req, ClonePromptCacheEntry& scratch);

  bool loaded_ = false;
  LoadOptions opts_{};
  cudaStream_t stream_ = nullptr;
  std::filesystem::path model_dir_;

  Weights weights_;
  std::unique_ptr<h3::text_encoder::Tokenizer> tokenizer_;
  TalkerRunner talker_;
  VocoderRunner vocoder_;
  SpeakerEncoderRunner speaker_enc_;
  SpeechEncoderRunner speech_enc_;
  std::unordered_map<std::string, ClonePromptCacheEntry> clone_cache_;

  Arena prompt_arena_;
  __nv_bfloat16* prefill_dev_ = nullptr;
  __nv_bfloat16* trailing_dev_ = nullptr;
  __nv_bfloat16* tts_special_dev_ = nullptr;  // [3, H]: bos, eos, pad
  __nv_bfloat16* tmp_proj_dev_ = nullptr;
  __nv_bfloat16* ext_spk_dev_ = nullptr;
  std::int32_t* ref_codes_dev_ = nullptr;
};

void write_wav_pcm16(const std::filesystem::path& path, const float* samples, std::size_t count, int sample_rate);

// Ensure ICL reference audio ends with at least `min_silence_ms` of silence (<= -45 dBFS)
// before Mimi 12.5Hz SpeechEncoder tokenization, preventing trailing-phoneme bleed into target frame 0.
std::vector<float> ensure_icl_trailing_silence(const float* wav, int num_samples, int sample_rate,
                                               int min_silence_ms = 550);

}  // namespace h3::qwen3_tts
