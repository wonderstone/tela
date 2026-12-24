// SoulX-Singer SVC content encoder: the frozen openai/whisper-base encoder of soulxsinger/models/modules/
// whisper_encoder.py (weights from the HF hub, not model-svc.pt), exact FP32 (no TF32) on CUDA. 16 kHz PCM ->
// WhisperFeatureExtractor(padding=False): STFT 400 / hop 160 power, last frame dropped, 80 Slaney mels, log10 clamp
// 1e-10, max(x, peak - 8), (x + 4) / 4, zero-padded / truncated to 3000 frames -> Conv1d(80, 512, 3) + GELU,
// Conv1d(512, 512, 3, stride 2) + GELU, + positions [1500, 512], 6 pre-LN layers (8 heads of 64, unmasked over all 1500
// rows, FFN 2048 GELU), final LayerNorm -> [1500, 512], sliced to the (ceil(N / 160) + 1) / 2 frames the audio covers.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::soulxsinger {

// whisper/config.json (WhisperConfig + WhisperFeatureExtractor of openai/whisper-base).
struct WhisperConfig {
  int sample_rate = 16000;
  int n_fft = 400;
  int hop = 160;
  int mels = 80;
  int frames = 3000;  // the encoder's fixed input length (max_source_positions * 2)
  int dim = 512;
  int layers = 6;
  int heads = 8;
  int ffn = 2048;
  float eps = 1e-5f;
};

class Whisper {
 public:
  static constexpr int k_max_samples = 16000 * 600;

  Whisper();
  ~Whisper();
  Whisper(const Whisper&) = delete;
  Whisper& operator=(const Whisper&) = delete;
  Whisper(Whisper&&) noexcept;
  Whisper& operator=(Whisper&&) noexcept;

  void load(const std::filesystem::path& path);
  void release();

  bool loaded() const noexcept;
  const WhisperConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // Encoder rows the reference keeps for a clip of `samples`: min(frames / 2, (ceil(samples / hop) + 1) / 2).
  int rows(std::size_t samples) const noexcept;

  // input_features of WhisperEncoder.encode: pcm [N] at sample_rate -> [frames, mels] (time-major).
  std::vector<float> features(std::span<const float> pcm);

  // encoder(input_features).last_hidden_state: features [frames, mels] -> [frames / 2, dim].
  std::vector<float> encode_features(std::span<const float> features);

  // WhisperEncoder.encode at sample_rate: pcm [N] -> [rows(N), dim].
  std::vector<float> encode(std::span<const float> pcm);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::soulxsinger
