// SoulX-Singer vocoder (model-svc.pt vocoder.model): Vocos with a ConvNeXt backbone and an ISTFT head, exact FP32 (no
// TF32) on CUDA. Normalized 24 kHz log-mel [frames, 128] (the DiT output) -> embed Conv1d(128, 1024, 7) + LayerNorm,
// 30 ConvNeXt blocks (depthwise Conv1d 7, LayerNorm, Linear 4096 + GELU, Linear 1024, layer scale gamma, residual),
// final LayerNorm, Linear(1024, n_fft + 2) -> magnitude exp(.) clipped at 100 and phase -> irfft(1920) * Hann, "same"
// overlap-add at hop 480 divided by the squared-window envelope -> audio [frames * 480].
#pragma once

#include "h3/soulxsinger_storage.h"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::soulxsinger {

// vocoder/config.json (the Vocos defaults of soulxsinger/models/modules/vocoder.py).
struct VocoderConfig {
  int mels = 128;
  int dim = 1024;
  int ffn = 4096;
  int layers = 30;
  int n_fft = 1920;
  int hop = 480;
};

class Vocoder {
 public:
  static constexpr int k_max_frames = 1 << 15;

  Vocoder();
  ~Vocoder();
  Vocoder(const Vocoder&) = delete;
  Vocoder& operator=(const Vocoder&) = delete;
  Vocoder(Vocoder&&) noexcept;
  Vocoder& operator=(Vocoder&&) noexcept;

  // bf16 storage keeps the ConvNeXt pointwise weights as BF16 (embed conv, ISTFT head and basis stay FP32).
  void load(const std::filesystem::path& path, Storage storage = Storage::f32);
  void release();

  bool loaded() const noexcept;
  Storage storage() const noexcept;
  const VocoderConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // Vocos.forward on mel [frames, mels] (time-major) -> audio [frames * hop].
  std::vector<float> decode(std::span<const float> mel);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::soulxsinger
