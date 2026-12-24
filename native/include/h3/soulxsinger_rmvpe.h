// SoulX-Singer RMVPE F0 extractor: the RVC E2E(n_blocks 4, n_gru 1, kernel (2, 2)) DeepUnet (5 encoder levels of 16..256
// channels, 4 intermediate levels of 512, 5 transposed-conv decoder levels) + Conv2d(16, 3) + BiGRU(384, 256) +
// Linear(512, 360) + sigmoid, exact FP32 (no TF32) on CUDA. 16 kHz mono PCM -> log-mel [frames, 128] (n_fft 1024, hop
// 160, Hann 1024, HTK mel 30-8000 Hz, log clamp 1e-5) -> salience [frames, 360] (20-cent bins) -> F0 in Hz.
#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::soulxsinger {

// rmvpe/config.json, written by tools/convert_soulxsinger_weights.py.
struct RmvpeConfig {
  int sample_rate = 16000;
  int n_fft = 1024;
  int hop = 160;
  int mels = 128;
  float clamp = 1e-5f;
  float threshold = 0.03f;   // decode: salience peak <= threshold is unvoiced
  bool reflect_pad = false;  // mel2hidden pads frames to a multiple of 32 with zeros (RVC) or F.pad "reflect"
};

class Rmvpe {
 public:
  static constexpr int k_bins = 360;

  Rmvpe();
  ~Rmvpe();
  Rmvpe(const Rmvpe&) = delete;
  Rmvpe& operator=(const Rmvpe&) = delete;
  Rmvpe(Rmvpe&&) noexcept;
  Rmvpe& operator=(Rmvpe&&) noexcept;

  // An rmvpe directory (weights.safetensors + config.json) or the weights file next to its config.json.
  void load(const std::filesystem::path& path);
  void release();

  bool loaded() const noexcept;
  const RmvpeConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // Frames of a clip: 1 + samples / hop (torch.stft center=True).
  int frames(std::size_t samples) const noexcept;

  // MelSpectrogram(keyshift 0, center True): [samples] at config().sample_rate -> [frames, mels].
  std::vector<float> mel(std::span<const float> pcm);

  // mel2hidden: [frames, mels] -> sigmoid salience [frames, 360].
  std::vector<float> salience(std::span<const float> mel);

  // infer_from_audio: [samples] -> F0 [frames] in Hz, 0 where unvoiced.
  std::vector<float> f0(std::span<const float> pcm);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// RMVPE.decode: to_local_average_cents over the 9 bins around each frame's peak, then 10 * 2^(cents / 1200) Hz; a frame
// whose peak is <= threshold is 0.
std::vector<float> decode_f0(std::span<const float> salience, float threshold);

}  // namespace h3::soulxsinger
