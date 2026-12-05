#pragma once

#include "core/arena.h"
#include "models/qwen3_tts/weights.h"

#include <cuda_runtime.h>

#include <filesystem>
#include <vector>

namespace h3::qwen3_tts {

// Read a mono or multi-channel WAV (PCM16/PCM24/PCM32/F32), convert to mono, and resample to target_sr.
std::vector<float> read_wav_resampled_f32(const std::filesystem::path& path, int target_sr = 24000);

// Compute 128-bin Slaney log-mel spectrogram matching Qwen3-TTS (n_fft=1024, hop=256, win=1024, sr=24000, fmax=12000).
// Returns row-major [frames, 128] plus writes frame count into out_frames.
std::vector<float> compute_mel_spectrogram_f32(const float* wav, int num_samples, int& out_frames);

class SpeakerEncoderRunner {
 public:
  SpeakerEncoderRunner() = default;
  SpeakerEncoderRunner(const SpeakerEncoderRunner&) = delete;
  SpeakerEncoderRunner& operator=(const SpeakerEncoderRunner&) = delete;

  void init(int enc_dim, int max_mel_frames = 3000);
  void release();

  std::vector<float> encode_mel(const Weights& weights, const float* mel_tc, int frames, cudaStream_t stream);
  std::vector<float> encode_wav(const Weights& weights, const float* wav_24k, int num_samples, cudaStream_t stream);

 private:
  void ensure_capacity(int frames, int enc_dim);
  void run_conv1d_reflect(const float* x_ct, const Conv1dF32& conv, int t_len, float* out_ct, cudaStream_t stream);
  void run_tdnn(const float* x_ct, const Conv1dF32& conv, int t_len, float* out_ct, cudaStream_t stream);

  bool initialized_ = false;
  int max_frames_ = 0;
  int enc_dim_ = 2048;

  Arena arena_;
  std::size_t blas_ws_bytes_ = 4u << 20;
  std::size_t max_col_floats_ = 16u << 20;

  float* x0_ct_ = nullptr;      // [128, T]
  float* b_out_ = nullptr;      // [3 * 512, T] = [1536, T] for cat blocks 1..3
  float* h_a_ = nullptr;        // [512, T]
  float* h_b_ = nullptr;        // [512, T]
  float* h_c_ = nullptr;        // [512, T]
  float* res64_tmp_ = nullptr;  // [64, T]
  float* se_vec_ = nullptr;     // [512]
  float* se_mid_ = nullptr;     // [128]
  float* mfa_ct_ = nullptr;     // [1536, T]
  float* asp_in_ = nullptr;     // [4608, T]
  float* asp_mid_ = nullptr;    // [128, T]
  float* asp_att_ = nullptr;    // [1536, T]
  float* asp_pool_ = nullptr;   // [3072]
  float* fc_out_ = nullptr;     // [enc_dim]
  float* col_buf_ = nullptr;
  void* blas_ws_ = nullptr;
};

}  // namespace h3::qwen3_tts
