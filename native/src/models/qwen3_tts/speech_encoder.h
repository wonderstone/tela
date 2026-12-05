#pragma once

#include "core/arena.h"
#include "models/qwen3_tts/weights.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace h3::qwen3_tts {

class SpeechEncoderRunner {
 public:
  SpeechEncoderRunner() = default;
  SpeechEncoderRunner(const SpeechEncoderRunner&) = delete;
  SpeechEncoderRunner& operator=(const SpeechEncoderRunner&) = delete;

  void init(int max_wav_samples = 720000);  // up to 30s @ 24kHz
  void release();

  // Encode 24 kHz mono audio into [frames, 16] codec tokens.
  std::vector<std::int32_t> encode_wav(const Weights& weights, const float* wav_24k, int num_samples,
                                       int& out_frames, cudaStream_t stream);

 private:
  void ensure_capacity(int wav_samples);
  void run_mimi_conv1d(const float* x_ct, const Conv1dF32& conv, int t_in, int stride, int pad_mode,
                       float* out_ct, int& out_t, cudaStream_t stream);

  bool initialized_ = false;
  int max_samples_ = 0;
  Arena arena_;
  std::size_t blas_ws_bytes_ = 4u << 20;
  std::size_t max_col_floats_ = 16u << 20;

  float* ct_a_ = nullptr;
  float* ct_b_ = nullptr;
  float* ct_res_ = nullptr;
  float* col_buf_ = nullptr;
  float2* rope_table_ = nullptr;
  float* tf_h_ = nullptr;
  float* tf_norm_ = nullptr;
  float* tf_qkv_ = nullptr;
  float* tf_attn_ = nullptr;
  float* tf_mlp_ = nullptr;
  float* tf_tmp_ = nullptr;
  float* dots_buf_ = nullptr;
  std::int32_t* d_codes_ = nullptr;
  void* blas_ws_ = nullptr;
};

}  // namespace h3::qwen3_tts
