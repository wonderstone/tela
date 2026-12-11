#pragma once

#include "core/arena.h"
#include "models/qwen3_tts/weights.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace h3::qwen3_tts {

struct VocoderDebug {
  std::vector<float> rvq_out;       // [512, frames]
  std::vector<float> pre_conv_out;  // [frames, 1024]
  std::vector<float> pre_tf_out;    // [frames, 1024]
};

class VocoderRunner {
 public:
  VocoderRunner() = default;
  VocoderRunner(const VocoderRunner&) = delete;
  VocoderRunner& operator=(const VocoderRunner&) = delete;

  void init(const Weights& weights, int max_window_frames, cudaStream_t stream);
  void release();

  void set_use_tf32(bool enable) { use_tf32_ = enable; }

  // Decode a contiguous window of codec frames [frames, 16] (1 <= frames <= max_window_frames).
  std::vector<float> decode_window(const Weights& weights, const std::int32_t* codes_tg, int frames,
                                   cudaStream_t stream, VocoderDebug* debug = nullptr);

  // Matches Qwen3TTSTokenizerV2Decoder.chunked_decode(chunk_size=300, left_context_size=25)
  // followed by (c0 > 0).sum() * 1920 truncation (or full effective_samples if trim_nonzero_c0 == true).
  // When prefix_frames > 0 (ICL VoiceClone), frames [0, prefix_frames) provide causal left context
  // for target frame 0 and are trimmed from the returned waveform.
  std::vector<float> decode_chunked(const Weights& weights, const std::int32_t* codes_tg, int total_frames,
                                    cudaStream_t stream, bool trim_nonzero_c0 = false,
                                    double* out_vocoder_ms = nullptr, int prefix_frames = 0);

 private:
  void run_conv1d(const float* x_ct, const Conv1dF32& conv, int t_len, float* out_ct, cudaStream_t stream);
  void run_transconv1d(const float* x_ct, const TransConv1dF32& tc, int t_in, int t_out, float* out_ct,
                       cudaStream_t stream);

  int max_window_frames_ = 325;
  bool initialized_ = false;
  bool use_tf32_ = false;

  Arena work_arena_;
  std::size_t blas_ws_bytes_ = 4u << 20;
  std::size_t max_col_floats_ = 16u << 20;

  std::int32_t* d_codes_ = nullptr;
  float2* rope_table_ = nullptr;
  float* ct_a_ = nullptr;
  float* ct_b_ = nullptr;
  float* ct_res_ = nullptr;
  float* col_buf_ = nullptr;
  float* tf_h_ = nullptr;
  float* tf_normed_ = nullptr;
  float* tf_qkv_ = nullptr;
  float* tf_attn_ = nullptr;
  float* tf_gate_up_ = nullptr;
  float* tf_mlp_act_ = nullptr;
  float* tf_tmp_ = nullptr;
  void* blas_ws_ = nullptr;
};

}  // namespace h3::qwen3_tts
