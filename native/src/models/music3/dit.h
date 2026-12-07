#pragma once

#include "core/arena.h"
#include "kernels/linear/linear.h"
#include "models/audio_codec/ops.h"
#include "models/music3/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace h3::music3 {

struct Music3LatentResult {
  std::vector<std::vector<float>> chunks_planar;  // each [128 * chunk_len]
  std::vector<int> chunk_lens;
  double cond_ms = 0.0;
  double dit_ms = 0.0;
};

class Music3DitModel {
 public:
  Music3DitModel() = default;
  ~Music3DitModel();
  Music3DitModel(const Music3DitModel&) = delete;
  Music3DitModel& operator=(const Music3DitModel&) = delete;

  void load(const std::filesystem::path& checkpoint, cudaStream_t stream = nullptr);
  void release();

  bool loaded() const noexcept { return loaded_; }
  std::size_t weights_bytes() const noexcept { return weights_arena_.capacity(); }

  // Condition encoder: frame_hiddens_bf16 [num_frames, 8 * 4096] -> aligned cond [out_latents, 2048] (BF16).
  // Output device pointer valid inside cond_arena_ until next align_condition() or generate().
  __nv_bfloat16* align_condition_bf16(const __nv_bfloat16* d_frame_hiddens, int num_frames,
                                      int& out_latents, cudaStream_t stream = nullptr);

  // Full chunked flow-matching generation matching Diffusers/ComfyUI 200-frame sliding windows + overlap blend.
  Music3LatentResult generate_latents(const __nv_bfloat16* d_all_frame_hiddens, int num_frames,
                                      int steps, float cfg_scale, std::uint64_t seed,
                                      cudaStream_t stream = nullptr);

  // Parity inspection hooks (single forward pass or fixed-noise 4-step Euler):
  std::vector<float> parity_align_condition(const float* host_frame_hiddens_f32, int num_frames,
                                            int& out_latents, cudaStream_t stream = nullptr);
  std::vector<float> parity_forward_single(const float* host_x_128_by_l, const float* host_cond_2048_by_l,
                                           int seq_len, float t_scalar, cudaStream_t stream = nullptr);
  std::vector<float> parity_euler_4step(const float* host_x0_128_by_l, const float* host_cond_2048_by_l,
                                        int seq_len, int steps, float cfg_scale, cudaStream_t stream = nullptr);

 private:
  struct DiTBlock {
    const __nv_bfloat16* pre_gamma = nullptr;
    const __nv_bfloat16* pre_beta = nullptr;
    h3::linear::Weight to_qkv;  // [6144, 2048]
    h3::linear::Weight to_out;  // [2048, 2048]
    const __nv_bfloat16* ff_gamma = nullptr;
    const __nv_bfloat16* ff_beta = nullptr;
    h3::linear::Weight ff_proj; // [16384, 2048] + bias
    h3::linear::Weight ff_out;  // [2048, 8192] + bias
  };

  void ensure_cond_scratch(int max_frames, int max_latents);
  void ensure_dit_scratch(int max_batch, int max_seq_latents);
  void forward_impl(const float* d_lat_ch_major, const __nv_bfloat16* d_cond_row_major,
                    float t_scalar, int batch, int lat_len, cudaStream_t stream);

  bool loaded_ = false;
  Arena weights_arena_;
  Arena cond_arena_;
  Arena work_arena_;

  // Condition encoder weights
  const float* d_cond_layer_weights_ = nullptr;  // [8] softmaxed
  float cond_layer_scale_ = 1.0f;
  h3::audio_codec::ops::Conv1dF32 cond_conv_;

  // DiT scalar & unquantized weights
  const __nv_bfloat16* timestep_features_w_ = nullptr;  // [128, 1]
  const __nv_bfloat16* time_fc1_w_ = nullptr;           // [2048, 256]
  const __nv_bfloat16* time_fc1_b_ = nullptr;           // [2048]
  const __nv_bfloat16* time_fc2_w_ = nullptr;           // [2048, 2048]
  const __nv_bfloat16* time_fc2_b_ = nullptr;           // [2048]
  const __nv_bfloat16* preprocess_conv_w_ = nullptr;    // [2304, 2304]
  const __nv_bfloat16* postprocess_conv_w_ = nullptr;   // [128, 128]
  const __nv_bfloat16* project_in_w_ = nullptr;         // [2048, 2304]
  const __nv_bfloat16* project_out_w_ = nullptr;        // [128, 2048]
  const float* inv_freq_ = nullptr;                     // [16]
  std::vector<DiTBlock> blocks_;

  // Condition scratch
  int cond_frames_cap_ = 0;
  int cond_lat_cap_ = 0;
  float* cond_mixed_f32_ = nullptr;
  float* cond_conv_f32_ = nullptr;
  float* cond_col_f32_ = nullptr;
  __nv_bfloat16* cond_out_bf16_ = nullptr;
  __nv_bfloat16* cond_in_tmp_ = nullptr;
  std::byte* cond_blas_ws_ = nullptr;

  // DiT work scratch
  int dit_batch_cap_ = 0;
  int dit_seq_cap_ = 0;
  float* d_lat_ = nullptr;          // [128, seq]
  float* d_noise_prompt_ = nullptr; // [128, 172]
  float* d_prev_lat_ = nullptr;     // [128, 172]
  __nv_bfloat16* d_prev_cond_ = nullptr;  // [172, 2048]
  __nv_bfloat16* d_cond_cur_ = nullptr;   // [seq, 2048]
  __nv_bfloat16* d_packed_ = nullptr;     // [B * seq, 2304]
  __nv_bfloat16* d_pre_out_ = nullptr;    // [B * seq, 2304]
  __nv_bfloat16* d_proj_in_ = nullptr;    // [B * seq, 2048]
  __nv_bfloat16* d_temb_feat_ = nullptr;  // [256]
  __nv_bfloat16* d_temb_mid_ = nullptr;   // [2048]
  __nv_bfloat16* d_temb_ = nullptr;       // [2048]
  __nv_bfloat16* d_h_ = nullptr;          // [B * (seq+1), 2048]
  __nv_bfloat16* d_normed_ = nullptr;     // [B * (seq+1), 2048]
  __nv_bfloat16* d_qkv_ = nullptr;        // [B * (seq+1), 6144]
  __nv_bfloat16* d_attn_ = nullptr;       // [B * (seq+1), 2048]
  __nv_bfloat16* d_proj_ = nullptr;       // [B * (seq+1), 2048]
  __nv_bfloat16* d_ff_mid_ = nullptr;     // [B * (seq+1), 16384]
  __nv_bfloat16* d_ff_act_ = nullptr;     // [B * (seq+1), 8192]
  __nv_bfloat16* d_stripped_ = nullptr;   // [B * seq, 2048]
  __nv_bfloat16* d_out_128_ = nullptr;    // [B * seq, 128]
  __nv_bfloat16* d_v_out_ = nullptr;      // [B * seq, 128]
  void* d_coded_ = nullptr;
  float2* d_rope_ = nullptr;              // [2 * (seq+1), 16]
  std::int32_t* d_segments_ = nullptr;    // [3]
  std::byte* d_blas_ws_ = nullptr;
};

}  // namespace h3::music3
