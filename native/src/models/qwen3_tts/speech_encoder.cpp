#include "models/qwen3_tts/speech_encoder.h"

#include "core/bump.h"
#include "core/check.h"
#include "kernels/linear/blas.h"
#include "models/qwen3_tts/ops.h"

#include <algorithm>
#include <stdexcept>

namespace h3::qwen3_tts {

void SpeechEncoderRunner::init(int max_wav_samples) {
  release();
  ensure_capacity(std::max(1, max_wav_samples));
  initialized_ = true;
}

void SpeechEncoderRunner::ensure_capacity(int wav_samples) {
  if (wav_samples <= max_samples_ && arena_.capacity() > 0) return;
  max_samples_ = std::max(wav_samples, 240000);
  const std::size_t max_ct = std::max<std::size_t>(std::size_t(64) * max_samples_, 64u << 10);
  const int max_tf_t = (max_samples_ + 959) / 960 + 8;  // 25 Hz latent steps
  const int max_frames = (max_tf_t + 1) / 2 + 4;        // 12.5 Hz codec frames

  auto measure = [&](Bump& b) {
    b.alloc<float>(max_ct);
    b.alloc<float>(max_ct);
    b.alloc<float>(max_ct);
    b.alloc<float>(max_col_floats_);
    b.alloc<float2>(std::size_t(max_tf_t) * 32);
    b.alloc<float>(std::size_t(max_tf_t) * 512);
    b.alloc<float>(std::size_t(max_tf_t) * 512);
    b.alloc<float>(std::size_t(max_tf_t) * 1536);
    b.alloc<float>(std::size_t(max_tf_t) * 512);
    b.alloc<float>(std::size_t(max_tf_t) * 2048);
    b.alloc<float>(std::size_t(max_tf_t) * 512);
    b.alloc<float>(std::size_t(max_frames) * 2048);
    b.alloc<std::int32_t>(std::size_t(max_frames) * 16);
    b.alloc<std::byte>(blas_ws_bytes_);
  };

  Bump wb = Bump::measure();
  measure(wb);
  arena_.resize(wb.bytes());

  Bump wp = Bump::over(arena_.at(0), arena_.capacity());
  ct_a_ = wp.alloc<float>(max_ct);
  ct_b_ = wp.alloc<float>(max_ct);
  ct_res_ = wp.alloc<float>(max_ct);
  col_buf_ = wp.alloc<float>(max_col_floats_);
  rope_table_ = wp.alloc<float2>(std::size_t(max_tf_t) * 32);
  tf_h_ = wp.alloc<float>(std::size_t(max_tf_t) * 512);
  tf_norm_ = wp.alloc<float>(std::size_t(max_tf_t) * 512);
  tf_qkv_ = wp.alloc<float>(std::size_t(max_tf_t) * 1536);
  tf_attn_ = wp.alloc<float>(std::size_t(max_tf_t) * 512);
  tf_mlp_ = wp.alloc<float>(std::size_t(max_tf_t) * 2048);
  tf_tmp_ = wp.alloc<float>(std::size_t(max_tf_t) * 512);
  dots_buf_ = wp.alloc<float>(std::size_t(max_frames) * 2048);
  d_codes_ = wp.alloc<std::int32_t>(std::size_t(max_frames) * 16);
  blas_ws_ = wp.alloc<std::byte>(blas_ws_bytes_);
}

void SpeechEncoderRunner::release() {
  initialized_ = false;
  max_samples_ = 0;
  arena_.release();
}

void SpeechEncoderRunner::run_mimi_conv1d(const float* x_ct, const Conv1dF32& conv, int t_in, int stride,
                                          int pad_mode, float* out_ct, int& out_t, cudaStream_t stream) {
  const int k_eff = (conv.kernel_size - 1) * conv.dilation + 1;
  const int left_pad = k_eff - stride;
  out_t = (t_in + stride - 1) / stride;
  const std::size_t k_dim = std::size_t(conv.in_c) * conv.kernel_size;
  const int max_t_strip = std::max(1, static_cast<int>(max_col_floats_ / k_dim));
  const auto mode = (pad_mode == 2) ? ops::ConvPadMode::replicate : ops::ConvPadMode::zero;

  for (int to0 = 0; to0 < out_t; to0 += max_t_strip) {
    const int tc = std::min(max_t_strip, out_t - to0);
    ops::conv1d_pad_im2col_f32(x_ct, conv.in_c, t_in, to0, tc, conv.kernel_size, stride, conv.dilation,
                               left_pad, mode, col_buf_, stream);
    linear::sgemm_rm(false, false, conv.out_c, tc, conv.in_c * conv.kernel_size, 1.0f,
                     conv.weight, conv.in_c * conv.kernel_size, col_buf_, tc, 0.0f,
                     out_ct + to0, out_t, false, blas_ws_, blas_ws_bytes_, stream);
  }
  if (conv.bias != nullptr) ops::add_bias_ct_f32(out_ct, conv.bias, conv.out_c, out_t, stream);
}

std::vector<std::int32_t> SpeechEncoderRunner::encode_wav(const Weights& weights, const float* wav_24k,
                                                          int num_samples, int& out_frames,
                                                          cudaStream_t stream) {
  if (!weights.has_speech_encoder) {
    throw std::runtime_error("qwen3_tts: model has no speech_tokenizer encoder weights");
  }
  if (num_samples <= 0) throw std::invalid_argument("qwen3_tts: empty wav for speech_encoder");
  ensure_capacity(num_samples);
  const auto& ew = weights.speech_encoder;

  CUDA_CHECK(cudaMemcpyAsync(ct_a_, wav_24k, std::size_t(num_samples) * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  int t_cur = num_samples;

  // 1. SEANet encoder CNN (use local ping-pong pointers so arena pointers stay immutable)
  float* cur = ct_res_;
  float* alt = ct_a_;
  run_mimi_conv1d(alt, ew.stem, t_cur, 1, 0, cur, t_cur, stream);
  for (const auto& stg : ew.stages) {
    const std::size_t res_elems = std::size_t(stg.res_conv1.in_c) * t_cur;
    CUDA_CHECK(cudaMemcpyAsync(ct_b_, cur, res_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    ops::elu_inplace_f32(ct_b_, res_elems, stream);
    int res_t = t_cur;
    run_mimi_conv1d(ct_b_, stg.res_conv1, t_cur, 1, 0, alt, res_t, stream);
    ops::elu_inplace_f32(alt, std::size_t(stg.res_conv1.out_c) * res_t, stream);
    run_mimi_conv1d(alt, stg.res_conv2, res_t, 1, 0, ct_b_, res_t, stream);
    ops::f32_add_inplace(cur, ct_b_, res_elems, stream);

    ops::elu_inplace_f32(cur, res_elems, stream);
    run_mimi_conv1d(cur, stg.down_conv, t_cur, stg.stride, 0, alt, t_cur, stream);
    std::swap(cur, alt);
  }

  ops::elu_inplace_f32(cur, std::size_t(ew.final_conv.in_c) * t_cur, stream);
  run_mimi_conv1d(cur, ew.final_conv, t_cur, 1, 0, ct_a_, t_cur, stream);

  // 2. 8-layer Mimi Encoder Transformer (hidden=512, 8 heads, head_dim=64, window=250, LayerNorm+GELU)
  ops::transpose_ct_to_tc_f32(ct_a_, tf_h_, 512, t_cur, stream);
  ops::bf16_build_rope_table(rope_table_, t_cur, 32, 10000.0f, stream);

  for (const auto& tl : ew.tf_layers) {
    ops::f32_layer_norm(tf_h_, tl.input_norm_w, tl.input_norm_b, tf_norm_, t_cur, 512, 1e-5f, stream);
    linear::sgemm_rm(false, true, t_cur, 1536, 512, 1.0f, tf_norm_, 512, tl.qkv, 512,
                     0.0f, tf_qkv_, 1536, false, blas_ws_, blas_ws_bytes_, stream);
    ops::f32_sliding_window_rope_attn(tf_qkv_, rope_table_, nullptr, t_cur, 8, 8, 64, 250, tf_attn_, stream);
    linear::sgemm_rm(false, true, t_cur, 512, 512, 1.0f, tf_attn_, 512, tl.o_proj, 512,
                     0.0f, tf_tmp_, 512, false, blas_ws_, blas_ws_bytes_, stream);
    ops::f32_layer_scale_add(tf_h_, tf_tmp_, tl.attn_scale, t_cur, 512, stream);

    ops::f32_layer_norm(tf_h_, tl.post_norm_w, tl.post_norm_b, tf_norm_, t_cur, 512, 1e-5f, stream);
    linear::sgemm_rm(false, true, t_cur, 2048, 512, 1.0f, tf_norm_, 512, tl.fc1, 512,
                     0.0f, tf_mlp_, 2048, false, blas_ws_, blas_ws_bytes_, stream);
    ops::gelu_exact_inplace_f32(tf_mlp_, std::size_t(t_cur) * 2048, stream);
    linear::sgemm_rm(false, true, t_cur, 512, 2048, 1.0f, tf_mlp_, 2048, tl.fc2, 2048,
                     0.0f, tf_tmp_, 512, false, blas_ws_, blas_ws_bytes_, stream);
    ops::f32_layer_scale_add(tf_h_, tf_tmp_, tl.mlp_scale, t_cur, 512, stream);
  }

  // 3. Downsample (stride=2, kernel=4, replicate pad)
  ops::transpose_tc_to_ct_f32(tf_h_, ct_a_, t_cur, 512, stream);
  int raw_frames = 0;
  run_mimi_conv1d(ct_a_, ew.downsample, t_cur, 2, 2, ct_b_, raw_frames, stream);
  ops::transpose_ct_to_tc_f32(ct_b_, tf_h_, 512, raw_frames, stream);

  // 4. Split-RVQ nearest centroid quantizer (1 semantic + 15 acoustic)
  const int n_groups = weights.cfg.talker.num_code_groups;
  float* resid_tc = ct_a_;

  linear::sgemm_rm(false, true, raw_frames, 256, 512, 1.0f, tf_h_, 512, ew.sem_in_proj, 512,
                   0.0f, resid_tc, 256, false, blas_ws_, blas_ws_bytes_, stream);
  linear::sgemm_rm(false, true, raw_frames, 2048, 256, -2.0f, resid_tc, 256, ew.sem_cb, 256,
                   0.0f, dots_buf_, 2048, false, blas_ws_, blas_ws_bytes_, stream);
  ops::rvq_argmin_sub_f32(dots_buf_, ew.sem_norm2, ew.sem_cb, resid_tc, raw_frames, 2048, 256,
                          d_codes_, n_groups, 0, stream);

  linear::sgemm_rm(false, true, raw_frames, 256, 512, 1.0f, tf_h_, 512, ew.ac_in_proj, 512,
                   0.0f, resid_tc, 256, false, blas_ws_, blas_ws_bytes_, stream);
  for (int g = 0; g < n_groups - 1; ++g) {
    linear::sgemm_rm(false, true, raw_frames, 2048, 256, -2.0f, resid_tc, 256, ew.ac_cbs[g], 256,
                     0.0f, dots_buf_, 2048, false, blas_ws_, blas_ws_bytes_, stream);
    ops::rvq_argmin_sub_f32(dots_buf_, ew.ac_norm2s[g], ew.ac_cbs[g], resid_tc, raw_frames, 2048, 256,
                            d_codes_, n_groups, g + 1, stream);
  }

  const int valid_frames = std::min(raw_frames, (num_samples + 1919) / 1920);
  out_frames = valid_frames;
  std::vector<std::int32_t> codes(std::size_t(valid_frames) * n_groups);
  CUDA_CHECK(cudaMemcpyAsync(codes.data(), d_codes_, codes.size() * sizeof(std::int32_t),
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return codes;
}

}  // namespace h3::qwen3_tts
