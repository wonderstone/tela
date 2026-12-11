#include "models/qwen3_tts/vocoder.h"

#include "core/bump.h"
#include "core/check.h"
#include "kernels/linear/blas.h"
#include "models/qwen3_tts/ops.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace h3::qwen3_tts {

void VocoderRunner::init(const Weights& weights, int max_window_frames, cudaStream_t stream) {
  release();
  if (max_window_frames <= 0) throw std::invalid_argument("qwen3_tts: invalid max_window_frames");
  max_window_frames_ = max_window_frames;
  const auto& vc = weights.cfg.vocoder;

  int t_cur = max_window_frames_;
  for (int ratio : vc.upsampling_ratios) t_cur *= ratio;
  int c_cur = vc.decoder_dim;
  std::size_t max_ct_elems = std::size_t(c_cur) * t_cur;
  max_ct_elems = std::max(max_ct_elems, std::size_t(vc.latent_dim) * 4 * t_cur);  // ConvNeXt pwconv1 [t_len, 4*1024]
  for (int rate : vc.upsample_rates) {
    c_cur /= 2;
    t_cur = (t_cur - 1) * rate;
    max_ct_elems = std::max(max_ct_elems, std::size_t(c_cur) * t_cur);
  }
  max_ct_elems = std::max(max_ct_elems, std::size_t(vc.codebook_dim) * max_window_frames_);

  const int tf_q_dim = vc.num_attention_heads * vc.head_dim;
  const int tf_qkv_dim = (vc.num_attention_heads + 2 * vc.num_key_value_heads) * vc.head_dim;

  auto measure = [&](Bump& b) {
    b.alloc<std::int32_t>(std::size_t(max_window_frames_) * vc.num_quantizers);
    b.alloc<float2>(std::size_t(max_window_frames_) * (vc.head_dim / 2));
    b.alloc<float>(max_ct_elems);
    b.alloc<float>(max_ct_elems);
    b.alloc<float>(max_ct_elems);
    b.alloc<float>(max_col_floats_);
    b.alloc<float>(std::size_t(max_window_frames_) * vc.latent_dim);  // max of latent_dim & hidden_size
    b.alloc<float>(std::size_t(max_window_frames_) * vc.hidden_size);
    b.alloc<float>(std::size_t(max_window_frames_) * tf_qkv_dim);
    b.alloc<float>(std::size_t(max_window_frames_) * tf_q_dim);
    b.alloc<float>(std::size_t(max_window_frames_) * 2 * vc.intermediate_size);
    b.alloc<float>(std::size_t(max_window_frames_) * vc.intermediate_size);
    b.alloc<float>(std::size_t(max_window_frames_) * std::max(vc.hidden_size, tf_q_dim));
    b.alloc<std::byte>(blas_ws_bytes_);
  };

  Bump wb = Bump::measure();
  measure(wb);
  work_arena_.resize(wb.bytes());

  Bump wp = Bump::over(work_arena_.at(0), work_arena_.capacity());
  d_codes_ = wp.alloc<std::int32_t>(std::size_t(max_window_frames_) * vc.num_quantizers);
  rope_table_ = wp.alloc<float2>(std::size_t(max_window_frames_) * (vc.head_dim / 2));
  ct_a_ = wp.alloc<float>(max_ct_elems);
  ct_b_ = wp.alloc<float>(max_ct_elems);
  ct_res_ = wp.alloc<float>(max_ct_elems);
  col_buf_ = wp.alloc<float>(max_col_floats_);
  tf_h_ = wp.alloc<float>(std::size_t(max_window_frames_) * vc.latent_dim);
  tf_normed_ = wp.alloc<float>(std::size_t(max_window_frames_) * vc.hidden_size);
  tf_qkv_ = wp.alloc<float>(std::size_t(max_window_frames_) * tf_qkv_dim);
  tf_attn_ = wp.alloc<float>(std::size_t(max_window_frames_) * tf_q_dim);
  tf_gate_up_ = wp.alloc<float>(std::size_t(max_window_frames_) * 2 * vc.intermediate_size);
  tf_mlp_act_ = wp.alloc<float>(std::size_t(max_window_frames_) * vc.intermediate_size);
  tf_tmp_ = wp.alloc<float>(std::size_t(max_window_frames_) * std::max(vc.hidden_size, tf_q_dim));
  blas_ws_ = wp.alloc<std::byte>(blas_ws_bytes_);

  ops::bf16_build_rope_table(rope_table_, max_window_frames_, vc.head_dim / 2, vc.rope_theta, stream);
  gpu::sync_setup(stream);
  initialized_ = true;
}

void VocoderRunner::release() {
  initialized_ = false;
  work_arena_.release();
}

void VocoderRunner::run_conv1d(const float* x_ct, const Conv1dF32& conv, int t_len, float* out_ct,
                               cudaStream_t stream) {
  const std::size_t k_dim = std::size_t(conv.in_c) * conv.kernel_size;
  const int max_t_strip = std::max(1, static_cast<int>(max_col_floats_ / k_dim));
  for (int t0 = 0; t0 < t_len; t0 += max_t_strip) {
    const int tc = std::min(max_t_strip, t_len - t0);
    ops::causal_im2col_f32(x_ct, conv.in_c, t_len, t0, tc, conv.kernel_size, conv.dilation, col_buf_, stream);
    linear::sgemm_rm(false, false, conv.out_c, tc, conv.in_c * conv.kernel_size, 1.0f,
                     conv.weight, conv.in_c * conv.kernel_size, col_buf_, tc, 0.0f,
                     out_ct + t0, t_len, use_tf32_, blas_ws_, blas_ws_bytes_, stream);
  }
  if (conv.bias != nullptr) {
    ops::add_bias_ct_f32(out_ct, conv.bias, conv.out_c, t_len, stream);
  }
}

void VocoderRunner::run_transconv1d(const float* x_ct, const TransConv1dF32& tc, int t_in, int t_out, float* out_ct,
                                    cudaStream_t stream) {
  const std::size_t col_per_tin = std::size_t(tc.out_c) * tc.kernel_size;
  const int max_tin_cap = std::max(2, static_cast<int>(max_col_floats_ / col_per_tin));
  const int max_tout_strip = std::max(tc.stride, (max_tin_cap - 2) * tc.stride);

  for (int to0 = 0; to0 < t_out; to0 += max_tout_strip) {
    const int to_count = std::min(max_tout_strip, t_out - to0);
    const int to1 = to0 + to_count;
    const int raw_lo = to0 + tc.left_pad - (tc.kernel_size - 1);
    const int tin_lo = (raw_lo <= 0) ? 0 : (raw_lo / tc.stride);
    const int tin_hi = std::min(t_in, (to1 - 1 + tc.left_pad) / tc.stride + 1);
    const int tin_count = std::max(1, tin_hi - tin_lo);

    linear::sgemm_rm(true, false, tc.out_c * tc.kernel_size, tin_count, tc.in_c, 1.0f,
                     tc.weight, tc.out_c * tc.kernel_size, x_ct + tin_lo, t_in, 0.0f,
                     col_buf_, tin_count, use_tf32_, blas_ws_, blas_ws_bytes_, stream);
    ops::transconv1d_overlap_add_f32(col_buf_, tc.bias, tc.out_c, tc.kernel_size, tc.stride, tc.left_pad,
                                     t_in, tin_lo, tin_count, t_out, to0, to_count, out_ct, stream);
  }
}

std::vector<float> VocoderRunner::decode_window(const Weights& weights, const std::int32_t* codes_tg, int frames,
                                                cudaStream_t stream, VocoderDebug* debug) {
  if (!initialized_) throw std::runtime_error("qwen3_tts: VocoderRunner not initialized");
  if (frames <= 0 || frames > max_window_frames_) {
    throw std::invalid_argument("qwen3_tts: decode_window frames out of bounds");
  }
  const auto& vc = weights.cfg.vocoder;
  const auto& vw = weights.vocoder;

  CUDA_CHECK(cudaMemcpyAsync(d_codes_, codes_tg, std::size_t(frames) * vc.num_quantizers * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));

  // 1. Split-RVQ lookup & sum -> ct_res_ [512, frames]
  const int cb_half = vc.codebook_dim / 2;
  ops::vocoder_rvq_lookup_sum(d_codes_, vw.rvq_first_cb, vw.rvq_rest_cb, frames, vc.num_quantizers,
                              vc.codebook_size, cb_half, ct_a_, ct_b_, stream);
  linear::sgemm_rm(false, false, vc.codebook_dim, frames, cb_half, 1.0f,
                   vw.rvq_first_proj, cb_half, ct_a_, frames, 0.0f, ct_res_, frames,
                   use_tf32_, blas_ws_, blas_ws_bytes_, stream);
  linear::sgemm_rm(false, false, vc.codebook_dim, frames, cb_half, 1.0f,
                   vw.rvq_rest_proj, cb_half, ct_b_, frames, 1.0f, ct_res_, frames,
                   use_tf32_, blas_ws_, blas_ws_bytes_, stream);

  if (debug != nullptr) {
    debug->rvq_out.resize(std::size_t(vc.codebook_dim) * frames);
    CUDA_CHECK(cudaMemcpyAsync(debug->rvq_out.data(), ct_res_, debug->rvq_out.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
  }

  // 2. pre_conv [512, frames] -> ct_a_ [1024, frames] -> transpose -> tf_h_ [frames, 1024]
  run_conv1d(ct_res_, vw.pre_conv, frames, ct_a_, stream);
  ops::transpose_ct_to_tc_f32(ct_a_, tf_h_, vc.latent_dim, frames, stream);
  if (debug != nullptr) {
    debug->pre_conv_out.resize(std::size_t(frames) * vc.latent_dim);
    CUDA_CHECK(cudaMemcpyAsync(debug->pre_conv_out.data(), tf_h_, debug->pre_conv_out.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
  }

  // 3. pre_transformer: input_proj [frames, 1024 -> 512] + 8 layers + norm + output_proj [512 -> 1024]
  linear::sgemm_rm(false, true, frames, vc.hidden_size, vc.latent_dim, 1.0f,
                   tf_h_, vc.latent_dim, vw.pre_tf_in_w, vc.latent_dim, 0.0f, ct_a_, vc.hidden_size,
                   use_tf32_, blas_ws_, blas_ws_bytes_, stream);
  ops::add_bias_tc_f32(ct_a_, vw.pre_tf_in_b, frames, vc.hidden_size, stream);
  CUDA_CHECK(cudaMemcpyAsync(tf_h_, ct_a_, std::size_t(frames) * vc.hidden_size * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));

  const int q_dim = vc.num_attention_heads * vc.head_dim;
  const int qkv_dim = (vc.num_attention_heads + 2 * vc.num_key_value_heads) * vc.head_dim;
  for (int l = 0; l < vc.num_hidden_layers; ++l) {
    const auto& pl = vw.pre_tf_layers[l];
    ops::f32_rms_norm(tf_h_, pl.input_norm, tf_normed_, frames, vc.hidden_size, vc.rms_norm_eps, stream);
    linear::sgemm_rm(false, true, frames, qkv_dim, vc.hidden_size, 1.0f,
                     tf_normed_, vc.hidden_size, pl.qkv, vc.hidden_size, 0.0f, tf_qkv_, qkv_dim,
                     use_tf32_, blas_ws_, blas_ws_bytes_, stream);
    ops::f32_sliding_window_rope_attn(tf_qkv_, rope_table_, nullptr, frames, vc.num_attention_heads,
                                      vc.num_key_value_heads, vc.head_dim, vc.sliding_window, tf_attn_, stream);
    linear::sgemm_rm(false, true, frames, vc.hidden_size, q_dim, 1.0f,
                     tf_attn_, q_dim, pl.o_proj, q_dim, 0.0f, tf_tmp_, vc.hidden_size,
                     use_tf32_, blas_ws_, blas_ws_bytes_, stream);
    ops::f32_layer_scale_add(tf_h_, tf_tmp_, pl.attn_scale, frames, vc.hidden_size, stream);

    ops::f32_rms_norm(tf_h_, pl.post_norm, tf_normed_, frames, vc.hidden_size, vc.rms_norm_eps, stream);
    linear::sgemm_rm(false, true, frames, 2 * vc.intermediate_size, vc.hidden_size, 1.0f,
                     tf_normed_, vc.hidden_size, pl.gate_up, vc.hidden_size, 0.0f, tf_gate_up_,
                     2 * vc.intermediate_size, use_tf32_, blas_ws_, blas_ws_bytes_, stream);
    ops::f32_swiglu(tf_gate_up_, tf_mlp_act_, frames, vc.intermediate_size, stream);
    linear::sgemm_rm(false, true, frames, vc.hidden_size, vc.intermediate_size, 1.0f,
                     tf_mlp_act_, vc.intermediate_size, pl.down_proj, vc.intermediate_size, 0.0f,
                     tf_tmp_, vc.hidden_size, use_tf32_, blas_ws_, blas_ws_bytes_, stream);
    ops::f32_layer_scale_add(tf_h_, tf_tmp_, pl.mlp_scale, frames, vc.hidden_size, stream);
  }

  ops::f32_rms_norm(tf_h_, vw.pre_tf_norm, tf_normed_, frames, vc.hidden_size, vc.rms_norm_eps, stream);
  linear::sgemm_rm(false, true, frames, vc.latent_dim, vc.hidden_size, 1.0f,
                   tf_normed_, vc.hidden_size, vw.pre_tf_out_w, vc.hidden_size, 0.0f,
                   tf_h_, vc.latent_dim, use_tf32_, blas_ws_, blas_ws_bytes_, stream);
  ops::add_bias_tc_f32(tf_h_, vw.pre_tf_out_b, frames, vc.latent_dim, stream);
  if (debug != nullptr) {
    debug->pre_tf_out.resize(std::size_t(frames) * vc.latent_dim);
    CUDA_CHECK(cudaMemcpyAsync(debug->pre_tf_out.data(), tf_h_, debug->pre_tf_out.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
  }

  ops::transpose_tc_to_ct_f32(tf_h_, ct_a_, frames, vc.latent_dim, stream);

  // 4. Upsample blocks: TransConv1d + ConvNeXt
  int t_cur = frames;
  float* cur = ct_a_;
  float* alt = ct_b_;
  for (std::size_t i = 0; i < vw.up_trans.size(); ++i) {
    const auto& tr = vw.up_trans[i];
    const auto& cn = vw.up_convnext[i];
    const int t_next = (t_cur - 1) * tr.stride + tr.kernel_size - 2 * tr.left_pad;
    run_transconv1d(cur, tr, t_cur, t_next, alt, stream);
    std::swap(cur, alt);
    t_cur = t_next;

    const int C = tr.out_c;
    ops::causal_dwconv1d_f32(cur, cn.dwconv.weight, cn.dwconv.bias, C, t_cur, cn.dwconv.kernel_size, alt, stream);
    // Ping-pong strictly between separate buffers (alt <-> ct_res_) to avoid layout-conversion races.
    ops::convnext_layernorm_tc_f32(alt, cn.norm_w, cn.norm_b, C, t_cur, 1e-6f, ct_res_, stream);
    linear::sgemm_rm(false, true, t_cur, 4 * C, C, 1.0f,
                     ct_res_, C, cn.pw1_w, C, 0.0f, alt, 4 * C, use_tf32_, blas_ws_, blas_ws_bytes_, stream);
    ops::add_bias_tc_f32(alt, cn.pw1_b, t_cur, 4 * C, stream);
    ops::gelu_exact_inplace_f32(alt, std::size_t(t_cur) * 4 * C, stream);
    linear::sgemm_rm(false, true, t_cur, C, 4 * C, 1.0f,
                     alt, 4 * C, cn.pw2_w, 4 * C, 0.0f, ct_res_, C, use_tf32_, blas_ws_, blas_ws_bytes_, stream);
    ops::add_bias_tc_f32(ct_res_, cn.pw2_b, t_cur, C, stream);
    ops::convnext_scale_add_ct_f32(cur, ct_res_, cn.gamma, C, t_cur, stream);
  }

  // 5. BigVGAN/SEANet Decoder
  run_conv1d(cur, vw.dec_in, t_cur, alt, stream);
  std::swap(cur, alt);
  float* res_buf = ct_res_;

  for (const auto& db : vw.dec_blocks) {
    ops::snake_beta_inplace_f32(cur, db.act.exp_alpha, db.act.inv_exp_beta, db.act.channels, t_cur, stream);
    const int t_next = (t_cur - 1) * db.transconv.stride + db.transconv.kernel_size - 2 * db.transconv.left_pad;
    run_transconv1d(cur, db.transconv, t_cur, t_next, alt, stream);
    std::swap(cur, alt);
    t_cur = t_next;

    for (const auto& ru : db.units) {
      const int ch = ru.act1.channels;
      const std::size_t elems = std::size_t(ch) * t_cur;
      CUDA_CHECK(cudaMemcpyAsync(alt, cur, elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      ops::snake_beta_inplace_f32(alt, ru.act1.exp_alpha, ru.act1.inv_exp_beta, ch, t_cur, stream);
      run_conv1d(alt, ru.conv1, t_cur, res_buf, stream);
      ops::snake_beta_inplace_f32(res_buf, ru.act2.exp_alpha, ru.act2.inv_exp_beta, ch, t_cur, stream);
      run_conv1d(res_buf, ru.conv2, t_cur, alt, stream);
      ops::f32_add_inplace(cur, alt, elems, stream);
    }
  }

  ops::snake_beta_inplace_f32(cur, vw.dec_out_act.exp_alpha, vw.dec_out_act.inv_exp_beta,
                              vw.dec_out_act.channels, t_cur, stream);
  run_conv1d(cur, vw.dec_out_conv, t_cur, alt, stream);
  ops::clamp_f32(alt, -1.0f, 1.0f, t_cur, stream);

  std::vector<float> wav(t_cur);
  CUDA_CHECK(cudaMemcpyAsync(wav.data(), alt, std::size_t(t_cur) * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return wav;
}

std::vector<float> VocoderRunner::decode_chunked(const Weights& weights, const std::int32_t* codes_tg,
                                                 int total_frames, cudaStream_t stream,
                                                 bool trim_nonzero_c0, double* out_vocoder_ms,
                                                 int prefix_frames) {
  if (total_frames <= 0) return {};
  const int pfx = std::clamp(prefix_frames, 0, total_frames);
  if (pfx >= total_frames) return {};
  const auto t0 = std::chrono::steady_clock::now();
  const auto& vc = weights.cfg.vocoder;
  const int left_ctx = 25;
  const int init_left_ctx = std::min(std::max(left_ctx, vc.sliding_window), std::max(1, max_window_frames_ - 1));
  const int chunk_size = std::max(1, max_window_frames_ - left_ctx);

  std::vector<float> out_wav;
  int start = pfx;
  while (start < total_frames) {
    const bool first_icl_chunk = (pfx > 0 && start == pfx);
    const int ctx = first_icl_chunk ? std::min(init_left_ctx, start) : std::min(left_ctx, start);
    const int cur_chunk = first_icl_chunk ? std::max(1, max_window_frames_ - ctx) : chunk_size;
    const int end = std::min(start + cur_chunk, total_frames);
    const int win_start = start - ctx;
    const int win_len = end - win_start;
    std::vector<float> chunk_wav = decode_window(
        weights, codes_tg + std::size_t(win_start) * vc.num_quantizers, win_len, stream, nullptr);
    const int skip = ctx * vc.decode_upsample_rate;
    if (static_cast<int>(chunk_wav.size()) > skip) {
      out_wav.insert(out_wav.end(), chunk_wav.begin() + skip, chunk_wav.end());
    }
    start = end;
  }

  if (trim_nonzero_c0) {
    std::size_t nonzero = 0;
    for (int f = pfx; f < total_frames; ++f) {
      if (codes_tg[std::size_t(f) * vc.num_quantizers] > 0) ++nonzero;
    }
    const std::size_t max_len = nonzero * std::size_t(vc.decode_upsample_rate);
    if (out_wav.size() > max_len) out_wav.resize(max_len);
  }

  const auto t1 = std::chrono::steady_clock::now();
  if (out_vocoder_ms != nullptr) {
    *out_vocoder_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  }
  return out_wav;
}

}  // namespace h3::qwen3_tts
