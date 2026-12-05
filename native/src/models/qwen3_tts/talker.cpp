#include "models/qwen3_tts/talker.h"

#include "core/bump.h"
#include "core/check.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/qwen3_tts/ops.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace h3::qwen3_tts {
namespace {

constexpr int k_cp_max_seq = 20;
constexpr int k_max_trail = 1024;

void gemm_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, const __nv_bfloat16* bias, __nv_bfloat16* y,
               int m, int n, int k, void* ws, std::size_t ws_bytes, cudaStream_t stream) {
  if (m == 1) {
    ops::bf16_gemv(w, x, bias, nullptr, y, n, k, stream);
    return;
  }
  linear::dense_gemm(linear::DenseGemm{
      .w = w,
      .x = x,
      .y = y,
      .bias = bias,
      .m = m,
      .n = n,
      .k = k,
      .ab_type = CUDA_R_16BF,
      .cd_type = CUDA_R_16BF,
      .compute = CUBLAS_COMPUTE_32F,
      .min_align = 16,
      .workspace = ws,
      .workspace_bytes = ws_bytes,
  }, stream);
}

bool same_graph_key(const SamplingOptions& a, const SamplingOptions& b, int trail_a, int trail_b) {
  return a.do_sample == b.do_sample && a.top_k == b.top_k && a.top_p == b.top_p &&
         a.temperature == b.temperature && a.repetition_penalty == b.repetition_penalty &&
         a.subtalker_dosample == b.subtalker_dosample && a.subtalker_top_k == b.subtalker_top_k &&
         a.subtalker_top_p == b.subtalker_top_p && a.subtalker_temperature == b.subtalker_temperature &&
         a.seed == b.seed && trail_a == trail_b;
}

}  // namespace

TalkerRunner::~TalkerRunner() {
  destroy_graph();
}

void TalkerRunner::destroy_graph() {
  if (step_exec_) {
    cudaGraphExecDestroy(step_exec_);
    step_exec_ = nullptr;
  }
  if (step_graph_) {
    cudaGraphDestroy(step_graph_);
    step_graph_ = nullptr;
  }
  graph_valid_ = false;
}

void TalkerRunner::init(const Weights& weights, int max_seq, cudaStream_t stream) {
  release();
  const auto& tc = weights.cfg.talker;
  const auto& cpc = tc.code_predictor;
  max_seq_ = max_seq;

  const std::size_t t_kv_elems = std::size_t(tc.num_key_value_heads) * max_seq_ * tc.head_dim;
  const std::size_t cp_kv_elems = std::size_t(cpc.num_key_value_heads) * k_cp_max_seq * cpc.head_dim;

  Bump kb = Bump::measure();
  for (int i = 0; i < tc.num_hidden_layers; ++i) {
    kb.alloc<__nv_bfloat16>(t_kv_elems);
    kb.alloc<__nv_bfloat16>(t_kv_elems);
  }
  for (int i = 0; i < cpc.num_hidden_layers; ++i) {
    kb.alloc<__nv_bfloat16>(cp_kv_elems);
    kb.alloc<__nv_bfloat16>(cp_kv_elems);
  }
  kb.alloc<float2>(std::size_t(max_seq_) * (tc.head_dim / 2));
  kb.alloc<float2>(std::size_t(k_cp_max_seq) * (cpc.head_dim / 2));
  kv_arena_.resize(kb.bytes());

  Bump kp = Bump::over(kv_arena_.at(0), kv_arena_.capacity());
  t_k_cache_.resize(tc.num_hidden_layers);
  t_v_cache_.resize(tc.num_hidden_layers);
  for (int i = 0; i < tc.num_hidden_layers; ++i) {
    t_k_cache_[i] = kp.alloc<__nv_bfloat16>(t_kv_elems);
    t_v_cache_[i] = kp.alloc<__nv_bfloat16>(t_kv_elems);
  }
  cp_k_cache_.resize(cpc.num_hidden_layers);
  cp_v_cache_.resize(cpc.num_hidden_layers);
  for (int i = 0; i < cpc.num_hidden_layers; ++i) {
    cp_k_cache_[i] = kp.alloc<__nv_bfloat16>(cp_kv_elems);
    cp_v_cache_[i] = kp.alloc<__nv_bfloat16>(cp_kv_elems);
  }
  t_rope_ = kp.alloc<float2>(std::size_t(max_seq_) * (tc.head_dim / 2));
  cp_rope_ = kp.alloc<float2>(std::size_t(k_cp_max_seq) * (cpc.head_dim / 2));

  ops::bf16_build_rope_table(t_rope_, max_seq_, tc.head_dim / 2, tc.rope_theta, stream);
  ops::bf16_build_rope_table(cp_rope_, k_cp_max_seq, cpc.head_dim / 2, cpc.rope_theta, stream);

  const int q_dim = tc.num_attention_heads * tc.head_dim;
  const int qkv_dim = (tc.num_attention_heads + 2 * tc.num_key_value_heads) * tc.head_dim;
  const int cp_q_dim = cpc.num_attention_heads * cpc.head_dim;
  const int cp_qkv_dim = (cpc.num_attention_heads + 2 * cpc.num_key_value_heads) * cpc.head_dim;

  auto measure_work = [&](Bump& b) {
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.hidden_size);
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.hidden_size);
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * qkv_dim);
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * q_dim);
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * q_dim);
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * 2 * tc.intermediate_size);
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.intermediate_size);
    b.alloc<__nv_bfloat16>(tc.hidden_size);
    b.alloc<__nv_bfloat16>(tc.hidden_size);
    b.alloc<__nv_bfloat16>(std::size_t(k_max_trail) * tc.hidden_size);
    b.alloc<__nv_bfloat16>(tc.hidden_size);
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.text_hidden_size);
    b.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.text_hidden_size);
    b.alloc<float>(tc.vocab_size);
    b.alloc<float>(cpc.vocab_size);
    b.alloc<float>(std::size_t(ops::k_gqa_splits) * std::max(tc.num_attention_heads, cpc.num_attention_heads) * 2);
    b.alloc<float>(std::size_t(ops::k_gqa_splits) * std::max(tc.num_attention_heads, cpc.num_attention_heads) * tc.head_dim);
    b.alloc<std::byte>(blas_ws_bytes_);

    b.alloc<__nv_bfloat16>(cpc.hidden_size);
    b.alloc<__nv_bfloat16>(cpc.hidden_size);
    b.alloc<__nv_bfloat16>(cp_qkv_dim);
    b.alloc<__nv_bfloat16>(cp_q_dim);
    b.alloc<__nv_bfloat16>(cp_q_dim);
    b.alloc<__nv_bfloat16>(2 * cpc.intermediate_size);
    b.alloc<__nv_bfloat16>(cpc.intermediate_size);
    b.alloc<__nv_bfloat16>(tc.hidden_size);

    b.alloc<std::int32_t>(tc.num_code_groups + 1);
    b.alloc<std::uint8_t>(tc.vocab_size);
    b.alloc<int>(1);
    b.alloc<int>(1);
    b.alloc<int>(k_cp_max_seq);
  };

  Bump wb = Bump::measure();
  measure_work(wb);
  work_arena_.resize(wb.bytes());

  Bump wp = Bump::over(work_arena_.at(0), work_arena_.capacity());
  h_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.hidden_size);
  normed_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.hidden_size);
  qkv_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * qkv_dim);
  q_buf_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * q_dim);
  attn_out_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * q_dim);
  gate_up_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * 2 * tc.intermediate_size);
  mlp_act_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.intermediate_size);
  past_hidden_ = wp.alloc<__nv_bfloat16>(tc.hidden_size);
  next_embed_ = wp.alloc<__nv_bfloat16>(tc.hidden_size);
  trailing_buf_ = wp.alloc<__nv_bfloat16>(std::size_t(k_max_trail) * tc.hidden_size);
  tts_pad_buf_ = wp.alloc<__nv_bfloat16>(tc.hidden_size);
  text_emb_tmp_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.text_hidden_size);
  text_proj_mid_ = wp.alloc<__nv_bfloat16>(std::size_t(max_prefill_) * tc.text_hidden_size);
  logits_f32_ = wp.alloc<float>(tc.vocab_size);
  cp_logits_f32_ = wp.alloc<float>(cpc.vocab_size);
  partial_ml_ = wp.alloc<float>(std::size_t(ops::k_gqa_splits) * std::max(tc.num_attention_heads, cpc.num_attention_heads) * 2);
  partial_o_ = wp.alloc<float>(std::size_t(ops::k_gqa_splits) * std::max(tc.num_attention_heads, cpc.num_attention_heads) * tc.head_dim);
  blas_ws_ = wp.alloc<std::byte>(blas_ws_bytes_);

  cp_h_ = wp.alloc<__nv_bfloat16>(cpc.hidden_size);
  cp_normed_ = wp.alloc<__nv_bfloat16>(cpc.hidden_size);
  cp_qkv_ = wp.alloc<__nv_bfloat16>(cp_qkv_dim);
  cp_q_buf_ = wp.alloc<__nv_bfloat16>(cp_q_dim);
  cp_attn_out_ = wp.alloc<__nv_bfloat16>(cp_q_dim);
  cp_gate_up_ = wp.alloc<__nv_bfloat16>(2 * cpc.intermediate_size);
  cp_mlp_act_ = wp.alloc<__nv_bfloat16>(cpc.intermediate_size);
  cp_tmp_emb_ = wp.alloc<__nv_bfloat16>(tc.hidden_size);

  d_tokens_ = wp.alloc<std::int32_t>(tc.num_code_groups + 1);
  d_next_c0_ = d_tokens_ + tc.num_code_groups;
  d_seen_mask_ = wp.alloc<std::uint8_t>(tc.vocab_size);
  d_pos_ = wp.alloc<int>(1);
  d_step_ = wp.alloc<int>(1);
  d_cp_pos_ = wp.alloc<int>(k_cp_max_seq);

  std::vector<int> cp_pos_host(k_cp_max_seq);
  for (int i = 0; i < k_cp_max_seq; ++i) cp_pos_host[i] = i;
  CUDA_CHECK(cudaMemcpyAsync(d_cp_pos_, cp_pos_host.data(), sizeof(int) * k_cp_max_seq, cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  initialized_ = true;
}

void TalkerRunner::release() {
  destroy_graph();
  initialized_ = false;
  t_k_cache_.clear();
  t_v_cache_.clear();
  cp_k_cache_.clear();
  cp_v_cache_.clear();
  work_arena_.release();
  kv_arena_.release();
}

void TalkerRunner::project_text_tokens(const Weights& weights, const std::vector<std::int32_t>& ids,
                                       __nv_bfloat16* dev_out, cudaStream_t stream) {
  if (ids.empty()) return;
  const int n = static_cast<int>(ids.size());
  if (n > max_prefill_) throw std::invalid_argument("qwen3_tts: text token count exceeds max_prefill");
  const int th = weights.cfg.talker.text_hidden_size;
  const int h = weights.cfg.talker.hidden_size;

  std::vector<__nv_bfloat16> host_emb(std::size_t(n) * th);
  for (int i = 0; i < n; ++i) {
    const int id = ids[i];
    if (id < 0 || id >= weights.cfg.talker.text_vocab_size) {
      throw std::invalid_argument("qwen3_tts: text token id out of range");
    }
    std::memcpy(host_emb.data() + std::size_t(i) * th,
                weights.text_emb_host + std::size_t(id) * th,
                std::size_t(th) * sizeof(__nv_bfloat16));
  }
  CUDA_CHECK(cudaMemcpyAsync(text_emb_tmp_, host_emb.data(), host_emb.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream));

  gemm_bf16(weights.text_proj_fc1_w, text_emb_tmp_, weights.text_proj_fc1_b, text_proj_mid_, n, th, th,
            blas_ws_, blas_ws_bytes_, stream);
  ops::bf16_silu_inplace(text_proj_mid_, std::size_t(n) * th, stream);
  gemm_bf16(weights.text_proj_fc2_w, text_proj_mid_, weights.text_proj_fc2_b, dev_out, n, h, th,
            blas_ws_, blas_ws_bytes_, stream);
  gpu::sync_setup(stream);
}

void TalkerRunner::run_step_ops(const Weights& weights, const SamplingOptions& opts, int trailing_len,
                                std::vector<float>* capture_cp0_logits, cudaStream_t stream) {
  const auto& tc = weights.cfg.talker;
  const auto& cpc = tc.code_predictor;
  const int H = tc.hidden_size;
  const int I = tc.intermediate_size;
  const int Q = tc.num_attention_heads;
  const int KV = tc.num_key_value_heads;
  const int D = tc.head_dim;
  const int qkv_dim = (Q + 2 * KV) * D;
  const int q_dim = Q * D;

  const int cp_H = cpc.hidden_size;
  const int cp_I = cpc.intermediate_size;
  const int cp_Q = cpc.num_attention_heads;
  const int cp_KV = cpc.num_key_value_heads;
  const int cp_D = cpc.head_dim;
  const int cp_qkv_dim = (cp_Q + 2 * cp_KV) * cp_D;

  const float cp_temp = opts.subtalker_dosample ? opts.subtalker_temperature : 0.0f;
  const int cp_topk = opts.subtalker_dosample ? opts.subtalker_top_k : 1;
  const float cp_topp = opts.subtalker_dosample ? opts.subtalker_top_p : 1.0f;

  // Latch c0 of the current frame from d_next_c0_ -> d_tokens_[0] before Talker overwrites d_next_c0_.
  ops::copy_i32(d_next_c0_, d_tokens_, stream);

  auto run_cp_decode_token = [&](int pos_idx, bool produce_logits, int group_idx) {
    ops::bf16_rms_norm(cp_h_, weights.cp_layers[0].input_norm, cp_normed_, 1, cp_H, cpc.rms_norm_eps, stream);
    const int n_cp_layers = cpc.num_hidden_layers;
    for (int l = 0; l < n_cp_layers; ++l) {
      const auto& lw = weights.cp_layers[l];
      ops::bf16_gemv(lw.qkv, cp_normed_, nullptr, nullptr, cp_qkv_, cp_qkv_dim, cp_H, stream);
      ops::qk_norm_rope_kv_write(cp_qkv_, lw.q_norm, lw.k_norm, cp_rope_, 0, d_cp_pos_ + pos_idx, 1,
                                  cp_Q, cp_KV, cp_D, cpc.rms_norm_eps, cp_q_buf_, cp_k_cache_[l],
                                  cp_v_cache_[l], k_cp_max_seq, stream);
      ops::gqa_decode_attn(cp_q_buf_, cp_k_cache_[l], cp_v_cache_[l], d_cp_pos_ + pos_idx, k_cp_max_seq,
                           cp_Q, cp_KV, cp_D, partial_ml_, partial_o_, cp_attn_out_, stream);
      ops::bf16_gemv(lw.o_proj, cp_attn_out_, nullptr, nullptr, cp_q_buf_, cp_H, cp_Q * cp_D, stream);
      ops::bf16_add_rms_norm(cp_h_, cp_q_buf_, lw.post_attn_norm, cp_normed_, 1, cp_H, cpc.rms_norm_eps, stream);
      ops::bf16_gemv(lw.gate_up, cp_normed_, nullptr, nullptr, cp_gate_up_, 2 * cp_I, cp_H, stream);
      ops::bf16_swiglu(cp_gate_up_, cp_mlp_act_, 1, cp_I, stream);
      ops::bf16_gemv(lw.down_proj, cp_mlp_act_, nullptr, nullptr, cp_q_buf_, cp_H, cp_I, stream);
      const __nv_bfloat16* next_nw = (l + 1 < n_cp_layers) ? weights.cp_layers[l + 1].input_norm : weights.cp_norm;
      ops::bf16_add_rms_norm(cp_h_, cp_q_buf_, next_nw, cp_normed_, 1, cp_H, cpc.rms_norm_eps, stream);
    }
    if (produce_logits) {
      ops::bf16_gemv_f32(weights.cp_lm_heads[group_idx], cp_normed_, nullptr, cp_logits_f32_,
                         cpc.vocab_size, cp_H, stream);
      if (group_idx == 0 && capture_cp0_logits != nullptr) {
        capture_cp0_logits->resize(cpc.vocab_size);
        CUDA_CHECK(cudaMemcpyAsync(capture_cp0_logits->data(), cp_logits_f32_,
                                   std::size_t(cpc.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        gpu::sync_download(stream);
      }
      const std::uint64_t cp_seed = opts.seed + 1000003ULL * std::uint64_t(group_idx + 1);
      ops::sample_token_f32(cp_logits_f32_, cpc.vocab_size, -1, 0, 0, 0,
                            cp_temp, cp_topk, cp_topp, 1.0f, nullptr, cp_seed, d_step_,
                            d_tokens_ + (group_idx + 1), nullptr, stream);
    }
  };

  // CodePredictor token 0: past_hidden_ at pos = 0 (causal: no logits emitted).
  if (weights.has_mtp_proj) {
    ops::bf16_gemv(weights.mtp_w, past_hidden_, weights.mtp_b, nullptr, cp_h_, cp_H, H, stream);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(cp_h_, past_hidden_, std::size_t(cp_H) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  }
  run_cp_decode_token(0, false, 0);

  // CodePredictor token 1: talker codec embedding of c0 at pos = 1 -> predicts c1 (group_idx = 0).
  ops::cp_prepare_input(weights.talker_codec_emb, d_tokens_, weights.mtp_w, weights.mtp_b,
                        weights.has_mtp_proj, H, cp_H, cp_tmp_emb_, cp_h_, stream);
  run_cp_decode_token(1, true, 0);

  // CodePredictor steps 2..15: cp_codec_embs[j - 1](c_j) -> predicts c_{j+1} (group_idx = j).
  for (int j = 1; j < tc.num_code_groups - 1; ++j) {
    ops::cp_prepare_input(weights.cp_codec_embs[j - 1], d_tokens_ + j, weights.mtp_w, weights.mtp_b,
                          weights.has_mtp_proj, H, cp_H, cp_tmp_emb_, cp_h_, stream);
    run_cp_decode_token(j + 1, true, j);
  }

  // Sum embeddings of c0..c15 + trailing_text_hidden[step] (or tts_pad) -> h_.
  ops::lookup_codec_and_sum_step(weights.talker_codec_emb, weights.cp_codec_embs_dev, d_tokens_,
                                 tc.num_code_groups, H, trailing_buf_, trailing_len, tts_pad_buf_,
                                 d_step_, h_, stream);

  // 28-layer Talker single-token decode at *d_pos_.
  ops::bf16_rms_norm(h_, weights.talker_layers[0].input_norm, normed_, 1, H, tc.rms_norm_eps, stream);
  const int n_layers = tc.num_hidden_layers;
  for (int l = 0; l < n_layers; ++l) {
    const auto& lw = weights.talker_layers[l];
    ops::bf16_gemv(lw.qkv, normed_, nullptr, nullptr, qkv_, qkv_dim, H, stream);
    ops::qk_norm_rope_kv_write(qkv_, lw.q_norm, lw.k_norm, t_rope_, 0, d_pos_, 1,
                                Q, KV, D, tc.rms_norm_eps, q_buf_, t_k_cache_[l],
                                t_v_cache_[l], max_seq_, stream);
    ops::gqa_decode_attn(q_buf_, t_k_cache_[l], t_v_cache_[l], d_pos_, max_seq_, Q, KV, D,
                         partial_ml_, partial_o_, attn_out_, stream);
    ops::bf16_gemv(lw.o_proj, attn_out_, nullptr, nullptr, q_buf_, H, q_dim, stream);
    ops::bf16_add_rms_norm(h_, q_buf_, lw.post_attn_norm, normed_, 1, H, tc.rms_norm_eps, stream);
    ops::bf16_gemv(lw.gate_up, normed_, nullptr, nullptr, gate_up_, 2 * I, H, stream);
    ops::bf16_swiglu(gate_up_, mlp_act_, 1, I, stream);
    ops::bf16_gemv(lw.down_proj, mlp_act_, nullptr, nullptr, q_buf_, H, I, stream);
    if (l + 1 < n_layers) {
      ops::bf16_add_rms_norm(h_, q_buf_, weights.talker_layers[l + 1].input_norm, normed_, 1, H, tc.rms_norm_eps, stream);
    } else {
      ops::bf16_add_rms_norm(h_, q_buf_, weights.talker_norm, past_hidden_, 1, H, tc.rms_norm_eps, stream);
    }
  }

  ops::bf16_gemv_f32(weights.talker_codec_head, past_hidden_, nullptr, logits_f32_, tc.vocab_size, H, stream);
  ops::increment_i32(d_pos_, 1, stream);
  ops::increment_i32(d_step_, 1, stream);

  const float t_temp = opts.do_sample ? opts.temperature : 0.0f;
  const int t_topk = opts.do_sample ? opts.top_k : 1;
  const float t_topp = opts.do_sample ? opts.top_p : 1.0f;
  ops::sample_token_f32(logits_f32_, tc.vocab_size, tc.codec_eos_token_id, tc.vocab_size - 1024, tc.vocab_size,
                        2, t_temp, t_topk, t_topp, opts.repetition_penalty, d_seen_mask_, opts.seed,
                        d_step_, d_next_c0_, d_seen_mask_, stream);
}

TalkerResult TalkerRunner::generate(const Weights& weights, const __nv_bfloat16* prefill_embeds_dev, int prefill_len,
                                    const __nv_bfloat16* trailing_hidden_dev, int trailing_len,
                                    const __nv_bfloat16* tts_pad_dev, const SamplingOptions& opts,
                                    cudaStream_t stream,
                                    const std::function<bool(int frame_idx, const std::int32_t* frame_codes)>& on_frame,
                                    std::vector<float>* out_first_logits,
                                    std::vector<float>* out_first_cp_logits) {
  if (!initialized_) throw std::runtime_error("qwen3_tts: TalkerRunner not initialized");
  const auto& tc = weights.cfg.talker;
  if (prefill_len <= 0 || prefill_len > max_prefill_) {
    throw std::invalid_argument("qwen3_tts: invalid prefill_len");
  }
  if (trailing_len < 0 || trailing_len > k_max_trail) {
    throw std::invalid_argument("qwen3_tts: trailing_len exceeds buffer capacity");
  }
  const int max_new = std::min(opts.max_new_tokens, max_seq_ - prefill_len - 1);
  if (max_new <= 0) throw std::invalid_argument("qwen3_tts: prefill_len leaves no decode headroom");

  const int H = tc.hidden_size;
  const int I = tc.intermediate_size;
  const int Q = tc.num_attention_heads;
  const int KV = tc.num_key_value_heads;
  const int D = tc.head_dim;
  const int q_dim = Q * D;
  const int qkv_dim = (Q + 2 * KV) * D;

  const auto t0 = std::chrono::steady_clock::now();
  CUDA_CHECK(cudaMemcpyAsync(h_, prefill_embeds_dev, std::size_t(prefill_len) * H * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  if (trailing_len > 0) {
    CUDA_CHECK(cudaMemcpyAsync(trailing_buf_, trailing_hidden_dev,
                               std::size_t(trailing_len) * H * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  }
  CUDA_CHECK(cudaMemcpyAsync(tts_pad_buf_, tts_pad_dev, std::size_t(H) * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(d_seen_mask_, 0, tc.vocab_size, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_pos_, &prefill_len, sizeof(int), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemsetAsync(d_step_, 0, sizeof(int), stream));

  // Talker Prefill
  ops::bf16_rms_norm(h_, weights.talker_layers[0].input_norm, normed_, prefill_len, H, tc.rms_norm_eps, stream);
  const int n_layers = tc.num_hidden_layers;
  for (int l = 0; l < n_layers; ++l) {
    const auto& lw = weights.talker_layers[l];
    gemm_bf16(lw.qkv, normed_, nullptr, qkv_, prefill_len, qkv_dim, H, blas_ws_, blas_ws_bytes_, stream);
    ops::qk_norm_rope_kv_write(qkv_, lw.q_norm, lw.k_norm, t_rope_, 0, nullptr, prefill_len,
                                Q, KV, D, tc.rms_norm_eps, q_buf_, t_k_cache_[l], t_v_cache_[l],
                                max_seq_, stream);
    flash::attend(flash::Args{
                      .q = q_buf_,
                      .k = t_k_cache_[l],
                      .v = t_v_cache_[l],
                      .row_stride = q_dim,
                      .head_stride = D,
                      .rows = prefill_len,
                      .q_heads = Q,
                      .kv_heads = KV,
                      .head_dim = D,
                      .kv_rows = prefill_len,
                      .kv_row_stride = D,
                      .kv_head_stride = std::int64_t(max_seq_) * D,
                      .norm = flash::Norm::none,
                      .mask = flash::Mask::causal,
                      .out = attn_out_,
                  },
                  stream);
    gemm_bf16(lw.o_proj, attn_out_, nullptr, q_buf_, prefill_len, H, q_dim, blas_ws_, blas_ws_bytes_, stream);
    ops::bf16_add_rms_norm(h_, q_buf_, lw.post_attn_norm, normed_, prefill_len, H, tc.rms_norm_eps, stream);
    gemm_bf16(lw.gate_up, normed_, nullptr, gate_up_, prefill_len, 2 * I, H, blas_ws_, blas_ws_bytes_, stream);
    ops::bf16_swiglu(gate_up_, mlp_act_, prefill_len, I, stream);
    gemm_bf16(lw.down_proj, mlp_act_, nullptr, q_buf_, prefill_len, H, I, blas_ws_, blas_ws_bytes_, stream);
    const __nv_bfloat16* next_nw = (l + 1 < n_layers) ? weights.talker_layers[l + 1].input_norm : weights.talker_norm;
    ops::bf16_add_rms_norm(h_, q_buf_, next_nw, normed_, prefill_len, H, tc.rms_norm_eps, stream);
  }

  CUDA_CHECK(cudaMemcpyAsync(past_hidden_, normed_ + std::size_t(prefill_len - 1) * H,
                             std::size_t(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  ops::bf16_gemv_f32(weights.talker_codec_head, past_hidden_, nullptr, logits_f32_, tc.vocab_size, H, stream);
  if (out_first_logits != nullptr) {
    out_first_logits->resize(tc.vocab_size);
    CUDA_CHECK(cudaMemcpyAsync(out_first_logits->data(), logits_f32_,
                               std::size_t(tc.vocab_size) * sizeof(float), cudaMemcpyDeviceToHost, stream));
  }

  const float t_temp = opts.do_sample ? opts.temperature : 0.0f;
  const int t_topk = opts.do_sample ? opts.top_k : 1;
  const float t_topp = opts.do_sample ? opts.top_p : 1.0f;
  ops::sample_token_f32(logits_f32_, tc.vocab_size, tc.codec_eos_token_id, tc.vocab_size - 1024, tc.vocab_size,
                        2, t_temp, t_topk, t_topp, opts.repetition_penalty, d_seen_mask_, opts.seed,
                        d_step_, d_next_c0_, d_seen_mask_, stream);

  std::int32_t next_c0 = 0;
  CUDA_CHECK(cudaMemcpyAsync(&next_c0, d_next_c0_, sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  const auto t1 = std::chrono::steady_clock::now();

  if (opts.use_cuda_graph && (!graph_valid_ || !same_graph_key(graph_opts_, opts, graph_trailing_len_, trailing_len))) {
    destroy_graph();
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run_step_ops(weights, opts, trailing_len, nullptr, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &step_graph_));
    CUDA_CHECK(cudaGraphInstantiate(&step_exec_, step_graph_, 0));
    graph_opts_ = opts;
    graph_trailing_len_ = trailing_len;
    graph_valid_ = true;
  }

  TalkerResult res;
  res.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::vector<std::int32_t> frame_and_next(tc.num_code_groups + 1);

  for (int frame_idx = 0; frame_idx < max_new; ++frame_idx) {
    if (next_c0 == tc.codec_eos_token_id) break;

    if (opts.use_cuda_graph && !(frame_idx == 0 && out_first_cp_logits != nullptr)) {
      CUDA_CHECK(cudaGraphLaunch(step_exec_, stream));
    } else {
      std::vector<float>* cp0 = (frame_idx == 0) ? out_first_cp_logits : nullptr;
      run_step_ops(weights, opts, trailing_len, cp0, stream);
    }

    CUDA_CHECK(cudaMemcpyAsync(frame_and_next.data(), d_tokens_,
                               frame_and_next.size() * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    res.codes.insert(res.codes.end(), frame_and_next.begin(), frame_and_next.begin() + tc.num_code_groups);
    res.frames += 1;
    if (on_frame && !on_frame(frame_idx, frame_and_next.data())) break;
    next_c0 = frame_and_next[tc.num_code_groups];
  }

  const auto t2 = std::chrono::steady_clock::now();
  res.decode_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
  return res;
}

}  // namespace h3::qwen3_tts
