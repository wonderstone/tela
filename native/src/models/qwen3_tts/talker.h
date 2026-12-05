#pragma once

#include "core/arena.h"
#include "models/qwen3_tts/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <vector>

namespace h3::qwen3_tts {

struct SamplingOptions {
  bool do_sample = true;
  int top_k = 50;
  float top_p = 1.0f;
  float temperature = 0.9f;
  float repetition_penalty = 1.05f;
  bool subtalker_dosample = true;
  int subtalker_top_k = 50;
  float subtalker_top_p = 1.0f;
  float subtalker_temperature = 0.9f;
  int max_new_tokens = 2048;
  std::uint64_t seed = 20261205ULL;
  bool use_cuda_graph = true;
};

struct TalkerResult {
  std::vector<std::int32_t> codes;  // [frames, num_code_groups]
  int frames = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
};

class TalkerRunner {
 public:
  TalkerRunner() = default;
  ~TalkerRunner();
  TalkerRunner(const TalkerRunner&) = delete;
  TalkerRunner& operator=(const TalkerRunner&) = delete;

  void init(const Weights& weights, int max_seq, cudaStream_t stream);
  void release();

  // Compute text_projection(text_embedding(ids)) -> [ids.size(), talker_hidden] on device or host.
  void project_text_tokens(const Weights& weights, const std::vector<std::int32_t>& ids,
                           __nv_bfloat16* dev_out, cudaStream_t stream);

  // Run prefill + autoregressive generation.
  // prefill_embeds_dev: [prefill_len, hidden], trailing_hidden_dev: [trailing_len, hidden], tts_pad_dev: [hidden]
  TalkerResult generate(const Weights& weights, const __nv_bfloat16* prefill_embeds_dev, int prefill_len,
                        const __nv_bfloat16* trailing_hidden_dev, int trailing_len, const __nv_bfloat16* tts_pad_dev,
                        const SamplingOptions& opts, cudaStream_t stream,
                        const std::function<bool(int frame_idx, const std::int32_t* frame_codes)>& on_frame = nullptr,
                        std::vector<float>* out_first_logits = nullptr,
                        std::vector<float>* out_first_cp_logits = nullptr);

  // Access internal device scratch for embedding assembly.
  Arena& scratch_arena() { return work_arena_; }

 private:
  void destroy_graph();
  void run_step_ops(const Weights& weights, const SamplingOptions& opts, int trailing_len,
                    std::vector<float>* capture_cp0_logits, cudaStream_t stream);

  int max_seq_ = 4096;
  int max_prefill_ = 1024;
  bool initialized_ = false;

  Arena kv_arena_;
  Arena work_arena_;

  // Static KV caches & RoPE tables in kv_arena_
  std::vector<__nv_bfloat16*> t_k_cache_;
  std::vector<__nv_bfloat16*> t_v_cache_;
  std::vector<__nv_bfloat16*> cp_k_cache_;
  std::vector<__nv_bfloat16*> cp_v_cache_;
  float2* t_rope_ = nullptr;
  float2* cp_rope_ = nullptr;

  // Work buffers in work_arena_
  __nv_bfloat16* h_ = nullptr;
  __nv_bfloat16* normed_ = nullptr;
  __nv_bfloat16* qkv_ = nullptr;
  __nv_bfloat16* q_buf_ = nullptr;
  __nv_bfloat16* attn_out_ = nullptr;
  __nv_bfloat16* gate_up_ = nullptr;
  __nv_bfloat16* mlp_act_ = nullptr;
  __nv_bfloat16* past_hidden_ = nullptr;
  __nv_bfloat16* next_embed_ = nullptr;
  __nv_bfloat16* trailing_buf_ = nullptr;
  __nv_bfloat16* tts_pad_buf_ = nullptr;
  __nv_bfloat16* text_emb_tmp_ = nullptr;
  __nv_bfloat16* text_proj_mid_ = nullptr;
  float* logits_f32_ = nullptr;
  float* cp_logits_f32_ = nullptr;
  float* partial_ml_ = nullptr;
  float* partial_o_ = nullptr;
  void* blas_ws_ = nullptr;
  std::size_t blas_ws_bytes_ = 4u << 20;

  __nv_bfloat16* cp_h_ = nullptr;
  __nv_bfloat16* cp_normed_ = nullptr;
  __nv_bfloat16* cp_qkv_ = nullptr;
  __nv_bfloat16* cp_q_buf_ = nullptr;
  __nv_bfloat16* cp_attn_out_ = nullptr;
  __nv_bfloat16* cp_gate_up_ = nullptr;
  __nv_bfloat16* cp_mlp_act_ = nullptr;
  __nv_bfloat16* cp_tmp_emb_ = nullptr;

  std::int32_t* d_tokens_ = nullptr;      // [16]
  std::int32_t* d_next_c0_ = nullptr;     // [1] contiguous right after d_tokens_
  std::uint8_t* d_seen_mask_ = nullptr;   // [vocab_size]
  int* d_pos_ = nullptr;
  int* d_step_ = nullptr;
  int* d_cp_pos_ = nullptr;               // [20] = {0,1,...,19}

  cudaGraph_t step_graph_ = nullptr;
  cudaGraphExec_t step_exec_ = nullptr;
  SamplingOptions graph_opts_{};
  int graph_trailing_len_ = -1;
  bool graph_valid_ = false;
};

}  // namespace h3::qwen3_tts
