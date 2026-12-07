#pragma once

#include "core/arena.h"
#include "models/acestep/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <vector>

namespace h3::acestep {

class Qwen3Model {
 public:
  Qwen3Model() = default;
  ~Qwen3Model();
  Qwen3Model(const Qwen3Model&) = delete;
  Qwen3Model& operator=(const Qwen3Model&) = delete;

  void load(const std::filesystem::path& model_dir, int max_seq = 4096, int kv_slots = 2,
            bool allocate_kv_cache = true, cudaStream_t stream = nullptr);
  void release();

  bool loaded() const noexcept { return loaded_; }
  const Qwen3Config& config() const noexcept { return cfg_; }
  int max_seq() const noexcept { return max_seq_; }
  int kv_slots() const noexcept { return kv_slots_; }
  int slot_pos(int slot) const;
  std::size_t weights_bytes() const noexcept { return weights_arena_.capacity(); }

  // Encoder / Embedding paths (does not touch KV cache).
  std::vector<float> encode_last_hidden_f32(std::span<const std::int32_t> token_ids, cudaStream_t stream = nullptr);
  std::vector<float> lookup_embeddings_f32(std::span<const std::int32_t> token_ids, cudaStream_t stream = nullptr);

  // Device-resident output versions (for DiT pipeline without CPU bounce).
  void encode_last_hidden_bf16(std::span<const std::int32_t> token_ids, __nv_bfloat16* d_out, cudaStream_t stream);
  void lookup_embeddings_bf16(std::span<const std::int32_t> token_ids, __nv_bfloat16* d_out, cudaStream_t stream);

  // Autoregressive CausalLM KV-cache path (supports separate cond/uncond slots for CFG).
  void reset_kv(int slot);
  void prefill_logits(int slot, std::span<const std::int32_t> prompt_ids, std::vector<float>& out_logits_f32,
                      cudaStream_t stream = nullptr);
  void step_logits(int slot, std::int32_t token_id, std::vector<float>& out_logits_f32, cudaStream_t stream = nullptr);
  void step_logits_cfg(int slot_cond, int slot_uncond, std::int32_t token_id,
                       std::vector<float>& out_cond_f32, std::vector<float>& out_uncond_f32,
                       cudaStream_t stream = nullptr);

 private:
  struct LayerWeights {
    const __nv_bfloat16* input_norm = nullptr;
    const __nv_bfloat16* qkv = nullptr;       // [(q_heads + 2*kv_heads)*head_dim, hidden]
    const __nv_bfloat16* q_norm = nullptr;    // [head_dim]
    const __nv_bfloat16* k_norm = nullptr;    // [head_dim]
    const __nv_bfloat16* o_proj = nullptr;    // [hidden, q_heads*head_dim]
    const __nv_bfloat16* post_norm = nullptr; // [hidden]
    const __nv_bfloat16* gate_up = nullptr;   // [2*inter, hidden]
    const __nv_bfloat16* down_proj = nullptr; // [hidden, inter]
  };

  void ensure_prefill_scratch(int rows);
  void run_transformer_prefill(std::span<const std::int32_t> token_ids, int pos_offset,
                               std::vector<__nv_bfloat16*>* opt_k_caches,
                               std::vector<__nv_bfloat16*>* opt_v_caches,
                               __nv_bfloat16* d_last_hidden_out, __nv_bfloat16* d_final_row_out,
                               cudaStream_t stream);

  Qwen3Config cfg_;
  bool loaded_ = false;
  int max_seq_ = 4096;
  int kv_slots_ = 0;

  Arena weights_arena_;
  Arena kv_arena_;
  Arena decode_arena_;
  Arena prefill_arena_;

  const __nv_bfloat16* embed_tokens_ = nullptr;
  const __nv_bfloat16* lm_head_ = nullptr;
  const __nv_bfloat16* final_norm_ = nullptr;
  std::vector<LayerWeights> layers_;

  // Decode / KV cache buffers
  std::vector<int> slot_pos_;
  std::vector<std::vector<__nv_bfloat16*>> k_caches_;  // [slot][layer] -> [kv_heads, max_seq, head_dim]
  std::vector<std::vector<__nv_bfloat16*>> v_caches_;
  float2* rope_table_ = nullptr;
  __nv_bfloat16* dec_h_ = nullptr;       // [2, hidden]
  __nv_bfloat16* dec_normed_ = nullptr;  // [2, hidden]
  __nv_bfloat16* dec_qkv_ = nullptr;     // [2, qkv_dim]
  __nv_bfloat16* dec_q_ = nullptr;       // [2, q_dim]
  __nv_bfloat16* dec_attn_ = nullptr;    // [2, q_dim]
  __nv_bfloat16* dec_proj_ = nullptr;    // [2, hidden]
  __nv_bfloat16* dec_gate_up_ = nullptr; // [2, 2*inter]
  __nv_bfloat16* dec_mlp_ = nullptr;     // [2, inter]
  float* dec_partial_ml_ = nullptr;
  float* dec_partial_o_ = nullptr;
  float* dec_logits0_ = nullptr;
  float* dec_logits1_ = nullptr;
  std::int32_t* dec_ids_ = nullptr;
  void* blas_ws_ = nullptr;

  // Dynamic prefill scratch
  int pf_cap_ = 0;
  std::int32_t* pf_ids_ = nullptr;
  __nv_bfloat16* pf_h_ = nullptr;
  __nv_bfloat16* pf_normed_ = nullptr;
  __nv_bfloat16* pf_qkv_ = nullptr;
  __nv_bfloat16* pf_q_ = nullptr;
  __nv_bfloat16* pf_k_ = nullptr;
  __nv_bfloat16* pf_v_ = nullptr;
  __nv_bfloat16* pf_attn_ = nullptr;
  __nv_bfloat16* pf_proj_ = nullptr;
  __nv_bfloat16* pf_gate_up_ = nullptr;
  __nv_bfloat16* pf_mlp_ = nullptr;
  float* pf_f32_ = nullptr;
  void* pf_blas_ws_ = nullptr;

  static constexpr std::size_t k_blas_ws_bytes = 32ull * 1024ull * 1024ull;
};

}  // namespace h3::acestep
