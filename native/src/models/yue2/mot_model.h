#pragma once

#include "core/arena.h"
#include "models/yue2/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace h3::yue2 {

class YuE2MotModel {
 public:
  YuE2MotModel() = default;
  ~YuE2MotModel();
  YuE2MotModel(const YuE2MotModel&) = delete;
  YuE2MotModel& operator=(const YuE2MotModel&) = delete;

  void load(const std::filesystem::path& model_dir, int max_seq = kContext, cudaStream_t stream = nullptr);
  void release();
  void release_workspace();

  bool loaded() const noexcept { return loaded_; }
  const YuE2Config& config() const noexcept { return cfg_; }
  int max_seq() const noexcept { return max_seq_; }
  std::size_t weights_bytes() const noexcept { return weights_arena_.capacity(); }

  // Autoregressive generation primitives (supports lazy Slot 1 allocation when CFG != 1.0)
  void reset_kv(int slot);
  void ensure_kv_slots(int slots_needed, cudaStream_t stream = nullptr);
  void prefill_ar_logits(int slot, std::span<const std::int32_t> prompt_ids,
                         std::vector<float>& out_logits_f32, cudaStream_t stream = nullptr);
  void step_ar_logits(int slot, std::int32_t token_id,
                      std::vector<float>& out_logits_f32, cudaStream_t stream = nullptr);
  void step_ar_logits_cfg(int slot_cond, int slot_uncond, std::int32_t token_id,
                          float cfg_scale, bool legacy_off,
                          std::vector<float>& out_combined_f32, cudaStream_t stream = nullptr);

  // Sample next token according to YuE2 distribution rules (pure CPU deterministic on exact logits).
  static std::int32_t sample_token(std::span<float> logits_f32, const SamplingConfig& cfg,
                                   std::span<const std::int32_t> history, int step, bool is_abc,
                                   bool legacy_off, std::uint64_t& rng_state);

  // CachedNAR flow matching primitives (reuses Slot 0 KV storage for invariant AR prefix)
  void nar_prefill_ar(std::span<const std::int32_t> ar_tokens, int nar_len, cudaStream_t stream = nullptr);
  void nar_velocity_f32(std::span<const float> state_f32, float raw_t,
                        std::vector<float>& out_vel_f32, cudaStream_t stream = nullptr);
  std::vector<float> nar_solve_chunk(std::span<const std::int32_t> ar_tokens,
                                     std::span<const float> init_noise_f32,
                                     int steps, cudaStream_t stream = nullptr);

 private:
  struct LayerWeights {
    // AR path
    const __nv_bfloat16* input_norm = nullptr;
    const __nv_bfloat16* qkv = nullptr;       // [(q_heads + 2*kv_heads)*D, H]
    const __nv_bfloat16* q_norm = nullptr;    // [D]
    const __nv_bfloat16* k_norm = nullptr;    // [D]
    const __nv_bfloat16* o_proj = nullptr;    // [H, Q*D]
    const __nv_bfloat16* post_norm = nullptr; // [H]
    const __nv_bfloat16* gate_up = nullptr;   // [2*I, H]
    const __nv_bfloat16* down_proj = nullptr; // [H, I]

    // NAR path
    const __nv_bfloat16* nar_input_norm = nullptr;
    const __nv_bfloat16* nar_qkv = nullptr;       // [(q_heads + 2*kv_heads)*D, H]
    const __nv_bfloat16* nar_q_norm = nullptr;    // [D]
    const __nv_bfloat16* nar_k_norm = nullptr;    // [D]
    const __nv_bfloat16* nar_o_proj = nullptr;    // [H, Q*D]
    const __nv_bfloat16* nar_pre_mlp_norm = nullptr;
    const __nv_bfloat16* nar_gate_up = nullptr;   // [2*I, H]
    const __nv_bfloat16* nar_down_proj = nullptr; // [H, I]
  };

  void ensure_prefill_scratch(int rows);
  void run_ar_prefill_internal(std::span<const std::int32_t> token_ids, int kv_stride,
                               std::vector<__nv_bfloat16*>* opt_k, std::vector<__nv_bfloat16*>* opt_v,
                               __nv_bfloat16* d_final_row_out, cudaStream_t stream);
  void run_nar_velocity_bf16(const __nv_bfloat16* d_state_bf16, int t_lat, float raw_t,
                             __nv_bfloat16* d_vel_bf16, cudaStream_t stream);

  YuE2Config cfg_;
  bool loaded_ = false;
  int max_seq_ = kContext;

  Arena weights_arena_;
  Arena kv0_arena_;
  Arena kv1_arena_;
  Arena decode_arena_;
  Arena prefill_arena_;

  const __nv_bfloat16* embed_tokens_ = nullptr;
  const __nv_bfloat16* lm_head_ = nullptr;
  const __nv_bfloat16* final_norm_ = nullptr;
  const __nv_bfloat16* vae2llm_w_ = nullptr;
  const __nv_bfloat16* vae2llm_b_ = nullptr;
  const __nv_bfloat16* llm2vae_w_ = nullptr;
  const __nv_bfloat16* llm2vae_b_ = nullptr;
  const __nv_bfloat16* time_mlp0_w_ = nullptr;
  const __nv_bfloat16* time_mlp0_b_ = nullptr;
  const __nv_bfloat16* time_mlp2_w_ = nullptr;
  const __nv_bfloat16* time_mlp2_b_ = nullptr;
  const __nv_bfloat16* latent_pos_emb_ = nullptr;
  std::vector<LayerWeights> layers_;

  // Decode & KV state
  int slot_pos_[2]{0, 0};
  std::vector<__nv_bfloat16*> k_cache_[2];
  std::vector<__nv_bfloat16*> v_cache_[2];
  float2* rope_table_ = nullptr;

  __nv_bfloat16* dec_h_ = nullptr;
  __nv_bfloat16* dec_normed_ = nullptr;
  __nv_bfloat16* dec_qkv_ = nullptr;
  __nv_bfloat16* dec_q_ = nullptr;
  __nv_bfloat16* dec_attn_ = nullptr;
  __nv_bfloat16* dec_proj_ = nullptr;
  __nv_bfloat16* dec_gate_up_ = nullptr;
  __nv_bfloat16* dec_mlp_ = nullptr;
  __nv_bfloat16* dec_time_sin_ = nullptr;
  __nv_bfloat16* dec_time_hid_ = nullptr;
  __nv_bfloat16* dec_time_emb_ = nullptr;
  float* dec_partial_ml_ = nullptr;
  float* dec_partial_o_ = nullptr;
  float* dec_logits0_ = nullptr;
  float* dec_logits1_ = nullptr;
  std::int32_t* dec_ids_ = nullptr;
  void* blas_ws_ = nullptr;

  // Dynamic prefill / NAR scratch
  int pf_cap_ = 0;
  std::int32_t* pf_ids_ = nullptr;
  __nv_bfloat16* pf_x_nar_ = nullptr;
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
  __nv_bfloat16* pf_ode_state_ = nullptr;
  __nv_bfloat16* pf_ode_mid_ = nullptr;
  __nv_bfloat16* pf_ode_vel_ = nullptr;
  float* pf_f32_ = nullptr;
  void* pf_blas_ws_ = nullptr;

  // CachedNAR state
  int nar_ar_len_ = 0;
  int nar_t_lat_ = 0;
  int nar_total_len_ = 0;

  static constexpr std::size_t k_blas_ws_bytes = 32ull * 1024ull * 1024ull;
};

}  // namespace h3::yue2
