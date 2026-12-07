#pragma once

#include "core/arena.h"
#include "kernels/linear/linear.h"
#include "models/music3/config.h"
#include "models/text/tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <vector>

namespace h3::music3 {

struct Music3ArResult {
  int num_frames = 0;
  __nv_bfloat16* d_frame_hiddens = nullptr;  // owned inside ArModel's output arena: [num_frames, 8 * 4096]
  std::vector<std::int32_t> codes_flat;      // [num_frames * 8] semantic/residual codes
  double tokenize_ms = 0.0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
};

class Music3ArModel {
 public:
  Music3ArModel() = default;
  ~Music3ArModel();
  Music3ArModel(const Music3ArModel&) = delete;
  Music3ArModel& operator=(const Music3ArModel&) = delete;

  void load(const std::filesystem::path& checkpoint, int max_seq = 6144, cudaStream_t stream = nullptr);
  void release();

  bool loaded() const noexcept { return loaded_; }
  int max_seq() const noexcept { return max_seq_; }
  std::size_t weights_bytes() const noexcept { return weights_arena_.capacity(); }
  const h3::text_encoder::Tokenizer& tokenizer() const noexcept { return tokenizer_; }

  std::vector<std::int32_t> tokenize_prompt(std::string_view caption, std::string_view lyrics) const;

  // Main autoregressive generation entrypoint (matches ComfyUI/Diffusers 25 Hz AR + 7 RVQ steps).
  // Output d_frame_hiddens lives until the next generate() or release().
  Music3ArResult generate(std::string_view caption, std::string_view lyrics,
                          double max_duration_seconds, std::uint64_t seed,
                          float cfg_scale = kDefaultArCfgScale, int top_k = kDefaultArTopK,
                          cudaStream_t stream = nullptr);

  // Parity inspection hooks (B=2 cond/uncond KV slots 0 and 1):
  void parity_prefill(std::span<const std::int32_t> cond_ids, std::span<const std::int32_t> uncond_ids,
                      std::vector<float>& out_last_hidden_f32, std::vector<float>& out_c0_logits_f32,
                      cudaStream_t stream = nullptr);
  void parity_depth_fixed(std::span<const std::int32_t> fixed_codes_8,
                          std::vector<float>& out_step1_logits_f32,
                          std::vector<float>& out_depth_parts_f32, cudaStream_t stream = nullptr);
  void parity_step_fixed(std::span<const std::int32_t> fixed_codes_8,
                         std::vector<float>& out_hidden_f32,
                         std::vector<float>& out_c0_logits_f32, cudaStream_t stream = nullptr);

 private:
  struct GlobalLayer {
    const __nv_bfloat16* input_norm = nullptr;
    h3::linear::Weight qkv;      // [6144, 4096]
    const __nv_bfloat16* q_norm = nullptr;
    const __nv_bfloat16* k_norm = nullptr;
    h3::linear::Weight o_proj;   // [4096, 4096]
    const __nv_bfloat16* post_norm = nullptr;
    h3::linear::Weight gate_up;  // [24576, 4096]
    h3::linear::Weight down;     // [4096, 12288]
  };

  struct DepthLayer {
    const __nv_bfloat16* input_norm = nullptr;
    h3::linear::Weight qkv;      // [12288, 4096]
    h3::linear::Weight o_proj;   // [4096, 4096]
    const __nv_bfloat16* post_norm = nullptr;
    h3::linear::Weight gate_up;  // [12288, 4096]
    h3::linear::Weight down;     // [4096, 6144]
  };

  void allocate_runtime_buffers(cudaStream_t stream);
  void ensure_prefill_scratch(int seq_len);
  void run_global_prefill(std::span<const std::int32_t> cond_ids,
                          std::span<const std::int32_t> uncond_ids, cudaStream_t stream);
  void run_global_step(const __nv_bfloat16* d_input_b2_h, cudaStream_t stream);
  void run_depth_step(int seq_len, const __nv_bfloat16* d_seq_b2_t_h, __nv_bfloat16* d_out_b2_h,
                      cudaStream_t stream);
  void compute_c0_logits_host(cudaStream_t stream);

  bool loaded_ = false;
  bool pruned_embedding_ = true;
  bool pruned_lm_head_ = true;
  int vocab_full_ = kArVocabFull;
  int max_seq_ = 6144;
  int kv_pos_ = 0;

  h3::text_encoder::Tokenizer tokenizer_;
  Arena weights_arena_;
  Arena kv_arena_;
  Arena work_arena_;
  Arena prefill_arena_;
  Arena frames_arena_;

  const __nv_bfloat16* embed_prefill_ = nullptr;  // [151675 or full, 4096]
  const __nv_bfloat16* embed_audio_ = nullptr;    // [16384, 4096] (or nullptr when unpruned)
  const __nv_bfloat16* lm_head_ = nullptr;        // [16385 or full, 4096]
  const __nv_bfloat16* final_norm_ = nullptr;     // [4096]
  const __nv_bfloat16* audio_extra_emb_ = nullptr;// [7168, 4096]

  std::vector<GlobalLayer> global_layers_;

  const __nv_bfloat16* depth_proj_ = nullptr;     // [4096, 4096]
  const __nv_bfloat16* depth_pos_emb_ = nullptr;  // [16, 4096]
  const __nv_bfloat16* depth_norm_ = nullptr;     // [4096]
  std::vector<const __nv_bfloat16*> depth_heads_; // 7 x [1024, 4096]
  std::vector<DepthLayer> depth_layers_;

  // KV caches [slot 0/1][layer 0..35] -> [kv_heads=8, max_seq, 128]
  std::vector<__nv_bfloat16*> k_cache_[2];
  std::vector<__nv_bfloat16*> v_cache_[2];
  float2* rope_table_ = nullptr;

  // Step & depth decode scratch (inside work_arena_)
  __nv_bfloat16* dec_h_ = nullptr;         // [2, 4096]
  __nv_bfloat16* dec_normed_ = nullptr;    // [2, 4096]
  __nv_bfloat16* dec_qkv_ = nullptr;       // [2, 6144]
  __nv_bfloat16* dec_q_ = nullptr;         // [2, 4096]
  __nv_bfloat16* dec_attn_ = nullptr;      // [2, 4096]
  __nv_bfloat16* dec_proj_ = nullptr;      // [2, 4096]
  __nv_bfloat16* dec_mlp_ = nullptr;       // [2, 12288]
  void* dec_coded_ = nullptr;              // max(coded(2, 4096), coded(2, 12288))
  float* dec_partial_ml_ = nullptr;
  float* dec_partial_o_ = nullptr;
  float* dec_logits0_ = nullptr;
  float* dec_logits1_ = nullptr;
  std::int32_t* dec_codes_7_ = nullptr;    // [7]

  // Depth scratch (seq <= 16, batch = 2 -> max 32 rows)
  __nv_bfloat16* dep_seq_ = nullptr;       // [2 * 16, 4096]
  __nv_bfloat16* dep_h_ = nullptr;         // [2 * 16, 4096]
  __nv_bfloat16* dep_normed_ = nullptr;    // [2 * 16, 4096]
  __nv_bfloat16* dep_qkv_ = nullptr;       // [2 * 16, 12288]
  __nv_bfloat16* dep_attn_ = nullptr;      // [2 * 16, 4096]
  __nv_bfloat16* dep_proj_ = nullptr;      // [2 * 16, 4096]
  __nv_bfloat16* dep_mlp_ = nullptr;       // [2 * 16, 6144]
  void* dep_coded_ = nullptr;              // coded(32, 6144)
  float* dep_logits0_ = nullptr;           // [1024]
  float* dep_logits1_ = nullptr;           // [1024]
  __nv_bfloat16* frame_acc_ = nullptr;     // [8 * 4096] staging row
  std::byte* blas_ws_ = nullptr;

  // Prefill dynamic scratch (inside prefill_arena_)
  int pf_cap_ = 0;
  std::int32_t* pf_ids_ = nullptr;
  __nv_bfloat16* pf_h_ = nullptr;
  __nv_bfloat16* pf_normed_ = nullptr;
  __nv_bfloat16* pf_qkv_ = nullptr;
  __nv_bfloat16* pf_q_ = nullptr;
  __nv_bfloat16* pf_attn_ = nullptr;
  __nv_bfloat16* pf_proj_ = nullptr;
  __nv_bfloat16* pf_mlp_ = nullptr;
  void* pf_coded_ = nullptr;
  std::byte* pf_blas_ws_ = nullptr;

  std::vector<float> host_c0_logits_c_;
  std::vector<float> host_c0_logits_u_;
};

}  // namespace h3::music3
