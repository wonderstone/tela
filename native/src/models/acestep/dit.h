#pragma once

#include "core/arena.h"
#include "models/acestep/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace h3::acestep {

enum class DiffusionSampler : std::uint8_t {
  ode_euler,
  ode_heun,
  sde,
};

struct DiTGenerateParams {
  int duration_frames = 750;       // 25 Hz latent frames (seconds * 25)
  int infer_steps = 8;             // 8 for turbo, ~30-60 for base
  float shift = 3.0f;              // 1.0 / 2.0 / 3.0
  float guidance_scale = 1.0f;     // >1.0 enables APG CFG on non-turbo models
  float cfg_interval_start = 0.0f;
  float cfg_interval_end = 1.0f;
  float apg_eta = 0.0f;
  float apg_norm_threshold = 2.5f;
  float apg_momentum = -0.75f;
  float audio_cover_strength = 1.0f;
  float cover_noise_strength = 0.0f;
  float repaint_injection_ratio = 0.5f;
  int repaint_crossfade_frames = 10;
  std::vector<float> custom_timesteps;
  DiffusionSampler sampler = DiffusionSampler::ode_euler;
  std::uint64_t seed = 42;
};

class AceStepDiTModel {
 public:
  AceStepDiTModel() = default;
  ~AceStepDiTModel();
  AceStepDiTModel(const AceStepDiTModel&) = delete;
  AceStepDiTModel& operator=(const AceStepDiTModel&) = delete;

  void load(const std::filesystem::path& checkpoint_dir, cudaStream_t stream = nullptr);
  void release();

  bool loaded() const noexcept { return loaded_; }
  const AceStepDiTConfig& config() const noexcept { return cfg_; }
  std::size_t weights_bytes() const noexcept { return weights_arena_.capacity(); }
  const __nv_bfloat16* silence_latent() const noexcept { return silence_latent_; }  // [15000, 64]

  // ResidualFSQ decode + 5Hz->25Hz detokenizer. Writes [min(n_codes*5, target_frames), 64] padded by silence_latent.
  void detokenize_codes(std::span<const std::int32_t> audio_codes, int target_frames,
                        __nv_bfloat16* d_out_25hz_64, cudaStream_t stream);

  // Audio tokenizer: [T_frames, 64] -> quantized [T_5hz] codes (and optional [T_5hz, 2048] embeddings).
  void tokenize_audio(const __nv_bfloat16* d_latents_25hz_64, int T_frames,
                      std::vector<std::int32_t>* out_codes, __nv_bfloat16* d_quantized_5hz_out,
                      cudaStream_t stream);

  // Encode conditioning streams and pack [lyric, timbre, text] -> d_enc_out ([L_enc, 2048]).
  // refer_packed: optional [N_ref, 750, 64] bf16; if nullptr/0, uses silence_latent[:750].
  void encode_condition(const __nv_bfloat16* d_text_hidden_1024, int L_text,
                        const __nv_bfloat16* d_lyric_embed_1024, int L_lyric,
                        const __nv_bfloat16* d_refer_packed_64, int N_ref, int refer_frames,
                        __nv_bfloat16* d_enc_out_2048, int* out_L_enc, cudaStream_t stream);

  // Prepare cached cross-attention K/V for one condition sequence (cond_slot=0, optional uncond=1).
  void prepare_cross_kv(int slot, const __nv_bfloat16* d_enc_hidden_2048, int L_enc, cudaStream_t stream);
  void prepare_null_cross_kv(int slot, cudaStream_t stream);

  // Single DiT step forward using prepared cross-KV slot(s).
  // If batch==2, slot_0 runs on b=0 and slot_1 runs on b=1.
  void forward_decoder_step(const __nv_bfloat16* d_xt_64, const __nv_bfloat16* d_ctx_128, int T, int batch,
                            int cross_slot_0, int cross_slot_1, float t_curr, float t_r,
                            __nv_bfloat16* d_vt_out_64, cudaStream_t stream);

  // Full diffusion generation loop. Returns [T, 64] bf16 latents on device.
  // d_clean_src_64 / d_repaint_mask (uint8 [T], 1=generate, 0=keep) may be nullptr when not repainting.
  // d_init_noise_f32 may be nullptr (generated deterministically from params.seed).
  void generate_latents(const __nv_bfloat16* d_enc_cond_2048, int L_enc_cond,
                        const __nv_bfloat16* d_ctx_cond_128,
                        const __nv_bfloat16* d_enc_noncover_2048, int L_enc_noncover,
                        const __nv_bfloat16* d_ctx_noncover_128,
                        const __nv_bfloat16* d_clean_src_64,
                        const std::uint8_t* d_repaint_mask,
                        const float* d_init_noise_f32,
                        const DiTGenerateParams& params,
                        __nv_bfloat16* d_out_latents_64,
                        cudaStream_t stream);

  // Convenience buffer allocation helper on device (callers can allocate exact output buffers cleanly).
  void reserve_work(std::size_t bytes);

 private:
  struct EncoderLayerWeights {
    const __nv_bfloat16* input_norm = nullptr;
    const __nv_bfloat16* q_proj = nullptr;
    const __nv_bfloat16* k_proj = nullptr;
    const __nv_bfloat16* v_proj = nullptr;
    const __nv_bfloat16* q_norm = nullptr;
    const __nv_bfloat16* k_norm = nullptr;
    const __nv_bfloat16* o_proj = nullptr;
    const __nv_bfloat16* post_norm = nullptr;
    const __nv_bfloat16* gate_up = nullptr;
    const __nv_bfloat16* down_proj = nullptr;
  };

  struct DiTLayerWeights {
    const __nv_bfloat16* scale_shift_table = nullptr;  // [6, D]
    const __nv_bfloat16* self_norm = nullptr;
    const __nv_bfloat16* self_q = nullptr;
    const __nv_bfloat16* self_k = nullptr;
    const __nv_bfloat16* self_v = nullptr;
    const __nv_bfloat16* self_q_norm = nullptr;
    const __nv_bfloat16* self_k_norm = nullptr;
    const __nv_bfloat16* self_o = nullptr;
    const __nv_bfloat16* cross_norm = nullptr;
    const __nv_bfloat16* cross_q = nullptr;
    const __nv_bfloat16* cross_k = nullptr;
    const __nv_bfloat16* cross_v = nullptr;
    const __nv_bfloat16* cross_q_norm = nullptr;
    const __nv_bfloat16* cross_k_norm = nullptr;
    const __nv_bfloat16* cross_o = nullptr;
    const __nv_bfloat16* mlp_norm = nullptr;
    const __nv_bfloat16* mlp_gate_up = nullptr;
    const __nv_bfloat16* mlp_down = nullptr;
  };

  struct TimeEmbedWeights {
    const __nv_bfloat16* l1_w = nullptr;
    const __nv_bfloat16* l1_b = nullptr;
    const __nv_bfloat16* l2_w = nullptr;
    const __nv_bfloat16* l2_b = nullptr;
    const __nv_bfloat16* proj_w = nullptr;
    const __nv_bfloat16* proj_b = nullptr;
  };

  struct CrossKvCache {
    int len = 0;
    Arena arena;
    std::vector<__nv_bfloat16*> k;  // [L] -> [len, kv_heads*D_head]
    std::vector<__nv_bfloat16*> v;  // [L] -> [len, kv_heads*D_head]
  };

  void linear(const __nv_bfloat16* w, const __nv_bfloat16* bias, const __nv_bfloat16* x,
              __nv_bfloat16* y, int m, int n, int k, void* ws, std::size_t ws_bytes, cudaStream_t stream);

  void run_encoder_stack(const std::vector<EncoderLayerWeights>& layers, const __nv_bfloat16* final_norm,
                         __nv_bfloat16* h, int batch, int seq_len, bool short_batched, cudaStream_t stream);

  void compute_time_embed(const TimeEmbedWeights& te, float t_scalar, __nv_bfloat16* temb_out,
                          __nv_bfloat16* proj_out, __nv_bfloat16* scratch_256_plus_2d, void* ws,
                          std::size_t ws_bytes, cudaStream_t stream);

  void ensure_enc_work(int total_rows);
  void ensure_dec_work(int batch, int T_pad);

  AceStepDiTConfig cfg_;
  bool loaded_ = false;

  Arena weights_arena_;
  Arena rope_arena_;
  Arena enc_work_arena_;
  Arena dec_work_arena_;
  Arena gen_work_arena_;

  const __nv_bfloat16* silence_latent_ = nullptr;      // [15000, 64]
  const __nv_bfloat16* null_condition_emb_ = nullptr;  // [2048]

  // Encoder condition weights
  const __nv_bfloat16* text_proj_w_ = nullptr;
  const __nv_bfloat16* lyric_embed_w_ = nullptr;
  const __nv_bfloat16* lyric_embed_b_ = nullptr;
  const __nv_bfloat16* lyric_norm_ = nullptr;
  std::vector<EncoderLayerWeights> lyric_layers_;

  const __nv_bfloat16* timbre_special_ = nullptr;
  const __nv_bfloat16* timbre_embed_w_ = nullptr;
  const __nv_bfloat16* timbre_embed_b_ = nullptr;
  const __nv_bfloat16* timbre_norm_ = nullptr;
  std::vector<EncoderLayerWeights> timbre_layers_;

  // Tokenizer / Quantizer / Detokenizer weights
  const __nv_bfloat16* acoustic_proj_w_ = nullptr;
  const __nv_bfloat16* acoustic_proj_b_ = nullptr;
  const __nv_bfloat16* pooler_special_ = nullptr;
  const __nv_bfloat16* pooler_embed_w_ = nullptr;
  const __nv_bfloat16* pooler_embed_b_ = nullptr;
  const __nv_bfloat16* pooler_norm_ = nullptr;
  std::vector<EncoderLayerWeights> pooler_layers_;

  const __nv_bfloat16* quant_in_w_ = nullptr;
  const __nv_bfloat16* quant_in_b_ = nullptr;
  const __nv_bfloat16* quant_out_w_ = nullptr;
  const __nv_bfloat16* quant_out_b_ = nullptr;

  const __nv_bfloat16* detok_special_ = nullptr;
  const __nv_bfloat16* detok_embed_w_ = nullptr;
  const __nv_bfloat16* detok_embed_b_ = nullptr;
  const __nv_bfloat16* detok_norm_ = nullptr;
  std::vector<EncoderLayerWeights> detok_layers_;
  const __nv_bfloat16* detok_proj_out_w_ = nullptr;
  const __nv_bfloat16* detok_proj_out_b_ = nullptr;

  // Decoder DiT weights
  const __nv_bfloat16* dec_proj_in_w_ = nullptr;   // [D, 384]
  const __nv_bfloat16* dec_proj_in_b_ = nullptr;   // [D]
  const __nv_bfloat16* dec_cond_embed_w_ = nullptr;
  const __nv_bfloat16* dec_cond_embed_b_ = nullptr;
  TimeEmbedWeights dec_time_embed_;
  TimeEmbedWeights dec_time_embed_r_;
  const __nv_bfloat16* dec_scale_shift_table_ = nullptr;  // [2, D]
  const __nv_bfloat16* dec_norm_out_ = nullptr;           // [D]
  const __nv_bfloat16* dec_proj_out_w_ = nullptr;         // [128, D]
  const __nv_bfloat16* dec_proj_out_b_ = nullptr;         // [128]
  std::vector<DiTLayerWeights> dec_layers_;

  float2* rope_table_ = nullptr;
  int max_rope_seq_ = 8192;

  CrossKvCache cross_slots_[4];
  std::size_t enc_work_cap_ = 0;
  std::size_t dec_work_cap_ = 0;
};

}  // namespace h3::acestep
