#pragma once

#include "core/arena.h"
#include "core/heap.h"
#include "kernels/linear/linear.h"
#include "models/longcat/longcat_lora.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace h3::longcat {

struct Config {
  int in_channels = 16;
  int out_channels = 16;
  int hidden_size = 4096;
  int depth = 48;
  int num_heads = 32;
  int head_dim = 128;
  int mlp_hidden = 11008;
  int caption_channels = 4096;
  int model_max_length = 512;
  int adaln_tembed_dim = 512;
  int frequency_embedding_size = 256;
  int audio_out_dim = 768;
  int audio_context_tokens = 32;
  int vae_scale_temporal = 4;
  float eps = 1e-6f;
  float flow_shift = 7.0f;
  int num_train_timesteps = 1000;
};

struct BlockWeights {
  // Modulations (INT8 ConvRot-256, in=512 is 2*256)
  linear::Weight adaln_mod{};        // [24576, 512] + bias
  linear::Weight audio_adaln_mod{};  // [12288, 512] + bias

  // Self-attention
  linear::Weight attn_qkv{};         // [12288, 4096] + bias
  __nv_bfloat16* attn_q_norm = nullptr;  // [128]
  __nv_bfloat16* attn_k_norm = nullptr;  // [128]
  linear::Weight attn_proj{};        // [4096, 4096] + bias

  // Text cross-attention
  __nv_bfloat16* pre_crs_norm_w = nullptr;  // [4096]
  __nv_bfloat16* pre_crs_norm_b = nullptr;  // [4096]
  linear::Weight cross_q{};          // [4096, 4096] + bias
  linear::Weight cross_kv{};         // [8192, 4096] + bias
  __nv_bfloat16* cross_q_norm = nullptr;  // [128]
  __nv_bfloat16* cross_k_norm = nullptr;  // [128]
  linear::Weight cross_proj{};       // [4096, 4096] + bias

  // Audio cross-attention
  __nv_bfloat16* pre_vid_norm_w = nullptr;  // [4096]
  __nv_bfloat16* pre_vid_norm_b = nullptr;  // [4096]
  linear::Weight audio_q{};          // [4096, 4096] + bias
  linear::Weight audio_kv{};         // [8192, 768] + bias
  __nv_bfloat16* audio_q_norm = nullptr;  // [128]
  __nv_bfloat16* audio_k_norm = nullptr;  // [128]
  linear::Weight audio_proj{};       // [4096, 4096] + bias

  // FFN SwiGLU: either fused gate_up [22016, 4096] (when LoRA folded or absent) or separate w1, w3 [11008, 4096]
  bool ffn_fused = true;
  linear::Weight ffn_gate_up{};      // [22016, 4096]
  linear::Weight ffn_w1{};           // [11008, 4096]
  linear::Weight ffn_w3{};           // [11008, 4096]
  linear::Weight ffn_w2{};           // [4096, 11008]
};

struct ProfileStats {
  double self_attn_ms = 0.0;
  double text_cross_ms = 0.0;
  double audio_cross_ms = 0.0;
  double ffn_ms = 0.0;
  double other_ms = 0.0;
  double total_dit_ms = 0.0;
  double vram_used_mb = 0.0;
};

struct LoadOptions {
  // Optional LoRA folded directly into ConvRot-256 INT8 weights at load time (zero runtime LoRA VRAM/overhead).
  std::filesystem::path fold_lora_path;
  float fold_lora_scale = 1.0f;
  // Keep w1 and w3 separate if we plan to attach runtime LoRAs to ffn.w1 / ffn.w3.
  bool fuse_ffn = true;
};

enum class AttnMode : std::uint8_t {
  bf16,
  int8_f16,
  int8,
};

struct SampleRequest {
  int T_lat = 24;              // 24 for 93f, 20 for 77f
  int H_lat = 60;              // 480 / 8
  int W_lat = 104;             // 832 / 8
  int num_cond_latents = 1;    // 1 for ai2v, 4 for 13-frame avc
  int num_ref_latents = 0;     // 0 for ai2v, 1 for avc with ref image
  int ref_img_index = -1;      // frame_index for RoPE when num_ref_latents > 0
  int steps = 8;               // 8 for 1.5 distill, 4 for 1.6 mix
  bool use_distill = true;
  bool is_v16 = false;
  float shift = 7.0f;
  AttnMode attn_mode = AttnMode::int8_f16;
  // Runtime LoRA scheduling (optional; nullptr = none):
  // For 1.5 runtime A/B: lora_a = dmd_lora, mix_steps = steps
  // For 1.6 dual LoRA: lora_a = loraA (DMD) for step < mix_steps, lora_b = loraB (OPSD) for step >= mix_steps (or mixed)
  const LoRAWeightSet* lora_a = nullptr;
  const LoRAWeightSet* lora_b = nullptr;
  int mix_steps = 4;
  float mix_alpha = 1.0f;
  bool profile = false;
};

// Pure-CPU 3D interleaved axial RoPE cos/sin table [T_lat * N_h * N_w, 64] float2.
std::vector<float2> build_rope_3d_cos_sin(int T_lat, int N_h, int N_w, int head_dim = 128,
                                          int frame_index = -1, int num_ref_latents = 0);

// Pure-CPU sinusoidal timestep embedding (dim=256, max_period=10000, cos then sin).
std::vector<float> timestep_embedding_cpu(float t, int dim = 256, float max_period = 10000.f);

// Pure-CPU FlowMatch Euler sigma schedule matching LongCat-Avatar 1.5 / 1.6.
// Returns `steps + 1` shifted sigmas ending with 0.0f.
std::vector<float> build_sigmas(int steps, bool use_distill, bool is_v16, float shift = 7.0f,
                                int num_train_timesteps = 1000);

struct LongCatDiT {
  Config cfg;
  Heap weights_heap;
  BumpArena scratch_arena;

  // Non-block weights (BF16 / INT8)
  linear::Weight x_embedder{};      // BF16 [4096, 64] + bias
  linear::Weight t_mlp0{};          // BF16 [512, 256] + bias
  linear::Weight t_mlp2{};          // BF16 [512, 512] + bias
  linear::Weight y_proj0{};         // INT8 [4096, 4096] + bias
  linear::Weight y_proj2{};         // INT8 [4096, 4096] + bias

  // AudioProjModel
  linear::Weight audio_proj1{};     // INT8 [512, 32000] + bias
  linear::Weight audio_proj1_vf{};  // INT8 [512, 51200] + bias
  linear::Weight audio_proj2{};     // INT8 [512, 512] + bias
  linear::Weight audio_proj3{};     // INT8 [24576, 512] + bias
  __nv_bfloat16* audio_norm_w = nullptr;  // [768]
  __nv_bfloat16* audio_norm_b = nullptr;  // [768]

  // Final layer
  linear::Weight final_adaln{};     // INT8 [8192, 512] + bias
  linear::Weight final_linear{};    // BF16 [64, 4096] + bias

  std::vector<BlockWeights> blocks;

  void* blas_ws = nullptr;
  std::size_t blas_ws_bytes = 32 * 1024 * 1024;
  bool loaded = false;

  void load(const std::filesystem::path& model_dir, const LoadOptions& opts, cudaStream_t stream);
  void unload();

  // Pre-project caption [512, 4096] BF16 -> [512, 4096] BF16 (applies zero-pad mask if text_mask != nullptr).
  void encode_caption(const __nv_bfloat16* raw_text, const std::int32_t* text_mask, __nv_bfloat16* out_text,
                      cudaStream_t stream);

  // Pre-project audio_embs [T_vid, 5, 5, 1280] BF16 -> [T_lat, 32, 768] BF16.
  void encode_audio(const __nv_bfloat16* audio_embs, int T_vid, int T_lat, __nv_bfloat16* out_audio,
                    cudaStream_t stream);

  // Run one DiT denoising step: latents [16, T_lat, H_lat, W_lat] FP32 -> v_pred [16, T_lat, H_lat, W_lat] FP32.
  void forward_step(const float* latents_f32, float timestep, const __nv_bfloat16* text_proj,
                    const __nv_bfloat16* audio_proj, const float2* rope_cos_sin,
                    const std::int32_t* attn_order, void* attn_ws,
                    const SampleRequest& req, int step_idx, float* v_pred_f32,
                    ProfileStats* prof, cudaStream_t stream);

  // Full sampling loop (in-place updates latents_f32 from noise+cond to denoised latents).
  ProfileStats sample(float* latents_f32, const __nv_bfloat16* raw_text, const std::int32_t* text_mask,
                      const __nv_bfloat16* audio_embs, int T_vid, const SampleRequest& req, cudaStream_t stream);
};

}  // namespace h3::longcat
