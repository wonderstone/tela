#pragma once

#include "models/ltx23/ltx23_config.h"
#include "models/ltx23/ltx23_lora.h"
#include "models/ltx23/ltx23_ops.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::ltx23 {

enum class DitPrecision : std::uint8_t {
  auto_detect = 0,
  fp8 = 1,
  bf16 = 2,
  int8_convrot = 3,
  gguf_native = 4,
};

struct DitForwardInput {
  const float* video_latents_f32 = nullptr;       // [V_tok, 128] host or already formatted? Always host here.
  const double* video_coords_start = nullptr;     // [3, V_tok] (t_sec, h_pix, w_pix)
  const double* video_coords_end = nullptr;       // [3, V_tok]
  const float* video_timesteps = nullptr;         // [V_tok] unscaled [0..1] (sigma * mask)
  int v_tokens = 0;

  const __nv_bfloat16* video_context_bf16 = nullptr;  // [C_v, 4096] host
  int v_context_len = 0;

  const float* audio_latents_f32 = nullptr;       // [A_tok, 128] host
  const double* audio_coords_start = nullptr;     // [A_tok] (t_sec)
  const double* audio_coords_end = nullptr;       // [A_tok]
  const float* audio_timesteps = nullptr;         // [A_tok] unscaled [0..1]
  int a_tokens = 0;

  const __nv_bfloat16* audio_context_bf16 = nullptr;  // [C_a, 2048] host
  int a_context_len = 0;

  // Optional guide attention mask attenuation (LTXVAddGuide strength < 1.0).
  int v_guide_start = 0;
  std::span<const float> v_guide_log_weights;

  bool run_a2v_cross_attn = true;                 // false disables A2V/V2A (ModalityGuidance baseline pass)
  std::span<const int> skip_stg_blocks;           // block indices to bypass self-attention (STG pass)
};

struct DitForwardOutput {
  std::vector<float> video_vel_f32;  // [V_tok, 128]
  std::vector<float> audio_vel_f32;  // [A_tok, 128]
};

// Joint Audio-Video DiT (48 blocks, dual-stream Video + Audio with bidirectional A2V/V2A cross-attention,
// adaptive GPU residency + 2-slot Pinned Ring streaming, and zero-reload runtime LoRA stack).
class AvDitModel {
 public:
  AvDitModel();
  ~AvDitModel();
  AvDitModel(const AvDitModel&) = delete;
  AvDitModel& operator=(const AvDitModel&) = delete;

  void load(const std::filesystem::path& dit_path, const Ltx23ModelConfig& cfg,
            DitPrecision precision = DitPrecision::auto_detect, std::size_t vram_budget_bytes = 0);

  bool is_loaded() const noexcept;
  void release() noexcept;

  int resident_block_count() const noexcept;
  int streamed_block_count() const noexcept;
  DitPrecision active_precision() const noexcept;
  std::size_t resident_vram_bytes() const noexcept;
  void validate_lora_stack(const LoraHostStack& loras) const;

  // Runs one full AV DiT denoising step with optional runtime LoRA stack.
  DitForwardOutput forward(const DitForwardInput& in, const LoraDeviceStack* loras = nullptr,
                           cudaStream_t stream = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::ltx23
