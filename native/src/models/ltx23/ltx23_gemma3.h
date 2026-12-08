#pragma once

#include "models/ltx23/ltx23_config.h"
#include "models/ltx23/ltx23_ops.cuh"
#include "models/ltx23/ltx23_tokenizer.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::ltx23 {

struct EncodedPrompt {
  std::vector<__nv_bfloat16> video_context_bf16;  // [seq_len, 4096]
  std::vector<__nv_bfloat16> audio_context_bf16;  // [seq_len, 2048]
  int seq_len = 0;
  int video_dim = 4096;
  int audio_dim = 2048;
  int valid_tokens = 0;
};

// Zero-Python Gemma-3 12B Text Encoder + DualLinearProjection + Video/Audio Embeddings1DConnectors.
// Keeps quantized Gemma-3 layer weights pinned in host RAM (streamed via 2-slot H2D Ring) and
// releases all transient GPU scratch once prompt embeddings are produced.
class Gemma3TextEncoder {
 public:
  Gemma3TextEncoder();
  ~Gemma3TextEncoder();
  Gemma3TextEncoder(const Gemma3TextEncoder&) = delete;
  Gemma3TextEncoder& operator=(const Gemma3TextEncoder&) = delete;

  // Loads Gemma-3 12B safetensors + DualLinearProjection/Connectors from LTX-2.3 checkpoint.
  // `tokenizer_model_path` is optional if `gemma_safetensors` already embeds `spiece_model`.
  void load(const std::filesystem::path& gemma_safetensors, const std::filesystem::path& ltx23_aux_safetensors,
            const std::filesystem::path& tokenizer_model_path, const Ltx23ModelConfig& cfg,
            std::size_t vram_budget_bytes = 0);

  bool is_loaded() const noexcept;
  void release_device() noexcept;
  void release_all() noexcept;

  // Encodes raw user prompt (auto-applies Gemma-3 LTX-2.3 chat template unless already formatted).
  EncodedPrompt encode(std::string_view prompt, bool apply_chat_template = true, cudaStream_t stream = nullptr);

  // Diagnostic sub-steps exposed for numerical parity verification against ComfyUI PyTorch.
  void debug_forward_hidden_and_proj(const std::vector<std::int32_t>& token_ids,
                                     const std::vector<std::int32_t>& attention_mask,
                                     std::vector<float>& out_proj_video, std::vector<float>& out_proj_audio,
                                     cudaStream_t stream = nullptr);

  const Gemma3Tokenizer& tokenizer() const;
  const Ltx23ModelConfig& config() const noexcept { return cfg_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  Ltx23ModelConfig cfg_{};
};

}  // namespace h3::ltx23
