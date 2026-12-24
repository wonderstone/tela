// SoulX-Singer flow-matching mel decoder (model-svc.pt cfm_decoder, Amphion FlowMatchingTransformer + DiffLlama),
// exact FP32 (no TF32) on CUDA: cond_emb Linear(512, 1024) over the content + F0 features, cond_mlp / mel_mlp /
// mel_out_mlp (Linear(4096) + SiLU + Linear), sinusoidal t (no 1000x scale) through diff_step_mlp, 22 bidirectional
// Llama layers (16 heads of 64, RoPE theta 1e4 from position 0, SwiGLU 4096) whose RMSNorms are adaptive (weight =
// Linear(t embedding), eps 1e-6), and reverse_diffusion: Euler midpoint-time steps t = (i + 0.5) / n from noise,
// prompt mel prepended, CFG against the prompt-free all-zero condition with std rescale 0.75.
#pragma once

#include "h3/soulxsinger_storage.h"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::soulxsinger {

// dit/config.json, written by tools/convert_soulxsinger_weights.py from config.yaml model.flow_matching.
struct DitConfig {
  int mel = 128;
  int hidden = 1024;
  int layers = 22;
  int heads = 16;
  int ffn = 4096;    // LlamaConfig intermediate_size = 4 hidden; also the width of every two-layer MLP
  int cond = 512;    // cond_emb input: Whisper content + F0 embedding width
  float rope_theta = 10000.0f;
  float eps = 1e-6f;
  float rescale = 0.75f;  // reverse_diffusion rescale_cfg
};

class Dit {
 public:
  static constexpr int k_max_rows = 8192;

  Dit();
  ~Dit();
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;
  Dit(Dit&&) noexcept;
  Dit& operator=(Dit&&) noexcept;

  // A dit directory (weights.safetensors + config.json) or the weights file next to its config.json. bf16 storage keeps
  // the layer, MLP and adaptive-norm weights as BF16 (cond_emb and biases stay FP32).
  void load(const std::filesystem::path& path, Storage storage = Storage::f32);
  void release();

  bool loaded() const noexcept;
  Storage storage() const noexcept;
  const DitConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // cond_emb: features [rows, cond] -> [rows, hidden].
  std::vector<float> embed(std::span<const float> features);

  // diff_estimator(x, t, cond, all-ones mask): x [rows, mel], cond [rows, hidden] (a cond_emb output; empty is the
  // all-zero CFG condition) -> flow [rows, mel].
  std::vector<float> estimate(std::span<const float> x, float t, std::span<const float> cond);

  // reverse_diffusion(cond_emb(features), prompt, n_timesteps = steps, cfg): prompt [P, mel], features [P + G, cond],
  // noise [G, mel] (the x0 ~ N(0, 1) draw) -> mel [G, mel].
  std::vector<float> sample(std::span<const float> prompt, std::span<const float> features,
                            std::span<const float> noise, int steps, float cfg);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::soulxsinger
