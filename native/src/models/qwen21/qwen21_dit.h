#pragma once

#include "core/arena.h"
#include "kernels/linear/linear.h"
#include "models/qwen21/cap.h"
#include "models/qwen21/qwen21_lora.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <vector>

namespace h3::qwen21_dit {

struct Config {
  int in_channels = 64;
  int out_channels = 64;
  int num_layers = 32;
  int num_heads = 32;
  int head_dim = 128;
  int inner_dim = 4096;
  int mlp_hidden = 12288;
  float eps = 1e-6f;
  double rope_theta = 10000.0;
  int axes_dim[3] = {16, 56, 56};
};

struct Segment {
  int start = 0;
  int end = 0;
  bool is_text = false;
};

struct RefLatentView {
  const __nv_bfloat16* data = nullptr;  // [64, h, w] on GPU
  int h = 0;
  int w = 0;
};

struct SequencePlan {
  int prefix_len = 0;
  int target_len = 0;
  int total_len = 0;
  std::vector<Segment> prefix_segments;
  // Concatenated 3D RoPE cos/sin pairs: total_len * 64 float2 values.
  // First prefix_len * 64 entries are for prefix; last target_len * 64 entries are for target.
  std::vector<float2> rope_cos_sin;
  // Text slice bounds for interleaving refs: for each ref k in [0..num_refs-1],
  // text[bounds[k]..bounds[k+1]) precedes ref k; text[bounds[num_refs]..bounds[num_refs+1]) precedes target.
  std::vector<int> text_bounds;
};

// Pure-CPU sequence & 3D parity-centered RoPE planner (unit-tested against ComfyUI).
SequencePlan build_sequence_plan(int txt_len, const std::vector<std::pair<int, int>>& ref_hw,
                                 const std::vector<int>& image_slots, int target_h, int target_w,
                                 const Config& cfg = {});

// Pure-CPU sinusoidal timestep embedding (dim=256, time_factor=1000.0, cos then sin).
std::vector<float> timestep_embedding_cpu(float t, int dim = 256, float max_period = 10000.f,
                                          float time_factor = 1000.f);

// Pure-CPU FlowMatch Euler sigma schedule with resolution-dependent mu shift (base 0.5@256, max 0.9@8192).
// If shift_override > 0, uses that mu directly instead of resolution-dependent mu.
std::vector<float> make_sigmas(int steps, int latent_h, int latent_w, float shift_override = 0.f);

// Pure-CPU dynamic shift mu formula matching Qwen-Image-2.1.
float compute_dynamic_mu(int latent_h, int latent_w);

struct PrefixCache {
  int prefix_len = 0;
  int num_layers = 0;
  int num_heads = 0;
  int head_dim = 0;
  std::vector<__nv_bfloat16*> layer_kv;  // each [2, num_heads, prefix_len, head_dim]
  Arena storage;
};

struct BlockWeights {
  __nv_bfloat16* norm_q = nullptr;  // [128]
  __nv_bfloat16* norm_k = nullptr;  // [128]
  linear::Weight to_q{};
  linear::Weight to_k{};
  linear::Weight to_v{};
  linear::Weight to_out{};
  linear::Weight gate_up{};
  linear::Weight mlp_out{};
};

struct CapStats {
  double prefix_ms = 0, steps_ms = 0;
  int forwards = 0;
};

struct CapContext {
  std::span<const __nv_bfloat16> states;
  int rows = 0;
};

struct Qwen21DiT {
  Config cfg{};
  linear::Format block_format = linear::Format::bf16;

  // Non-block BF16 weights
  linear::Weight img_in{};        // [4096, 64]
  __nv_bfloat16* txt_norm = nullptr;  // [4096] ZeroCenteredRMSNorm
  linear::Weight txt_in_1{};      // [4096, 4096]
  linear::Weight txt_in_2{};      // [4096, 4096]
  linear::Weight time_lin1{};     // [4096, 256]
  linear::Weight time_lin2{};     // [4096, 4096]
  linear::Weight mod_linear{};    // [16384, 4096]
  linear::Weight norm_out_lin{};  // [4096, 4096]
  linear::Weight proj_out{};      // [64, 4096]

  std::vector<BlockWeights> blocks;
  Arena weight_arena;
  Arena scratch_arena;

  // Load either NoctQ_V4 INT8 ConvRot or turbo_bf16 BF16 safetensors.
  void load(const std::filesystem::path& path, cudaStream_t stream);
  void unload();
  bool loaded() const { return !blocks.empty(); }

  // Build step-independent t=0 Prefix KV Cache (text + 0..8 ordered refs) across all 32 blocks.
  void build_prefix_cache(const __nv_bfloat16* txt_context, int txt_len,
                          const std::vector<RefLatentView>& refs,
                          const std::vector<int>& image_slots,
                          int target_h, int target_w,
                          PrefixCache& out_cache, SequencePlan& out_plan,
                          cudaStream_t stream,
                          const LoraStack* lora = nullptr);

  // Run one denoising forward pass for target latent x_nchw [64, target_h, target_w] at timestep t in [0, 1],
  // attending to cached prefix K/V. Writes velocity prediction to out_nchw [64, target_h, target_w].
  void forward_target(const __nv_bfloat16* x_nchw, int target_h, int target_w, float timestep,
                      const PrefixCache& cache, const SequencePlan& plan,
                      __nv_bfloat16* out_nchw, cudaStream_t stream,
                      const LoraStack* lora = nullptr);

  // Host FP32 NCHW, with spatial mask and optional unified lambda map.
  CapStats sample_cap(std::span<float> anchor, std::span<const float> src, int h, int w,
                      std::span<const float> mask, std::span<const float> lambda, const cap::Options& opt,
                      CapContext source, CapContext target, CapContext empty, cudaStream_t stream);

  // Full FlowMatch Euler sampling loop (supports CFG when cfg_scale > 1.0 and uncond_context != nullptr).
  // `x_nchw` starts as initial standard normal noise [64, target_h, target_w] and is updated in-place to final latent.
  void sample_euler(__nv_bfloat16* x_nchw, int target_h, int target_w,
                    const __nv_bfloat16* cond_context, int cond_len,
                    const std::vector<RefLatentView>& cond_refs, const std::vector<int>& cond_slots,
                    const __nv_bfloat16* uncond_context, int uncond_len,
                    const std::vector<RefLatentView>& uncond_refs, const std::vector<int>& uncond_slots,
                    const std::vector<float>& sigmas, float cfg_scale,
                    cudaStream_t stream,
                    double* out_prefix_ms = nullptr,
                    double* out_steps_ms = nullptr,
                    const LoraStack* lora = nullptr);
};

}  // namespace h3::qwen21_dit
