#pragma once

#include "core/arena.h"
#include "core/config.h"
#include "core/heap.h"
#include "core/ring.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "kernels/norm/norm.h"
#include "layout/layout.h"
#include "lora/lora.h"
#include "lora/ref_branch.h"
#include "plan/plan.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::model {

enum class Sampler : std::uint8_t {
  lcm,
  euler,
  piflow,
};
inline constexpr std::pair<std::string_view, Sampler> sampler_names[] = {
    {"lcm", Sampler::lcm}, {"euler", Sampler::euler}, {"piflow", Sampler::piflow}};
int noise_count(Sampler sampler, int steps);

struct Request {
  layout::Layout layout;
  std::vector<__nv_bfloat16> text;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  float visual_aug = 0, audio_aug = 0;
  std::vector<float> video;
  int video_t = 0, video_h = 0, video_w = 0;
  std::vector<float> audio;
  int audio_t = 0;
  float audio_scale = 1;
  std::vector<float> noise_video, noise_audio;
  std::vector<float> clean_video, clean_audio;
  std::vector<float> mask_video, mask_audio;
  std::vector<std::vector<float>> step_noise_video, step_noise_audio;
  std::vector<float> sigmas;
  Sampler sampler = Sampler::lcm;
  float shift_video = 0, shift_audio = 0;
  std::vector<__nv_bfloat16> text_uncond;
  layout::Layout layout_uncond;
  float cfg_scale = 0.f;
  std::filesystem::path dwd_adapter;
  bool dwd_decode = true;
};

struct Result {
  std::vector<float> video, audio;
  double refiner_ms = 0;
  std::vector<double> step_ms;
  std::vector<std::uint8_t> dwd_frames;
  int dwd_frame_count = 0, dwd_width = 0, dwd_height = 0;
};

struct Block {
  linear::Weight qkv, out, fc1, fc2;
  std::array<std::span<const lora::Factors>, 4> branch;
  const __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  const __nv_bfloat16* adaln = nullptr;
  const float* adaln_bias = nullptr;
};

struct RefinerBlock {
  linear::Weight qkv, out, fc1, fc2;
  std::array<std::span<const lora::Factors>, 4> branch;
  const __nv_bfloat16 *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
};

struct Weights {
  std::array<Block, block_count> blocks;
  std::array<RefinerBlock, refiner_block_count> refiner;
  linear::Weight condition;
  std::span<const lora::Factors> condition_branch;
  const __nv_bfloat16* refiner_norm = nullptr;
  const __nv_bfloat16 *video_patch = nullptr, *audio_patch = nullptr;
  const float *video_patch_bias = nullptr, *audio_patch_bias = nullptr;
  const float* curve_table = nullptr;
  const float* inv_freq = nullptr;
  const __nv_bfloat16 *head_norm = nullptr, *head_adaln = nullptr;
  const float* head_adaln_bias = nullptr;
  bool has_audio = true;
  int pdd_steps = 1;
  std::vector<float> pdd_sigmas;
  std::vector<float> video_head_raw_w;
  std::vector<float> video_head_raw_b;
  const __nv_bfloat16 *video_head = nullptr, *audio_head = nullptr;
  const float *video_head_bias = nullptr, *audio_head_bias = nullptr;
  __nv_bfloat16* video_head_dyn = nullptr;
  float* video_head_dyn_bias = nullptr;
  std::vector<lora::Factors> branch_factors;
  std::array<std::size_t, block_count> block_offset{};
  std::array<std::size_t, block_count> block_bytes{};
  std::size_t non_block_bytes = 0;
};

struct Latents {
  float* noise = nullptr;
  float* clean = nullptr;
  float* mask = nullptr;
  float* step_noise = nullptr;
  std::size_t video_floats = 0, floats = 0;
};

struct Buffers {

  Latents latents;
  __nv_bfloat16* text_states = nullptr;
  float *cond_video = nullptr, *cond_audio = nullptr;
  double* positions = nullptr;
  float* curve_t = nullptr;

  float *x = nullptr, *x_in = nullptr, *denoised = nullptr;
  __nv_bfloat16* text = nullptr;
  __nv_bfloat16* rope = nullptr;
  float* curve = nullptr;
  norm::Range* ranges = nullptr;
  int timesteps = 0, range_count = 0;
  void* plan_state = nullptr;

  __nv_bfloat16* text_rope = nullptr;
  std::int32_t* text_order = nullptr;
  norm::Range* text_range = nullptr;
  float *zeros = nullptr, *ones = nullptr;

  __nv_bfloat16* h = nullptr;
  float *video_rows = nullptr, *audio_rows = nullptr;
  __nv_bfloat16 *h1 = nullptr, *qkv = nullptr, *attn = nullptr, *y = nullptr, *h2 = nullptr, *fc1 = nullptr;
  void *codes_qkv = nullptr, *codes_out = nullptr, *codes_fc1 = nullptr, *codes_fc2 = nullptr;
  float *adaln = nullptr, *head_adaln = nullptr, *head_rows = nullptr;
  void *attn_workspace = nullptr, *plan_scratch = nullptr, *branch_scratch = nullptr, *ref_branch_scratch = nullptr;
  void* stream_ring = nullptr;
  std::size_t attn_workspace_bytes = 0;
  int swiglu_chunk = mlp_rows;
  int qkv_chunk = 0;
  int qkv_cfg_branch = 0;
  float* qkv_stats = nullptr;
  float* qkv_v_peak_next = nullptr;
  std::array<bool, block_count * 2> qkv_stats_valid{};
};

struct Progress {
  void* ctx = nullptr;

  void (*on_block)(void* ctx, int step, int steps, int block, int blocks, cudaStream_t stream) = nullptr;

  void (*on_step_x0)(void* ctx, int step, int steps, const float* denoised, bool is_device,
                     int video_t, int video_h, int video_w, double step_ms, cudaStream_t stream) = nullptr;
};

struct Model {
  gpu::Profile profile;
  Heap heap;
  Heap branch_heap;
  Arena arena;
  Buffers buffers;
  plan::Resources plan;
  Weights weights;
  std::size_t vram_budget = 0;
  int resident_blocks = block_count;
  Progress* progress = nullptr;
  Pieces stream_pieces;
  std::unique_ptr<Pinned> refiner_pinned;
  std::unique_ptr<lora::RefBranch> ref_lora;
};

std::vector<lora::Linear> linears();
std::span<const lora::Linear> adaln_linears();
std::vector<lora::Linear> lora_targets();

using CalibrateProgress = std::function<void(int done, int total, double elapsed_ms, std::string_view key)>;

struct W4A4LoadOptions {
  std::filesystem::path w4a4_weights;
  std::filesystem::path act_scales;
  std::vector<lora::File> fold_loras;
  std::filesystem::path adapter_overlay;
  std::size_t vram_budget = 0;
  CalibrateProgress on_calibrate;
};

struct PddConfig {
  int steps = 1;
  std::vector<float> sigmas;
};
struct PddSpan {
  int start = 0;
  int stop = 1;
};
PddConfig parse_pdd_config(std::string_view config_json, std::int64_t video_out_rows = 0);
PddSpan pdd_span(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next);
void blend_pdd_head(std::span<const float> raw, std::size_t stride, std::span<const float> grid,
                    int start, int stop, float* out);

bool has_w4a4_blocks(const Safetensors& file);
bool is_self_contained_w4a4(const Safetensors& file);

void load(Model& model, const std::filesystem::path& checkpoint, const lora::Stack& stack, cudaStream_t stream,
          const W4A4LoadOptions& w4a4 = {});

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4 = {});

void attach_branches(Model& model, const lora::Stack& stack, cudaStream_t stream);

void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream = nullptr);

struct Modulation {
  std::vector<float> timesteps;
  std::vector<norm::Range> ranges;
  int video_t = 0, audio_t = 0;
};
Modulation assign_modulation(const Request& request, float sigma);

float shift_sigma(float sigma, float from, float to);

void run_refiner(Model& model, const __nv_bfloat16* states, int rows, __nv_bfloat16* text, cudaStream_t stream);

Block rebase_block(const Block& src, std::uintptr_t old_base, std::uintptr_t new_base);

void run_block(Model& model, const Block& block, const plan::Position& at, const Modulation& mod,
               const plan::Settings& attention, __nv_bfloat16* h, cudaStream_t stream);
void run_block(Model& model, const plan::Position& at, const Modulation& mod, const plan::Settings& attention,
               __nv_bfloat16* h, cudaStream_t stream);

void run_linear(const Model& model, linear::Format format, const linear::Weight& w, std::span<const lora::Factors> branch,
                const __nv_bfloat16* x, int rows, void* codes, __nv_bfloat16* y, cudaStream_t stream);
void run_mlp(const Model& model, linear::Format format, const linear::Weight& fc1, const linear::Weight& fc2,
             std::span<const lora::Factors> fc1_branch, std::span<const lora::Factors> fc2_branch,
             const __nv_bfloat16* x, int rows, __nv_bfloat16* y, cudaStream_t stream);

void evaluate(Model& model, const Request& request, int step, const plan::Settings& attention, const float* x_in,
              float* denoised, cudaStream_t stream);

void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in, cudaStream_t stream);
void mask_output(const Latents& latents, float* denoised, cudaStream_t stream);

void step_lcm(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
              cudaStream_t stream);

Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream);

}
