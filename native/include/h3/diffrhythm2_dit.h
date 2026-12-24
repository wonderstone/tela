// DiffRhythm 2 block flow-matching DiT: 16 bidirectional Llama layers (q/k RMSNorm, full RoPE) over [text rows; latent
// history; current block], conditioned per row on a MuQ-MuLan style vector and the flow time, sampled block by block
// with Euler + CFG and a KV history (CFM.sample_block_cache). Exact FP32 (no TF32) on CUDA; latents are 64-d at 5 Hz.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace h3::diffrhythm2 {

// config.json, plus the constants DiT.__init__ and LlamaConfig fix (cond_dim, freq_dim, eps, rope_theta).
struct DitConfig {
  int dim = 2048;
  int depth = 16;
  int heads = 16;
  int ff_mult = 4;
  int mel_dim = 64;
  int text_num_embeds = 1000;
  int block_size = 10;
  int cond_dim = 512;
  int freq_dim = 256;
  float eps = 1e-6f;
  double rope_theta = 10000.0;

  int head_dim() const { return dim / heads; }
  int intermediate() const { return dim * ff_mult; }
};

DitConfig load_dit_config(const std::filesystem::path& config_json);

enum class Branch : std::uint8_t { cond, uncond };

// f32 keeps every layer FP32 on the GPU. bf16 / f16 round the transformer layers' weights to 16 bits at load (the
// checkpoint is FP32) and widen one layer at a time into a shared FP32 slot, so the math stays FP32 on about half the
// memory; the embeddings, time MLP and output head stay FP32 in every mode.
enum class Storage : std::uint8_t { f32, bf16, f16 };

struct LoadOptions {
  Storage storage = Storage::f32;
};

const char* storage_name(Storage storage) noexcept;
// "f32" | "fp32", "bf16", "f16" | "fp16"; anything else throws.
Storage parse_storage(const std::string& text);

struct Song {
  std::span<const std::int32_t> text;  // lyric ids (g2p phone id + 1, structure tags 500..512); may be empty
  std::span<const float> style;        // MuQ-MuLan embedding [cond_dim]
  int max_frames = 0;                  // inference(duration) passes int(duration_s * 5)
};

struct Sampling {
  int steps = 16;  // time grid linspace(0, 1, steps): steps - 1 Euler forwards per block and branch
  float cfg_strength = 2.0f;
  std::span<const float> noise;  // [blocks, block_size, mel_dim] in draw order; empty draws seeded_noise(seed)
  std::uint64_t seed = 0;
  bool batched_cfg = true;  // cond and uncond rows walk the stack together (each weight read once per step)
};

class Dit {
 public:
  Dit();
  ~Dit();
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;
  Dit(Dit&&) noexcept;
  Dit& operator=(Dit&&) noexcept;

  // A dit directory (weights.safetensors + config.json) or a weights file next to its config.json. Accepts the
  // converted names and the upstream "transformer."-prefixed model.safetensors; the REPA projectors are not loaded.
  void load(const std::filesystem::path& path, const LoadOptions& options = {});
  void release();

  bool loaded() const noexcept;
  Storage storage() const noexcept;
  const DitConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // Binds one song: the text rows at time -1 fill both branches' text KV (cond: ids + style, uncond: id 0 + zero
  // style) and the latent history is emptied.
  void prepare(const Song& song);
  int frames() const noexcept;  // committed latent frames
  int capacity_frames() const noexcept;

  // One network forward of the next block at flow time t: x [block_size, mel_dim] -> velocity of the same shape.
  std::vector<float> velocity(std::span<const float> x, float t, Branch branch);

  // The time-1 cache pass: appends a sampled block [block_size, mel_dim] to both branches' history.
  void commit(std::span<const float> block);

  // sample_block_cache from a freshly prepared song -> [frames, mel_dim], trimmed at the end-of-song frames.
  std::vector<float> sample(const Sampling& sampling);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// torch.linspace(0, 1, steps) in FP32 (the scalar CPU formula).
std::vector<float> time_grid(int steps);

// Standard normal [blocks * block_size * mel_dim] from a seeded mt19937_64 (Box-Muller); not torch's generator.
std::vector<float> seeded_noise(int blocks, int block_size, int mel_dim, std::uint64_t seed);

// Frames kept by sample_block_cache once the stream's last frame has mse(frame, 1) <= 0.05 (it also drops the last
// frame above the bar); -1 while the last frame is still music.
int end_frame(std::span<const float> stream, int mel_dim);

}  // namespace h3::diffrhythm2
