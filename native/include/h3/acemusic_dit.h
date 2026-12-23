// ACE Music v1 Flash DiT: the causal Qwen3.5 caption and lyrics towers, the 24-layer bidirectional Qwen3.5 flow tower
// with its refiner (layers 18-23), and the flow-ODE samplers, exact FP32 (no TF32) on CUDA. Latents are 128-d at 25 Hz.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::acemusic {

enum class Text : std::uint8_t { prompt, lyric };
enum class Flow : std::uint8_t { euler, ab3, midpoint };

// config.json "sampler"; only guidance scale one runs (the evaluated Flash recipe).
struct SamplerConfig {
  int num_steps = 50;
  float cfg_scale = 1.0f;
  float shift = 1.0f;
};

struct DitOptions {
  // false: towers stay BF16 on the GPU and each layer is widened to FP32 right before it runs (same math, half VRAM).
  bool resident_f32 = false;
};

struct Window {
  std::span<const float> prompt;               // encode(Text::prompt, ...) [prompt_rows, text_hidden]
  std::span<const float> lyric;                // encode(Text::lyric, ...) [lyric_rows, text_hidden]
  std::span<const std::int32_t> music_tokens;  // one per latent frame
  bool full_context = true;                    // pad an odd song with one silence row (the full-song recipe)
};

struct Sampling {
  Flow flow = Flow::euler;
  int forwards = 8;  // network forwards: euler = intervals, midpoint = 2 per interval, ab3 = intervals + 1
  float shift = 1.0f;
  std::span<const float> reference;  // [reference_rows, latent_dim] continuation prefix, empty for a fresh window
  int redo = 0;                      // trailing reference rows regenerated and cross-faded
};

class Dit {
 public:
  Dit();
  ~Dit();
  Dit(const Dit&) = delete;
  Dit& operator=(const Dit&) = delete;
  Dit(Dit&&) noexcept;
  Dit& operator=(Dit&&) noexcept;

  // A dit directory (weights.safetensors + config.json) or the weights file next to its config.json.
  void load(const std::filesystem::path& path, const DitOptions& options = {});
  void release();

  bool loaded() const noexcept;
  int latent_dim() const noexcept;
  int hidden() const noexcept;
  int text_hidden() const noexcept;
  int frames() const noexcept;        // of the prepared window
  int model_frames() const noexcept;  // frames plus the full-context padding row
  const SamplerConfig& sampler() const noexcept;
  std::size_t weights_bytes() const noexcept;
  std::size_t workspace_bytes() const noexcept;

  // Token ids through the causal text tower and its final norm -> [ids, text_hidden].
  std::vector<float> encode(Text text, std::span<const std::int32_t> ids);

  // Binds the ODE-invariant inputs of one window: prefix projections, silence source, masks, music embeddings.
  void prepare(const Window& window);

  // One network forward at flow time t on the model input [model_frames, latent_dim] -> velocity of the same shape.
  std::vector<float> velocity(std::span<const float> value, double t);

  // Integrates the prepared window from noise [frames, latent_dim] at t = 1 to t = 0 -> [frames, latent_dim].
  std::vector<float> sample(std::span<const float> noise, const Sampling& sampling);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// MLX float32 normal noise [frames, 128] from Threefry2x32-20 (dit_noise.seeded_noise). A streaming window draws the
// whole window's rows and keeps its first frames.
std::vector<float> seeded_noise(int frames, std::uint64_t seed);

// Flow times [intervals + 1] from 1 to 0: u = torch.linspace(1, 0) in FP32, t = shift u / (1 + (shift - 1) u).
std::vector<float> flow_times(int intervals, double shift);

}  // namespace h3::acemusic
