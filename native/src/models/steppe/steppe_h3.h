#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

namespace h3::steppe {

inline constexpr int k_latent_channels = 24;
inline constexpr int k_window_size = 8;
inline constexpr int k_h3_chunk_frames = 17;
inline constexpr int k_h3_latents_per_chunk = 5;
inline constexpr int k_h3_token_drop = 3;
inline constexpr int k_frequency_dim = 256;
inline constexpr float k_sigma_scale = 1000.0f;
inline constexpr float k_hff_scale = 1000.0f;
inline constexpr float k_guidance_scale = 500.0f;
inline constexpr float k_rope_base = 100.0f;

struct H3VideoConfig {
  int width = 768;
  int depth = 16;
  int head_dim = 64;
  int mlp_ratio = 4;
  int condition_dim = 512;
  int source_encoder_blocks = 2;
  int spatiotemporal_every = 4;
  bool guided = true;  // true for 4-step distilled student, false for 30-step flow base
};

struct SteppeH3Info {
  std::string name;
  std::string kind;
  H3VideoConfig config;
};

struct SteppeH3Params {
  bool spatial = true;
  bool temporal = false;
  float hff = -1.0f;          // < 0 selects null HFF embedding
  float guidance = 1.0f;      // distilled guidance (4step) or CFG scale (base)
  float negative_hff = -1.0f; // base model CFG negative branch HFF (< 0 = null)
  int steps = 0;              // 0 = model default (4 for 4step, 30 for base)
  float shift = 0.0f;         // <= 0 = model default (1.0 for 4step, 2.0 for base)
  float noise_scale = -1.0f;  // < 0 = default 1.0
  std::uint64_t seed = 0;
  int temporal_window = 0;    // 0 = whole clip at once
  int temporal_context = 2;   // overlap source latent frames across windows
};

struct TargetGeometry {
  int t_out = 0;
  int h_out = 0;
  int w_out = 0;
  int h_src_pad = 0;
  int w_src_pad = 0;
  int h_tgt_pad = 0;
  int w_tgt_pad = 0;
  int mode_index = 0;  // 0: spatiotemporal, 1: spatial, 2: temporal
};

struct TemporalInterp {
  std::vector<int> first;
  std::vector<int> second;
  std::vector<float> weight;
};

struct TemporalWindow {
  int src_begin = 0;
  int src_end = 0;
  int tgt_begin = 0;
  int tgt_end = 0;
  int keep_from = 0;
};

struct SteppeH3Output {
  std::vector<float> video;  // [24, t_out, h_out, w_out] planar row-major FP32
  int t_out = 0;
  int h_out = 0;
  int w_out = 0;
  int mode_index = 0;
  int steps_run = 0;
  double elapsed_ms = 0.0;
  std::size_t peak_vram_bytes = 0;
};

// Pure CPU helpers (exposed for unit tests and engine geometry planning).
SteppeH3Info read_h3_video_info(const std::filesystem::path& path);
TargetGeometry compute_target_geometry(int t_src, int h_src, int w_src, bool spatial, bool temporal);
int pixel_frames_of(int num_latent_frames);
std::vector<double> latent_time_centers(int num_pixel_frames, double frame_step);
TemporalInterp compute_temporal_interpolation(int t_src, int t_tgt);
std::vector<TemporalWindow> compute_temporal_windows(int t_src, bool temporal, int window, int context);
std::vector<float> build_steppe_sigmas(const H3VideoConfig& cfg, int steps, float shift);
std::vector<float> generate_steppe_noise(std::size_t count, std::uint64_t seed, float noise_scale);

// Conservative VRAM estimate (weights + stream + workspace) for engine heap eviction.
std::size_t estimate_vram_bytes(const H3VideoConfig& cfg, int t_src, int h_src, int w_src, bool spatial,
                                bool temporal, int temporal_window = 0, int temporal_context = 2);

// Upscale H3 video latent [24, t_src, h_src, w_src] -> [24, t_out, h_out, w_out] on GPU.
SteppeH3Output upscale_h3_video(const std::filesystem::path& model_path, std::span<const float> src_latent,
                                int t_src, int h_src, int w_src, const SteppeH3Params& params,
                                cudaStream_t stream, std::span<const float> override_noise = {});

}  // namespace h3::steppe
