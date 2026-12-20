#pragma once

#include "models/dit/dwd_head.h"
#include "models/dit/model.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <vector>

namespace h3::model {

enum class StepKind : std::uint8_t { lcm, euler, piflow };

int noise_count_for(StepKind kind, int steps);

struct DwdCapture {
  __nv_bfloat16* video_h = nullptr;
  float* t_emb = nullptr;
};

struct RenderExtra {
  std::optional<StepKind> step_override;
  std::span<const __nv_bfloat16> text_uncond;
  const layout::Layout* layout_uncond = nullptr;
  float cfg_scale = 0.f;
  const SolH3DWDHead* dwd_head = nullptr;
  std::filesystem::path dwd_adapter;
  DwdOutput* dwd_out = nullptr;
  bool dwd_decode = true;
};

void evaluate_with_capture(Model& model, const Request& request, int step, const plan::Settings& attention,
                           const float* x_in, float* denoised, const DwdCapture* capture, cudaStream_t stream);

void step_euler(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
                cudaStream_t stream);

void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream);

Result render_ext(Model& model, const Request& request, const plan::Settings& attention, const RenderExtra& extra,
                  cudaStream_t stream);

struct ContextWindow {
  layout::Layout layout;
  std::vector<float> cond_video;
  std::vector<float> cond_audio;
  int video_begin = 0, video_len = 0;
  int audio_begin = 0, audio_len = 0;
  std::vector<float> video_weights;
  std::vector<float> audio_weights;
  std::vector<__nv_bfloat16> text;
  int pin_video_t = 0;
  int pin_audio_t = 0;
};

Request make_window_request(const Request& base, const ContextWindow& win);
Request make_window_request(const Request& base, std::span<const ContextWindow> windows);

Result render_windowed(Model& model, const Request& base, std::span<const ContextWindow> windows,
                       const plan::Settings& attention, cudaStream_t stream);

}
