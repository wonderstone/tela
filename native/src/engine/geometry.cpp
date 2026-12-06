#include "engine/stages.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace h3::engine {

namespace {

constexpr double fps = 24, audio_hz = 40;
constexpr int canvas_multiple = 32, feed_multiple = 16;
constexpr int canvas_short_edge = 768, canvas_max_pixels = 768 * 1344;
constexpr int audio_vae_rate = 32000, samples_per_step = audio_vae_rate / int(audio_hz);

int round_to(double value, int multiple) { return int(std::nearbyint(value / multiple)) * multiple; }

std::pair<int, int> fit_mp(int width, int height, double megapixels, int multiple) {
  const double scale = std::sqrt(megapixels * 1024 * 1024 / (double(width) * height));
  return {round_to(width * scale, multiple), round_to(height * scale, multiple)};
}

std::pair<int, int> reference_canvas(int width, int height) {
  const double ratio = double(width) / height;
  double w = ratio >= 1 ? canvas_short_edge * ratio : canvas_short_edge, h = ratio >= 1 ? canvas_short_edge : canvas_short_edge / ratio;
  if (w * h > canvas_max_pixels) {
    const double scale = std::sqrt(double(canvas_max_pixels) / (w * h));
    w *= scale, h *= scale;
  }
  const int canvas_w = std::max(canvas_multiple, round_to(w, canvas_multiple)), canvas_h = std::max(canvas_multiple, round_to(h, canvas_multiple));
  if (width * height < canvas_w * canvas_h)
    return {std::max(canvas_multiple, round_to(width, canvas_multiple)), std::max(canvas_multiple, round_to(height, canvas_multiple))};
  return {canvas_w, canvas_h};
}

int clip_frames(int count) { return (count - 5) / 17 * 17 + 5; }

}

std::pair<int, int> fit_megapixels(int width, int height, double megapixels, int multiple) {
  if (width <= 0 || height <= 0 || !std::isfinite(megapixels) || megapixels <= 0.0 || multiple <= 0)
    throw std::runtime_error("geometry: fit_megapixels needs positive dimensions, megapixels, and multiple");
  const auto [w, h] = fit_mp(width, height, megapixels, multiple);
  return {std::max(multiple, w), std::max(multiple, h)};
}

std::pair<int, int> size_short_edge(int width, int height, int low, int high) {
  if (width <= 0 || height <= 0 || low <= 0 || high < low)
    throw std::runtime_error("geometry: size_short_edge needs positive dimensions and low <= high");
  const int short_edge = std::min(width, height);
  const double scale = double(std::clamp(short_edge, low, high)) / double(short_edge);
  return {std::max(canvas_multiple, round_to(width * scale, canvas_multiple)),
          std::max(canvas_multiple, round_to(height * scale, canvas_multiple))};
}

int latent_frames(int frames) {
  if (frames <= 0) return 0;
  if (frames == 1) return 1;
  return frames <= 5 ? 2 : (frames - 5) / 17 * 5 + 2;
}

std::vector<h3_picture> input_sheets(const h3_inputs& in) {
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must not be negative");
  if (in.sheet_count > 0) {
    if (!in.sheets) throw std::runtime_error("inputs: sheets is NULL with positive sheet_count");
    return {in.sheets, in.sheets + in.sheet_count};
  }
  if (!in.sheet && in.sheet_width == 0 && in.sheet_height == 0) return {};
  return {h3_picture{in.sheet, in.sheet_width, in.sheet_height, 0.0}};
}

Geometry geometry(const h3_inputs& in, const PackSettings& settings) {
  const auto refuse = [](const std::string& what) { throw std::runtime_error("inputs: " + what); };
  const bool has_guide = in.guide != nullptr || in.guide_frames > 0 || in.guide_width > 0 || in.guide_height > 0;
  if (has_guide) {
    if (in.guide_frames < 5 || std::min(in.guide_width, in.guide_height) <= 0)
      refuse("the guide needs at least 5 frames of a positive size");
    if (std::abs(in.guide_fps - fps) > 1e-3)
      refuse("the guide is " + std::to_string(in.guide_fps) + " fps, the engine renders at 24");
  }
  const bool has_first_frame =
      in.first_frame != nullptr || in.first_frame_width > 0 || in.first_frame_height > 0;
  if (has_first_frame && (!in.first_frame || std::min(in.first_frame_width, in.first_frame_height) <= 0))
    refuse("first_frame needs pixels and a positive size");
  const bool has_last_frame =
      in.last_frame != nullptr || in.last_frame_width > 0 || in.last_frame_height > 0;
  if (has_last_frame && (!in.last_frame || std::min(in.last_frame_width, in.last_frame_height) <= 0))
    refuse("last_frame needs pixels and a positive size");
  const bool has_cond_video =
      in.cond_video != nullptr || in.cond_frames > 0 || in.cond_width > 0 || in.cond_height > 0;
  if (has_cond_video) {
    if (!in.cond_video || in.cond_frames < 1 || std::min(in.cond_width, in.cond_height) <= 0)
      refuse("cond_video needs at least 1 frame of a positive size");
    if (in.cond_fps > 0.f && std::abs(in.cond_fps - fps) > 1e-3f)
      refuse("cond_video is " + std::to_string(in.cond_fps) + " fps, the engine renders at 24");
  }
  const bool has_cond_audio =
      in.cond_audio != nullptr || in.cond_audio_samples > 0 || in.cond_audio_rate > 0 || in.cond_audio_channels > 0;
  if (has_cond_audio && (!in.cond_audio || in.cond_audio_samples <= 0 || in.cond_audio_rate <= 0 ||
                         in.cond_audio_channels < 1 || in.cond_audio_channels > 2))
    refuse("cond_audio needs positive samples, sample rate, and one or two channels");
  const std::vector<h3_picture> pics = input_sheets(in);
  for (std::size_t i = 0; i < pics.size(); ++i) {
    if (std::min(pics[i].width, pics[i].height) <= 0)
      refuse(pics.size() == 1 ? "the sheet has no pixels" : "sheet " + std::to_string(i + 1) + " has no pixels");
    if (!std::isfinite(pics[i].megapixels) || pics[i].megapixels < 0)
      refuse("sheet " + std::to_string(i + 1) + " megapixels must be non-negative");
  }
  if (in.frames < 0) refuse("frames must be non-negative");

  Geometry g;
  if (in.frames == 1) {
    g.frames = 1;
  } else if (in.frames > 1) {
    g.frames = std::max(5, in.frames);
    while (g.frames % 17 != 5) ++g.frames;
  } else {
    g.frames = has_guide ? clip_frames(in.guide_frames) : 73;
    if (has_cond_video && in.cond_frames > g.frames) {
      g.frames = std::max(5, in.cond_frames);
      while (g.frames % 17 != 5) ++g.frames;
    }
  }
  if (g.frames == 1 && (has_first_frame || has_last_frame || has_cond_video || has_cond_audio))
    refuse("first_frame, last_frame, cond_video, and cond_audio require video renders with frames >= 5");
  g.cond_keyframe_count = (has_first_frame ? 1 : 0) + (has_last_frame ? 1 : 0);

  if (in.width || in.height) {
    if (in.width % canvas_multiple || in.height % canvas_multiple || std::min(in.width, in.height) <= 0)
      refuse("the output size " + std::to_string(in.width) + "x" + std::to_string(in.height) + " is not a positive multiple of 32");
    g.width = in.width, g.height = in.height;
  } else if (has_first_frame) {
    std::tie(g.width, g.height) = fit_mp(in.first_frame_width, in.first_frame_height, settings.megapixels, canvas_multiple);
  } else if (has_guide) {
    std::tie(g.width, g.height) = fit_mp(in.guide_width, in.guide_height, settings.megapixels, canvas_multiple);
  } else if (has_cond_video) {
    std::tie(g.width, g.height) = fit_mp(in.cond_width, in.cond_height, settings.megapixels, canvas_multiple);
  } else if (!pics.empty()) {
    std::tie(g.width, g.height) = fit_mp(pics[0].width, pics[0].height, settings.megapixels, canvas_multiple);
  } else if (has_last_frame) {
    std::tie(g.width, g.height) = fit_mp(in.last_frame_width, in.last_frame_height, settings.megapixels, canvas_multiple);
  } else if (g.frames == 1) {
    std::tie(g.width, g.height) = fit_mp(1, 1, settings.megapixels, canvas_multiple);
  } else {
    std::tie(g.width, g.height) = fit_mp(16, 9, settings.megapixels, canvas_multiple);
  }
  g.video_t = latent_frames(g.frames);
  g.audio_t = (g.frames == 1) ? 0 : int(std::nearbyint(g.frames / fps * audio_hz));

  if (has_cond_video && g.frames >= 5) {
    const int eff = (in.cond_frames < 5) ? 1 : clip_frames(in.cond_frames);
    const int idx = (in.cond_frame_idx >= 0) ? in.cond_frame_idx : (g.frames + in.cond_frame_idx);
    if (idx < 0 || idx + eff > g.frames)
      refuse("cond_video (" + std::to_string(eff) + " frames at frame_idx " + std::to_string(in.cond_frame_idx) +
             ") exceeds target " + std::to_string(g.frames) + " frames");
    if (has_first_frame && idx == 0)
      refuse("cannot combine first_frame with cond_video anchored at frame 0");
    if (has_last_frame && idx + eff > g.frames - 1)
      refuse("cannot combine last_frame with cond_video overlapping final frame");
    g.cond_video_frames = eff;
    g.cond_video_frame_idx = idx;
  }

  if (has_guide && g.frames >= 5) {
    g.guide_frames = clip_frames(std::min(in.guide_frames, g.frames));
    std::tie(g.guide_feed_width, g.guide_feed_height) = fit_mp(in.guide_width, in.guide_height, settings.guide_megapixels, feed_multiple);
    std::tie(g.guide_width, g.guide_height) = reference_canvas(g.guide_feed_width, g.guide_feed_height);
  }

  if (settings.sheet_megapixels && (!std::isfinite(*settings.sheet_megapixels) || *settings.sheet_megapixels <= 0))
    refuse("sheet_megapixels must be positive");
  const double default_pixels = settings.sheet_megapixels ? *settings.sheet_megapixels * 1024 * 1024 : double(g.width) * g.height;
  g.sheets.reserve(pics.size());
  for (const h3_picture& pic : pics) {
    if (settings.is_image_model && pic.megapixels <= 0 && !settings.sheet_megapixels) {

      const auto [vw, vh] = size_short_edge(pic.width, pic.height, 1024, 2048);
      const auto [qw, qh] = size_short_edge(pic.width, pic.height, 1024, 1024);
      g.sheets.push_back({vw, vh, qw, qh});
    } else {
      const double sheet_pixels = pic.megapixels > 0 ? pic.megapixels * 1024 * 1024 : default_pixels;
      const double scale = std::min(1.0, std::sqrt(sheet_pixels / (double(pic.width) * pic.height)));
      const int sw = std::max(canvas_multiple, round_to(pic.width * scale, canvas_multiple));
      const int sh = std::max(canvas_multiple, round_to(pic.height * scale, canvas_multiple));
      g.sheets.push_back({sw, sh, sw, sh});
    }
  }
  g.sheet_width = g.sheets.empty() ? 0 : g.sheets[0].width;
  g.sheet_height = g.sheets.empty() ? 0 : g.sheets[0].height;

  if (in.audio && g.audio_t > 0) {
    if (in.audio_rate <= 0 || in.audio_channels < 1 || in.audio_channels > 2) refuse("the sound needs a sample rate and one or two channels");
    g.sound_cut = int(std::min<double>(in.audio_samples, std::nearbyint(g.frames / fps * in.audio_rate)));
    g.sound_samples = int((std::int64_t(g.sound_cut) * audio_vae_rate + in.audio_rate - 1) / in.audio_rate);
    g.reference_t = g.sound_samples / samples_per_step;
    g.reference_offset = g.sound_samples % samples_per_step / 2;
  }
  if (has_cond_audio && g.audio_t > 0) {
    g.cond_audio_cut = int(std::min<double>(in.cond_audio_samples, std::nearbyint(g.frames / fps * in.cond_audio_rate)));
    g.cond_audio_samples = int((std::int64_t(g.cond_audio_cut) * audio_vae_rate + in.cond_audio_rate - 1) / in.cond_audio_rate);
    const int avail_steps = g.cond_audio_samples / samples_per_step;
    if (avail_steps < 1) refuse("cond_audio is shorter than one 25 ms audio latent step");
    g.cond_audio_t = std::min(g.audio_t, avail_steps);
  }
  return g;
}

}
