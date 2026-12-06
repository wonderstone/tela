#include "engine/pack.h"

#include "layout/layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine {
namespace {

using layout::Kind;
using layout::Segment;
using model::audio_in;
using model::audio_streams;
using model::latent_channels;
using model::patch;

constexpr int latent_pixels = 16;
constexpr std::array<int, 5> frames_per_token = {1, 4, 4, 4, 4};
constexpr double frame_rescale = 5.0 / 3.0;
constexpr std::size_t row_floats = std::size_t(latent_channels) * patch * patch;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error(what); }

using Words = std::array<std::uint32_t, 4>;

Words philox(std::uint64_t index, std::uint32_t stream, std::uint64_t seed) {
  Words c = {std::uint32_t(index), std::uint32_t(index >> 32), stream, 0};
  std::uint32_t k0 = std::uint32_t(seed), k1 = std::uint32_t(seed >> 32);
  for (int round = 0; round < 10; ++round) {
    const std::uint64_t p0 = std::uint64_t(0xD2511F53u) * c[0], p1 = std::uint64_t(0xCD9E8D57u) * c[2];
    c = {std::uint32_t(p1 >> 32) ^ c[1] ^ k0, std::uint32_t(p1), std::uint32_t(p0 >> 32) ^ c[3] ^ k1, std::uint32_t(p0)};
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  return c;
}

void box_muller(std::uint32_t radius_word, std::uint32_t angle_word, float* out) {
  const float u = (float(radius_word >> 9) + 0.5f) * 0x1p-23f;
  const float angle = float(angle_word >> 8) * 0x1p-24f * 2.f * std::numbers::pi_v<float>;
  const float radius = std::sqrt(-2.f * std::log(u));
  out[0] = radius * std::cos(angle), out[1] = radius * std::sin(angle);
}

enum Stream : std::uint32_t { noise_video_stream, noise_audio_stream, cond_video_stream, cond_audio_stream, step_noise_stream };

std::vector<float> normal(std::size_t count, std::uint64_t seed, std::uint32_t stream) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; i += 4) {
    const Words w = philox(i / 4, stream, seed);
    float z[4];
    box_muller(w[0], w[1], z), box_muller(w[2], w[3], z + 2);
    for (std::size_t j = 0; j < 4 && i + j < count; ++j) out[i + j] = z[j];
  }
  return out;
}

struct Frame {
  int rows = 0, cols = 0;
  std::vector<double> row_at, col_at;
};

Frame frame_of(int h, int w) {
  if (h % patch || w % patch || std::min(h, w) <= 0)
    fail("pack: a latent of " + std::to_string(h) + "x" + std::to_string(w) + " does not split into 2x2 patches");
  const double sqrt_area = std::sqrt(double(h) * w);
  const auto axis = [&](int dim) {
    const double ratio = dim / sqrt_area;
    const int n = dim / patch;
    std::vector<double> at(n);
    for (int i = 0; i < n; ++i) at[i] = (double(i) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0;
    return at;
  };
  return {h / patch, w / patch, axis(h), axis(w)};
}

double frame_span(int k) { return frame_rescale * frames_per_token[k % 5]; }

double time_span(int frames) {
  double sum = 0;
  for (int k = 0; k < frames; ++k) sum += frame_span(k);
  return sum;
}

int count_kept(std::span<const std::uint8_t> keep) {
  return int(std::count_if(keep.begin(), keep.end(), [](std::uint8_t v) { return v != 0; }));
}

struct Sequence {
  std::vector<Segment> segments;
  std::vector<double> positions;
  int rows = 0;

  void add(Kind kind, int n, int t, int h, int w, bool sparse = false) {
    segments.push_back({rows, rows + n, kind, t, h, w, sparse});
    rows += n;
  }
  void text(int n) {
    add(Kind::text, n, 0, 0, 0);
    for (int i = 0; i < n; ++i) positions.insert(positions.end(), {double(i), 0., 0.});
  }
  void emit_video_positions(int t, const Frame& f, double cursor, std::span<const std::uint8_t> keep) {
    double span_sum = 0;
    std::size_t idx = 0;
    for (int k = 0; k < t; ++k) {
      for (int i = 0; i < f.rows; ++i)
        for (int j = 0; j < f.cols; ++j, ++idx)
          if (keep.empty() || keep[idx]) positions.insert(positions.end(), {cursor + span_sum, f.row_at[i], f.col_at[j]});
      span_sum += frame_span(k);
    }
  }
  void video(Kind kind, int t, const Frame& f, double cursor) {
    add(kind, t * f.rows * f.cols, t, f.rows, f.cols);
    emit_video_positions(t, f, cursor, {});
  }

  void video_sparse(Kind kind, int t, const Frame& f, double cursor, std::span<const std::uint8_t> keep, bool reusable_tail = false) {
    if (keep.empty()) return video(kind, t, f, cursor);
    if (keep.size() != std::size_t(t) * f.rows * f.cols) fail("pack: sparse keep mask size mismatch");
    const int kept = count_kept(keep);
    if (kept <= 0) fail("pack: sparse keep mask keeps 0 tokens");

    add(kind, kept, reusable_tail ? 1 : t, reusable_tail ? t * f.rows : f.rows, f.cols, true);
    emit_video_positions(t, f, cursor, keep);
  }
  void audio(Kind kind, int steps, double cursor, double w_low, double w_high) {
    add(kind, audio_streams * steps, 0, 0, 0);
    for (const double w : {w_low, w_high})
      for (int k = 0; k < steps; ++k) positions.insert(positions.end(), {cursor + double(k), 0., w});
  }
};

std::vector<float> patchify(const std::vector<float>& latent, int t, int h, int w) {
  const int rows_h = h / patch, rows_w = w / patch, width = latent_channels * patch * patch;
  std::vector<float> rows(std::size_t(t) * rows_h * rows_w * width);
  for (int c = 0; c < latent_channels; ++c)
    for (int k = 0; k < t; ++k)
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          rows[((std::size_t(k) * rows_h + y / patch) * rows_w + x / patch) * width + c * patch * patch + (y % patch) * patch + x % patch] =
              latent[((std::size_t(c) * t + k) * h + y) * w + x];
  return rows;
}

std::vector<float> audio_rows(const std::vector<float>& latent, int steps) {
  std::vector<float> rows(std::size_t(audio_streams) * steps * audio_in);
  for (int c = 0; c < audio_in; ++c)
    for (int s = 0; s < audio_streams; ++s)
      for (int k = 0; k < steps; ++k) rows[(std::size_t(s) * steps + k) * audio_in + c] = latent[(std::size_t(c) * audio_streams + s) * steps + k];
  return rows;
}

void augment(std::span<float> rows, float aug, std::uint64_t seed, std::uint32_t stream) {
  if (aug >= 1.f) return;
  const std::vector<float> noise = normal(rows.size(), seed, stream);
  const float keep = aug, add = float(1.0 - double(aug));
  for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = keep * rows[i] + add * noise[i];
}

void append_filtered(std::vector<float>& dst, std::span<const float> rows, std::span<const std::uint8_t> keep) {
  if (keep.empty()) {
    dst.insert(dst.end(), rows.begin(), rows.end());
    return;
  }
  for (std::size_t i = 0; i < keep.size(); ++i)
    if (keep[i]) dst.insert(dst.end(), rows.begin() + i * row_floats, rows.begin() + (i + 1) * row_floats);
}

std::vector<float> noise_scaling(float sigma, const std::vector<float>& noise, const std::vector<float>& clean) {
  std::vector<float> x(noise.size());
  for (std::size_t i = 0; i < x.size(); ++i) x[i] = sigma * noise[i] + (1.f - sigma) * clean[i];
  return x;
}

std::span<const Sheet> encoded_sheets(const Encoded& e) {
  if (!e.sheets.empty()) return std::span<const Sheet>(e.sheets);
  if (e.sheet.latent.empty() && e.sheet.h == 0 && e.sheet.w == 0) return {};
  return std::span(&e.sheet, 1);
}

void set_cfg_fields(model::Request& r, const Encoded& e, float cfg_scale) {
  if (cfg_scale > 1.0f && !e.prompt_neg.states.empty()) {
    r.text_uncond = e.prompt_neg.states;
    r.layout_uncond = pack_uncond_layout(r.layout, e.prompt_neg);
    r.cfg_scale = cfg_scale;
  }
}

void check_knots(const std::vector<float>& knots, std::string_view who) {
  if (knots.size() < 2) fail(std::string(who) + ": knots needs at least 2 sigmas");
  for (std::size_t i = 1; i < knots.size(); ++i)
    if (!(knots[i] < knots[i - 1])) fail(std::string(who) + ": knots must decrease");
}

struct PcrgGuideMasks {
  bool active = false;
  std::vector<std::uint8_t> keep_only, cache_only;
  int keep_n = 0, cache_n = 0;
};

PcrgGuideMasks split_pcrg_guide(const Guide& guide, const Frame& frame) {
  PcrgGuideMasks out;
  if (guide.cache.empty()) return out;
  out.active = true;
  const std::size_t total = std::size_t(guide.t) * frame.rows * frame.cols;
  if (guide.cache.size() != total || (!guide.keep.empty() && guide.keep.size() != total))
    fail("pack: PCRG cache/keep mask size mismatch");
  out.keep_only.assign(total, 0);
  out.cache_only.assign(total, 0);
  for (std::size_t i = 0; i < total; ++i) {
    if (!guide.keep.empty() && !guide.keep[i]) continue;
    if (guide.cache[i]) out.cache_only[i] = 1, ++out.cache_n;
    else out.keep_only[i] = 1, ++out.keep_n;
  }
  return out;
}

void check_pieces(const Encoded& e, const Geometry& g, AudioMode audio_mode) {
  const auto refuse = [](const std::string& what) { fail("pack: " + what); };
  const std::size_t text_rows = e.prompt.tags.size();
  if (!text_rows || e.prompt.states.size() != text_rows * model::text_dim)
    refuse("the prompt needs one 5120-wide state and one tag per text row");
  const auto grid = [&](const std::string& name, int got_t, int got_h, int got_w, std::size_t floats, int want_t, int want_h, int want_w) {
    if (got_t != want_t || got_h != want_h || got_w != want_w || floats != std::size_t(latent_channels) * got_t * got_h * got_w)
      refuse(name + " is " + std::to_string(got_t) + "x" + std::to_string(got_h) + "x" + std::to_string(got_w) + " latents with " +
             std::to_string(floats) + " values, the inputs need " + std::to_string(want_t) + "x" + std::to_string(want_h) + "x" + std::to_string(want_w));
  };
  const std::span<const Sheet> sheets = encoded_sheets(e);
  if (sheets.size() != g.sheets.size())
    refuse("got " + std::to_string(sheets.size()) + " encoded sheets, the inputs need " + std::to_string(g.sheets.size()));
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const std::string label = sheets.size() == 1 ? "the sheet" : "sheet " + std::to_string(i + 1);
    grid(label, 1, sheets[i].h, sheets[i].w, sheets[i].latent.size(), 1, g.sheets[i].height / latent_pixels, g.sheets[i].width / latent_pixels);
  }
  if (g.guide_frames > 0) {
    grid("the guide", e.guide.t, e.guide.h, e.guide.w, e.guide.latent.size(), latent_frames(g.guide_frames),
         g.guide_height / latent_pixels, g.guide_width / latent_pixels);
  }
  const AudioMode eff_audio = (g.audio_t <= 0) ? AudioMode::none : audio_mode;
  const auto latent_size = [](int steps) { return std::size_t(audio_in) * audio_streams * steps; };
  if (g.cond_audio_t > 0 &&
      (e.cond_audio_t != g.cond_audio_t || e.cond_audio.size() != latent_size(e.cond_audio_t)))
    refuse("cond_audio has " + std::to_string(e.cond_audio_t) + " audio steps, the inputs need " + std::to_string(g.cond_audio_t));
  if (eff_audio == AudioMode::forced && g.reference_t <= 0 && g.cond_audio_t <= 0)
    refuse("the render needs the clip's sound (forced audio); pass --audio generate or --audio none for silent inputs");
  if ((eff_audio == AudioMode::forced || (eff_audio == AudioMode::generate && g.reference_t > 0)) && g.reference_t > 0 &&
      (e.sound.reference_t != g.reference_t || e.sound.reference.size() != latent_size(e.sound.reference_t)))
    refuse("the sound's reference has " + std::to_string(e.sound.reference_t) + " audio steps, the inputs need " + std::to_string(g.reference_t));
  if (eff_audio == AudioMode::forced && g.reference_t > 0 &&
      (e.sound.target_t != g.audio_t || e.sound.target.size() != latent_size(e.sound.target_t)))
    refuse("the sound's target has " + std::to_string(e.sound.target_t) + " audio steps, the target needs " + std::to_string(g.audio_t));
}

void check_cond_pieces(const Encoded& e, const Geometry& g, const h3_inputs& in) {
  const auto refuse = [](const std::string& what) { fail("pack: " + what); };
  const int tgt_h = g.height / latent_pixels, tgt_w = g.width / latent_pixels;
  const auto check_cf = [&](const char* name, const std::optional<CondFrame>& cf, int want_t, int want_idx) {
    if (!cf) refuse(std::string(name) + " is not encoded");
    if (cf->t != want_t || cf->h != tgt_h || cf->w != tgt_w ||
        cf->latent.size() != std::size_t(latent_channels) * want_t * tgt_h * tgt_w)
      refuse(std::string(name) + " shape does not match target geometry");
    if (cf->frame_idx != want_idx)
      refuse(std::string(name) + " frame index does not match geometry");
  };
  if (in.first_frame != nullptr && in.first_frame_width > 0 && in.first_frame_height > 0)
    check_cf("first_frame", e.first_frame, 1, 0);
  if (g.cond_video_frames > 0)
    check_cf("cond_video", e.cond_video, latent_frames(g.cond_video_frames), g.cond_video_frame_idx);
  if (in.last_frame != nullptr && in.last_frame_width > 0 && in.last_frame_height > 0)
    check_cf("last_frame", e.last_frame, 1, std::max(0, g.frames - 1));
}

struct CondVideoSlice {
  int t = 0;
  int frame_idx = 0;
  std::span<const float> rows;
};

struct SequenceSlice {
  const std::vector<std::uint8_t>& prompt_tags;
  std::span<const Sheet> sheets;
  const std::vector<std::vector<float>>& sheet_rows;
  const Frame& target;
  int video_t = 0;
  int audio_t = 0;
  bool has_ref_audio = false;
  int ref_audio_t = 0;
  bool has_guide = false;
  const Frame& guide;
  int guide_t = 0;
  std::span<const float> guide_rows;
  std::span<const std::uint8_t> guide_keep;
  bool pcrg_active = false;
  std::span<const std::uint8_t> pcrg_keep;
  std::span<const std::uint8_t> pcrg_cache;
  double rope_shift = 0.0;
  std::span<const CondVideoSlice> cond_videos;
  bool has_cond_audio = false;
  int cond_audio_t = 0;
};

struct PackedSequence {
  layout::Layout layout;
  std::vector<float> cond_video;
};

PackedSequence pack_sequence(const SequenceSlice& s) {
  const int text_rows = int(s.prompt_tags.size());
  Sequence seq;
  double cursor = double(text_rows);
  seq.text(text_rows);
  const double ref_cursor = cursor + double(s.sheets.size()) + s.rope_shift;
  const double target_cursor =
      ref_cursor + std::max(s.has_ref_audio ? double(s.ref_audio_t) : 0.0, s.has_guide ? time_span(s.guide_t) : 0.0);
  const bool has_pcrg_keep = s.has_guide && s.pcrg_active && count_kept(s.pcrg_keep) > 0;
  const bool has_pcrg_cache = s.has_guide && s.pcrg_active && count_kept(s.pcrg_cache) > 0;

  const auto guide_tail = [&]() -> std::span<const std::uint8_t> {
    if (!s.has_guide) return {};
    if (s.pcrg_active) return has_pcrg_cache ? s.pcrg_cache : std::span<const std::uint8_t>{};
    return s.guide_keep;
  }();
  const bool emit_guide_tail = s.has_guide && (!s.pcrg_active || has_pcrg_cache);

  if (has_pcrg_keep) seq.video_sparse(Kind::cond, s.guide_t, s.guide, ref_cursor, s.pcrg_keep, false);
  for (const CondVideoSlice& cv : s.cond_videos) {
    const double cond_t = target_cursor + frame_rescale * double(cv.frame_idx);
    seq.video(Kind::cond, cv.t, s.target, cond_t);
  }
  if (s.has_cond_audio && s.cond_audio_t > 0) {
    seq.audio(Kind::cond_audio, s.cond_audio_t, target_cursor, s.target.col_at.front(), s.target.col_at.back());
  }
  for (const Sheet& sh : s.sheets) {
    seq.video_sparse(Kind::ref_img, 1, frame_of(sh.h, sh.w), cursor, sh.keep);
    cursor += 1.0;
  }
  if (s.has_ref_audio && s.ref_audio_t > 0) {
    const Frame& audio_ref_frame = s.has_guide ? s.guide : s.target;
    seq.audio(Kind::ref_audio, s.ref_audio_t, ref_cursor, audio_ref_frame.col_at.front(), audio_ref_frame.col_at.back());
  }
  if (emit_guide_tail) seq.video_sparse(Kind::ref_img, s.guide_t, s.guide, ref_cursor, guide_tail, s.pcrg_active);
  if (s.audio_t > 0) seq.audio(Kind::audio, s.audio_t, target_cursor, s.target.col_at.front(), s.target.col_at.back());
  seq.video(Kind::video, s.video_t, s.target, target_cursor);

  PackedSequence out;
  out.layout = layout::regroup(seq.segments, seq.positions, s.prompt_tags);
  if (has_pcrg_keep) append_filtered(out.cond_video, s.guide_rows, s.pcrg_keep);
  for (const CondVideoSlice& cv : s.cond_videos)
    out.cond_video.insert(out.cond_video.end(), cv.rows.begin(), cv.rows.end());
  for (std::size_t si = 0; si < s.sheets.size(); ++si) append_filtered(out.cond_video, s.sheet_rows[si], s.sheets[si].keep);
  if (emit_guide_tail) append_filtered(out.cond_video, s.guide_rows, guide_tail);
  return out;
}

std::vector<std::vector<float>> build_sheet_rows(std::span<const Sheet> sheets, float visual_aug, std::uint64_t seed) {
  std::vector<std::vector<float>> out;
  out.reserve(sheets.size());
  for (const Sheet& s : sheets) {
    std::vector<float> rows = patchify(s.latent, 1, s.h, s.w);
    augment(rows, visual_aug, seed, cond_video_stream);
    out.push_back(std::move(rows));
  }
  return out;
}

void init_request_noise(model::Request& r, const Encoded& e, const Geometry& g, AudioMode eff_audio,
                        const h3_inputs& inputs, const PackSettings& settings, const LatentInit& init, bool allow_cfg) {
  const std::uint64_t seed = inputs.seed;
  r.text = e.prompt.states;
  r.visual_aug = settings.visual_aug, r.audio_aug = settings.audio_aug;
  r.video_t = g.video_t, r.video_h = g.height / latent_pixels, r.video_w = g.width / latent_pixels, r.audio_t = g.audio_t;
  const std::size_t video_floats = std::size_t(latent_channels) * r.video_t * r.video_h * r.video_w;
  const std::size_t audio_floats = std::size_t(audio_in) * audio_streams * r.audio_t;
  r.shift_video = settings.shift_video, r.shift_audio = settings.shift_audio;
  r.audio_scale = settings.shift_video / settings.shift_audio;

  r.noise_video = normal(video_floats, seed, noise_video_stream);
  if (!init.clean_video.empty()) {
    if (init.clean_video.size() != video_floats)
      fail("pack: init clean_video has " + std::to_string(init.clean_video.size()) + " floats, expected " +
           std::to_string(video_floats));
    r.clean_video.assign(init.clean_video.begin(), init.clean_video.end());
  } else {
    r.clean_video.assign(video_floats, 0.f);
  }
  if (audio_floats > 0) {
    r.noise_audio = normal(audio_floats, seed, noise_audio_stream);
    if (!init.clean_audio.empty() && eff_audio != AudioMode::forced) {
      if (init.clean_audio.size() != audio_floats)
        fail("pack: init clean_audio has " + std::to_string(init.clean_audio.size()) + " floats, expected " +
             std::to_string(audio_floats));
      r.clean_audio.assign(init.clean_audio.begin(), init.clean_audio.end());
      for (float& value : r.clean_audio) value *= r.audio_scale;
      r.mask_audio.clear();
    } else if (eff_audio == AudioMode::forced && g.reference_t > 0) {
      r.clean_audio = e.sound.target;
      for (float& value : r.clean_audio) value *= r.audio_scale;
      r.mask_audio.assign(audio_floats, 0.f);
    } else if (eff_audio == AudioMode::forced && g.cond_audio_t > 0) {
      r.clean_audio.assign(audio_floats, 0.f);
      r.mask_audio.assign(audio_floats, 1.f);
      for (int lane = 0; lane < audio_in * audio_streams; ++lane) {
        for (int k = 0; k < e.cond_audio_t && k < r.audio_t; ++k) {
          r.clean_audio[std::size_t(lane) * r.audio_t + k] = e.cond_audio[std::size_t(lane) * e.cond_audio_t + k] * r.audio_scale;
          r.mask_audio[std::size_t(lane) * r.audio_t + k] = 0.f;
        }
      }
    } else {
      r.clean_audio.assign(audio_floats, 0.f);
      r.mask_audio.clear();
    }
  }
  r.sigmas = settings.knots;
  r.video = noise_scaling(r.sigmas.front(), r.noise_video, r.clean_video);
  if (audio_floats > 0) r.audio = noise_scaling(r.sigmas.front(), r.noise_audio, r.clean_audio);

  r.sampler = settings.sampler;
  const int noises = model::noise_count(settings.sampler, int(r.sigmas.size()) - 1);
  for (int i = 0; i < noises; ++i) {
    r.step_noise_video.push_back(normal(video_floats, seed, step_noise_stream + 2 * i));
    if (audio_floats > 0) r.step_noise_audio.push_back(normal(audio_floats, seed, step_noise_stream + 2 * i + 1));
    else r.step_noise_audio.emplace_back();
  }
  if (allow_cfg) set_cfg_fields(r, e, inputs.cfg_scale);
}

}

model::Request pack(const Encoded& e, const h3_inputs& inputs, const PackSettings& settings) {
  return pack_with_geometry(e, geometry(inputs, settings), inputs, settings);
}

model::Request pack_with_geometry(const Encoded& e, const Geometry& g, const h3_inputs& inputs,
                                  const PackSettings& settings, const LatentInit& init) {
  check_pieces(e, g, settings.audio_mode);
  check_cond_pieces(e, g, inputs);
  check_knots(settings.knots, "pack");

  const std::span<const Sheet> sheets = encoded_sheets(e);
  const Frame target = frame_of(g.height / latent_pixels, g.width / latent_pixels);
  const bool has_guide = g.guide_frames > 0;
  const Frame guide = has_guide ? frame_of(e.guide.h, e.guide.w) : Frame{};
  const PcrgGuideMasks pcrg = has_guide ? split_pcrg_guide(e.guide, guide) : PcrgGuideMasks{};
  const AudioMode eff_audio = (g.audio_t <= 0) ? AudioMode::none : settings.audio_mode;
  const bool has_ref_audio = eff_audio != AudioMode::none && g.reference_t > 0;
  const bool has_cond_audio = g.audio_t > 0 && g.cond_audio_t > 0;
  const std::uint64_t seed = inputs.seed;

  std::vector<std::vector<float>> cond_row_owners;
  std::vector<CondVideoSlice> cond_videos;
  auto push_cf = [&](const CondFrame& cf) {
    std::vector<float> rows = patchify(cf.latent, cf.t, cf.h, cf.w);
    augment(rows, settings.visual_aug, seed, cond_video_stream);
    cond_row_owners.push_back(std::move(rows));
    cond_videos.push_back({cf.t, cf.frame_idx, cond_row_owners.back()});
  };
  if (inputs.first_frame != nullptr && inputs.first_frame_width > 0 && inputs.first_frame_height > 0 && e.first_frame)
    push_cf(*e.first_frame);
  if (g.cond_video_frames > 0 && e.cond_video)
    push_cf(*e.cond_video);
  if (inputs.last_frame != nullptr && inputs.last_frame_width > 0 && inputs.last_frame_height > 0 && e.last_frame)
    push_cf(*e.last_frame);

  std::vector<float> guide_rows;
  if (has_guide) {
    guide_rows = patchify(e.guide.latent, e.guide.t, e.guide.h, e.guide.w);
    augment(guide_rows, settings.visual_aug, seed, cond_video_stream);
  }
  const std::vector<std::vector<float>> sheet_rows = build_sheet_rows(sheets, settings.visual_aug, seed);

  PackedSequence packed = pack_sequence({
      .prompt_tags = e.prompt.tags,
      .sheets = sheets,
      .sheet_rows = sheet_rows,
      .target = target,
      .video_t = g.video_t,
      .audio_t = g.audio_t,
      .has_ref_audio = has_ref_audio,
      .ref_audio_t = g.reference_t,
      .has_guide = has_guide,
      .guide = guide,
      .guide_t = e.guide.t,
      .guide_rows = guide_rows,
      .guide_keep = e.guide.keep,
      .pcrg_active = pcrg.active,
      .pcrg_keep = pcrg.keep_only,
      .pcrg_cache = pcrg.cache_only,
      .rope_shift = 0.0,
      .cond_videos = cond_videos,
      .has_cond_audio = has_cond_audio,
      .cond_audio_t = has_cond_audio ? g.cond_audio_t : 0,
  });

  model::Request r;
  r.layout = std::move(packed.layout);
  r.cond_video = std::move(packed.cond_video);
  if (has_cond_audio) {
    r.cond_audio = audio_rows(e.cond_audio, e.cond_audio_t);
    augment(r.cond_audio, settings.audio_aug, seed, cond_audio_stream);
  }
  if (has_ref_audio) {
    std::vector<float> ref_rows = audio_rows(e.sound.reference, e.sound.reference_t);
    augment(ref_rows, settings.audio_aug, seed, cond_audio_stream);
    r.cond_audio.insert(r.cond_audio.end(), ref_rows.begin(), ref_rows.end());
  }
  init_request_noise(r, e, g, eff_audio, inputs, settings, init, true);
  return r;
}

int snap_window_tokens(int frames) {
  const int j = std::max(2, (frames - 5 + 8) / 17);
  return 5 * j + 2;
}

int window_pixel_frames(int latent_t) {
  if (latent_t <= 2) return 5;
  return (latent_t - 2) / 5 * 17 + 5;
}

int window_audio_ticks(int latent_t) {
  return int(std::nearbyint(double(window_pixel_frames(latent_t)) * frame_rescale));
}

std::vector<float> pyramid_weights(int len, bool is_first, bool is_last) {
  std::vector<float> w(std::max(0, len), 1.f);
  if (len <= 1) return w;
  const float mid = 0.5f * float(len + 1);
  for (int j = 0; j < len; ++j) {
    const float left = is_first ? mid : float(j + 1);
    const float right = is_last ? mid : float(len - j);
    w[j] = std::min({left, right, mid}) / mid;
  }
  return w;
}

namespace {

std::size_t estimate_single_pass_bytes(int total_video_t, int total_audio_t, int total_ref_audio_t,
                                       int video_h, int video_w) {
  const std::size_t patches = std::size_t(std::max(1, video_h / patch)) * std::size_t(std::max(1, video_w / patch));
  const std::size_t video_tokens = std::size_t(total_video_t) * patches;
  const std::size_t guide_tokens = total_ref_audio_t > 0 ? video_tokens : 0;
  const std::size_t audio_tokens = std::size_t(audio_streams) * std::size_t(total_audio_t + total_ref_audio_t);
  constexpr std::size_t k_text_tokens = 256;
  const std::size_t total_tokens = video_tokens + guide_tokens + patches + audio_tokens + k_text_tokens;
  const std::size_t est_arena_bytes = (std::size_t(400) << 20) + total_tokens * (std::size_t(78) << 10);
  return est_arena_bytes + (std::size_t(2560) << 20);
}

int choose_window_stride(int win_t, int window_overlap) {
  if (window_overlap > 0) {
    const int want_o = std::clamp(int(std::nearbyint(double(window_overlap) * 5.0 / 17.0)), 5, win_t - 5);
    return std::clamp(((win_t - want_o + 2) / 5) * 5, 5, win_t - 5);
  }
  if (win_t >= 27) return win_t - 12;
  if (win_t == 22) return 15;
  return std::max(5, ((win_t - 7) / 5) * 5);
}

Window build_window_span(int start_t, int win_t, int win_audio, int win_ref_audio,
                         int total_audio_t, int total_ref_audio_t, bool is_first, bool is_last) {
  const double origin = time_span(start_t);
  const auto audio_start = [&](int total_t, int span_t) {
    if (span_t <= 0) return 0;
    return is_last ? (total_t - span_t) : std::clamp(int(std::nearbyint(origin)), 0, total_t - span_t);
  };
  return Window{
      .video_begin = start_t, .video_len = win_t,
      .audio_begin = audio_start(total_audio_t, win_audio), .audio_len = win_audio,
      .ref_audio_begin = audio_start(total_ref_audio_t, win_ref_audio), .ref_audio_len = win_ref_audio,
      .time_origin = origin,
      .video_weights = pyramid_weights(win_t, is_first, is_last),
      .audio_weights = pyramid_weights(win_audio, is_first, is_last),
  };
}

struct WindowPackShared {
  const Encoded& e;
  const Geometry& g;
  std::span<const Sheet> sheets;
  const std::vector<std::vector<float>>& sheet_rows;
  const Frame& target;
  const Frame& guide;
  const PcrgGuideMasks& pcrg;
  const std::vector<float>& full_guide_rows;
  const std::vector<float>& full_ref_audio_rows;
  bool has_guide = false;
  bool has_ref_audio = false;
};

PackedWindow pack_single_window(const WindowPackShared& sh, const Window& win, const Prompt& win_prompt,
                                bool is_windowed, bool is_window_rope_global, bool has_custom_prompts) {
  if (win.video_begin < 0 || win.video_len <= 0 || win.video_begin + win.video_len > sh.g.video_t)
    fail("pack_windows: video window out of bounds");
  if (win.video_begin % 5 != 0 || (win.video_len >= 5 && (win.video_len - 2) % 5 != 0))
    fail("pack_windows: window violates MiniMax-H3 5-token phase invariant");
  if (win.audio_begin < 0 || win.audio_len < 0 || win.audio_begin + win.audio_len > sh.g.audio_t)
    fail("pack_windows: audio window out of bounds");
  if (sh.has_ref_audio && (win.ref_audio_begin < 0 || win.ref_audio_len < 0 || win.ref_audio_begin + win.ref_audio_len > sh.g.reference_t))
    fail("pack_windows: reference audio window out of bounds");

  const int guide_cells = sh.guide.rows * sh.guide.cols;
  const int g_len = sh.has_guide ? std::min(win.video_len, sh.e.guide.t) : 0;
  const int g_begin = !sh.has_guide ? 0
                                    : ((sh.e.guide.t == sh.g.video_t)
                                           ? win.video_begin
                                           : std::min(win.video_begin, ((sh.e.guide.t - g_len) / 5) * 5));
  const std::size_t g_tok_off = std::size_t(g_begin) * guide_cells;
  const std::size_t g_tok_cnt = std::size_t(g_len) * guide_cells;
  const std::span<const float> win_guide_rows =
      sh.has_guide ? std::span<const float>(sh.full_guide_rows.data() + g_tok_off * row_floats, g_tok_cnt * row_floats)
                   : std::span<const float>{};

  auto slice_mask = [&](const std::vector<std::uint8_t>& mask) -> std::span<const std::uint8_t> {
    if (!sh.has_guide || mask.empty()) return {};
    return std::span<const std::uint8_t>(mask.data() + g_tok_off, g_tok_cnt);
  };
  const std::span<const std::uint8_t> win_keep = slice_mask(sh.e.guide.keep);
  const std::span<const std::uint8_t> win_pcrg_keep = sh.pcrg.active ? slice_mask(sh.pcrg.keep_only) : std::span<const std::uint8_t>{};
  const std::span<const std::uint8_t> win_pcrg_cache = sh.pcrg.active ? slice_mask(sh.pcrg.cache_only) : std::span<const std::uint8_t>{};

  if (is_windowed && sh.has_guide && !win_keep.empty() && !sh.pcrg.active && count_kept(win_keep) == 0)
    fail("pack_windows: non-uniform sparse guide dropping is not supported with windowed MultiDiffusion; pass --ref-tokens full or increase --window-frames");

  PackedSequence packed = pack_sequence({
      .prompt_tags = win_prompt.tags, .sheets = sh.sheets, .sheet_rows = sh.sheet_rows, .target = sh.target,
      .video_t = win.video_len, .audio_t = win.audio_len, .has_ref_audio = sh.has_ref_audio,
      .ref_audio_t = win.ref_audio_len, .has_guide = sh.has_guide, .guide = sh.guide, .guide_t = g_len,
      .guide_rows = win_guide_rows, .guide_keep = win_keep, .pcrg_active = sh.pcrg.active,
      .pcrg_keep = win_pcrg_keep, .pcrg_cache = win_pcrg_cache,
      .rope_shift = is_window_rope_global ? win.time_origin : 0.0,
  });

  PackedWindow pw;
  pw.layout = std::move(packed.layout);
  pw.cond_video = std::move(packed.cond_video);
  if (has_custom_prompts) pw.text = win_prompt.states;
  if (sh.has_ref_audio && win.ref_audio_len > 0) {
    pw.cond_audio.reserve(std::size_t(audio_streams) * win.ref_audio_len * audio_in);
    for (int st = 0; st < audio_streams; ++st) {
      const std::size_t off = (std::size_t(st) * sh.e.sound.reference_t + win.ref_audio_begin) * audio_in;
      const std::size_t cnt = std::size_t(win.ref_audio_len) * audio_in;
      pw.cond_audio.insert(pw.cond_audio.end(), sh.full_ref_audio_rows.begin() + off,
                           sh.full_ref_audio_rows.begin() + off + cnt);
    }
  }
  return pw;
}

}

WindowPlan plan_windows(int total_video_t, int total_audio_t, int total_ref_audio_t,
                        int window_frames, int window_overlap, std::size_t effective_vram_budget,
                        int video_h, int video_w) {
  auto single = [&] {
    Window w = build_window_span(0, total_video_t, total_audio_t, total_ref_audio_t,
                                 total_audio_t, total_ref_audio_t, true, true);
    return WindowPlan{.window_t = total_video_t, .stride_t = total_video_t, .overlap_t = 0, .windows = {std::move(w)}};
  };
  if (total_video_t < 12 || (total_video_t - 2) % 5 != 0) return single();

  int win_t = 0;
  bool auto_windowed = false;
  std::size_t est_single_pass_bytes = 0;
  if (window_frames > 0) {
    win_t = snap_window_tokens(window_frames);
  } else {
    est_single_pass_bytes = estimate_single_pass_bytes(total_video_t, total_audio_t, total_ref_audio_t, video_h, video_w);
    if (effective_vram_budget == 0 || est_single_pass_bytes <= effective_vram_budget) return single();
    auto_windowed = true;
    win_t = effective_vram_budget >= (std::size_t(14) << 30) ? 42
                                                             : (effective_vram_budget >= (std::size_t(9) << 30) ? 27 : 22);
  }
  if (total_video_t <= win_t) return single();

  const int stride_t = choose_window_stride(win_t, window_overlap);
  std::vector<int> starts;
  for (int s = 0; s + win_t < total_video_t; s += stride_t) starts.push_back(s);
  const int last_s = total_video_t - win_t;
  if (starts.empty() || starts.back() != last_s) starts.push_back(last_s);

  const int win_audio = total_audio_t > 0 ? std::min(total_audio_t, window_audio_ticks(win_t)) : 0;
  const int win_ref_audio = total_ref_audio_t > 0 ? std::min(total_ref_audio_t, window_audio_ticks(win_t)) : 0;

  WindowPlan plan{.window_t = win_t, .stride_t = stride_t, .overlap_t = win_t - stride_t,
                  .auto_windowed = auto_windowed, .est_single_pass_bytes = est_single_pass_bytes};
  plan.windows.reserve(starts.size());
  for (std::size_t i = 0; i < starts.size(); ++i) {
    plan.windows.push_back(build_window_span(starts[i], win_t, win_audio, win_ref_audio,
                                             total_audio_t, total_ref_audio_t, i == 0, i + 1 == starts.size()));
  }
  return plan;
}

std::vector<std::string> split_prompt_for_windows(std::string_view prompt, const WindowPlan& plan) {
  const std::size_t n_win = plan.windows.size();
  if (n_win <= 1 || prompt.empty()) return {};

  auto trim = [](std::string_view sv) -> std::string_view {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) sv.remove_suffix(1);
    return sv;
  };

  const std::string_view sep = (prompt.find(" || ") != std::string_view::npos)
                                   ? std::string_view(" || ")
                                   : ((prompt.find('\n') == std::string_view::npos &&
                                       prompt.find(" | ") != std::string_view::npos)
                                          ? std::string_view(" | ")
                                          : std::string_view{});
  if (sep.empty()) return {};

  std::vector<std::string> parts;
  std::size_t pos = 0;
  while (pos <= prompt.size()) {
    const std::size_t next = prompt.find(sep, pos);
    const std::string_view seg = trim(next == std::string_view::npos ? prompt.substr(pos) : prompt.substr(pos, next - pos));
    if (!seg.empty()) parts.push_back(std::string(seg));
    if (next == std::string_view::npos) break;
    pos = next + sep.size();
  }
  if (parts.size() < 2) return {};

  std::vector<std::string> out(n_win);
  for (std::size_t wi = 0; wi < n_win; ++wi) out[wi] = parts[std::min(wi, parts.size() - 1)];
  return out;
}

WindowPackContext pack_windows(const Encoded& e, const h3_inputs& inputs, const PackSettings& settings,
                               const WindowPlan& plan, bool is_window_rope_global,
                               std::span<const Prompt> window_prompts) {
  const Geometry g = geometry(inputs, settings);
  check_pieces(e, g, settings.audio_mode);
  check_knots(settings.knots, "pack_windows");
  if (plan.windows.empty()) fail("pack_windows: empty window plan");
  if (plan.is_windowed() && inputs.cfg_scale > 1.0f)
    fail("pack_windows: CFG (--cfg > 1.0) is not supported with windowed MultiDiffusion; use --cfg 1.0 or increase --window-frames");
  const bool has_hard_cond =
      (inputs.first_frame != nullptr && inputs.first_frame_width > 0 && inputs.first_frame_height > 0) ||
      (inputs.last_frame != nullptr && inputs.last_frame_width > 0 && inputs.last_frame_height > 0) ||
      g.cond_video_frames > 0 || g.cond_audio_t > 0;
  if (has_hard_cond)
    fail("pack_windows: first_frame/last_frame/cond_video/cond_audio are not supported with windowed MultiDiffusion; increase --window-frames or --vram-budget");
  if (!window_prompts.empty() && window_prompts.size() != plan.windows.size())
    fail("pack_windows: window_prompts size must match plan.windows size");

  const std::span<const Sheet> sheets = encoded_sheets(e);
  const Frame target = frame_of(g.height / latent_pixels, g.width / latent_pixels);
  const bool has_guide = g.guide_frames > 0;
  const Frame guide = has_guide ? frame_of(e.guide.h, e.guide.w) : Frame{};
  const PcrgGuideMasks pcrg = has_guide ? split_pcrg_guide(e.guide, guide) : PcrgGuideMasks{};
  const AudioMode eff_audio = (g.audio_t <= 0) ? AudioMode::none : settings.audio_mode;
  const bool has_ref_audio = eff_audio != AudioMode::none && g.reference_t > 0;
  const std::uint64_t seed = inputs.seed;

  std::vector<float> full_guide_rows;
  if (has_guide) {
    full_guide_rows = patchify(e.guide.latent, e.guide.t, e.guide.h, e.guide.w);
    augment(full_guide_rows, settings.visual_aug, seed, cond_video_stream);
  }
  const std::vector<std::vector<float>> sheet_rows_list = build_sheet_rows(sheets, settings.visual_aug, seed);
  std::vector<float> full_ref_audio_rows;
  if (has_ref_audio) {
    full_ref_audio_rows = audio_rows(e.sound.reference, e.sound.reference_t);
    augment(full_ref_audio_rows, settings.audio_aug, seed, cond_audio_stream);
  }

  const WindowPackShared shared{e, g, sheets, sheet_rows_list, target, guide, pcrg,
                                full_guide_rows, full_ref_audio_rows, has_guide, has_ref_audio};
  WindowPackContext ctx;
  ctx.windows.reserve(plan.windows.size());
  for (std::size_t wi = 0; wi < plan.windows.size(); ++wi) {
    const Prompt& win_prompt = window_prompts.empty() ? e.prompt : window_prompts[wi];
    PackedWindow pw = pack_single_window(shared, plan.windows[wi], win_prompt,
                                         plan.is_windowed(), is_window_rope_global, !window_prompts.empty());
    if (plan.is_windowed() && !ctx.windows.empty() &&
        (pw.cond_video.size() != ctx.windows.front().cond_video.size() ||
         (window_prompts.empty() && pw.layout.rows != ctx.windows.front().layout.rows)))
      fail("pack_windows: non-uniform sparse guide dropping is not supported with windowed MultiDiffusion; pass --ref-tokens full or increase --window-frames");
    ctx.windows.push_back(std::move(pw));
  }

  init_request_noise(ctx.base_request, e, g, eff_audio, inputs, settings, LatentInit{}, !plan.is_windowed());
  return ctx;
}

layout::Layout pack_uncond_layout(const layout::Layout& cond_layout, const Prompt& prompt_neg) {
  if (cond_layout.segments.empty() || cond_layout.segments.front().kind != Kind::text)
    fail("pack_uncond_layout: conditional layout must begin with a text segment");
  const int neg_rows = int(prompt_neg.tags.size());
  if (neg_rows <= 0 || prompt_neg.states.size() != std::size_t(neg_rows) * model::text_dim)
    fail("pack_uncond_layout: negative prompt needs positive rows and 5120-wide states");
  const int cond_text_rows = cond_layout.segments.front().end - cond_layout.segments.front().begin;
  const double delta_t = double(neg_rows - cond_text_rows);

  std::vector<Segment> segments;
  segments.reserve(cond_layout.segments.size());
  std::vector<double> positions;
  const int new_total = cond_layout.rows - cond_text_rows + neg_rows;
  positions.reserve(std::size_t(new_total) * 3);

  segments.push_back({0, neg_rows, Kind::text, 0, 0, 0, false});
  for (int i = 0; i < neg_rows; ++i) positions.insert(positions.end(), {double(i), 0.0, 0.0});

  int row_cursor = neg_rows;
  for (std::size_t si = 1; si < cond_layout.segments.size(); ++si) {
    const Segment& s = cond_layout.segments[si];
    const int n = s.end - s.begin;
    segments.push_back({row_cursor, row_cursor + n, s.kind, s.t, s.h, s.w, s.is_sparse});
    for (int r_in = s.begin; r_in < s.end; ++r_in) {
      const int er = cond_layout.engine_row[r_in];
      const double* p = cond_layout.positions.data() + std::size_t(er) * 3;
      positions.insert(positions.end(), {p[0] + delta_t, p[1], p[2]});
    }
    row_cursor += n;
  }
  return layout::regroup(segments, positions, prompt_neg.tags);
}

std::vector<float> extend_intermediate_sigmas(std::span<const float> sigmas, const ExtendSigmas& spec) {
  if (spec.steps < 1) fail("extend_intermediate_sigmas: steps must be at least 1");
  if (spec.steps == 1 || sigmas.size() < 2) return {sigmas.begin(), sigmas.end()};
  const double start_limit = spec.start_at_sigma < 0.f ? std::numeric_limits<double>::infinity()
                                                       : double(spec.start_at_sigma);
  const double end_limit = double(spec.end_at_sigma);
  std::vector<double> spacing;
  spacing.reserve(std::size_t(spec.steps - 1));
  for (int k = 1; k < spec.steps; ++k) {
    const double x = double(k) / double(spec.steps);
    double w = x;
    if (spec.spacing == ExtendSpacing::cosine) w = std::sin(x * std::numbers::pi / 2.0);
    else if (spec.spacing == ExtendSpacing::sine) w = 1.0 - std::cos(x * std::numbers::pi / 2.0);
    spacing.push_back(w);
  }
  std::vector<float> out;
  out.reserve(sigmas.size() * std::size_t(spec.steps));
  for (std::size_t i = 0; i + 1 < sigmas.size(); ++i) {
    const float cur = sigmas[i], nxt = sigmas[i + 1];
    out.push_back(cur);
    if (double(cur) >= end_limit && double(cur) <= start_limit) {
      for (double w : spacing) out.push_back(static_cast<float>(w * (double(nxt) - double(cur)) + double(cur)));
    }
  }
  out.push_back(sigmas.back());
  return out;
}

namespace {

double betacf(double a, double b, double x) {
  constexpr int max_iter = 200;
  constexpr double eps = 3e-14, fpmin = 1e-30;
  const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
  double c = 1.0, d = 1.0 - qab * x / qap;
  if (std::abs(d) < fpmin) d = fpmin;
  d = 1.0 / d;
  double h = d;
  for (int m = 1; m <= max_iter; ++m) {
    const double m2 = 2.0 * m;
    double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
    d = 1.0 + aa * d;
    if (std::abs(d) < fpmin) d = fpmin;
    c = 1.0 + aa / c;
    if (std::abs(c) < fpmin) c = fpmin;
    d = 1.0 / d;
    h *= d * c;
    aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
    d = 1.0 + aa * d;
    if (std::abs(d) < fpmin) d = fpmin;
    c = 1.0 + aa / c;
    if (std::abs(c) < fpmin) c = fpmin;
    d = 1.0 / d;
    const double del = d * c;
    h *= del;
    if (std::abs(del - 1.0) <= eps) break;
  }
  return h;
}

double betainc(double a, double b, double x) {
  if (x <= 0.0) return 0.0;
  if (x >= 1.0) return 1.0;
  const double bt = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
                             a * std::log(x) + b * std::log(1.0 - x));
  if (x < (a + 1.0) / (a + b + 2.0)) return bt * betacf(a, b, x) / a;
  return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

double beta_ppf(double p, double a, double b) {
  if (p <= 0.0) return 0.0;
  if (p >= 1.0) return 1.0;
  double lo = 0.0, hi = 1.0;
  for (int it = 0; it < 64; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (betainc(a, b, mid) < p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

std::vector<float> beta_sigmas(int steps, float shift_video, double alpha, double beta) {
  constexpr int total_timesteps = 999;  // len(ModelSamplingAV.sigmas) - 1 == 1000 - 1
  const auto sigma_at = [&](int idx) -> float {
    const double t = double(idx + 1) / 1000.0;
    const double s = double(shift_video);
    return static_cast<float>((s * t) / (1.0 + (s - 1.0) * t));
  };
  std::vector<float> sigs;
  sigs.reserve(std::size_t(steps) + 1);
  int last_t = -1;
  for (int i = 0; i < steps; ++i) {
    const double u = 1.0 - double(i) / double(steps);
    const int t = std::clamp(static_cast<int>(std::nearbyint(beta_ppf(u, alpha, beta) * total_timesteps)), 0,
                             total_timesteps);
    if (t != last_t) sigs.push_back(sigma_at(t));
    last_t = t;
  }
  sigs.push_back(0.f);
  return sigs;
}

}  // namespace

std::vector<float> build_sigmas(model::Sampler sampler, Scheduler scheduler, int steps, float shift_video,
                                float denoise, const ExtendSigmas& extend) {
  if (!std::isfinite(denoise) || denoise <= 0.f || denoise > 1.f)
    fail("build_sigmas: denoise must be in (0, 1]");
  if (!(shift_video > 0.f)) fail("build_sigmas: shift_video must be positive");
  std::vector<float> sigmas;
  if (scheduler == Scheduler::native_flow && sampler == model::Sampler::piflow) {
    if (denoise < 1.f) fail("build_sigmas: piflow sampler does not support partial --denoise");
    sigmas = piflow_sigmas(steps > 0 ? steps : 4, shift_video);
  } else if (steps <= 0 && scheduler == Scheduler::native_flow && denoise >= 1.f) {
    sigmas = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
  } else {
    const int want_steps = steps > 0 ? steps : 6;
    const int total_steps =
        denoise < 1.f ? std::max(want_steps, static_cast<int>(std::floor(double(want_steps) / double(denoise) + 1e-6)))
                      : want_steps;
    if (scheduler == Scheduler::native_flow) {
      sigmas.reserve(std::size_t(total_steps) + 1);
      const float s = shift_video;
      for (int i = 0; i < total_steps; ++i) {
        const float t = 1.f - float(i) / float(total_steps);
        sigmas.push_back((s * t) / (1.f + (s - 1.f) * t));
      }
      sigmas.push_back(0.f);
    } else if (scheduler == Scheduler::beta) {
      sigmas = beta_sigmas(total_steps, shift_video, 0.6, 0.6);
    } else {
      sigmas = beta_sigmas(total_steps, shift_video, 0.5, 0.7);
    }
    if (denoise < 1.f && sigmas.size() > std::size_t(want_steps) + 1) {
      const std::size_t drop = sigmas.size() - (std::size_t(want_steps) + 1);
      sigmas.erase(sigmas.begin(), sigmas.begin() + std::ptrdiff_t(drop));
    }
  }
  return extend_intermediate_sigmas(sigmas, extend);
}

std::vector<float> piflow_sigmas(int steps, float shift_video, float max_raw_t,
                                 float final_step_size_scale, float min_raw_t) {
  if (steps < 1) fail("piflow_sigmas: steps must be at least 1");
  if (!(shift_video > 0.f)) fail("piflow_sigmas: shift_video must be positive");
  if (!(final_step_size_scale > 0.f)) fail("piflow_sigmas: final_step_size_scale must be positive");
  if (max_raw_t <= 0.f) max_raw_t = (steps <= 2) ? 0.93f : (steps == 4 ? 0.96f : 1.0f);
  if (min_raw_t < 0.f || max_raw_t > 1.f || min_raw_t >= max_raw_t)
    fail("piflow_sigmas: require 0 <= min_raw_t < max_raw_t <= 1");

  const float end_t = (max_raw_t - min_raw_t) * final_step_size_scale /
                          (float(steps - 1) + final_step_size_scale) +
                      min_raw_t;
  std::vector<float> sigmas;
  sigmas.reserve(std::size_t(steps) + 1);
  for (int i = 0; i < steps; ++i) {
    const float raw_t =
        (steps == 1) ? max_raw_t : max_raw_t + (end_t - max_raw_t) * (float(i) / float(steps - 1));
    const float shifted = (shift_video * raw_t) / (1.f + (shift_video - 1.f) * raw_t);
    sigmas.push_back(shifted);
  }
  sigmas.push_back(0.f);
  for (std::size_t i = 1; i < sigmas.size(); ++i)
    if (!(sigmas[i] < sigmas[i - 1]))
      fail("piflow_sigmas: parameters produced a non-strictly-decreasing sigma schedule");
  return sigmas;
}

}
