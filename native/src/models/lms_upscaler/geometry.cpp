#include "models/lms_upscaler/geometry.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace h3::lms_upscaler {
namespace {

int align_pixels(double pixels) {
  if (!(pixels > 0.0) || pixels > std::numeric_limits<int>::max() - 32)
    throw std::runtime_error("lms_upscaler: invalid target dimension");
  const int lo = int(pixels / 32);
  const double fraction = pixels / 32 - lo;
  const int grid = lo + (fraction > 0.5 || (fraction == 0.5 && lo % 2 != 0));
  return std::max(16, grid * 32);
}

}

Target target(int h_in, int w_in, double width_pixels, double height_pixels) {
  if (h_in <= 0 || w_in <= 0) throw std::runtime_error("lms_upscaler: invalid source geometry");
  const int width = align_pixels(width_pixels), height = align_pixels(height_pixels);
  const double scale = (width_pixels / (16.0 * w_in) + height_pixels / (16.0 * h_in)) / 2;
  if (scale < 1.0 && (width / 16 < w_in || height / 16 < h_in))
    throw std::runtime_error("lms_upscaler: target would downscale the source");
  return {width, height, scale};
}

Target target_mp(int h_in, int w_in, double megapixels) {
  if (h_in <= 0 || w_in <= 0) throw std::runtime_error("lms_upscaler: invalid source geometry");
  const double aspect = double(w_in) / h_in;
  const double height = std::sqrt(megapixels * 1024 * 1024 / aspect);
  return target(h_in, w_in, height * aspect, height);
}

int Segment::input_frame(int i, int frames) const {
  return std::clamp(lo + i - overlap, 0, frames - 1);
}

float Segment::weight(int t) const {
  if (t < start) return float(t - out_start + 1) / float(start - out_start + 1);
  if (t >= end) return float(out_end - t) / float(out_end - end + 1);
  return 1.f;
}

std::vector<Segment> segments(int t, int overlap, bool chunking) {
  if (t <= 0 || overlap < 0 || t > std::numeric_limits<int>::max() - 2LL * overlap)
    throw std::runtime_error("lms_upscaler: invalid temporal geometry");
  if (!chunking || t <= k_chunk) return {{0, t, 0, t, 0, t, 0}};
  std::vector<Segment> out;
  for (int start = 0; start < t;) {
    const int end = start + std::min(t - start, k_chunk);
    const int out_start = std::max(0, start - overlap);
    const int out_end = std::min(t, end + overlap);
    const int lo = std::max(0, out_start - overlap);
    const int hi = out_end + overlap;
    out.push_back({lo, hi, out_start, out_end, start, end, overlap});
    start = end;
  }
  return out;
}

void Segment::extract(std::span<const float> in, Shape shape, Domain domain, std::vector<float>& out) const {
  const std::size_t hw = std::size_t(shape.h) * shape.w;
  out.resize(std::size_t(shape.c) * frames() * hw);
  for (int c = 0; c < shape.c; ++c) {
    for (int i = 0; i < frames(); ++i) {
      const auto a = in.data() + (std::size_t(c) * shape.t + input_frame(i, shape.t)) * hw;
      auto* b = out.data() + (std::size_t(c) * frames() + i) * hw;
      if (domain == Domain::vae_raw) {
        for (std::size_t p = 0; p < hw; ++p) b[p] = normalize(a[p], c);
      } else {
        std::copy_n(a, hw, b);
      }
    }
  }
}

void Segment::accumulate(std::span<const float> in, Shape shape, std::span<float> weights, std::span<float> out) const {
  const std::size_t hw = std::size_t(shape.h) * shape.w;
  for (int t = out_start; t < out_end; ++t) {
    const float w = weight(t);
    weights[t] += w;
    const int i = valid_from() + t - out_start;
    for (int c = 0; c < shape.c; ++c) {
      const auto a = in.data() + (std::size_t(c) * frames() + i) * hw;
      auto* b = out.data() + (std::size_t(c) * shape.t + t) * hw;
      for (std::size_t p = 0; p < hw; ++p) b[p] += a[p] * w;
    }
  }
}

void finish(std::span<const float> weights, Shape shape, Domain domain, std::span<float> output) {
  const std::size_t hw = std::size_t(shape.h) * shape.w;
  for (int c = 0; c < shape.c; ++c) {
    for (int t = 0; t < shape.t; ++t) {
      auto* frame = output.data() + (std::size_t(c) * shape.t + t) * hw;
      const float inv = 1.f / std::max(1e-8f, weights[t]);
      for (std::size_t p = 0; p < hw; ++p) {
        const float x = frame[p] * inv;
        frame[p] = domain == Domain::vae_raw ? denormalize(x, c) : x;
      }
    }
  }
}

}
