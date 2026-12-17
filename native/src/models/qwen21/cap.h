#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace h3::qwen21_dit::cap {

enum class Mode { flowedit_fresh, unified_lambda, code_only };
enum class Pool { maximum, average };

struct Options {
  Mode mode = Mode::flowedit_fresh;
  int steps = 28, start_step = 6;
  float beta = 0.65f, lam = 0.45f;
  float src_cfg = 1.5f, tar_cfg = 4.f;
  bool is_local = true;
  std::uint64_t seed = 42;

  void validate() const {
    if (steps < 1 || steps > 60 || start_step < 0 || start_step > steps)
      throw std::invalid_argument("cap_ti2i: require steps in 1..60 and start_step in 0..steps");
    if (!(beta >= 0.f && beta <= 1.f && lam >= 0.f && lam <= 1.f))
      throw std::invalid_argument("cap_ti2i: beta and lam must be in [0,1]");
    if (!std::isfinite(src_cfg) || !std::isfinite(tar_cfg) || src_cfg < 0.f || tar_cfg < 0.f)
      throw std::invalid_argument("cap_ti2i: src_cfg and tar_cfg must be finite and nonnegative");
  }

  bool copy_draft(bool all_white) const {
    return mode == Mode::code_only || (start_step == steps && beta == 1.f && (!is_local || all_white));
  }

  bool needs_cfg() const { return src_cfg != 1.f || tar_cfg != 1.f; }
};

inline std::vector<float> pool(std::span<const std::uint8_t> gray, int h, int w, int oh, int ow, Pool kind) {
  if (h <= 0 || w <= 0 || oh <= 0 || ow <= 0 || oh > h || ow > w || gray.size() != std::size_t(h) * w)
    throw std::invalid_argument("cap_ti2i: invalid mask dimensions");
  std::vector<float> out(std::size_t(oh) * ow);
  for (int y = 0; y < oh; ++y) {
    const int y0 = y * h / oh, y1 = ((y + 1) * h + oh - 1) / oh;
    for (int x = 0; x < ow; ++x) {
      const int x0 = x * w / ow, x1 = ((x + 1) * w + ow - 1) / ow;
      int value = 0;
      for (int j = y0; j < y1; ++j) {
        for (int i = x0; i < x1; ++i) {
          const int pixel = gray[std::size_t(j) * w + i];
          value = kind == Pool::maximum ? std::max(value, pixel) : value + pixel;
        }
      }
      const int count = kind == Pool::maximum ? 1 : (y1 - y0) * (x1 - x0);
      out[std::size_t(y) * ow + x] = float(value) / (255.f * count);
    }
  }
  return out;
}

inline std::vector<float> transpose(std::span<const float> in, int rows, int cols) {
  if (rows <= 0 || cols <= 0 || in.size() != std::size_t(rows) * cols)
    throw std::invalid_argument("cap_ti2i: invalid latent layout");
  std::vector<float> out(in.size());
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < cols; ++c)
      out[std::size_t(c) * rows + r] = in[std::size_t(r) * cols + c];
  return out;
}

inline void init_anchor(std::span<float> draft, std::span<const float> src, std::span<const float> mask,
                        const Options& opt) {
  if (mask.empty() || draft.size() != src.size() || src.size() % mask.size() != 0)
    throw std::invalid_argument("cap_ti2i: invalid anchor dimensions");
  for (std::size_t i = 0; i < src.size(); ++i) {
    const float m = opt.is_local ? mask[i % mask.size()] : 1.f;
    const float anchor = src[i] + m * opt.beta * (draft[i] - src[i]);
    draft[i] = opt.is_local && opt.start_step == opt.steps ? m * anchor + (1.f - m) * src[i] : anchor;
  }
}

inline std::vector<float> lambda_map(std::span<const float> mask, std::span<const float> face, float lam) {
  if (!face.empty() && face.size() != mask.size())
    throw std::invalid_argument("cap_ti2i: face mask size mismatch");
  std::vector<float> out(mask.size());
  for (std::size_t i = 0; i < mask.size(); ++i) {
    const float base = lam + (std::max(lam, 0.36f) - lam) * (face.empty() ? 0.f : face[i]);
    out[i] = mask[i] * base + (1.f - mask[i]);
  }
  return out;
}

inline bool needs_source(Mode mode, std::span<const float> lambda) {
  return mode == Mode::flowedit_fresh ||
         std::any_of(lambda.begin(), lambda.end(), [](float l) { return l != 0.f; });
}

inline std::uint32_t fresh_seed(std::uint64_t seed, int i) {
  return static_cast<std::uint32_t>((seed + 1009ull * (i + 1)) & 0xffffffffu);
}

inline void noise(std::span<float> out, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.f, 1.f);
  for (float& value : out) value = normal(rng);
}

inline std::vector<float> make_noise(const Options& opt, std::size_t count) {
  const bool fresh = opt.mode == Mode::flowedit_fresh;
  const int draws = fresh ? opt.steps - opt.start_step : 1;
  std::vector<float> out(count * draws);
  for (int i = 0; i < draws; ++i)
    noise(std::span<float>(out).subspan(i * count, count), fresh ? fresh_seed(opt.seed, opt.start_step + i) : opt.seed);
  return out;
}

}  // namespace h3::qwen21_dit::cap
