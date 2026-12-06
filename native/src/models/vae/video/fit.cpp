#include "models/vae/video/config.h"
#include "models/vae/video/vae.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>

namespace h3::vae {
namespace {

constexpr int k_precision_bits = 32 - 8 - 2;

template <class F>
void parallel_for(int n, F&& body) {
  const int threads = std::max(1, std::min<int>(n, static_cast<int>(std::thread::hardware_concurrency())));
  if (threads == 1) {
    for (int i = 0; i < n; ++i) body(i);
    return;
  }
  std::vector<std::jthread> pool;
  pool.reserve(std::size_t(threads));
  for (int t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
      for (int i = t; i < n; i += threads) body(i);
    });
}

template <class F>
void run_rows(int n, bool parallel, F&& body) {
  if (parallel) parallel_for(n, std::forward<F>(body));
  else for (int i = 0; i < n; ++i) body(i);
}

double sinc(double x) { return x == 0.0 ? 1.0 : std::sin(x * std::numbers::pi) / (x * std::numbers::pi); }
double lanczos(double x) { return -3.0 <= x && x < 3.0 ? sinc(x) * sinc(x / 3) : 0.0; }

struct Taps {
  int size = 0;
  std::vector<int> first, count, weight;
};

Taps make_taps(int in, int out) {
  const double scale = static_cast<double>(in) / out, filterscale = std::max(scale, 1.0), support = 3.0 * filterscale;
  Taps t;
  t.size = static_cast<int>(std::ceil(support)) * 2 + 1;
  t.first.resize(out), t.count.resize(out), t.weight.assign(std::size_t(out) * t.size, 0);
  std::vector<double> k(t.size);
  for (int i = 0; i < out; ++i) {
    const double center = (i + 0.5) * scale, ss = 1.0 / filterscale;
    const int lo = std::max(static_cast<int>(center - support + 0.5), 0);
    const int n = std::min(static_cast<int>(center + support + 0.5), in) - lo;
    double total = 0.0;
    for (int x = 0; x < n; ++x) total += k[x] = lanczos((x + lo - center + 0.5) * ss);
    for (int x = 0; x < n; ++x) {
      const double v = total != 0.0 ? k[x] / total : k[x];
      t.weight[std::size_t(i) * t.size + x] =
          static_cast<int>(v < 0 ? -0.5 + v * (1 << k_precision_bits) : 0.5 + v * (1 << k_precision_bits));
    }
    t.first[i] = lo, t.count[i] = n;
  }
  return t;
}

std::uint8_t clip8(int v) { return static_cast<std::uint8_t>(std::clamp(v >> k_precision_bits, 0, 255)); }

void resample_rows(const std::uint8_t* in, int in_w, int rows, const Taps& t, int out_w, std::uint8_t* out, bool parallel) {
  run_rows(rows, parallel, [&](int y) {
    const std::uint8_t* src = in + std::size_t(y) * in_w * k_rgb_channels;
    std::uint8_t* dst = out + std::size_t(y) * out_w * k_rgb_channels;
    for (int x = 0; x < out_w; ++x) {
      const int* k = &t.weight[std::size_t(x) * t.size];
      for (int c = 0; c < k_rgb_channels; ++c) {
        int sum = 1 << (k_precision_bits - 1);
        for (int i = 0; i < t.count[x]; ++i) sum += src[(t.first[x] + i) * k_rgb_channels + c] * k[i];
        dst[x * k_rgb_channels + c] = clip8(sum);
      }
    }
  });
}

void resample_columns(const std::uint8_t* in, int w, const Taps& t, int out_h, std::uint8_t* out, bool parallel) {
  run_rows(out_h, parallel, [&](int y) {
    const int* k = &t.weight[std::size_t(y) * t.size];
    std::uint8_t* dst = out + std::size_t(y) * w * k_rgb_channels;
    for (int x = 0; x < w * k_rgb_channels; ++x) {
      int sum = 1 << (k_precision_bits - 1);
      for (int i = 0; i < t.count[y]; ++i) sum += in[std::size_t(t.first[y] + i) * w * k_rgb_channels + x] * k[i];
      dst[x] = clip8(sum);
    }
  });
}

struct LanczosPlan {
  int width = 0, height = 0, w = 0, h = 0;
  bool rows_first = true;
  Taps tx, ty;
};

LanczosPlan make_lanczos_plan(int width, int height, int w, int h) {
  LanczosPlan p;
  p.width = width, p.height = height, p.w = w, p.h = h;
  p.rows_first = !(height - h > 0 && height - h > (width - w) * 2);
  if (w != width) p.tx = make_taps(width, w);
  if (h != height) p.ty = make_taps(height, h);
  return p;
}

void lanczos_into(const std::uint8_t* rgb, const LanczosPlan& p, std::uint8_t* out, std::vector<std::uint8_t>& mid, bool parallel) {
  const bool do_x = p.w != p.width, do_y = p.h != p.height;
  if (!do_x && !do_y) { std::copy(rgb, rgb + std::size_t(p.h) * p.w * k_rgb_channels, out); return; }
  if (!do_y) { resample_rows(rgb, p.width, p.height, p.tx, p.w, out, parallel); return; }
  if (!do_x) { resample_columns(rgb, p.width, p.ty, p.h, out, parallel); return; }
  if (p.rows_first) {
    mid.resize(std::size_t(p.height) * p.w * k_rgb_channels);
    resample_rows(rgb, p.width, p.height, p.tx, p.w, mid.data(), parallel);
    resample_columns(mid.data(), p.w, p.ty, p.h, out, parallel);
  } else {
    mid.resize(std::size_t(p.h) * p.width * k_rgb_channels);
    resample_columns(rgb, p.width, p.ty, p.h, mid.data(), parallel);
    resample_rows(mid.data(), p.width, p.h, p.tx, p.w, out, parallel);
  }
}

void area_into(const std::uint8_t* rgb, int width, int height, int w, int h, std::uint8_t* out, bool parallel) {
  run_rows(h, parallel, [&](int oy) {
    const int y0 = oy * height / h, y1 = ((oy + 1) * height + h - 1) / h;
    for (int ox = 0; ox < w; ++ox) {
      const int x0 = ox * width / w, x1 = ((ox + 1) * width + w - 1) / w;
      for (int c = 0; c < k_rgb_channels; ++c) {
        float sum = 0.f;
        for (int y = y0; y < y1; ++y)
          for (int x = x0; x < x1; ++x)
            sum += static_cast<float>(rgb[(std::size_t(y) * width + x) * k_rgb_channels + c]) / 255.f;
        const float mean = sum / static_cast<float>(y1 - y0) / static_cast<float>(x1 - x0);
        out[(std::size_t(oy) * w + ox) * k_rgb_channels + c] = static_cast<std::uint8_t>(std::clamp(255.f * mean, 0.f, 255.f));
      }
    }
  });
}

void check_dims(int width, int height, int w, int h, const char* what) {
  if (width <= 0 || height <= 0 || w <= 0 || h <= 0)
    throw std::runtime_error(std::string("vae fit: ") + what + " " + std::to_string(width) + "x" +
                             std::to_string(height) + " -> " + std::to_string(w) + "x" + std::to_string(h));
}

}

std::vector<std::uint8_t> fit_guide(const std::uint8_t* frames, int count, int width, int height, int feed_w, int feed_h,
                                    int w, int h) {
  if (count <= 0) throw std::invalid_argument("vae fit: frame count must be positive");
  check_dims(width, height, feed_w, feed_h, "guide feed");
  check_dims(feed_w, feed_h, w, h, "guide canvas");

  const LanczosPlan plan = make_lanczos_plan(feed_w, feed_h, w, h);
  const std::size_t in_stride = std::size_t(height) * width * k_rgb_channels;
  const std::size_t feed_bytes = std::size_t(feed_h) * feed_w * k_rgb_channels;
  const std::size_t out_stride = std::size_t(h) * w * k_rgb_channels;
  std::vector<std::uint8_t> out(std::size_t(count) * out_stride);

  const bool parallel_rows = (count == 1);
  parallel_for(count, [&](int f) {
    std::vector<std::uint8_t> fed(feed_bytes), mid;
    area_into(frames + std::size_t(f) * in_stride, width, height, feed_w, feed_h, fed.data(), parallel_rows);
    lanczos_into(fed.data(), plan, out.data() + std::size_t(f) * out_stride, mid, parallel_rows);
  });
  return out;
}

std::vector<std::uint8_t> fit_sheet(const std::uint8_t* rgb, int width, int height, int w, int h) {
  check_dims(width, height, w, h, "sheet");
  const LanczosPlan plan = make_lanczos_plan(width, height, w, h);
  std::vector<std::uint8_t> out(std::size_t(h) * w * k_rgb_channels), mid;
  lanczos_into(rgb, plan, out.data(), mid,  true);
  return out;
}

std::vector<std::uint8_t> resize_frames_lanczos(const std::uint8_t* frames, int count, int width, int height,
                                                int out_w, int out_h) {
  if (count <= 0) throw std::invalid_argument("vae fit: frame count must be positive");
  check_dims(width, height, out_w, out_h, "resize");
  const std::size_t in_stride = std::size_t(height) * width * k_rgb_channels;
  const std::size_t out_stride = std::size_t(out_h) * out_w * k_rgb_channels;
  std::vector<std::uint8_t> out(std::size_t(count) * out_stride);
  if (width == out_w && height == out_h) {
    std::copy(frames, frames + std::size_t(count) * in_stride, out.data());
    return out;
  }
  const LanczosPlan plan = make_lanczos_plan(width, height, out_w, out_h);
  const bool parallel_rows = (count == 1);
  parallel_for(count, [&](int f) {
    std::vector<std::uint8_t> mid;
    lanczos_into(frames + std::size_t(f) * in_stride, plan, out.data() + std::size_t(f) * out_stride, mid, parallel_rows);
  });
  return out;
}

std::vector<std::uint8_t> fit_frames_center_crop(const std::uint8_t* frames, int count, int width, int height,
                                                 int out_w, int out_h) {
  if (count <= 0) throw std::invalid_argument("vae fit: frame count must be positive");
  check_dims(width, height, out_w, out_h, "center_crop");
  if (width == out_w && height == out_h) {
    const std::size_t bytes = std::size_t(count) * height * width * k_rgb_channels;
    return std::vector<std::uint8_t>(frames, frames + bytes);
  }
  const double old_aspect = double(width) / double(height);
  const double new_aspect = double(out_w) / double(out_h);
  int x = 0, y = 0;
  if (old_aspect > new_aspect) {
    x = std::clamp(int(std::llround((double(width) - double(width) * (new_aspect / old_aspect)) / 2.0)), 0, (width - 1) / 2);
  } else if (old_aspect < new_aspect) {
    y = std::clamp(int(std::llround((double(height) - double(height) * (old_aspect / new_aspect)) / 2.0)), 0, (height - 1) / 2);
  }
  const int crop_w = width - 2 * x;
  const int crop_h = height - 2 * y;
  const std::size_t in_stride = std::size_t(height) * width * k_rgb_channels;
  const std::size_t crop_stride = std::size_t(crop_h) * crop_w * k_rgb_channels;
  const std::size_t out_stride = std::size_t(out_h) * out_w * k_rgb_channels;
  const LanczosPlan plan = make_lanczos_plan(crop_w, crop_h, out_w, out_h);
  std::vector<std::uint8_t> out(std::size_t(count) * out_stride);
  const bool parallel_rows = (count == 1);
  parallel_for(count, [&](int f) {
    const std::uint8_t* src = frames + std::size_t(f) * in_stride;
    if (x == 0 && y == 0) {
      std::vector<std::uint8_t> mid;
      lanczos_into(src, plan, out.data() + std::size_t(f) * out_stride, mid, parallel_rows);
      return;
    }
    std::vector<std::uint8_t> cropped(crop_stride), mid;
    for (int row = 0; row < crop_h; ++row) {
      const std::uint8_t* srow = src + (std::size_t(y + row) * width + x) * k_rgb_channels;
      std::copy(srow, srow + std::size_t(crop_w) * k_rgb_channels, cropped.data() + std::size_t(row) * crop_w * k_rgb_channels);
    }
    lanczos_into(cropped.data(), plan, out.data() + std::size_t(f) * out_stride, mid, parallel_rows);
  });
  return out;
}

}
