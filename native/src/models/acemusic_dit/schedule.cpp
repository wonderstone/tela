#include "models/acemusic_dit/schedule.h"

#include "h3/acemusic_dit.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace h3::acemusic {

namespace {

constexpr int k_noise_cols = 128;
constexpr std::uint32_t k_threefry_parity = 0x1BD11BDAu;
constexpr int k_threefry_blocks = 5;
constexpr int k_rotations[2][4] = {{13, 15, 26, 6}, {17, 29, 16, 24}};

std::uint32_t rotl(std::uint32_t x, int s) { return (x << s) | (x >> (32 - s)); }

// ATen calc_erfinv<float>: rational start, then two Newton steps.
float erfinv(float y) {
  constexpr float a[4] = {0.886226899f, -1.645349621f, 0.914624893f, -0.140543331f};
  constexpr float b[4] = {-2.118377725f, 1.442710462f, -0.329097515f, 0.012229801f};
  constexpr float c[4] = {-1.970840454f, -1.624906493f, 3.429567803f, 1.641345311f};
  constexpr float d[2] = {3.543889200f, 1.637067800f};
  const float y_abs = std::abs(y);
  if (y_abs > 1.0f) return std::numeric_limits<float>::quiet_NaN();
  if (y_abs == 1.0f) return std::copysign(std::numeric_limits<float>::infinity(), y);
  float x = 0.0f;
  if (y_abs <= 0.7f) {
    const float z = y * y;
    const float num = ((a[3] * z + a[2]) * z + a[1]) * z + a[0];
    const float dem = (((b[3] * z + b[2]) * z + b[1]) * z + b[0]) * z + 1.0f;
    x = y * num;
    x = x / dem;
  } else {
    const float z = std::sqrt(-std::log((1.0f - y_abs) / 2.0f));
    const float num = ((c[3] * z + c[2]) * z + c[1]) * z + c[0];
    const float dem = (d[1] * z + d[0]) * z + 1.0f;
    x = std::copysign(num, y) / dem;
  }
  const float two_over_root_pi = 2.0f / float(std::sqrt(3.14159265358979323846));
  for (int i = 0; i < 2; ++i) x = x - (std::erf(x) - y) / (two_over_root_pi * std::exp(-x * x));
  return x;
}

}  // namespace

namespace schedule {

std::vector<float> linspace(float start, float end, int steps) {
  if (steps < 1) throw std::invalid_argument("acemusic: linspace needs at least one step");
  std::vector<float> out(static_cast<std::size_t>(steps));
  if (steps == 1) {
    out[0] = start;
    return out;
  }
  const float step = (end - start) / float(steps - 1);
  const int halfway = steps / 2;
  for (int i = 0; i < steps; ++i)
    out[std::size_t(i)] = i < halfway ? start + step * float(i) : end - step * float(steps - i - 1);
  return out;
}

std::vector<double> adams_weights(const std::vector<double>& nodes, double start, double end) {
  const double middle = (start + end) / 2, half = (start - end) / 2;
  const double points[2] = {middle - half / std::sqrt(3.0), middle + half / std::sqrt(3.0)};
  std::vector<double> weights(nodes.size());
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    double sum = 0.0;
    for (const double x : points) {
      double value = 1.0;
      for (std::size_t other = 0; other < nodes.size(); ++other)
        if (other != index) value *= (x - nodes[other]) / (nodes[index] - nodes[other]);
      sum += value;
    }
    weights[index] = sum / 2;
  }
  return weights;
}

}  // namespace schedule

std::vector<float> flow_times(int intervals, double shift) {
  if (intervals < 1) throw std::invalid_argument("acemusic: flow_times needs at least one interval");
  std::vector<float> t = schedule::linspace(1.0f, 0.0f, intervals + 1);
  const float scale = float(shift), bend = float(shift - 1.0);
  for (float& u : t) u = (scale * u) / (1.0f + bend * u);
  return t;
}

std::vector<float> seeded_noise(int frames, std::uint64_t seed) {
  if (frames <= 0) throw std::invalid_argument("acemusic: seeded_noise needs frames > 0");
  const std::size_t half = std::size_t(frames) * k_noise_cols / 2;
  const std::uint32_t key_hi = std::uint32_t(seed >> 32), key_lo = std::uint32_t(seed & 0xffffffffu);
  const std::uint32_t keys[3] = {key_hi, key_lo, key_hi ^ key_lo ^ k_threefry_parity};
  const float upper = std::nextafter(1.0f, 0.0f);
  std::vector<float> out(2 * half);
  for (std::size_t i = 0; i < half; ++i) {
    std::uint32_t left = std::uint32_t(i) + key_hi;
    std::uint32_t right = std::uint32_t(half + i) + key_lo;
    for (int block = 0; block < k_threefry_blocks; ++block) {
      for (const int s : k_rotations[block % 2]) {
        left += right;
        right = left ^ rotl(right, s);
      }
      left += keys[(block + 1) % 3];
      right += keys[(block + 2) % 3] + std::uint32_t(block + 1);
    }
    out[i] = float(left);
    out[half + i] = float(right);
  }
  const float scale = 1.0f / 4294967296.0f, root_two = float(std::sqrt(2.0));
  for (float& v : out) {
    float u = v * scale;
    u = u < upper ? u : upper;
    u = u * 2.0f - upper;
    v = erfinv(u) * root_two;
  }
  return out;
}

}  // namespace h3::acemusic
