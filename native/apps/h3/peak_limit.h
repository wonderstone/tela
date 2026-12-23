// Output headroom for served audio: one linear gain that pulls the sample peak down to a dBFS ceiling (never boosts),
// so a 16-bit or float WAV never sits at 0 dBFS and clips in players or a later lossy encode.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>

namespace h3::cli {

constexpr double k_peak_ceiling_dbfs = -1.0;
// 0.01 dB under the ceiling so 16-bit rounding (lround(x * 32767)) cannot land above it.
constexpr double k_peak_margin = 0.999;
constexpr double k_silence_dbfs = -std::numeric_limits<double>::infinity();

struct PeakStats {
  double peak_in_dbfs = k_silence_dbfs;
  double peak_out_dbfs = k_silence_dbfs;
  double gain_db = 0.0;
  bool limited = false;
};

inline double to_dbfs(double linear) { return linear > 0.0 ? 20.0 * std::log10(linear) : k_silence_dbfs; }

// Scales samples in place when their peak exceeds ceiling_dbfs; non-finite samples throw (a broken decode must not be
// written as if it were music).
inline PeakStats limit_peak(std::span<float> samples, double ceiling_dbfs = k_peak_ceiling_dbfs) {
  if (!(ceiling_dbfs <= 0.0) || ceiling_dbfs < -24.0) throw std::invalid_argument("peak ceiling must be in [-24, 0] dBFS");
  float peak = 0.0f;
  for (const float s : samples) {
    if (!std::isfinite(s)) throw std::runtime_error("decoded audio holds a non-finite sample");
    peak = std::max(peak, std::fabs(s));
  }
  PeakStats stats;
  stats.peak_in_dbfs = to_dbfs(peak);
  const double ceiling = std::pow(10.0, ceiling_dbfs / 20.0) * k_peak_margin;
  if (double(peak) <= ceiling) {
    stats.peak_out_dbfs = stats.peak_in_dbfs;
    return stats;
  }
  const float gain = float(ceiling / double(peak));
  float peak_out = 0.0f;
  for (float& s : samples) {
    s *= gain;
    peak_out = std::max(peak_out, std::fabs(s));
  }
  stats.peak_out_dbfs = to_dbfs(peak_out);
  stats.gain_db = to_dbfs(gain);
  stats.limited = true;
  return stats;
}

}  // namespace h3::cli
