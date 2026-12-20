#pragma once

#include "models/lms_upscaler/geometry.h"

#include <cmath>

#if defined(__CUDACC__)
#define H3_LMS_HD __host__ __device__
#else
#define H3_LMS_HD
#endif

namespace h3::lms_upscaler {

struct Point {
  int t, h, w;
};

H3_LMS_HD inline Point point(int index, Shape s) {
  return {index / s.w / s.h, index / s.w % s.h, index % s.w};
}

H3_LMS_HD inline int tap(Point p, Shape s, int kt, int kh, int kw, int pad_t, int pad_h, int pad_w) {
  const int t = p.t + kt - pad_t, h = p.h + kh - pad_h, w = p.w + kw - pad_w;
  if (t < 0 || t >= s.t || h < 0 || h >= s.h || w < 0 || w >= s.w) return -1;
  return (t * s.h + h) * s.w + w;
}

H3_LMS_HD inline float silu(float x) {
  return x / (1.f + expf(-x));
}

struct Axis {
  int lo, hi;
  float weight;
};

H3_LMS_HD inline Axis sample(int index, int src, int dst) {
  if (src == dst) return {index, index, 0.f};
  const float position = fmaxf((float(src) / float(dst)) * (float(index) + 0.5f) - 0.5f, 0.f);
  const int base = int(position);
  const int lo = base < src ? base : src - 1;
  return {lo, lo + (lo < src - 1), position - float(lo)};
}

H3_LMS_HD inline float lerp(float a, float b, float weight) {
  return (1.f - weight) * a + weight * b;
}

H3_LMS_HD inline float interpolate(const float* x, Shape s, Axis t, Axis h, Axis w) {
  const auto offset = [s](int ti, int hi) { return (ti * s.h + hi) * s.w; };
  const int a = offset(t.lo, h.lo), b = offset(t.lo, h.hi);
  const int c = offset(t.hi, h.lo), d = offset(t.hi, h.hi);
  return lerp(lerp(lerp(x[a + w.lo], x[a + w.hi], w.weight), lerp(x[b + w.lo], x[b + w.hi], w.weight), h.weight),
              lerp(lerp(x[c + w.lo], x[c + w.hi], w.weight), lerp(x[d + w.lo], x[d + w.hi], w.weight), h.weight),
              t.weight);
}

struct Moments {
  int count;
  float mean, m2;

  H3_LMS_HD void add(float x) {
    const float delta = x - mean;
    mean += delta / float(++count);
    m2 += delta * (x - mean);
  }

  H3_LMS_HD void merge(Moments b) {
    if (b.count == 0) return;
    if (count == 0) {
      *this = b;
      return;
    }
    const float delta = b.mean - mean;
    const float fraction = float(b.count) / float(count + b.count);
    mean += delta * fraction;
    m2 += b.m2 + delta * delta * (float(count) * fraction);
    count += b.count;
  }

  H3_LMS_HD float variance() const { return fmaxf(0.f, m2 / float(count)); }
};

}
#undef H3_LMS_HD
