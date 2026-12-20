#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace h3::lms_upscaler {

enum class Precision { auto_, fp16, bf16, fp32 };
enum class Domain { normalized, vae_raw };

struct Shape {
  int c, t, h, w;

  std::size_t spatial() const { return std::size_t(t) * h * w; }
  std::size_t elems() const { return std::size_t(c) * spatial(); }
};

struct Target {
  int width, height;
  double scale;
};

struct Segment {
  int lo, hi, out_start, out_end, start, end, overlap;
  int frames() const { return hi - lo; }
  int valid_from() const { return out_start + overlap - lo; }
  int input_frame(int i, int frames) const;
  float weight(int t) const;
  void extract(std::span<const float> in, Shape shape, Domain domain, std::vector<float>& out) const;
  void accumulate(std::span<const float> in, Shape shape, std::span<float> weights, std::span<float> out) const;
};

inline constexpr int k_channels = 24;
inline constexpr int k_groups = 32;
inline constexpr int k_chunk = 32;
inline constexpr float k_norm_eps = 1e-5f;

inline constexpr float k_mean[k_channels] = {
    0.858090341091156f, -0.9606591463088989f, 1.0661640167236328f, -0.5090325474739075f,
    -0.2727581858634949f, -1.3675414323806763f, -0.2553254961967468f, -0.26907554268836975f,
    -0.5376840829849243f, -0.0464097298681736f, 0.6657370328903198f, 0.19690127670764923f,
    -0.5460608005523682f, -0.4035342037677765f, -0.23683024942874908f, 0.25928452610969543f,
    -0.30133944749832153f, 0.211341992020607f, -1.1206848621368408f, 0.3581933379173279f,
    -0.04225143790245056f, 0.2604829967021942f, 0.22864092886447906f, 0.7056031823158264f,
};

inline constexpr float k_std[k_channels] = {
    1.2223774194717407f, 1.2767263650894165f, 1.6831774711608887f, 1.7549455165863037f,
    1.5636216402053833f, 2.194143533706665f, 0.9653137922286987f, 1.0569885969161987f,
    0.841948926448822f, 0.7729952931404114f, 1.8955937623977661f, 0.946841835975647f,
    0.7996809482574463f, 0.44988900423049927f, 0.7197399735450745f, 0.6936293244361877f,
    2.961095094680786f, 2.7694199085235596f, 3.0496184825897217f, 2.1088054180145264f,
    3.276226282119751f, 3.1627357006073f, 2.2816812992095947f, 2.6127843856811523f,
};

inline float normalize(float x, int c) { return (x - k_mean[c]) / k_std[c]; }
inline float denormalize(float x, int c) { return x * k_std[c] + k_mean[c]; }

Target target(int h_in, int w_in, double width_pixels, double height_pixels);
Target target_mp(int h_in, int w_in, double megapixels);
std::vector<Segment> segments(int t, int overlap, bool chunking);
void finish(std::span<const float> weights, Shape shape, Domain domain, std::span<float> output);

}
