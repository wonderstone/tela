#include "models/lms_upscaler/architecture.h"
#include "models/lms_upscaler/geometry.h"
#include "models/lms_upscaler/math.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace h3::lms_upscaler;

namespace {

void require(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

void near(float value, float expected, float tolerance = 1e-6f) {
  if (!(std::abs(value - expected) <= tolerance))
    throw std::runtime_error("expected " + std::to_string(expected) + ", got " + std::to_string(value));
}

void rejects(auto&& fn, const char* reason) {
  try {
    fn();
  } catch (const std::runtime_error& err) {
    require(std::string(err.what()).find(reason) != std::string::npos, err.what());
    return;
  }
  throw std::runtime_error(std::string("expected rejection: ") + reason);
}

void geometry() {
  const auto size = target(32, 60, 1920, 1080);
  require(size.width == 1920 && size.height == 1088, "1080 pixels round to 68 latent rows");
  near(size.scale, (2.f + 1080.f / 512.f) / 2.f);
  require(target(2, 2, 80, 112).width == 64 && target(2, 2, 80, 112).height == 128,
          "32-pixel alignment uses ties to even");
  const auto mp = target_mp(32, 32, 1.0);
  require(mp.width == 1024 && mp.height == 1024 && mp.scale == 2.f, "megapixel units match LBH");
  rejects([] { (void)target(48, 48, 512, 512); }, "downscale");
  rejects([] { (void)target_mp(32, 32, -1); }, "dimension");
}

void normalization() {
  for (int c = 0; c < k_channels; ++c) {
    near(normalize(k_mean[c], c), 0.f);
    near(normalize(k_mean[c] + k_std[c], c), 1.f);
    near(denormalize(normalize(0.75f, c), c), 0.75f, 2e-7f);
  }
  near(normalize(5.f, 0), 3.388405f, 2e-6f);
  near(denormalize(1.f, 23), 3.3183875f);

  std::array<float, k_groups> group_output{};
  for (int g = 0; g < k_groups; ++g) {
    Moments a{}, b{};
    for (int i = 0; i < 3; ++i) a.add(64.f + 2.f * g + float(i));
    for (int i = 3; i < 6; ++i) b.add(64.f + 2.f * g + float(i));
    a.merge(b);
    require(a.count == 6, "GroupNorm reduces channels and T/H/W within each group");
    near(a.mean, 66.5f + 2.f * g);
    near(a.variance(), 35.f / 12.f);
    group_output[g] = (64.f + 2.f * g - a.mean) / std::sqrt(a.variance() + k_norm_eps);
  }
  for (float normalized : group_output) near(normalized, -1.4638476f, 3e-6f);
  near(silu(0.f), 0.f);
  near(silu(2.f), 1.7615942f);
  near(silu(-2.f), -0.23840584f);
}

void convolution() {
  constexpr Shape s{1, 2, 2, 2};
  const std::array<float, 8> x{1, 2, 3, 4, 5, 6, 7, 8};
  auto filter = [&](int i) {
    const Point p = point(i, s);
    float sum = 0.f;
    for (int k = 0; k < 27; ++k) {
      const int src = tap(p, s, k / 9, k / 3 % 3, k % 3, 1, 1, 1);
      if (src >= 0) sum += float(k + 1) * x[src];
    }
    return sum - 0.5f;
  };
  near(filter(0), 823.5f);
  near(filter(7), 355.5f);

  constexpr Shape z{2, 3, 1, 1};
  const std::array<float, 6> v{1, 5, 6, 8, -2, 7};
  const std::array<std::array<float, 3>, 2> filters{{{1, 2, 3}, {-1, 0, 2}}};
  std::array<float, 6> temporal{};
  for (int c = 0; c < 2; ++c) {
    for (int t = 0; t < z.t; ++t) {
      float sum = 0.f;
      for (int k = 0; k < 3; ++k) {
        const int src = tap(point(t, z), z, k, 0, 0, 1, 0, 0);
        if (src >= 0) sum += filters[c][k] * v[c * z.t + src];
      }
      temporal[c * z.t + t] = sum;
    }
  }
  require(temporal == std::array<float, 6>{17, 29, 17, -4, 6, 2}, "temporal depthwise convolution");
  near(v[1] + 0.5f * temporal[1] - temporal[4], 13.5f);
}

void trilinear() {
  constexpr Shape src{1, 2, 2, 2};
  const float x[8]{0, 1, 10, 11, 100, 101, 110, 111};
  auto eval = [&](int t, int h, int w) {
    return interpolate(x, src, sample(t, 2, 4), sample(h, 2, 4), sample(w, 2, 4));
  };
  near(eval(0, 0, 0), 0.f);
  near(eval(3, 3, 3), 111.f);
  near(eval(1, 2, 1), 32.75f);
  near(interpolate(x, src, sample(0, 2, 1), sample(0, 2, 1), sample(0, 2, 1)), 55.5f);
  require(sample(1, 2, 2).lo == 1 && sample(1, 2, 2).weight == 0.f, "unchanged time axis");
}

void chunking() {
  constexpr Shape s{24, 66, 1, 1};
  const auto chunks = segments(s.t, 5, true);
  require(chunks.size() == 3 && chunks[0].frames() == 42 && chunks[1].frames() == 49 &&
          chunks[2].frames() == 17, "reference padded intervals and short tail");
  require(chunks[1].valid_from() == 10 && chunks[0].input_frame(0, s.t) == 0 &&
          chunks[2].input_frame(16, s.t) == 65, "replicate padding and output slice");
  near(chunks[0].weight(32), 5.f / 6);
  near(chunks[0].weight(36), 1.f / 6);
  near(chunks[1].weight(27), 1.f / 6);
  near(chunks[1].weight(31), 5.f / 6);
  require(segments(32, 5, true).front().frames() == 32 &&
          segments(33, 5, false).front().frames() == 33, "un-padded single segment fallback");

  std::vector<float> input(s.elems()), temp;
  for (std::size_t i = 0; i < input.size(); ++i) input[i] = float(i % 11) * 0.125f;
  auto run = [&](bool chunked) {
    std::vector<float> output(s.elems()), weights(s.t);
    for (const Segment& seg : segments(s.t, 5, chunked)) {
      seg.extract(input, s, Domain::vae_raw, temp);
      for (float& v : temp) v = 0.25f * v + 0.375f;
      seg.accumulate(temp, s, weights, output);
    }
    finish(weights, s, Domain::vae_raw, output);
    return output;
  };
  const auto a = run(true), b = run(false);
  for (std::size_t i = 0; i < a.size(); ++i) near(a[i], b[i], 7e-7f);

  std::vector<float> ramp(s.elems()), weights(s.t);
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    temp.assign(std::size_t(s.c) * chunks[i].frames(), float(i));
    chunks[i].accumulate(temp, s, weights, ramp);
  }
  finish(weights, s, Domain::normalized, ramp);
  near(ramp[26], 0.f);
  near(ramp[27], 1.f / 7);
  near(ramp[31], 5.f / 11);
  near(ramp[32], 6.f / 11);
  near(ramp[36], 6.f / 7);
  near(ramp[37], 1.f);
}

std::vector<Tensor> schema() {
  std::vector<Tensor> out;
  auto layer = [&](const std::string& key, std::vector<std::int64_t> shape) {
    out.push_back({key + ".bias", {shape.front()}, Precision::bf16});
    out.push_back({key + ".weight", std::move(shape), Precision::fp16});
  };
  auto res = [&](const std::string& p, int in, int c) {
    layer(p + "in_layers.0", {in});
    layer(p + "in_layers.2", {c, in, 3, 3, 3});
    layer(p + "emb_layers.1", {2 * c, 64});
    layer(p + "out_norm", {c});
    layer(p + "out_layers.2", {c, c, 3, 3, 3});
    if (in != c) layer(p + "skip", {c, in, 1, 1, 1});
  };
  layer("conv_in", {32, 24, 3, 3, 3});
  layer("embed.0", {64, 1});
  layer("embed.2", {64, 64});
  res("in_blocks.0.", 32, 64);
  layer("in_blocks.1.norm", {64});
  layer("in_blocks.1.dwconv", {64, 1, 5, 1, 1});
  layer("in_blocks.1.pwconv", {64, 64, 1, 1, 1});
  res("out_blocks.0.", 64, 32);
  layer("norm_out", {32});
  layer("conv_out", {24, 32, 3, 3, 3});
  return out;
}

void architecture() {
  auto t = schema();
  std::reverse(t.begin(), t.end());
  const auto a = detect(t);
  require(a.channels == 32 && a.mid_channels == 64 && a.out_channels == 32 && a.max_channels == 64 &&
          a.in.size() == 2 && a.out.size() == 1 && a.in[0].skip.weight >= 0 && a.overlap == 5 && a.in[1].tk == 5 &&
          t[a.conv_in.weight].key == "conv_in.weight", "detect real module indexing and changing channels");
  for (auto& w : t) w.key = "upscaler." + w.key;
  t.push_back({"ignored.attn.weight", {1}, Precision::auto_});
  require(detect(t).in.size() == 2, "ignore only external tensors with prefixed checkpoint");
  t.push_back({"upscaler.out_blocks.1.attn.q.weight", {1}, Precision::fp32});
  rejects([&] { (void)detect(t); }, "attention");
  t.back().key = "upscaler.unknown.weight";
  rejects([&] { (void)detect(t); }, "unknown tensor");
  t.pop_back();
  t.front().dims[0] = 1;
  rejects([&] { (void)detect(t); }, "unexpected shape");
  t = schema();
  std::erase_if(t, [](const Tensor& w) { return w.key == "out_blocks.0.emb_layers.1.bias"; });
  rejects([&] { (void)detect(t); }, "missing tensor out_blocks.0.emb_layers.1.bias");
  t = schema();
  t.front().dtype = Precision::auto_;
  rejects([&] { (void)detect(t); }, "unsupported dtype");
  t = schema();
  for (auto& w : t) if (w.key.starts_with("in_blocks.1.")) w.key[10] = '2';
  rejects([&] { (void)detect(t); }, "missing tensor in_blocks.1.");
}

}

int main() {
  try {
    geometry();
    normalization();
    convolution();
    trilinear();
    chunking();
    architecture();
    std::puts("lms_upscaler_math ok");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "lms_upscaler_math FAILED: %s\n", error.what());
    return 1;
  }
}
