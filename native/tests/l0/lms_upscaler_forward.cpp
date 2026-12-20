#include "check.h"
#include "core/check.h"
#include "models/lms_upscaler/lms_upscaler.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>

using namespace h3;
using namespace h3::lms_upscaler;
using check::require;

namespace {

struct Fixture {
  std::vector<std::vector<float>> buffers;
  std::vector<std::pair<std::string, TensorView>> views;

  void tensor(std::string key, std::vector<std::int64_t> shape, float initial = 0.f) {
    const auto n = std::accumulate(shape.begin(), shape.end(), std::size_t(1), std::multiplies<>());
    const auto& b = buffers.emplace_back(n, initial);
    views.emplace_back("upscaler." + key,
                       TensorView{Dtype::f32, std::move(shape), reinterpret_cast<const std::byte*>(b.data()), n * sizeof(float)});
  }

  void layer(const std::string& name, std::vector<std::int64_t> shape, float initial = 0.f) {
    tensor(name + ".bias", {shape.front()});
    tensor(name + ".weight", std::move(shape), initial);
  }

  void res(const std::string& p) {
    layer(p + "in_layers.0", {32}, 1.f);
    layer(p + "in_layers.2", {32, 32, 3, 3, 3});
    layer(p + "emb_layers.1", {64, 64});
    layer(p + "out_norm", {32}, 1.f);
    layer(p + "out_layers.2", {32, 32, 3, 3, 3});
  }

  void save(const std::filesystem::path& path) {
    layer("conv_in", {32, 24, 3, 3, 3});
    buffers.back()[13] = 1.f;
    layer("embed.0", {64, 1});
    layer("embed.2", {64, 64});
    res("in_blocks.0.");
    layer("in_blocks.1.norm", {32}, 1.f);
    layer("in_blocks.1.dwconv", {32, 1, 3, 1, 1});
    buffers.back()[0] = 0.25f;
    buffers.back()[1] = 0.5f;
    layer("in_blocks.1.pwconv", {32, 32, 1, 1, 1});
    buffers.back()[0] = 1.f;
    res("out_blocks.0.");
    layer("norm_out", {32}, 1.f);
    layer("conv_out", {24, 32, 3, 3, 3});
    buffers.back()[13] = 1.f;
    write_safetensors(path, views);
  }
};

std::vector<double> normalized_silu(std::span<const double> x) {
  const double mean = std::accumulate(x.begin(), x.end(), 0.0) / x.size();
  double squared = 0.0;
  for (double v : x) squared += (v - mean) * (v - mean);
  const double stdev = std::sqrt(squared / x.size() + 1e-5);
  std::vector<double> out;
  for (double v : x) {
    const double z = (v - mean) / stdev;
    out.push_back(z / (1 + std::exp(-z)));
  }
  return out;
}

std::vector<double> reference(const std::vector<double>& source) {
  const auto v = normalized_silu(source);
  std::vector<double> x = source;
  for (int i = 0; i < int(x.size()); ++i) {
    x[i] += 0.5 * v[i];
    if (i >= 4) x[i] += 0.25 * v[i - 4];
  }
  constexpr double lerp[4]{0.0, 0.25, 0.75, 1.0};
  std::vector<double> resized;
  for (int t = 0; t < 2; ++t) {
    for (double h : lerp) {
      for (double w : lerp) {
        const int i = t * 4;
        resized.push_back((1 - h) * ((1 - w) * x[i] + w * x[i + 1]) + h * ((1 - w) * x[i + 2] + w * x[i + 3]));
      }
    }
  }
  return normalized_silu(resized);
}

struct Session {
  cudaStream_t stream = nullptr;
  std::filesystem::path path;
  ~Session() {
    if (stream) cudaStreamDestroy(stream);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);
  }
};

}

int main() {
  return check::run("lms_upscaler_forward", [] {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no usable CUDA device"};
    Session session{.path = check::scratch("lms-forward.safetensors")};
    Fixture{}.save(session.path);
    CUDA_CHECK(cudaStreamCreate(&session.stream));
    const Shape src{24, 2, 2, 2};
    const Target size = target(src.h, src.w, 64, 64);
    const std::vector<double> channel{-0.25, 0.5, 0.75, 1.125, -0.5, 0.25, 1.5, -0.125};
    const auto want = reference(channel);
    std::vector<float> normalized(src.elems()), raw(src.elems());
    std::copy(channel.begin(), channel.end(), normalized.begin());
    for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = denormalize(normalized[i], int(i / src.spatial()));

    for (auto [precision, tolerance] : {std::pair{Precision::auto_, 3e-5}, {Precision::fp16, 0.004}, {Precision::bf16, 0.02}}) {
      Model model(session.path, precision);
      require(model.vram_bytes(src, size, true) > 0, "nonidentity model allocation");
      const auto got = model.upscale(raw, src, size, true, session.stream, Domain::vae_raw);
      require(got.size() == 24 * want.size(), "24-channel output shape");
      for (std::size_t i = 0; i < got.size(); ++i) {
        const int c = int(i / want.size());
        const double expected = c == 0 ? want[i] : 0.0;
        require(std::abs(normalize(got[i], c) - expected) <= tolerance, "forward mismatch at " + std::to_string(i));
      }
    }
  });
}
