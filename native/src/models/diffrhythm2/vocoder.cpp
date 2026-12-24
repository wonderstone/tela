#include "h3/diffrhythm2_vocoder.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/audio_codec/audio_io.h"
#include "models/diffrhythm2/ops.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::diffrhythm2 {

namespace {

namespace fs = std::filesystem;
using Shape = std::vector<std::int64_t>;

constexpr std::size_t k_col_floats = 16ull << 20;
constexpr std::size_t k_blas_bytes = 32ull << 20;
constexpr int k_strip_align = 64;
constexpr int k_edge_kernel = 7;  // conv_pre / conv_post: Conv1d(kernel 7, padding 3)
constexpr float k_snake_eps = 1e-9f;
constexpr int k_max_chunk_frames = 256;
const std::string k_upstream_prefix = "generator.";

void fail(const std::string& what) { throw std::runtime_error("diffrhythm2 vocoder: " + what); }

std::size_t elems_of(const Shape& shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t(1),
                         [](std::size_t a, std::int64_t d) { return a * std::size_t(d); });
}

std::string shape_text(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

struct Conv {
  const float* weight = nullptr;  // Conv1d [out, in, kernel]; ConvTranspose1d [in, out, kernel]
  const float* bias = nullptr;
  int in = 0, out = 0, kernel = 0, dilation = 1, pad = 0;
};

struct Act {
  const float* alpha = nullptr;
  const float* inv_beta = nullptr;
};

struct ResBlock {
  int channels = 0;
  std::vector<Conv> convs1, convs2;
  std::vector<Act> acts;  // [a1, a2] per dilation: activations[::2] feed convs1, activations[1::2] feed convs2
};

struct Stage {
  Conv up;
  int stride = 1;
  std::vector<ResBlock> blocks;
};

enum class Kind : std::uint8_t { plain, weight_norm, alpha, inv_beta };

struct Upload {
  std::string name;  // weight_norm: the module prefix holding weight_g / weight_v (or a folded weight)
  Kind kind = Kind::plain;
  Shape shape;
  const float** target = nullptr;
};

int get_padding(int kernel, int dilation) { return (kernel * dilation - dilation) / 2; }

int strip_for(std::size_t rows, int frames) {
  std::size_t strip = k_col_floats / rows;
  if (strip >= std::size_t(frames)) return frames;
  strip = strip / k_strip_align * k_strip_align;
  if (strip == 0) fail("column buffer too small for one strip");
  return int(strip);
}

}  // namespace

int VocoderConfig::samples_per_latent() const {
  return std::accumulate(upsample_rates.begin(), upsample_rates.end(), 1, [](int a, int b) { return a * b; });
}

int VocoderConfig::final_channels() const { return upsample_initial_channel >> int(upsample_rates.size()); }

VocoderConfig load_vocoder_config(const fs::path& config_json) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) fail("cannot open " + config_json.string());
  const auto j = nlohmann::json::parse(in);
  if (j.value("resblock", std::string("1")) != "1") fail("only resblock \"1\" (AMPBlock1) is supported");
  if (j.value("activation", std::string("snakebeta")) != "snakebeta") fail("only the snakebeta activation is supported");
  VocoderConfig c;
  c.upsample_rates = j.value("upsample_rates", c.upsample_rates);
  c.upsample_kernel_sizes = j.value("upsample_kernel_sizes", c.upsample_kernel_sizes);
  c.upsample_initial_channel = j.value("upsample_initial_channel", c.upsample_initial_channel);
  c.resblock_kernel_sizes = j.value("resblock_kernel_sizes", c.resblock_kernel_sizes);
  c.resblock_dilation_sizes = j.value("resblock_dilation_sizes", c.resblock_dilation_sizes);
  c.in_channels = j.value("in_channels", c.in_channels);
  c.sample_rate = j.value("sampling_rate", c.sample_rate);
  c.snake_logscale = j.value("snake_logscale", c.snake_logscale);
  c.use_tanh_at_final = j.value("use_tanh_at_final", true);
  c.use_bias_at_final = j.value("use_bias_at_final", true);
  return c;
}

struct Vocoder::Impl {
  VocoderConfig cfg;
  bool loaded = false;
  cudaStream_t stream = nullptr;
  std::string prefix;

  Arena weights;
  Arena work;
  Conv pre, post;
  std::vector<Stage> stages;
  Act post_act;
  const float* up_filter = nullptr;
  const float* down_filter = nullptr;
  std::vector<float> filters_host;  // [up; down] of the first activation, every other one must match

  float* lat = nullptr;
  float* cur = nullptr;
  float* upd = nullptr;
  float* acc = nullptr;
  float* res = nullptr;
  float* t1 = nullptr;
  float* t2 = nullptr;
  float* wave = nullptr;
  float* col = nullptr;
  void* blas = nullptr;
  std::vector<float> lat_host;

  void validate() const;
  std::string name(const std::string& tail) const { return prefix + tail; }
  void want_conv(std::vector<Upload>& u, const Safetensors& sf, const std::string& base, Shape shape, int bias_len,
                 Conv& c) const;
  void want_act(std::vector<Upload>& u, const Safetensors& sf, const std::string& base, int channels, Act& a);
  std::vector<Upload> describe(const Safetensors& sf);
  void fold(const Safetensors& sf, const Upload& up, std::vector<float>& out) const;
  void upload(const Safetensors& sf, const std::vector<Upload>& uploads);
  void plan();

  ops::Snake snake_of(const Act& a) const;
  void conv(const Conv& c, const float* x, int frames, float* y) const;
  void transposed(const Conv& c, int stride, const float* x, int in_frames, float* y) const;
  void resblock(const ResBlock& rb, const float* x, int frames, float* r) const;
  void run(const float* latent, int frames);
};

void Vocoder::Impl::validate() const {
  const VocoderConfig& c = cfg;
  if (c.upsample_rates.empty() || c.upsample_rates.size() != c.upsample_kernel_sizes.size())
    fail("upsample_rates and upsample_kernel_sizes must pair up");
  for (std::size_t i = 0; i < c.upsample_rates.size(); ++i) {
    const int u = c.upsample_rates[i], k = c.upsample_kernel_sizes[i];
    if (u <= 0 || k < u || (k - u) % 2 != 0) fail("upsampler " + std::to_string(i) + " does not scale by its rate");
  }
  if (c.resblock_kernel_sizes.empty() || c.resblock_kernel_sizes.size() != c.resblock_dilation_sizes.size())
    fail("resblock_kernel_sizes and resblock_dilation_sizes must pair up");
  if (c.upsample_initial_channel <= 0 || c.final_channels() <= 0 ||
      (c.final_channels() << int(c.upsample_rates.size())) != c.upsample_initial_channel)
    fail("upsample_initial_channel must halve cleanly through every upsampler");
  if (c.in_channels <= 0 || c.sample_rate <= 0) fail("in_channels and sampling_rate must be positive");
  if (c.chunk_frames <= 0 || c.chunk_frames > k_max_chunk_frames || c.chunk_overlap < 0 ||
      c.chunk_overlap >= c.chunk_frames)
    fail("need 0 <= chunk_overlap < chunk_frames <= " + std::to_string(k_max_chunk_frames));
}

void Vocoder::Impl::want_conv(std::vector<Upload>& u, const Safetensors& sf, const std::string& base, Shape shape,
                              int bias_len, Conv& c) const {
  const std::string full = name(base);
  if (sf.has(full + ".weight")) {
    if (sf.at(full + ".weight").shape != shape)
      fail(full + ".weight has shape " + shape_text(sf.at(full + ".weight").shape) + ", expected " + shape_text(shape));
  } else {
    if (!sf.has(full + ".weight_v") || !sf.has(full + ".weight_g")) fail("missing tensor " + full + ".weight_v/_g");
    if (sf.at(full + ".weight_v").shape != shape)
      fail(full + ".weight_v has shape " + shape_text(sf.at(full + ".weight_v").shape) + ", expected " +
           shape_text(shape));
    const Shape g{shape[0], 1, 1};
    if (sf.at(full + ".weight_g").shape != g) fail(full + ".weight_g has shape " + shape_text(sf.at(full + ".weight_g").shape));
  }
  u.push_back({full, Kind::weight_norm, shape, &c.weight});
  c.bias = nullptr;
  if (bias_len > 0) {
    if (!sf.has(full + ".bias")) fail("missing tensor " + full + ".bias");
    if (sf.at(full + ".bias").shape != Shape{bias_len}) fail(full + ".bias has the wrong shape");
    u.push_back({full + ".bias", Kind::plain, Shape{bias_len}, &c.bias});
  } else if (sf.has(full + ".bias")) {
    fail(full + ".bias present but the config disables it");
  }
}

void Vocoder::Impl::want_act(std::vector<Upload>& u, const Safetensors& sf, const std::string& base, int channels,
                             Act& a) {
  const std::string full = name(base);
  for (const char* p : {".act.alpha", ".act.beta"}) {
    if (!sf.has(full + p)) fail("missing tensor " + full + p);
    if (sf.at(full + p).shape != Shape{channels}) fail(full + p + " has the wrong shape");
  }
  u.push_back({full + ".act.alpha", Kind::alpha, Shape{channels}, &a.alpha});
  u.push_back({full + ".act.beta", Kind::inv_beta, Shape{channels}, &a.inv_beta});

  const Shape filter{1, 1, ops::k_filter_taps};
  std::vector<float> both;
  for (const char* p : {".upsample.filter", ".downsample.lowpass.filter"}) {
    if (!sf.has(full + p)) fail("missing tensor " + full + p);
    if (sf.at(full + p).shape != filter) fail(full + p + " is not a 12-tap filter");
    const std::vector<float> f = read_as<float>(sf, full + p);
    both.insert(both.end(), f.begin(), f.end());
  }
  if (filters_host.empty()) filters_host = both;
  else if (std::memcmp(both.data(), filters_host.data(), both.size() * sizeof(float)) != 0)
    fail(full + " uses different resampling filters than the first activation");
}

std::vector<Upload> Vocoder::Impl::describe(const Safetensors& sf) {
  const VocoderConfig& c = cfg;
  std::vector<Upload> u;
  filters_host.clear();
  const int init = c.upsample_initial_channel;
  pre = Conv{nullptr, nullptr, c.in_channels, init, k_edge_kernel, 1, k_edge_kernel / 2};
  want_conv(u, sf, "conv_pre", Shape{init, c.in_channels, k_edge_kernel}, init, pre);
  stages.assign(c.upsample_rates.size(), Stage{});
  for (std::size_t i = 0; i < stages.size(); ++i) {
    Stage& s = stages[i];
    const int cin = init >> int(i), cout = init >> int(i + 1), u_rate = c.upsample_rates[i],
              k = c.upsample_kernel_sizes[i];
    s.stride = u_rate;
    s.up = Conv{nullptr, nullptr, cin, cout, k, 1, (k - u_rate) / 2};
    want_conv(u, sf, "ups." + std::to_string(i) + ".0", Shape{cin, cout, k}, cout, s.up);
    s.blocks.assign(c.resblock_kernel_sizes.size(), ResBlock{});
    for (std::size_t j = 0; j < s.blocks.size(); ++j) {
      ResBlock& rb = s.blocks[j];
      const std::string p = "resblocks." + std::to_string(i * s.blocks.size() + j) + ".";
      const int kr = c.resblock_kernel_sizes[j];
      const std::vector<int>& dil = c.resblock_dilation_sizes[j];
      rb.channels = cout;
      rb.convs1.assign(dil.size(), Conv{});
      rb.convs2.assign(dil.size(), Conv{});
      rb.acts.assign(2 * dil.size(), Act{});
      for (std::size_t m = 0; m < dil.size(); ++m) {
        rb.convs1[m] = Conv{nullptr, nullptr, cout, cout, kr, dil[m], get_padding(kr, dil[m])};
        rb.convs2[m] = Conv{nullptr, nullptr, cout, cout, kr, 1, get_padding(kr, 1)};
        want_conv(u, sf, p + "convs1." + std::to_string(m), Shape{cout, cout, kr}, cout, rb.convs1[m]);
        want_conv(u, sf, p + "convs2." + std::to_string(m), Shape{cout, cout, kr}, cout, rb.convs2[m]);
      }
      for (std::size_t a = 0; a < rb.acts.size(); ++a)
        want_act(u, sf, p + "activations." + std::to_string(a), cout, rb.acts[a]);
    }
  }
  const int last = c.final_channels();
  want_act(u, sf, "activation_post", last, post_act);
  post = Conv{nullptr, nullptr, last, 1, k_edge_kernel, 1, k_edge_kernel / 2};
  want_conv(u, sf, "conv_post", Shape{1, last, k_edge_kernel}, c.use_bias_at_final ? 1 : 0, post);
  return u;
}

// torch._weight_norm(v, g, 0) = v * (g / ||v||), the norm over every dim but the first.
void Vocoder::Impl::fold(const Safetensors& sf, const Upload& up, std::vector<float>& out) const {
  const std::size_t count = elems_of(up.shape);
  out.resize(count);
  switch (up.kind) {
    case Kind::plain:
      read_into(sf, up.name, out.data(), count);
      return;
    case Kind::alpha:
    case Kind::inv_beta:
      read_into(sf, up.name, out.data(), count);
      for (float& v : out) {
        const float e = cfg.snake_logscale ? std::exp(v) : v;
        v = up.kind == Kind::alpha ? e : 1.0f / (e + k_snake_eps);
      }
      return;
    case Kind::weight_norm:
      break;
  }
  if (sf.has(up.name + ".weight")) {
    read_into(sf, up.name + ".weight", out.data(), count);
    return;
  }
  read_into(sf, up.name + ".weight_v", out.data(), count);
  const std::vector<float> g = read_as<float>(sf, up.name + ".weight_g");
  const std::size_t rows = std::size_t(up.shape[0]), per = count / rows;
  for (std::size_t r = 0; r < rows; ++r) {
    float* row = out.data() + r * per;
    double sq = 0.0;
    for (std::size_t i = 0; i < per; ++i) sq += double(row[i]) * double(row[i]);
    if (sq <= 0.0) fail(up.name + ".weight_v has an all-zero slice");
    const float scale = g[r] / float(std::sqrt(sq));
    for (std::size_t i = 0; i < per; ++i) row[i] *= scale;
  }
}

void Vocoder::Impl::upload(const Safetensors& sf, const std::vector<Upload>& uploads) {
  Bump m = Bump::measure();
  for (const Upload& up : uploads) m.alloc<float>(elems_of(up.shape));
  m.alloc<float>(filters_host.size());
  weights.resize(m.bytes());

  Bump b = Bump::over(weights.at(0), weights.capacity());
  std::vector<float> staged;
  for (const Upload& up : uploads) {
    float* dst = b.alloc<float>(elems_of(up.shape));
    fold(sf, up, staged);
    CUDA_CHECK(cudaMemcpyAsync(dst, staged.data(), staged.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    *up.target = dst;
  }
  float* filt = b.alloc<float>(filters_host.size());
  CUDA_CHECK(cudaMemcpyAsync(filt, filters_host.data(), filters_host.size() * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  up_filter = filt;
  down_filter = filt + ops::k_filter_taps;
  gpu::sync_setup(stream);
}

void Vocoder::Impl::plan() {
  const int frames = cfg.chunk_frames;
  std::size_t big = std::size_t(cfg.upsample_initial_channel) * frames;
  std::size_t t = std::size_t(frames);
  for (const Stage& s : stages) {
    t *= std::size_t(s.stride);
    big = std::max(big, std::size_t(s.up.out) * t);
  }
  auto layout = [&](Bump& w) {
    lat = w.alloc<float>(std::size_t(cfg.in_channels) * frames);
    cur = w.alloc<float>(big);
    upd = w.alloc<float>(big);
    acc = w.alloc<float>(big);
    res = w.alloc<float>(big);
    t1 = w.alloc<float>(big);
    t2 = w.alloc<float>(big);
    wave = w.alloc<float>(t);
    col = w.alloc<float>(k_col_floats);
    blas = w.alloc<std::byte>(k_blas_bytes);
  };
  Bump m = Bump::measure();
  layout(m);
  work.resize(m.bytes());
  Bump w = Bump::over(work.at(0), work.capacity());
  layout(w);
  lat_host.assign(std::size_t(cfg.in_channels) * frames, 0.0f);
}

ops::Snake Vocoder::Impl::snake_of(const Act& a) const {
  ops::Snake s;
  s.alpha = a.alpha;
  s.inv_beta = a.inv_beta;
  s.up = up_filter;
  s.down = down_filter;
  return s;
}

void Vocoder::Impl::conv(const Conv& c, const float* x, int frames, float* y) const {
  ops::Taps taps;
  taps.channels = c.in;
  taps.frames = frames;
  taps.kernel = c.kernel;
  taps.dilation = c.dilation;
  taps.pad = c.pad;
  const int rows = c.in * c.kernel;
  const int strip = strip_for(std::size_t(rows), frames);
  ops::fill_bias(y, c.bias, c.out, frames, stream);
  for (int t0 = 0; t0 < frames; t0 += strip) {
    const int count = std::min(strip, frames - t0);
    ops::im2col(x, taps, t0, count, col, stream);
    linear::sgemm_rm(false, false, c.out, count, rows, 1.0f, c.weight, rows, col, count, 1.0f, y + t0, frames, false,
                     blas, k_blas_bytes, stream);
  }
}

void Vocoder::Impl::transposed(const Conv& c, int stride, const float* x, int in_frames, float* y) const {
  ops::Transposed t;
  t.out_channels = c.out;
  t.kernel = c.kernel;
  t.stride = stride;
  t.pad = c.pad;
  t.in_frames = in_frames;
  t.out_frames = in_frames * stride;
  const int rows = c.out * c.kernel;
  const int strip = strip_for(std::size_t(rows), in_frames);
  ops::fill_bias(y, c.bias, c.out, t.out_frames, stream);
  for (int t0 = 0; t0 < in_frames; t0 += strip) {
    const int count = std::min(strip, in_frames - t0);
    linear::sgemm_rm(true, false, rows, count, c.in, 1.0f, c.weight, rows, x + t0, in_frames, 0.0f, col, count, false,
                     blas, k_blas_bytes, stream);
    ops::gather(col, t, t0, count, y, stream);
  }
}

void Vocoder::Impl::resblock(const ResBlock& rb, const float* x, int frames, float* r) const {
  const std::size_t n = std::size_t(rb.channels) * frames;
  CUDA_CHECK(cudaMemcpyAsync(r, x, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  for (std::size_t m = 0; m < rb.convs1.size(); ++m) {
    ops::snake(r, snake_of(rb.acts[2 * m]), rb.channels, frames, t1, stream);
    conv(rb.convs1[m], t1, frames, t2);
    ops::snake(t2, snake_of(rb.acts[2 * m + 1]), rb.channels, frames, t1, stream);
    conv(rb.convs2[m], t1, frames, t2);
    ops::add(r, t2, n, stream);
  }
}

void Vocoder::Impl::run(const float* latent, int frames) {
  const perf::Range range("diffrhythm2_vocoder");
  const int in = cfg.in_channels;
  for (int t = 0; t < frames; ++t)
    for (int c = 0; c < in; ++c) lat_host[std::size_t(c) * frames + t] = latent[std::size_t(t) * in + c];
  CUDA_CHECK(cudaMemcpyAsync(lat, lat_host.data(), std::size_t(in) * frames * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  conv(pre, lat, frames, cur);
  int t = frames;
  for (const Stage& s : stages) {
    transposed(s.up, s.stride, cur, t, upd);
    t *= s.stride;
    const std::size_t n = std::size_t(s.up.out) * t;
    for (std::size_t j = 0; j < s.blocks.size(); ++j) {
      resblock(s.blocks[j], upd, t, j == 0 ? acc : res);
      if (j > 0) ops::add(acc, res, n, stream);
    }
    ops::divide(acc, float(s.blocks.size()), n, stream);
    std::swap(cur, acc);
  }
  ops::snake(cur, snake_of(post_act), cfg.final_channels(), t, t1, stream);
  conv(post, t1, t, wave);
  ops::bound(wave, t, cfg.use_tanh_at_final, stream);
}

Vocoder::Vocoder() : impl_(std::make_unique<Impl>()) {}
Vocoder::~Vocoder() = default;
Vocoder::Vocoder(Vocoder&&) noexcept = default;
Vocoder& Vocoder::operator=(Vocoder&&) noexcept = default;

void Vocoder::load(const fs::path& path) {
  release();
  const bool is_dir = fs::is_directory(path);
  const fs::path file = is_dir ? path / "weights.safetensors" : path;
  const fs::path config_json = (is_dir ? path : path.parent_path()) / "config.json";
  if (!fs::exists(config_json)) fail("missing " + config_json.string());
  Impl& m = *impl_;
  m.cfg = load_vocoder_config(config_json);
  m.validate();
  const Safetensors sf(file);
  m.prefix = sf.has(k_upstream_prefix + "conv_pre.bias") ? k_upstream_prefix : "";
  if (!sf.has(m.prefix + "conv_pre.bias")) fail(file.string() + " is not a BigVGAN generator (no conv_pre.bias)");
  const std::vector<Upload> uploads = m.describe(sf);
  m.upload(sf, uploads);
  sf.advise_dontneed();
  m.plan();
  m.loaded = true;
}

void Vocoder::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.work.release();
  m.weights.release();
  m.stages.clear();
  m.lat_host.clear();
  m.filters_host.clear();
}

bool Vocoder::loaded() const noexcept { return impl_ && impl_->loaded; }
const VocoderConfig& Vocoder::config() const noexcept { return impl_->cfg; }
std::size_t Vocoder::weights_bytes() const noexcept { return impl_->weights.capacity(); }
std::size_t Vocoder::workspace_bytes() const noexcept { return impl_->work.capacity(); }

std::vector<float> Vocoder::forward(const float* latent, int frames) {
  if (!loaded()) fail("forward before load");
  Impl& m = *impl_;
  if (latent == nullptr || frames <= 0 || frames > m.cfg.chunk_frames)
    fail("forward needs 1.." + std::to_string(m.cfg.chunk_frames) + " latent frames");
  m.run(latent, frames);
  std::vector<float> out(std::size_t(frames) * m.cfg.samples_per_latent());
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.wave, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

std::vector<float> Vocoder::decode(const float* latent, int frames) {
  if (!loaded()) fail("decode before load");
  const VocoderConfig& c = impl_->cfg;
  const int chunk = c.chunk_frames, hop = chunk - c.chunk_overlap, in = c.in_channels;
  if (latent == nullptr || frames < chunk) fail("decode needs at least chunk_frames latent frames");
  std::vector<int> starts;
  for (int s = 0; s <= frames - chunk; s += hop) starts.push_back(s);
  if (starts.back() + chunk != frames) starts.push_back(frames - chunk);

  const std::int64_t spl = c.samples_per_latent();
  const std::int64_t chunk_len = std::int64_t(chunk) * spl, size = std::int64_t(frames) * spl;
  const std::int64_t ol = std::int64_t(c.chunk_overlap / 2) * spl;
  std::vector<float> y(std::size_t(size), 0.0f);
  const int count = int(starts.size());
  for (int i = 0; i < count; ++i) {
    const std::vector<float> part = forward(latent + std::size_t(starts[std::size_t(i)]) * in, chunk);
    const bool last = i == count - 1;
    std::int64_t t_start = last ? size - chunk_len : std::int64_t(i) * hop * spl;
    std::int64_t t_end = last ? size : t_start + chunk_len;
    std::int64_t from = 0;
    if (i > 0) {
      t_start += ol;
      from += ol;
    }
    if (!last) t_end -= ol;
    std::copy(part.begin() + from, part.begin() + from + (t_end - t_start), y.begin() + t_start);
  }
  return y;
}

std::vector<float> fake_stereo(const std::vector<float>& mono, int sample_rate) {
  const std::size_t delay = std::size_t(0.01 * sample_rate);
  std::vector<float> out(mono.size() * 2, 0.0f);
  for (std::size_t i = 0; i < mono.size(); ++i) {
    out[2 * i] = mono[i];
    out[2 * i + 1] = i >= delay ? mono[i - delay] * 0.8f : 0.0f;
  }
  return out;
}

void write_audio(const fs::path& path, const std::vector<float>& interleaved, int channels, int sample_rate) {
  if (channels <= 0 || interleaved.size() % std::size_t(channels) != 0) fail("write_audio needs whole frames");
  audio_codec::AudioBuffer audio;
  audio.channels = channels;
  audio.frames = int(interleaved.size() / std::size_t(channels));
  audio.sample_rate = sample_rate;
  audio.planar.resize(interleaved.size());
  for (int i = 0; i < audio.frames; ++i)
    for (int ch = 0; ch < channels; ++ch)
      audio.planar[std::size_t(ch) * audio.frames + i] = interleaved[std::size_t(i) * channels + ch];
  audio_codec::write_audio(path, audio, true);
}

}  // namespace h3::diffrhythm2
