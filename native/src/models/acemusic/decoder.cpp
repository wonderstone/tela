#include "h3/acemusic_decoder.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/acemusic/ops.h"
#include "models/audio_codec/audio_io.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::acemusic {

namespace {

constexpr int k_hop = 480;
constexpr int k_bottleneck_bins = 8;
constexpr int k_stream_blocks = 7;
constexpr int k_strip_align_elems = 64;
constexpr std::size_t k_col_floats = 64ull << 20;
constexpr std::size_t k_blas_ws_bytes = 32ull << 20;

struct BlockSpec {
  int in_mult, out_mult, stride_rows, stride_cols;
};

constexpr std::array<BlockSpec, k_stream_blocks> k_stream{{
    {8, 8, 2, 2}, {8, 4, 2, 2}, {4, 4, 1, 2}, {4, 4, 1, 2}, {4, 2, 1, 4}, {2, 2, 1, 2}, {2, 1, 1, 2},
}};

struct Conv {
  const float* weight = nullptr;
  const float* bias = nullptr;
};

struct Block {
  int in = 0, out = 0, bins = 0;
  ops::Snake act;
  Conv conv1, transposed, projection;
  ops::Transposed geom;
  bool has_projection = false;
};

struct Upload {
  std::string name;
  std::size_t count = 0;
  const float** target = nullptr;
};

std::size_t elems_of(const TensorView& view) {
  return std::accumulate(view.shape.begin(), view.shape.end(), std::size_t(1),
                         [](std::size_t a, std::int64_t d) { return a * std::size_t(d); });
}

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

// Records one tensor to upload after checking it against one of the accepted shapes.
void want(std::vector<Upload>& uploads, const Safetensors& sf, const std::string& name,
          std::initializer_list<std::vector<std::int64_t>> shapes, const float*& target) {
  if (!sf.has(name)) throw std::runtime_error("acemusic: missing tensor " + name);
  const TensorView& view = sf.at(name);
  if (std::find(shapes.begin(), shapes.end(), view.shape) == shapes.end())
    throw std::runtime_error("acemusic: " + name + " has shape " + shape_text(view.shape) + ", expected " +
                             shape_text(*shapes.begin()));
  uploads.push_back({name, elems_of(view), &target});
}

void want_bias(std::vector<Upload>& uploads, const Safetensors& sf, const std::string& name, int out,
               const float*& target) {
  if (sf.has(name)) want(uploads, sf, name, {{out}}, target);
}

void want_conv(std::vector<Upload>& uploads, const Safetensors& sf, const std::string& prefix, int out, int kr, int kc,
               int in, Conv& conv) {
  if (kr == 1 && kc == 1)
    want(uploads, sf, prefix + ".weight", {{out, in}, {out, 1, 1, in}}, conv.weight);
  else
    want(uploads, sf, prefix + ".weight", {{out, kr, kc, in}}, conv.weight);
  want_bias(uploads, sf, prefix + ".bias", out, conv.bias);
}

void want_snake(std::vector<Upload>& uploads, const Safetensors& sf, const std::string& prefix, int size,
                ops::Snake& snake) {
  snake.size = size;
  want(uploads, sf, prefix + ".alpha", {{size}}, snake.alpha);
  want(uploads, sf, prefix + ".inverse_beta", {{size}}, snake.inverse_beta);
}

int kernel_for(int stride) { return std::max(3, 2 * stride); }

// Fills b in place: the uploads keep pointers to its weight fields.
void make_block(std::vector<Upload>& uploads, const Safetensors& sf, const std::string& prefix, int in, int out,
                int stride_rows, int stride_cols, int bins, Block& b) {
  b = Block{};
  b.in = in;
  b.out = out;
  b.bins = bins;
  b.geom = {out, kernel_for(stride_rows), kernel_for(stride_cols), stride_rows, stride_cols,
            (kernel_for(stride_rows) - stride_rows) / 2, (kernel_for(stride_cols) - stride_cols) / 2};
  if (b.geom.kernel_rows - 2 * b.geom.pad_rows != stride_rows || b.geom.kernel_cols - 2 * b.geom.pad_cols != stride_cols)
    throw std::runtime_error("acemusic: " + prefix + " transposed conv does not upsample exactly by its stride");
  b.has_projection = in != out || stride_rows != 1 || stride_cols != 1;
  want_snake(uploads, sf, prefix + ".act", bins, b.act);
  want_conv(uploads, sf, prefix + ".conv1", out, 3, 3, in, b.conv1);
  want_conv(uploads, sf, prefix + ".transposed_conv", out, b.geom.kernel_rows, b.geom.kernel_cols, out, b.transposed);
  if (b.has_projection) want_conv(uploads, sf, prefix + ".projection", out, 1, 1, in, b.projection);
}

int strip_unit_rows(int cols) { return k_strip_align_elems / std::gcd(cols, k_strip_align_elems); }

}  // namespace

DecoderConfig load_config(const std::filesystem::path& config_json) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) throw std::runtime_error("acemusic: cannot open " + config_json.string());
  const auto j = nlohmann::json::parse(in);
  DecoderConfig c;
  c.width = j.value("width", c.width);
  c.latent_dim = j.value("latent_dim", c.latent_dim);
  c.fft_size = j.value("fft_size", c.fft_size);
  c.chunk_frames = j.value("chunk_frames", c.chunk_frames);
  c.chunk_overlap = j.value("chunk_overlap", c.chunk_overlap);
  c.samples_per_latent = j.value("samples_per_latent", c.samples_per_latent);
  c.sample_rate = j.value("sample_rate", c.sample_rate);
  return c;
}

struct Decoder::Impl {
  DecoderConfig cfg;
  bool loaded = false;
  cudaStream_t stream = nullptr;

  Arena weights;
  Arena work;

  ops::Snake bottleneck_act, bottleneck_act2;
  Conv bottleneck_conv1, bottleneck_conv2, bottleneck_shortcut;
  Block pre_split;
  std::array<Block, k_stream_blocks> stream_blocks;
  Conv output_conv;
  const float* window = nullptr;
  const float2* twiddle = nullptr;

  float* lat = nullptr;
  float* bott_s = nullptr;
  float* bott_h = nullptr;
  float* split = nullptr;
  float* big_a = nullptr;
  float* big_b = nullptr;
  float* side_s = nullptr;
  float* side_h = nullptr;
  float* col = nullptr;
  float* spec = nullptr;
  float* frames = nullptr;
  float* pcm = nullptr;
  void* blas_ws = nullptr;
  std::vector<float> lat_host;

  int wide() const { return 64 * cfg.width; }
  int narrow() const { return 8 * cfg.width; }

  void validate() const;
  std::vector<Upload> describe(const Safetensors& sf);
  void upload(const Safetensors& sf, const std::vector<Upload>& uploads);
  void plan_workspace();

  void gemm(int m, int n, int k, const float* a, const float* b, int ldb, float* c, int ldc, float beta = 0.0f) const;
  void conv3x3(const Block& b, const float* x, int rows, int cols, float* y) const;
  void transposed(const Block& b, const float* h, int rows, int cols, float* y) const;
  void run_block(const Block& b, float* x, int rows, int cols, float* y) const;
  void run_bottleneck(int t) const;
  void run_chunk(const float* latent, int start, int count);
};

void Decoder::Impl::validate() const {
  if (cfg.fft_size != ops::k_fft_size) throw std::runtime_error("acemusic: fft_size must be 4096");
  if (cfg.samples_per_latent != 4 * k_hop) throw std::runtime_error("acemusic: samples_per_latent must be 1920");
  if (cfg.width <= 0 || cfg.latent_dim <= 0) throw std::runtime_error("acemusic: width and latent_dim must be > 0");
  if (cfg.chunk_frames <= 0 || cfg.chunk_overlap < 0 || cfg.chunk_overlap >= cfg.chunk_frames ||
      cfg.chunk_overlap % 2 != 0)
    throw std::runtime_error("acemusic: need 0 <= chunk_overlap (even) < chunk_frames");
}

std::vector<Upload> Decoder::Impl::describe(const Safetensors& sf) {
  std::vector<Upload> u;
  const int d = cfg.latent_dim;
  const int mid = std::max(d, wide());
  if (mid != wide()) throw std::runtime_error("acemusic: latent_dim wider than the bottleneck is not supported");
  bottleneck_conv1 = bottleneck_conv2 = bottleneck_shortcut = output_conv = Conv{};
  want_snake(u, sf, "bottleneck_block.act", d, bottleneck_act);
  want_conv(u, sf, "bottleneck_block.conv1", mid, 1, 1, d, bottleneck_conv1);
  want_snake(u, sf, "bottleneck_block.act2", mid, bottleneck_act2);
  want_conv(u, sf, "bottleneck_block.conv2", wide(), 1, 1, mid, bottleneck_conv2);
  if (d != wide()) want_conv(u, sf, "bottleneck_block.shortcut", wide(), 1, 1, d, bottleneck_shortcut);

  make_block(u, sf, "pre_split_block", narrow(), 2 * narrow(), 1, 1, k_bottleneck_bins, pre_split);
  int bins = k_bottleneck_bins;
  for (int i = 0; i < k_stream_blocks; ++i) {
    const BlockSpec& s = k_stream[i];
    make_block(u, sf, "decoder_stream." + std::to_string(i), s.in_mult * cfg.width, s.out_mult * cfg.width,
               s.stride_rows, s.stride_cols, bins, stream_blocks[i]);
    bins *= s.stride_cols;
  }
  if (bins != ops::k_fft_bins) throw std::runtime_error("acemusic: decoder stream does not reach 2048 bins");
  want_conv(u, sf, "output_conv", ops::k_head_outputs, ops::k_head_kernel, ops::k_head_kernel, cfg.width, output_conv);
  return u;
}

void Decoder::Impl::upload(const Safetensors& sf, const std::vector<Upload>& uploads) {
  Bump m = Bump::measure();
  for (const Upload& up : uploads) m.alloc<float>(up.count);
  m.alloc<float>(ops::k_fft_size);
  m.alloc<float2>(ops::k_fft_bins);
  weights.resize(m.bytes());

  Bump b = Bump::over(weights.at(0), weights.capacity());
  std::vector<float> staged;
  for (const Upload& up : uploads) {
    float* dst = b.alloc<float>(up.count);
    const TensorView& view = sf.at(up.name);
    const void* src = view.data;
    if (view.dtype != Dtype::f32) {
      staged.resize(up.count);
      read_into(sf, up.name, staged.data(), up.count);
      src = staged.data();
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, src, up.count * sizeof(float), cudaMemcpyHostToDevice, stream));
    *up.target = dst;
  }

  std::vector<float> hann(ops::k_fft_size);
  std::vector<float2> tw(ops::k_fft_bins);
  for (int n = 0; n < ops::k_fft_size; ++n)
    hann[n] = float(0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * n / ops::k_fft_size));
  for (int k = 0; k < ops::k_fft_bins; ++k) {
    const double angle = 2.0 * std::numbers::pi * k / ops::k_fft_size;
    tw[k] = make_float2(float(std::cos(angle)), float(std::sin(angle)));
  }
  float* window_dev = b.alloc<float>(ops::k_fft_size);
  float2* twiddle_dev = b.alloc<float2>(ops::k_fft_bins);
  CUDA_CHECK(cudaMemcpyAsync(window_dev, hann.data(), hann.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(twiddle_dev, tw.data(), tw.size() * sizeof(float2), cudaMemcpyHostToDevice, stream));
  window = window_dev;
  twiddle = twiddle_dev;
  gpu::sync_setup(stream);
}

void Decoder::Impl::plan_workspace() {
  const int t = cfg.chunk_frames;
  std::size_t big = 0, side = std::size_t(2) * narrow() * t * k_bottleneck_bins;
  int rows = t, cols = k_bottleneck_bins;
  for (const Block& b : stream_blocks) {
    side = std::max(side, std::size_t(b.out) * rows * cols);
    rows *= b.geom.stride_rows;
    cols *= b.geom.stride_cols;
    big = std::max(big, std::size_t(b.out) * rows * cols);
  }
  const int spec_frames = 4 * t;
  auto layout = [&](Bump& w) {
    lat = w.alloc<float>(std::size_t(cfg.latent_dim) * t);
    bott_s = w.alloc<float>(std::size_t(wide()) * t);
    bott_h = w.alloc<float>(std::size_t(wide()) * t);
    split = w.alloc<float>(std::size_t(2) * narrow() * t * k_bottleneck_bins);
    big_a = w.alloc<float>(big);
    big_b = w.alloc<float>(big);
    side_s = w.alloc<float>(side);
    side_h = w.alloc<float>(side);
    col = w.alloc<float>(k_col_floats);
    spec = w.alloc<float>(std::size_t(2) * 2 * spec_frames * ops::k_fft_bins);
    frames = w.alloc<float>(std::size_t(2) * spec_frames * ops::k_fft_size);
    pcm = w.alloc<float>(std::size_t(2) * t * cfg.samples_per_latent);
    blas_ws = w.alloc<std::byte>(k_blas_ws_bytes);
  };
  Bump m = Bump::measure();
  layout(m);
  work.resize(m.bytes());
  Bump w = Bump::over(work.at(0), work.capacity());
  layout(w);
  lat_host.assign(std::size_t(cfg.latent_dim) * t, 0.0f);
}

void Decoder::Impl::gemm(int m, int n, int k, const float* a, const float* b, int ldb, float* c, int ldc,
                         float beta) const {
  linear::sgemm_rm(false, false, m, n, k, 1.0f, a, k, b, ldb, beta, c, ldc, false, blas_ws, k_blas_ws_bytes, stream);
}

void Decoder::Impl::conv3x3(const Block& b, const float* x, int rows, int cols, float* y) const {
  const std::size_t pixels = std::size_t(rows) * cols;
  const int k = 9 * b.in;
  std::size_t strip = k_col_floats / k / k_strip_align_elems * k_strip_align_elems;
  if (strip == 0) throw std::runtime_error("acemusic: conv3x3 column buffer too small");
  strip = std::min(strip, pixels);
  for (std::size_t p0 = 0; p0 < pixels; p0 += strip) {
    const int count = int(std::min(strip, pixels - p0));
    ops::im2col3x3(x, b.in, rows, cols, p0, count, col, stream);
    gemm(b.out, count, k, b.conv1.weight, col, count, y + p0, int(pixels));
  }
  ops::add_bias(y, b.conv1.bias, b.out, pixels, stream);
}

void Decoder::Impl::transposed(const Block& b, const float* h, int rows, int cols, float* y) const {
  const int taps = b.out * b.geom.kernel_rows * b.geom.kernel_cols;
  const int unit = strip_unit_rows(cols);
  int strip = int(k_col_floats / (std::size_t(taps) * cols)) / unit * unit;
  if (strip == 0) throw std::runtime_error("acemusic: transposed conv column buffer too small");
  strip = std::min(strip, rows);
  const int pixels = rows * cols;
  for (int r0 = 0; r0 < rows; r0 += strip) {
    const int count = std::min(strip, rows - r0);
    gemm(taps, count * cols, b.out, b.transposed.weight, h + std::size_t(r0) * cols, pixels, col, count * cols);
    ops::gather_transposed(col, b.geom, r0, count, cols, rows * b.geom.stride_rows, cols * b.geom.stride_cols, y,
                           stream);
  }
}

void Decoder::Impl::run_block(const Block& b, float* x, int rows, int cols, float* y) const {
  if (cols != b.bins) throw std::runtime_error("acemusic: block input bins != its activation's bins");
  const std::size_t pixels = std::size_t(rows) * cols;
  if (b.has_projection) {
    gemm(b.out, int(pixels), b.in, b.projection.weight, x, int(pixels), side_s, int(pixels));
  } else {
    CUDA_CHECK(cudaMemcpyAsync(side_s, x, pixels * b.in * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  ops::snake_bins(x, b.act, std::size_t(b.in) * rows, cols, stream);
  conv3x3(b, x, rows, cols, side_h);
  ops::snake_bins(side_h, b.act, std::size_t(b.out) * rows, cols, stream);
  ops::spread(side_s, b.has_projection ? b.projection.bias : nullptr, b.transposed.bias, b.out,
              rows * b.geom.stride_rows, cols * b.geom.stride_cols, b.geom.stride_rows, b.geom.stride_cols, y, stream);
  transposed(b, side_h, rows, cols, y);
}

void Decoder::Impl::run_bottleneck(int t) const {
  const int d = cfg.latent_dim;
  if (bottleneck_shortcut.weight) {
    gemm(wide(), t, d, bottleneck_shortcut.weight, lat, t, bott_s, t);
    ops::add_bias(bott_s, bottleneck_shortcut.bias, wide(), t, stream);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(bott_s, lat, std::size_t(d) * t * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  ops::snake_channels(lat, bottleneck_act, d, t, stream);
  gemm(wide(), t, d, bottleneck_conv1.weight, lat, t, bott_h, t);
  ops::add_bias(bott_h, bottleneck_conv1.bias, wide(), t, stream);
  ops::snake_channels(bott_h, bottleneck_act2, wide(), t, stream);
  gemm(wide(), t, wide(), bottleneck_conv2.weight, bott_h, t, bott_s, t, 1.0f);
  ops::add_bias(bott_s, bottleneck_conv2.bias, wide(), t, stream);
  ops::unfold_bins(bott_s, narrow(), k_bottleneck_bins, t, bott_h, stream);
}

void Decoder::Impl::run_chunk(const float* latent, int start, int count) {
  const perf::Range range("acemusic_chunk");
  const int d = cfg.latent_dim;
  for (int t = 0; t < count; ++t)
    for (int c = 0; c < d; ++c) lat_host[std::size_t(c) * count + t] = latent[std::size_t(start + t) * d + c];
  CUDA_CHECK(cudaMemcpyAsync(lat, lat_host.data(), std::size_t(d) * count * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  run_bottleneck(count);
  run_block(pre_split, bott_h, count, k_bottleneck_bins, split);

  const std::size_t half = std::size_t(narrow()) * count * k_bottleneck_bins;
  const int spec_frames = 4 * count;
  for (int s = 0; s < 2; ++s) {
    float* x = split + s * half;
    float* y = big_a;
    int rows = count, cols = k_bottleneck_bins;
    for (const Block& b : stream_blocks) {
      run_block(b, x, rows, cols, y);
      rows *= b.geom.stride_rows;
      cols *= b.geom.stride_cols;
      x = y;
      y = (y == big_a) ? big_b : big_a;
    }
    if (rows != spec_frames || cols != ops::k_fft_bins) throw std::runtime_error("acemusic: unexpected spectrum shape");
    ops::head(x, output_conv.weight, output_conv.bias, cfg.width, rows, cols,
              spec + std::size_t(s) * 2 * spec_frames * ops::k_fft_bins, stream);
  }
  ops::irfft_window(spec, twiddle, window, 2, spec_frames, frames, stream);
  ops::overlap_add(frames, window, 2, spec_frames, k_hop, count * cfg.samples_per_latent, pcm, stream);
}

Decoder::Decoder() : impl_(std::make_unique<Impl>()) {}
Decoder::~Decoder() = default;
Decoder::Decoder(Decoder&&) noexcept = default;
Decoder& Decoder::operator=(Decoder&&) noexcept = default;

void Decoder::load(const std::filesystem::path& path) {
  release();
  const bool is_dir = std::filesystem::is_directory(path);
  const std::filesystem::path file = is_dir ? path / "weights.safetensors" : path;
  const std::filesystem::path config_json = (is_dir ? path : path.parent_path()) / "config.json";
  impl_->cfg = std::filesystem::exists(config_json) ? load_config(config_json) : DecoderConfig{};

  const Safetensors sf(file);
  if (sf.has("bottleneck_block.act.alpha"))
    impl_->cfg.latent_dim = int(sf.at("bottleneck_block.act.alpha").shape.at(0));
  impl_->validate();
  const std::vector<Upload> uploads = impl_->describe(sf);
  impl_->upload(sf, uploads);
  sf.advise_dontneed();
  impl_->plan_workspace();
  impl_->loaded = true;
}

void Decoder::release() {
  impl_->loaded = false;
  impl_->work.release();
  impl_->weights.release();
  impl_->lat_host.clear();
}

bool Decoder::loaded() const noexcept { return impl_ && impl_->loaded; }
const DecoderConfig& Decoder::config() const noexcept { return impl_->cfg; }
std::size_t Decoder::weights_bytes() const noexcept { return impl_->weights.capacity(); }
std::size_t Decoder::workspace_bytes() const noexcept { return impl_->work.capacity(); }

std::vector<float> Decoder::decode_pcm(const float* latent, int frames, std::int64_t start_sample) {
  if (!loaded()) throw std::runtime_error("acemusic: decode_pcm called before load");
  if (latent == nullptr || frames <= 0) throw std::invalid_argument("acemusic: empty latent");
  Impl& m = *impl_;
  const std::int64_t spl = m.cfg.samples_per_latent;
  const std::int64_t total_samples = std::int64_t(frames) * spl;
  if (start_sample < 0 || start_sample > total_samples)
    throw std::invalid_argument("acemusic: start_sample outside latent window");
  std::vector<float> out(std::size_t(total_samples - start_sample) * 2);
  if (out.empty()) return out;

  const int chunk = m.cfg.chunk_frames;
  const int last = std::max(0, frames - chunk);
  std::vector<int> starts;
  for (int s = 0; s < last; s += chunk - m.cfg.chunk_overlap) starts.push_back(s);
  starts.push_back(last);

  std::int64_t position = start_sample;
  for (const int start : starts) {
    const int end = std::min(frames, start + chunk);
    const int stable_end = start == last ? end : end - m.cfg.chunk_overlap / 2;
    if (std::int64_t(stable_end) * spl <= position) continue;
    m.run_chunk(latent, start, end - start);
    const std::int64_t from = position - std::int64_t(start) * spl;
    const std::int64_t count = std::int64_t(stable_end) * spl - position;
    CUDA_CHECK(cudaMemcpyAsync(out.data() + std::size_t(position - start_sample) * 2, m.pcm + std::size_t(from) * 2,
                               std::size_t(count) * 2 * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
    gpu::sync_download(m.stream);
    position = std::int64_t(stable_end) * spl;
  }
  return out;
}

void write_wav(const std::filesystem::path& path, const std::vector<float>& interleaved_stereo, int sample_rate) {
  audio_codec::AudioBuffer audio;
  audio.channels = 2;
  audio.frames = int(interleaved_stereo.size() / 2);
  audio.sample_rate = sample_rate;
  audio.planar.resize(std::size_t(audio.frames) * 2);
  for (int i = 0; i < audio.frames; ++i) {
    audio.planar[i] = interleaved_stereo[std::size_t(i) * 2];
    audio.planar[std::size_t(audio.frames) + i] = interleaved_stereo[std::size_t(i) * 2 + 1];
  }
  audio_codec::write_audio(path, audio, true);
}

}  // namespace h3::acemusic
