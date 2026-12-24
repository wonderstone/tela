#include "h3/soulxsinger_rmvpe.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/soulxsinger/ops.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::soulxsinger {

namespace {

namespace fs = std::filesystem;
using Shape = std::vector<std::int64_t>;

constexpr int k_levels = 5;      // encoder levels = decoder levels
constexpr int k_inters = 4;      // intermediate levels
constexpr int k_blocks = 4;      // ConvBlockRes per level
constexpr int k_base = 16;       // en_out_channels
constexpr int k_width = 128;     // mel bins = the UNet's width
constexpr int k_cnn_out = 3;
constexpr int k_gru = 256;
constexpr int k_frame_align = 32;  // 2^k_levels
constexpr int k_max_frames = 60000;
constexpr float k_bn_eps = 1e-5f;
constexpr std::size_t k_blas_bytes = 32ull << 20;
constexpr std::size_t k_col_budget = 16ull << 20;  // floats of one im2col chunk

void fail(const std::string& what) { throw std::runtime_error("soulxsinger rmvpe: " + what); }

std::string shape_text(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

std::vector<float> take(const Safetensors& sf, const std::string& name, const Shape& shape) {
  if (!sf.has(name)) fail("missing tensor " + name);
  const TensorView& view = sf.at(name);
  if (view.shape != shape) fail(name + " has shape " + shape_text(view.shape) + ", expected " + shape_text(shape));
  std::vector<float> out = read_as<float>(sf, name);
  for (const float v : out)
    if (!std::isfinite(v)) fail(name + " is not finite");
  return out;
}

std::uint32_t alignment_of(const void* p) {
  const auto bits = reinterpret_cast<std::uintptr_t>(p);
  const std::uintptr_t low = bits & (~bits + 1);
  return std::uint32_t(std::min<std::uintptr_t>(low ? low : 256, 256));
}

// BatchNorm2d (eval) as a per-channel scale and shift.
struct Affine {
  std::vector<float> scale, shift;
};

Affine batch_norm(const Safetensors& sf, const std::string& prefix, int channels) {
  const Shape c{channels};
  const std::vector<float> g = take(sf, prefix + ".weight", c), b = take(sf, prefix + ".bias", c);
  const std::vector<float> m = take(sf, prefix + ".running_mean", c), v = take(sf, prefix + ".running_var", c);
  Affine a{std::vector<float>(std::size_t(channels)), std::vector<float>(std::size_t(channels))};
  for (std::size_t i = 0; i < std::size_t(channels); ++i) {
    const double s = double(g[i]) / std::sqrt(double(v[i]) + double(k_bn_eps));
    a.scale[i] = float(s);
    a.shift[i] = float(double(b[i]) - double(m[i]) * s);
  }
  return a;
}

// Conv2d weight [out, in, k, k] (no bias) followed by BatchNorm2d, folded: w' = w * scale[out], b' = shift[out].
std::pair<std::vector<float>, std::vector<float>> fold_conv(const Safetensors& sf, const std::string& conv,
                                                            const std::string& bn, int out, int in) {
  std::vector<float> w = take(sf, conv + ".weight", {out, in, 3, 3});
  const Affine a = batch_norm(sf, bn, out);
  const std::size_t per = std::size_t(in) * 9;
  for (std::size_t o = 0; o < std::size_t(out); ++o)
    for (std::size_t i = 0; i < per; ++i) w[o * per + i] *= a.scale[o];
  return {std::move(w), a.shift};
}

// ConvTranspose2d weight [in, out, 3, 3] (no bias) followed by BatchNorm2d over out, folded.
std::pair<std::vector<float>, std::vector<float>> fold_up(const Safetensors& sf, const std::string& conv,
                                                          const std::string& bn, int in, int out) {
  std::vector<float> w = take(sf, conv + ".weight", {in, out, 3, 3});
  const Affine a = batch_norm(sf, bn, out);
  for (std::size_t i = 0; i < std::size_t(in); ++i)
    for (std::size_t o = 0; o < std::size_t(out); ++o)
      for (std::size_t k = 0; k < 9; ++k) w[(i * out + o) * 9 + k] *= a.scale[o];
  return {std::move(w), a.shift};
}

struct Conv {
  const float* w = nullptr;  // [out, in * taps]
  const float* b = nullptr;  // [out]
  int out = 0, in = 0;
};

struct Block {
  Conv first, second, shortcut;  // shortcut.w null when in == out (identity)
};

struct Up {
  const float* w = nullptr;  // [in, out * 9]
  const float* b = nullptr;  // [out]
  int in = 0, out = 0;
};

struct Staged {
  std::vector<float> host;
  const float** target = nullptr;
};

RmvpeConfig read_config(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  RmvpeConfig c;
  c.sample_rate = j.value("sample_rate", c.sample_rate);
  c.n_fft = j.value("n_fft", c.n_fft);
  c.hop = j.value("hop_length", c.hop);
  c.mels = j.value("n_mels", c.mels);
  c.clamp = j.value("clamp", c.clamp);
  c.threshold = j.value("threshold", c.threshold);
  const std::string pad = j.value("frame_pad", std::string("constant"));
  if (pad != "constant" && pad != "reflect") fail("frame_pad must be \"constant\" or \"reflect\"");
  c.reflect_pad = pad == "reflect";
  if (j.value("win_length", c.n_fft) != c.n_fft) fail("win_length must equal n_fft");
  if (c.mels != k_width) fail("n_mels must be 128 (the UNet width)");
  if (c.n_fft <= 0 || c.n_fft % 2 || c.hop <= 0 || !(c.clamp > 0.0f)) fail("invalid STFT config");
  return c;
}

std::string block_prefix(const std::string& level, int j) { return level + ".conv." + std::to_string(j); }

}  // namespace

struct Rmvpe::Impl {
  RmvpeConfig cfg;
  bool loaded = false;
  cudaStream_t stream = nullptr;

  Arena params;
  void* blas = nullptr;
  const float* in_scale = nullptr;
  const float* in_shift = nullptr;
  std::array<std::array<Block, k_blocks>, k_levels> encoder{};
  std::array<std::array<Block, k_blocks>, k_inters> inter{};
  std::array<Up, k_levels> up{};
  std::array<std::array<Block, k_blocks>, k_levels> decoder{};
  Conv cnn;
  std::array<const float*, 2> wih{}, bih{}, whh_t{}, bhh{};
  const float* fc_w = nullptr;
  const float* fc_b = nullptr;
  const float* dft = nullptr;        // [n_fft, 2 bins], Hann window folded in
  const float* mel_basis = nullptr;  // [mels, bins]

  Arena work;
  int planned_samples = 0, planned_rows = 0;
  float* pcm = nullptr;
  float* framed = nullptr;
  float* spec = nullptr;
  float* mag = nullptr;
  float* input = nullptr;  // [rows, 128] log-mel, rows = frames padded to 32
  std::array<float*, 3> buf{};
  std::array<float*, k_levels> skip{};
  float* col = nullptr;
  std::size_t col_floats = 0;
  float* feat = nullptr;
  std::array<float*, 2> gates{};
  float* rnn = nullptr;
  float* logits = nullptr;

  int bins() const { return cfg.n_fft / 2 + 1; }

  void check_names(const Safetensors& sf) const;
  void load_params(const Safetensors& sf);
  void plan(int samples, int rows);

  void gemm(const float* x, int ldx, bool trans_x, const float* w, int ldw, bool trans_w, int m, int n, int k,
            float* y, int ldy, float beta) const;
  void conv3(const Conv& c, const float* x, int height, int width, float* y);
  void block(const Block& b, int height, int width, int& cur);
  void run_unet(int rows);
  void run_head(int rows);
  void mel_into_input(std::span<const float> audio, int frames);
};

void Rmvpe::Impl::check_names(const Safetensors& sf) const {
  std::set<std::string> known = {"mel_basis", "cnn.weight", "cnn.bias", "fc.1.weight", "fc.1.bias"};
  for (const char* suffix : {"", "_reverse"})
    for (const char* field : {"weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"})
      known.insert(std::string("fc.0.gru.") + field + suffix);
  auto bn = [&](const std::string& p) {
    for (const char* f : {".weight", ".bias", ".running_mean", ".running_var", ".num_batches_tracked"})
      known.insert(p + f);
  };
  auto res = [&](const std::string& level, bool shortcut) {
    for (int j = 0; j < k_blocks; ++j) {
      const std::string p = block_prefix(level, j);
      known.insert(p + ".conv.0.weight");
      bn(p + ".conv.1");
      known.insert(p + ".conv.3.weight");
      bn(p + ".conv.4");
      if (j == 0 && shortcut) {
        known.insert(p + ".shortcut.weight");
        known.insert(p + ".shortcut.bias");
      }
    }
  };
  bn("unet.encoder.bn");
  for (int i = 0; i < k_levels; ++i) res("unet.encoder.layers." + std::to_string(i), true);
  for (int i = 0; i < k_inters; ++i) res("unet.intermediate.layers." + std::to_string(i), i == 0);
  for (int i = 0; i < k_levels; ++i) {
    const std::string p = "unet.decoder.layers." + std::to_string(i);
    known.insert(p + ".conv1.0.weight");
    bn(p + ".conv1.1");
    res(p + ".conv2", true);
  }
  for (const std::string& name : sf.names())
    if (!known.contains(name)) fail("unsupported tensor " + name + " (not the E2E(4, 1, (2, 2)) layout)");
}

void Rmvpe::Impl::load_params(const Safetensors& sf) {
  std::vector<Staged> staged;
  auto keep = [&](std::vector<float> host, const float*& target) { staged.push_back({std::move(host), &target}); };
  auto res_block = [&](const std::string& p, int in, int out, Block& b) {
    auto [w1, b1] = fold_conv(sf, p + ".conv.0", p + ".conv.1", out, in);
    auto [w2, b2] = fold_conv(sf, p + ".conv.3", p + ".conv.4", out, out);
    b.first = Conv{nullptr, nullptr, out, in};
    b.second = Conv{nullptr, nullptr, out, out};
    keep(std::move(w1), b.first.w);
    keep(std::move(b1), b.first.b);
    keep(std::move(w2), b.second.w);
    keep(std::move(b2), b.second.b);
    b.shortcut = Conv{nullptr, nullptr, out, in};
    if (in != out) {
      keep(take(sf, p + ".shortcut.weight", {out, in, 1, 1}), b.shortcut.w);
      keep(take(sf, p + ".shortcut.bias", {out}), b.shortcut.b);
    }
  };
  auto level = [&](const std::string& p, int in, int out, std::array<Block, k_blocks>& blocks) {
    for (int j = 0; j < k_blocks; ++j) res_block(block_prefix(p, j), j == 0 ? in : out, out, blocks[std::size_t(j)]);
  };

  Affine norm = batch_norm(sf, "unet.encoder.bn", 1);
  keep(std::move(norm.scale), in_scale);
  keep(std::move(norm.shift), in_shift);
  int channels = 1;
  for (int i = 0; i < k_levels; ++i) {
    level("unet.encoder.layers." + std::to_string(i), channels, k_base << i, encoder[std::size_t(i)]);
    channels = k_base << i;
  }
  const int deep = k_base << k_levels;  // 512
  for (int i = 0; i < k_inters; ++i)
    level("unet.intermediate.layers." + std::to_string(i), i == 0 ? channels : deep, deep, inter[std::size_t(i)]);
  channels = deep;
  for (int i = 0; i < k_levels; ++i) {
    const std::string p = "unet.decoder.layers." + std::to_string(i);
    const int out = channels / 2;
    Up& u = up[std::size_t(i)];
    u = Up{nullptr, nullptr, channels, out};
    auto [w, b] = fold_up(sf, p + ".conv1.0", p + ".conv1.1", channels, out);
    keep(std::move(w), u.w);
    keep(std::move(b), u.b);
    level(p + ".conv2", 2 * out, out, decoder[std::size_t(i)]);
    channels = out;
  }
  cnn = Conv{nullptr, nullptr, k_cnn_out, k_base};
  keep(take(sf, "cnn.weight", {k_cnn_out, k_base, 3, 3}), cnn.w);
  keep(take(sf, "cnn.bias", {k_cnn_out}), cnn.b);

  const int feat_width = k_cnn_out * k_width, rows = 3 * k_gru;
  for (int d = 0; d < 2; ++d) {
    const std::string s = d ? "_reverse" : "";
    keep(take(sf, "fc.0.gru.weight_ih_l0" + s, {rows, feat_width}), wih[std::size_t(d)]);
    keep(take(sf, "fc.0.gru.bias_ih_l0" + s, {rows}), bih[std::size_t(d)]);
    keep(take(sf, "fc.0.gru.bias_hh_l0" + s, {rows}), bhh[std::size_t(d)]);
    const std::vector<float> whh = take(sf, "fc.0.gru.weight_hh_l0" + s, {rows, k_gru});
    std::vector<float> t(whh.size());
    for (int r = 0; r < rows; ++r)
      for (int k = 0; k < k_gru; ++k) t[std::size_t(k) * rows + r] = whh[std::size_t(r) * k_gru + k];
    keep(std::move(t), whh_t[std::size_t(d)]);
  }
  keep(take(sf, "fc.1.weight", {Rmvpe::k_bins, 2 * k_gru}), fc_w);
  keep(take(sf, "fc.1.bias", {Rmvpe::k_bins}), fc_b);
  keep(take(sf, "mel_basis", {cfg.mels, bins()}), mel_basis);

  // Real DFT of a periodic-Hann-windowed frame: [n, k] = w[n] cos(2 pi n k / N), [n, bins + k] = -w[n] sin(...).
  const int n_fft = cfg.n_fft, nb = bins();
  std::vector<float> basis(std::size_t(n_fft) * 2 * nb);
  const double tau = 2.0 * 3.14159265358979323846;
  for (int n = 0; n < n_fft; ++n) {
    const double w = 0.5 - 0.5 * std::cos(tau * n / n_fft);
    for (int k = 0; k < nb; ++k) {
      const double angle = tau * double((std::int64_t(n) * k) % n_fft) / n_fft;
      basis[std::size_t(n) * 2 * nb + k] = float(w * std::cos(angle));
      basis[std::size_t(n) * 2 * nb + nb + k] = float(-w * std::sin(angle));
    }
  }
  keep(std::move(basis), dft);

  Bump m = Bump::measure();
  for (const Staged& s : staged) m.alloc<float>(s.host.size());
  m.alloc<std::byte>(k_blas_bytes);
  params.resize(m.bytes());
  Bump b = Bump::over(params.at(0), params.capacity());
  for (const Staged& s : staged) {
    float* dst = b.alloc<float>(s.host.size());
    CUDA_CHECK(cudaMemcpyAsync(dst, s.host.data(), s.host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    *s.target = dst;
  }
  blas = b.alloc<std::byte>(k_blas_bytes);
  gpu::sync_setup(stream);  // the staged host vectors die with this scope
}

// Buffers for a clip of `samples` (0: salience from a given mel) and a UNet of `rows` = frames padded to 32.
void Rmvpe::Impl::plan(int samples, int rows) {
  if (samples <= planned_samples && rows <= planned_rows) return;
  const int s = std::max(samples, planned_samples), r = std::max(rows, planned_rows);
  const int frames = s ? 1 + s / cfg.hop : 0, nb = bins();
  const std::size_t plane = std::size_t(r) * k_width;
  // The widest map is a decoder's concat at full resolution: 2 * 16 channels; the widest up-sampling col is the last
  // decoder's 16 * 9 rows over its (r / 2) * 64 input positions.
  const std::size_t map = 2 * k_base * plane;
  const std::size_t up_col = std::size_t(k_base) * 9 * (plane / 4);
  const std::size_t row_col = std::size_t(2 * k_base) * 9 * k_width;
  const std::size_t need_col = std::max({up_col, row_col, std::min(k_col_budget, std::size_t(2 * k_base) * 9 * plane)});
  auto layout = [&](Bump& b) {
    pcm = b.alloc<float>(std::size_t(s));
    framed = b.alloc<float>(std::size_t(frames) * cfg.n_fft);
    spec = b.alloc<float>(std::size_t(frames) * 2 * nb);
    mag = b.alloc<float>(std::size_t(frames) * nb);
    input = b.alloc<float>(plane);
    for (float*& p : buf) p = b.alloc<float>(map);
    for (int k = 0; k < k_levels; ++k) skip[std::size_t(k)] = b.alloc<float>((std::size_t(k_base) * plane) >> k);
    col = b.alloc<float>(need_col);
    feat = b.alloc<float>(std::size_t(r) * k_cnn_out * k_width);
    for (float*& g : gates) g = b.alloc<float>(std::size_t(r) * 3 * k_gru);
    rnn = b.alloc<float>(std::size_t(r) * 2 * k_gru);
    logits = b.alloc<float>(std::size_t(r) * Rmvpe::k_bins);
  };
  Bump m = Bump::measure();
  layout(m);
  work.resize(m.bytes());
  Bump b = Bump::over(work.at(0), work.capacity());
  layout(b);
  col_floats = need_col;
  planned_samples = s;
  planned_rows = r;
}

void Rmvpe::Impl::gemm(const float* x, int ldx, bool trans_x, const float* w, int ldw, bool trans_w, int m, int n,
                       int k, float* y, int ldy, float beta) const {
  // Rows start at ld-strided offsets too (the mel basis is 513 wide), so the leading dimensions bound the alignment.
  const auto stride = [](int ld) { return alignment_of(reinterpret_cast<const void*>(std::uintptr_t(ld) * 4)); };
  const std::uint32_t align = std::min({alignment_of(x), alignment_of(w), alignment_of(y), stride(ldx), stride(ldw),
                                        stride(ldy)});
  h3::linear::DenseGemm g;
  g.w = w;
  g.x = x;
  g.y = y;
  g.m = m;
  g.n = n;
  g.k = k;
  g.ldx = ldx;
  g.ldy = ldy;
  g.beta = beta;
  g.min_align = align;
  g.workspace = blas;
  g.workspace_bytes = k_blas_bytes;
  g.ldw = ldw;
  g.trans_w = trans_w;
  g.trans_x = trans_x;
  h3::linear::dense_gemm(g, stream);
}

// y [out, height, width] = conv3x3(x) without bias, im2col in row chunks within the col budget.
void Rmvpe::Impl::conv3(const Conv& c, const float* x, int height, int width, float* y) {
  const int taps = c.in * 9;
  if (std::size_t(taps) * width > col_floats) fail("im2col row exceeds the planned col buffer");
  const int chunk = int(std::clamp<std::size_t>(col_floats / (std::size_t(taps) * width), 1, std::size_t(height)));
  for (int row0 = 0; row0 < height; row0 += chunk) {
    const int rows = std::min(chunk, height - row0), n = rows * width;
    ops::im2col3(x, c.in, height, width, row0, rows, col, stream);
    gemm(c.w, taps, false, col, n, false, c.out, n, taps, y + std::size_t(row0) * width, height * width, 0.0f);
  }
}

// ConvBlockRes on buf[cur]: relu(bn(conv(relu(bn(conv(x)))))) + (shortcut(x) or x); the result's buffer becomes cur.
void Rmvpe::Impl::block(const Block& b, int height, int width, int& cur) {
  const int plane = height * width;
  float* x = buf[std::size_t(cur)];
  float* t1 = buf[std::size_t((cur + 1) % 3)];
  float* t2 = buf[std::size_t((cur + 2) % 3)];
  conv3(b.first, x, height, width, t1);
  ops::bias_relu_add(t1, b.first.b, nullptr, t1, b.first.out, plane, stream);
  if (!b.shortcut.w) {
    conv3(b.second, t1, height, width, t2);
    ops::bias_relu_add(t2, b.second.b, x, x, b.second.out, plane, stream);
    return;
  }
  gemm(b.shortcut.w, b.shortcut.in, false, x, plane, false, b.shortcut.out, plane, b.shortcut.in, t2, plane, 0.0f);
  ops::add_bias_rows(t2, b.shortcut.b, b.shortcut.out, plane, stream);
  conv3(b.second, t1, height, width, x);
  ops::bias_relu_add(x, b.second.b, t2, t2, b.second.out, plane, stream);
  cur = (cur + 2) % 3;
}

// DeepUnet + cnn on input [rows, 128] -> feat [rows, 3 * 128] (E2E: cnn(unet(mel)).transpose(1, 2).flatten(-2)).
void Rmvpe::Impl::run_unet(int rows) {
  const perf::Range range("soulxsinger_rmvpe_unet");
  int cur = 0, height = rows, width = k_width;
  CUDA_CHECK(cudaMemcpyAsync(buf[0], input, std::size_t(rows) * k_width * sizeof(float), cudaMemcpyDeviceToDevice,
                             stream));
  ops::affine(buf[0], in_scale, in_shift, 1, rows * k_width, stream);
  for (int i = 0; i < k_levels; ++i) {
    for (const Block& b : encoder[std::size_t(i)]) block(b, height, width, cur);
    const int channels = k_base << i;
    const std::size_t floats = std::size_t(channels) * height * width;
    CUDA_CHECK(cudaMemcpyAsync(skip[std::size_t(i)], buf[std::size_t(cur)], floats * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    cur = (cur + 1) % 3;
    ops::avg_pool2(skip[std::size_t(i)], channels, height, width, buf[std::size_t(cur)], stream);
    height /= 2;
    width /= 2;
  }
  for (const auto& level : inter)
    for (const Block& b : level) block(b, height, width, cur);
  for (int i = 0; i < k_levels; ++i) {
    const Up& u = up[std::size_t(i)];
    const int plane = height * width;
    gemm(u.w, u.out * 9, true, buf[std::size_t(cur)], plane, false, u.out * 9, plane, u.in, col, plane, 0.0f);
    cur = (cur + 1) % 3;
    float* cat = buf[std::size_t(cur)];
    ops::col2im_up2(col, u.out, height, width, cat, stream);
    height *= 2;
    width *= 2;
    const std::size_t half = std::size_t(u.out) * height * width;
    ops::bias_relu_add(cat, u.b, nullptr, cat, u.out, height * width, stream);
    CUDA_CHECK(cudaMemcpyAsync(cat + half, skip[std::size_t(k_levels - 1 - i)], half * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));
    for (const Block& b : decoder[std::size_t(i)]) block(b, height, width, cur);
  }
  float* out = buf[std::size_t((cur + 1) % 3)];
  conv3(cnn, buf[std::size_t(cur)], height, width, out);
  ops::add_bias_rows(out, cnn.b, k_cnn_out, height * width, stream);
  ops::swap_outer(out, k_cnn_out, rows, k_width, feat, stream);
}

// BiGRU(384, 256) + Linear(512, 360) + sigmoid over all rows (padding included, as the reference runs it).
void Rmvpe::Impl::run_head(int rows) {
  const perf::Range range("soulxsinger_rmvpe_head");
  const int width = k_cnn_out * k_width;
  for (std::size_t d = 0; d < 2; ++d)
    gemm(feat, width, false, wih[d], width, true, rows, 3 * k_gru, width, gates[d], 3 * k_gru, 0.0f);
  const ops::GruDirection fwd{gates[0], bih[0], whh_t[0], bhh[0]};
  const ops::GruDirection rev{gates[1], bih[1], whh_t[1], bhh[1]};
  ops::bigru(fwd, rev, rows, k_gru, rnn, stream);
  gemm(rnn, 2 * k_gru, false, fc_w, 2 * k_gru, true, rows, Rmvpe::k_bins, 2 * k_gru, logits, Rmvpe::k_bins, 0.0f);
  ops::bias_sigmoid(logits, fc_b, rows, Rmvpe::k_bins, stream);
}

// MelSpectrogram into input[0, frames): reflect-framed STFT magnitude, mel projection, log clamp.
void Rmvpe::Impl::mel_into_input(std::span<const float> audio, int frames) {
  const perf::Range range("soulxsinger_rmvpe_mel");
  const int nb = bins(), samples = int(audio.size());
  CUDA_CHECK(cudaMemcpyAsync(pcm, audio.data(), audio.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  ops::frame_reflect(pcm, samples, frames, cfg.hop, cfg.n_fft, framed, stream);
  gemm(framed, cfg.n_fft, false, dft, 2 * nb, false, frames, 2 * nb, cfg.n_fft, spec, 2 * nb, 0.0f);
  ops::magnitude(spec, frames, nb, mag, stream);
  gemm(mag, nb, false, mel_basis, nb, true, frames, cfg.mels, nb, input, cfg.mels, 0.0f);
  ops::log_clamp(input, std::size_t(frames) * cfg.mels, cfg.clamp, stream);
}

namespace {

int padded_rows(int frames) { return (frames + k_frame_align - 1) / k_frame_align * k_frame_align; }

void check_frames(int frames) {
  if (frames <= 0 || frames > k_max_frames)
    fail(std::to_string(frames) + " frames outside (0, " + std::to_string(k_max_frames) + "]");
}

}  // namespace

Rmvpe::Rmvpe() : impl_(std::make_unique<Impl>()) {}
Rmvpe::~Rmvpe() = default;
Rmvpe::Rmvpe(Rmvpe&&) noexcept = default;
Rmvpe& Rmvpe::operator=(Rmvpe&&) noexcept = default;

void Rmvpe::load(const std::filesystem::path& path) {
  release();
  Impl& m = *impl_;
  const bool is_dir = fs::is_directory(path);
  const fs::path file = is_dir ? path / "weights.safetensors" : path;
  const fs::path config = (is_dir ? path : path.parent_path()) / "config.json";
  if (!fs::exists(config)) fail("missing " + config.string());
  m.cfg = read_config(config);
  const Safetensors sf(file);
  m.check_names(sf);
  m.load_params(sf);
  m.loaded = true;
}

void Rmvpe::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.params.release();
  m.work.release();
  m.planned_samples = m.planned_rows = 0;
  m.col_floats = 0;
}

bool Rmvpe::loaded() const noexcept { return impl_ && impl_->loaded; }
const RmvpeConfig& Rmvpe::config() const noexcept { return impl_->cfg; }
std::size_t Rmvpe::weights_bytes() const noexcept { return impl_->params.capacity(); }
std::size_t Rmvpe::workspace_bytes() const noexcept { return impl_->work.capacity(); }
int Rmvpe::frames(std::size_t samples) const noexcept { return 1 + int(samples / std::size_t(impl_->cfg.hop)); }

std::vector<float> Rmvpe::mel(std::span<const float> pcm) {
  if (!loaded()) fail("mel before load");
  Impl& m = *impl_;
  const int n = frames(pcm.size());
  check_frames(n);
  m.plan(int(pcm.size()), padded_rows(n));
  m.mel_into_input(pcm, n);
  std::vector<float> out(std::size_t(n) * m.cfg.mels);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.input, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

std::vector<float> Rmvpe::salience(std::span<const float> mel) {
  if (!loaded()) fail("salience before load");
  Impl& m = *impl_;
  if (mel.empty() || mel.size() % std::size_t(m.cfg.mels)) fail("mel must be [frames, 128]");
  const int n = int(mel.size() / std::size_t(m.cfg.mels)), rows = padded_rows(n);
  check_frames(n);
  m.plan(0, rows);
  CUDA_CHECK(cudaMemcpyAsync(m.input, mel.data(), mel.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  ops::pad_rows(m.input, n, rows, m.cfg.mels, m.cfg.reflect_pad, m.stream);
  m.run_unet(rows);
  m.run_head(rows);
  std::vector<float> out(std::size_t(n) * k_bins);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.logits, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

std::vector<float> Rmvpe::f0(std::span<const float> pcm) {
  if (!loaded()) fail("f0 before load");
  Impl& m = *impl_;
  const int n = frames(pcm.size()), rows = padded_rows(n);
  check_frames(n);
  m.plan(int(pcm.size()), rows);
  m.mel_into_input(pcm, n);
  ops::pad_rows(m.input, n, rows, m.cfg.mels, m.cfg.reflect_pad, m.stream);
  m.run_unet(rows);
  m.run_head(rows);
  std::vector<float> sal(std::size_t(n) * k_bins);
  CUDA_CHECK(cudaMemcpyAsync(sal.data(), m.logits, sal.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return decode_f0(sal, m.cfg.threshold);
}

std::vector<float> decode_f0(std::span<const float> salience, float threshold) {
  constexpr int bins = Rmvpe::k_bins, half = 4;
  if (salience.size() % std::size_t(bins)) fail("salience must be [frames, 360]");
  const std::size_t frames = salience.size() / std::size_t(bins);
  std::vector<float> f0(frames, 0.0f);
  for (std::size_t t = 0; t < frames; ++t) {
    const float* row = salience.data() + t * bins;
    const int center = int(std::max_element(row, row + bins) - row);
    if (!(row[center] > threshold)) continue;
    double product = 0.0, weight = 0.0;
    for (int b = center - half; b <= center + half; ++b) {
      if (b < 0 || b >= bins) continue;  // the reference's zero padding of salience and cents
      const double cents = 20.0 * b + 1997.3794084376191;
      product += double(row[b]) * cents;
      weight += double(row[b]);
    }
    const double hz = 10.0 * std::pow(2.0, product / weight / 1200.0);
    f0[t] = hz == 10.0 ? 0.0f : float(hz);
  }
  return f0;
}

}  // namespace h3::soulxsinger
