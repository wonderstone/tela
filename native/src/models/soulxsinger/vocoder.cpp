#include "h3/soulxsinger_vocoder.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/soulxsinger/nn.h"
#include "models/soulxsinger/ops.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <set>
#include <string>

namespace h3::soulxsinger {

namespace {

namespace fs = std::filesystem;
using nn::Shape;

const std::string k_scope = "vocoder";
constexpr int k_kernel = 7;
constexpr float k_ln_eps = 1e-6f;

[[noreturn]] void fail(const std::string& what) { nn::fail(k_scope, what); }

VocoderConfig read_config(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  VocoderConfig c;
  c.mels = j.value("input_channels", c.mels);
  c.dim = j.value("dim", c.dim);
  c.ffn = j.value("intermediate_dim", c.ffn);
  c.layers = j.value("num_layers", c.layers);
  c.n_fft = j.value("n_fft", c.n_fft);
  c.hop = j.value("hop_size", c.hop);
  if (j.value("padding", std::string("same")) != "same") fail("only the \"same\" ISTFT padding is supported");
  if (j.contains("adanorm_num_embeddings") && !j.at("adanorm_num_embeddings").is_null())
    fail("AdaLayerNorm (adanorm_num_embeddings) is not the SVC vocoder");
  if (c.n_fft <= 0 || c.n_fft % 2 || c.hop <= 0 || (c.n_fft - c.hop) % 2 || c.hop > c.n_fft) fail("invalid ISTFT");
  if (c.mels <= 0 || c.dim <= 0 || c.ffn <= 0 || c.layers <= 0) fail("invalid backbone config");
  return c;
}

struct Block {
  const float* dw_w = nullptr;  // [dim, 7]
  const float* dw_b = nullptr;
  const float* ln_w = nullptr;
  const float* ln_b = nullptr;
  nn::Weight w1;  // [ffn, dim]
  const float* b1 = nullptr;
  nn::Weight w2;  // [dim, ffn]
  const float* b2 = nullptr;
  const float* gamma = nullptr;
};

std::string block_prefix(int i) { return "backbone.convnext." + std::to_string(i) + "."; }

// irfft(n = N, norm "backward") of [re | im] times the window as a [2 bins, N] GEMM operand: x[n] = (1 / N) sum_k c_k
// (re_k cos(2 pi k n / N) - im_k sin(2 pi k n / N)), c = 1 at DC and Nyquist (whose imaginary parts irfft drops), else 2.
std::vector<float> irfft_basis(const std::vector<float>& window) {
  const int n_fft = int(window.size()), bins = n_fft / 2 + 1;
  std::vector<float> basis(std::size_t(2) * bins * n_fft);
  const double tau = 2.0 * 3.14159265358979323846;
  for (int k = 0; k < bins; ++k) {
    const bool edge = k == 0 || k == bins - 1;
    const double c = (edge ? 1.0 : 2.0) / double(n_fft);
    for (int n = 0; n < n_fft; ++n) {
      const double angle = tau * double((std::int64_t(n) * k) % n_fft) / n_fft;
      const double w = double(window[std::size_t(n)]);
      basis[std::size_t(k) * n_fft + n] = float(c * std::cos(angle) * w);
      basis[std::size_t(bins + k) * n_fft + n] = edge ? 0.0f : float(-c * std::sin(angle) * w);
    }
  }
  return basis;
}

}  // namespace

struct Vocoder::Impl {
  VocoderConfig cfg;
  bool loaded = false;
  Storage storage = Storage::f32;
  cudaStream_t stream = nullptr;

  Arena params;
  nn::Gemm gemm;
  const float* embed_w = nullptr;  // [dim, mels * 7]
  const float* embed_b = nullptr;
  const float* norm_w = nullptr;
  const float* norm_b = nullptr;
  std::vector<Block> blocks;
  const float* final_w = nullptr;
  const float* final_b = nullptr;
  const float* head_w = nullptr;  // [n_fft + 2, dim]
  const float* head_b = nullptr;
  const float* basis = nullptr;      // [n_fft + 2, n_fft]
  const float* window_sq = nullptr;  // [n_fft]

  Arena work;
  int planned_frames = 0;
  float* mel = nullptr;
  float* col = nullptr;
  float* x = nullptr;
  float* t = nullptr;
  float* wide = nullptr;
  float* head = nullptr;
  float* spec = nullptr;
  float* frames = nullptr;
  float* audio = nullptr;
  std::uint16_t* narrow = nullptr;  // BF16 GEMM operand [count, max(ffn, dim)], bf16 storage only

  int bins() const { return cfg.n_fft / 2 + 1; }
  void check_names(const Safetensors& sf) const;
  void load_params(const Safetensors& sf);
  void plan(int count);
  void backbone(int count);
  void istft(int count);
};

void Vocoder::Impl::check_names(const Safetensors& sf) const {
  std::set<std::string> known = {"backbone.embed.weight", "backbone.embed.bias", "backbone.norm.weight",
                                 "backbone.norm.bias", "backbone.final_layer_norm.weight",
                                 "backbone.final_layer_norm.bias", "head.out.weight", "head.out.bias",
                                 "head.istft.window"};
  for (int i = 0; i < cfg.layers; ++i)
    for (const char* f : {"dwconv.weight", "dwconv.bias", "norm.weight", "norm.bias", "pwconv1.weight",
                          "pwconv1.bias", "pwconv2.weight", "pwconv2.bias", "gamma"})
      known.insert(block_prefix(i) + f);
  for (const std::string& name : sf.names())
    if (!known.contains(name)) fail("unsupported tensor " + name + " (not the Vocos ConvNeXt + ISTFTHead layout)");
  if (sf.names().size() != known.size()) fail("tensor count differs from the Vocos layout");
}

void Vocoder::Impl::load_params(const Safetensors& sf) {
  const int D = cfg.dim, F = cfg.ffn, out = cfg.n_fft + 2;
  auto t = [&](const std::string& name, const Shape& shape) -> const TensorView& {
    return nn::tensor(sf, k_scope, name, shape);
  };
  const bool b16 = storage == Storage::bf16;
  nn::Staging s(k_scope);
  s.whole(t("backbone.embed.weight", {D, cfg.mels, k_kernel}), &embed_w);
  s.whole(t("backbone.embed.bias", {D}), &embed_b);
  s.whole(t("backbone.norm.weight", {D}), &norm_w);
  s.whole(t("backbone.norm.bias", {D}), &norm_b);
  blocks.assign(std::size_t(cfg.layers), Block{});
  for (int i = 0; i < cfg.layers; ++i) {
    const std::string p = block_prefix(i);
    Block& b = blocks[std::size_t(i)];
    s.whole(t(p + "dwconv.weight", {D, 1, k_kernel}), &b.dw_w);
    s.whole(t(p + "dwconv.bias", {D}), &b.dw_b);
    s.whole(t(p + "norm.weight", {D}), &b.ln_w);
    s.whole(t(p + "norm.bias", {D}), &b.ln_b);
    s.whole(t(p + "pwconv1.weight", {F, D}), &b.w1, b16);
    s.whole(t(p + "pwconv1.bias", {F}), &b.b1);
    s.whole(t(p + "pwconv2.weight", {D, F}), &b.w2, b16);
    s.whole(t(p + "pwconv2.bias", {D}), &b.b2);
    s.whole(t(p + "gamma", {D}), &b.gamma);
  }
  s.whole(t("backbone.final_layer_norm.weight", {D}), &final_w);
  s.whole(t("backbone.final_layer_norm.bias", {D}), &final_b);
  s.whole(t("head.out.weight", {out, D}), &head_w);
  s.whole(t("head.out.bias", {out}), &head_b);
  t("head.istft.window", {cfg.n_fft});
  const std::vector<float> window = read_as<float>(sf, "head.istft.window");
  std::vector<float> sq(window.size());
  for (std::size_t i = 0; i < window.size(); ++i) sq[i] = window[i] * window[i];
  s.fill(s.block(std::size_t(out) * cfg.n_fft, &basis), 0, irfft_basis(window));
  const std::size_t sq_n = sq.size();
  s.fill(s.block(sq_n, &window_sq), 0, std::move(sq));
  s.upload(params, nn::k_blas_bytes, &gemm.workspace, stream);
  gemm.workspace_bytes = nn::k_blas_bytes;
  gemm.stream = stream;
}

void Vocoder::Impl::plan(int count) {
  if (count <= 0 || count > k_max_frames) fail(std::to_string(count) + " frames outside (0, " +
                                               std::to_string(k_max_frames) + "]");
  if (count <= planned_frames) return;
  const std::size_t r = std::size_t(count), D = std::size_t(cfg.dim), two_bins = 2 * std::size_t(bins());
  const std::size_t narrow_elems = storage == Storage::bf16 ? r * std::max(D, std::size_t(cfg.ffn)) : 0;
  auto layout = [&](Bump& b) {
    mel = b.alloc<float>(r * cfg.mels);
    col = b.alloc<float>(r * cfg.mels * k_kernel);
    x = b.alloc<float>(r * D);
    t = b.alloc<float>(r * D);
    wide = b.alloc<float>(r * cfg.ffn);
    head = b.alloc<float>(r * two_bins);
    spec = b.alloc<float>(r * two_bins);
    frames = b.alloc<float>(r * cfg.n_fft);
    audio = b.alloc<float>(r * cfg.hop);
    if (narrow_elems) narrow = b.alloc<std::uint16_t>(narrow_elems);
  };
  Bump m = Bump::measure();
  layout(m);
  work.resize(m.bytes());
  Bump b = Bump::over(work.at(0), work.capacity());
  layout(b);
  gemm.narrow = narrow_elems ? narrow : nullptr;
  gemm.narrow_elems = narrow_elems;
  planned_frames = count;
}

void Vocoder::Impl::backbone(int count) {
  const perf::Range range("soulxsinger_vocoder_backbone");
  const int D = cfg.dim, F = cfg.ffn, taps = cfg.mels * k_kernel;
  ops::im2col1d(mel, count, cfg.mels, k_kernel, 1, k_kernel / 2, count, col, stream);
  gemm.linear(col, taps, embed_w, taps, count, D, taps, x, D);
  ops::bias_act(x, D, count, D, embed_b, ops::Act::none, stream);
  ops::layer_norm(x, x, norm_w, norm_b, count, D, k_ln_eps, stream);
  for (const Block& b : blocks) {
    ops::depthwise(x, count, D, b.dw_w, b.dw_b, k_kernel, t, stream);
    ops::layer_norm(t, t, b.ln_w, b.ln_b, count, D, k_ln_eps, stream);
    gemm.linear(t, D, b.w1, D, count, F, D, wide, F);
    ops::bias_act(wide, F, count, F, b.b1, ops::Act::gelu, stream);
    gemm.linear(wide, F, b.w2, F, count, D, F, t, D);
    ops::bias_act(t, D, count, D, b.b2, ops::Act::none, stream);
    ops::add_scaled(x, t, b.gamma, count, D, stream);
  }
  ops::layer_norm(x, t, final_w, final_b, count, D, k_ln_eps, stream);
}

void Vocoder::Impl::istft(int count) {
  const perf::Range range("soulxsinger_vocoder_istft");
  const int two_bins = 2 * bins();
  gemm.linear(t, cfg.dim, head_w, cfg.dim, count, two_bins, cfg.dim, head, two_bins);
  ops::bias_act(head, two_bins, count, two_bins, head_b, ops::Act::none, stream);
  ops::polar(head, count, bins(), spec, stream);
  gemm.plain(spec, two_bins, basis, cfg.n_fft, count, cfg.n_fft, two_bins, frames, cfg.n_fft);
  ops::overlap_add(frames, count, cfg.hop, cfg.n_fft, (cfg.n_fft - cfg.hop) / 2, window_sq, audio, stream);
}

Vocoder::Vocoder() : impl_(std::make_unique<Impl>()) {}
Vocoder::~Vocoder() = default;
Vocoder::Vocoder(Vocoder&&) noexcept = default;
Vocoder& Vocoder::operator=(Vocoder&&) noexcept = default;

void Vocoder::load(const std::filesystem::path& path, Storage storage) {
  release();
  Impl& m = *impl_;
  m.storage = storage;
  const nn::Files files = nn::component(path, k_scope);
  m.cfg = read_config(files.config);
  const Safetensors sf(files.weights);
  m.check_names(sf);
  m.load_params(sf);
  m.loaded = true;
}

void Vocoder::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.params.release();
  m.work.release();
  m.blocks.clear();
  m.planned_frames = 0;
  m.narrow = nullptr;
  m.gemm.narrow = nullptr;
  m.gemm.narrow_elems = 0;
}

bool Vocoder::loaded() const noexcept { return impl_ && impl_->loaded; }
Storage Vocoder::storage() const noexcept { return impl_->storage; }
const VocoderConfig& Vocoder::config() const noexcept { return impl_->cfg; }
std::size_t Vocoder::weights_bytes() const noexcept { return impl_->params.capacity(); }
std::size_t Vocoder::workspace_bytes() const noexcept { return impl_->work.capacity(); }

std::vector<float> Vocoder::decode(std::span<const float> mel) {
  if (!loaded()) fail("decode before load");
  Impl& m = *impl_;
  const std::size_t width = std::size_t(m.cfg.mels);
  if (mel.empty() || mel.size() % width) fail("mel must be [frames, " + std::to_string(width) + "]");
  const int count = int(mel.size() / width);
  m.plan(count);
  CUDA_CHECK(cudaMemcpyAsync(m.mel, mel.data(), mel.size_bytes(), cudaMemcpyHostToDevice, m.stream));
  m.backbone(count);
  m.istft(count);
  std::vector<float> audio(std::size_t(count) * m.cfg.hop);
  CUDA_CHECK(cudaMemcpyAsync(audio.data(), m.audio, audio.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return audio;
}

}  // namespace h3::soulxsinger
