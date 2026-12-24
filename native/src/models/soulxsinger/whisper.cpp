#include "h3/soulxsinger_whisper.h"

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
#include <fstream>
#include <set>
#include <string>

namespace h3::soulxsinger {

namespace {

namespace fs = std::filesystem;
using nn::Shape;

const std::string k_scope = "whisper";
constexpr int k_head_dim = 64;
constexpr int k_conv = 3;
constexpr float k_log_floor = 1e-10f;

[[noreturn]] void fail(const std::string& what) { nn::fail(k_scope, what); }

WhisperConfig read_config(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  WhisperConfig c;
  c.sample_rate = j.value("sampling_rate", c.sample_rate);
  c.n_fft = j.value("n_fft", c.n_fft);
  c.hop = j.value("hop_length", c.hop);
  c.mels = j.value("num_mel_bins", c.mels);
  c.frames = 2 * j.value("max_source_positions", c.frames / 2);
  c.dim = j.value("d_model", c.dim);
  c.layers = j.value("encoder_layers", c.layers);
  c.heads = j.value("encoder_attention_heads", c.heads);
  c.ffn = j.value("encoder_ffn_dim", c.ffn);
  if (j.value("activation_function", std::string("gelu")) != "gelu") fail("only the exact GELU activation is supported");
  if (c.heads <= 0 || c.dim != c.heads * k_head_dim) fail("d_model must be encoder_attention_heads * 64");
  if (c.n_fft <= 0 || c.n_fft % 2 || c.hop <= 0 || c.mels <= 0 || c.frames <= 0 || c.layers <= 0 || c.ffn <= 0)
    fail("invalid config");
  return c;
}

struct Layer {
  const float* ln1_w = nullptr;
  const float* ln1_b = nullptr;
  const float* qkv_w = nullptr;  // [3 dim, dim] = q_proj; k_proj; v_proj
  const float* qkv_b = nullptr;  // [3 dim], the bias-free k_proj as zeros
  const float* o_w = nullptr;
  const float* o_b = nullptr;
  const float* ln2_w = nullptr;
  const float* ln2_b = nullptr;
  const float* fc1_w = nullptr;
  const float* fc1_b = nullptr;
  const float* fc2_w = nullptr;
  const float* fc2_b = nullptr;
};

std::string layer_prefix(int l) { return "layers." + std::to_string(l) + "."; }

}  // namespace

struct Whisper::Impl {
  WhisperConfig cfg;
  bool loaded = false;
  cudaStream_t stream = nullptr;

  Arena params;
  nn::Gemm gemm;
  const float* conv1_w = nullptr;  // [dim, mels * 3]
  const float* conv1_b = nullptr;
  const float* conv2_w = nullptr;  // [dim, dim * 3]
  const float* conv2_b = nullptr;
  const float* pos = nullptr;      // [frames / 2, dim]
  std::vector<Layer> layers;
  const float* final_w = nullptr;
  const float* final_b = nullptr;
  const float* filters = nullptr;  // [bins, mels]
  const float* dft = nullptr;      // [n_fft, 2 bins]

  Arena work;
  int planned_samples = 0;
  float* pcm = nullptr;
  float* framed = nullptr;
  float* spec = nullptr;
  float* pw = nullptr;
  float* mel = nullptr;
  float* peak = nullptr;
  float* feats = nullptr;
  float* col = nullptr;
  float* c1 = nullptr;
  float* h = nullptr;
  float* n = nullptr;
  float* qkv = nullptr;
  float* attn = nullptr;
  float* wide = nullptr;
  float* scores = nullptr;

  int bins() const { return cfg.n_fft / 2 + 1; }
  int positions() const { return cfg.frames / 2; }
  void check_names(const Safetensors& sf) const;
  void load_params(const Safetensors& sf);
  void plan(int samples);
  void extract(std::span<const float> audio);
  void encoder();
};

void Whisper::Impl::check_names(const Safetensors& sf) const {
  std::set<std::string> known = {"conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "embed_positions.weight",
                                 "layer_norm.weight", "layer_norm.bias", "mel_filters"};
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = layer_prefix(l);
    for (const char* f : {"self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.v_proj.bias",
                          "self_attn.q_proj.weight", "self_attn.q_proj.bias", "self_attn.out_proj.weight",
                          "self_attn.out_proj.bias", "self_attn_layer_norm.weight", "self_attn_layer_norm.bias",
                          "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias", "final_layer_norm.weight",
                          "final_layer_norm.bias"})
      known.insert(p + f);
  }
  for (const std::string& name : sf.names())
    if (!known.contains(name)) fail("unsupported tensor " + name + " (not the WhisperEncoder layout)");
  if (sf.names().size() != known.size()) fail("tensor count differs from the WhisperEncoder layout");
}

void Whisper::Impl::load_params(const Safetensors& sf) {
  const int D = cfg.dim, F = cfg.ffn;
  const std::size_t dd = std::size_t(D) * D;
  auto t = [&](const std::string& name, const Shape& shape) -> const TensorView& {
    return nn::tensor(sf, k_scope, name, shape);
  };
  nn::Staging s(k_scope);
  s.whole(t("conv1.weight", {D, cfg.mels, k_conv}), &conv1_w);
  s.whole(t("conv1.bias", {D}), &conv1_b);
  s.whole(t("conv2.weight", {D, D, k_conv}), &conv2_w);
  s.whole(t("conv2.bias", {D}), &conv2_b);
  s.whole(t("embed_positions.weight", {positions(), D}), &pos);
  layers.assign(std::size_t(cfg.layers), Layer{});
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = layer_prefix(l);
    Layer& L = layers[std::size_t(l)];
    s.whole(t(p + "self_attn_layer_norm.weight", {D}), &L.ln1_w);
    s.whole(t(p + "self_attn_layer_norm.bias", {D}), &L.ln1_b);
    const int w = s.block(3 * dd, &L.qkv_w);
    s.fill(w, 0, t(p + "self_attn.q_proj.weight", {D, D}));
    s.fill(w, dd, t(p + "self_attn.k_proj.weight", {D, D}));
    s.fill(w, 2 * dd, t(p + "self_attn.v_proj.weight", {D, D}));
    const int b = s.block(3 * std::size_t(D), &L.qkv_b);
    s.fill(b, 0, t(p + "self_attn.q_proj.bias", {D}));
    s.fill(b, std::size_t(D), std::vector<float>(std::size_t(D), 0.0f));
    s.fill(b, 2 * std::size_t(D), t(p + "self_attn.v_proj.bias", {D}));
    s.whole(t(p + "self_attn.out_proj.weight", {D, D}), &L.o_w);
    s.whole(t(p + "self_attn.out_proj.bias", {D}), &L.o_b);
    s.whole(t(p + "final_layer_norm.weight", {D}), &L.ln2_w);
    s.whole(t(p + "final_layer_norm.bias", {D}), &L.ln2_b);
    s.whole(t(p + "fc1.weight", {F, D}), &L.fc1_w);
    s.whole(t(p + "fc1.bias", {F}), &L.fc1_b);
    s.whole(t(p + "fc2.weight", {D, F}), &L.fc2_w);
    s.whole(t(p + "fc2.bias", {D}), &L.fc2_b);
  }
  s.whole(t("layer_norm.weight", {D}), &final_w);
  s.whole(t("layer_norm.bias", {D}), &final_b);
  s.whole(t("mel_filters", {bins(), cfg.mels}), &filters);
  s.fill(s.block(std::size_t(cfg.n_fft) * 2 * bins(), &dft), 0, nn::dft_basis(cfg.n_fft));
  s.upload(params, nn::k_blas_bytes, &gemm.workspace, stream);
  gemm.workspace_bytes = nn::k_blas_bytes;
  gemm.stream = stream;
}

void Whisper::Impl::plan(int samples) {
  if (samples > k_max_samples) fail(std::to_string(samples) + " samples above " + std::to_string(k_max_samples));
  if (work.capacity() && samples <= planned_samples) return;
  const int s = std::max(samples, planned_samples), frames_all = 1 + s / cfg.hop;
  const std::size_t T = std::size_t(cfg.frames), P = std::size_t(positions()), D = std::size_t(cfg.dim);
  const std::size_t col_floats = std::max(T * cfg.mels * k_conv, P * D * k_conv);
  auto layout = [&](Bump& b) {
    pcm = b.alloc<float>(std::size_t(std::max(s, 1)));
    framed = b.alloc<float>(std::size_t(frames_all) * cfg.n_fft);
    spec = b.alloc<float>(std::size_t(frames_all) * 2 * bins());
    pw = b.alloc<float>(std::size_t(frames_all) * bins());
    mel = b.alloc<float>(std::size_t(frames_all) * cfg.mels);
    peak = b.alloc<float>(1);
    feats = b.alloc<float>(T * cfg.mels);
    col = b.alloc<float>(col_floats);
    c1 = b.alloc<float>(T * D);
    h = b.alloc<float>(P * D);
    n = b.alloc<float>(P * D);
    qkv = b.alloc<float>(P * 3 * D);
    attn = b.alloc<float>(P * D);
    wide = b.alloc<float>(P * cfg.ffn);
    scores = b.alloc<float>(P * std::size_t(nn::score_ld(positions())));
  };
  Bump m = Bump::measure();
  layout(m);
  work.resize(m.bytes());
  Bump b = Bump::over(work.at(0), work.capacity());
  layout(b);
  planned_samples = s;
}

// WhisperFeatureExtractor._torch_extract_fbank_features over the whole clip, then the encode() pad / truncation.
void Whisper::Impl::extract(std::span<const float> audio) {
  const perf::Range range("soulxsinger_whisper_features");
  const int samples = int(audio.size()), used = samples / cfg.hop, kept = std::min(used, cfg.frames);
  const std::size_t count = std::size_t(used) * cfg.mels;
  CUDA_CHECK(cudaMemcpyAsync(pcm, audio.data(), audio.size_bytes(), cudaMemcpyHostToDevice, stream));
  ops::frame(pcm, samples, used, cfg.hop, cfg.n_fft, cfg.n_fft / 2, framed, stream);
  gemm.plain(framed, cfg.n_fft, dft, 2 * bins(), used, 2 * bins(), cfg.n_fft, spec, 2 * bins());
  ops::power(spec, used, bins(), 0.0f, false, pw, stream);
  gemm.plain(pw, bins(), filters, cfg.mels, used, cfg.mels, bins(), mel, cfg.mels);
  ops::log10_clamp(mel, count, k_log_floor, stream);
  ops::peak(mel, count, peak, stream);
  ops::whisper_scale(mel, count, peak, stream);
  CUDA_CHECK(cudaMemsetAsync(feats, 0, std::size_t(cfg.frames) * cfg.mels * sizeof(float), stream));
  CUDA_CHECK(cudaMemcpyAsync(feats, mel, std::size_t(kept) * cfg.mels * sizeof(float), cudaMemcpyDeviceToDevice,
                             stream));
}

// WhisperEncoder.forward on feats -> n [positions, dim].
void Whisper::Impl::encoder() {
  const perf::Range range("soulxsinger_whisper_encoder");
  const int T = cfg.frames, P = positions(), D = cfg.dim, F = cfg.ffn;
  const int taps1 = cfg.mels * k_conv, taps2 = D * k_conv;
  ops::im2col1d(feats, T, cfg.mels, k_conv, 1, 1, T, col, stream);
  gemm.linear(col, taps1, conv1_w, taps1, T, D, taps1, c1, D);
  ops::bias_act(c1, D, T, D, conv1_b, ops::Act::gelu, stream);
  ops::im2col1d(c1, T, D, k_conv, 2, 1, P, col, stream);
  gemm.linear(col, taps2, conv2_w, taps2, P, D, taps2, h, D);
  ops::bias_act(h, D, P, D, conv2_b, ops::Act::gelu, stream);
  ops::add(h, pos, std::size_t(P) * D, stream);
  const float scale = 1.0f / std::sqrt(float(k_head_dim));
  for (const Layer& L : layers) {
    ops::layer_norm(h, n, L.ln1_w, L.ln1_b, P, D, cfg.eps, stream);
    gemm.linear(n, D, L.qkv_w, D, P, 3 * D, D, qkv, 3 * D);
    ops::bias_act(qkv, 3 * D, P, 3 * D, L.qkv_b, ops::Act::none, stream);
    nn::attention(gemm, qkv, qkv + D, qkv + 2 * D, 3 * D, P, cfg.heads, k_head_dim, scale, scores, attn, D);
    gemm.linear(attn, D, L.o_w, D, P, D, D, h, D, 1.0f);
    ops::bias_act(h, D, P, D, L.o_b, ops::Act::none, stream);
    ops::layer_norm(h, n, L.ln2_w, L.ln2_b, P, D, cfg.eps, stream);
    gemm.linear(n, D, L.fc1_w, D, P, F, D, wide, F);
    ops::bias_act(wide, F, P, F, L.fc1_b, ops::Act::gelu, stream);
    gemm.linear(wide, F, L.fc2_w, F, P, D, F, h, D, 1.0f);
    ops::bias_act(h, D, P, D, L.fc2_b, ops::Act::none, stream);
  }
  ops::layer_norm(h, n, final_w, final_b, P, D, cfg.eps, stream);
}

Whisper::Whisper() : impl_(std::make_unique<Impl>()) {}
Whisper::~Whisper() = default;
Whisper::Whisper(Whisper&&) noexcept = default;
Whisper& Whisper::operator=(Whisper&&) noexcept = default;

void Whisper::load(const std::filesystem::path& path) {
  release();
  Impl& m = *impl_;
  const nn::Files files = nn::component(path, k_scope);
  m.cfg = read_config(files.config);
  const Safetensors sf(files.weights);
  m.check_names(sf);
  m.load_params(sf);
  m.loaded = true;
}

void Whisper::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.params.release();
  m.work.release();
  m.layers.clear();
  m.planned_samples = 0;
}

bool Whisper::loaded() const noexcept { return impl_ && impl_->loaded; }
const WhisperConfig& Whisper::config() const noexcept { return impl_->cfg; }
std::size_t Whisper::weights_bytes() const noexcept { return impl_->params.capacity(); }
std::size_t Whisper::workspace_bytes() const noexcept { return impl_->work.capacity(); }

int Whisper::rows(std::size_t samples) const noexcept {
  const WhisperConfig& c = impl_->cfg;
  const std::size_t mask = (samples + std::size_t(c.hop) - 1) / std::size_t(c.hop);
  return int(std::min<std::size_t>(std::size_t(c.frames / 2), (mask + 1) / 2));
}

std::vector<float> Whisper::features(std::span<const float> pcm) {
  if (!loaded()) fail("features before load");
  Impl& m = *impl_;
  if (pcm.size() <= std::size_t(m.cfg.n_fft)) fail("a clip needs more than n_fft samples");
  m.plan(int(pcm.size()));
  m.extract(pcm);
  std::vector<float> out(std::size_t(m.cfg.frames) * m.cfg.mels);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.feats, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

std::vector<float> Whisper::encode_features(std::span<const float> features) {
  if (!loaded()) fail("encode before load");
  Impl& m = *impl_;
  if (features.size() != std::size_t(m.cfg.frames) * m.cfg.mels) fail("features must be [frames, mels]");
  m.plan(0);
  CUDA_CHECK(cudaMemcpyAsync(m.feats, features.data(), features.size_bytes(), cudaMemcpyHostToDevice, m.stream));
  m.encoder();
  std::vector<float> out(std::size_t(m.positions()) * m.cfg.dim);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.n, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

std::vector<float> Whisper::encode(std::span<const float> pcm) {
  if (!loaded()) fail("encode before load");
  Impl& m = *impl_;
  if (pcm.size() <= std::size_t(m.cfg.n_fft)) fail("a clip needs more than n_fft samples");
  m.plan(int(pcm.size()));
  m.extract(pcm);
  m.encoder();
  std::vector<float> out(std::size_t(rows(pcm.size())) * m.cfg.dim);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.n, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

}  // namespace h3::soulxsinger
