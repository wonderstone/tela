#include "h3/soulxsinger_dit.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/qwen35/ops.h"
#include "models/soulxsinger/nn.h"
#include "models/soulxsinger/ops.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <set>
#include <string>

namespace h3::soulxsinger {

namespace {

namespace fs = std::filesystem;
using nn::Shape;
using qwen35::ops::Rows;

const std::string k_scope = "dit";
const std::string k_est = "diff_estimator.";
constexpr int k_head_dim = 64;
const std::vector<std::string> k_mlps = {"cond_mlp", "mel_mlp", "mel_out_mlp", "diff_step_mlp"};

[[noreturn]] void fail(const std::string& what) { nn::fail(k_scope, what); }

DitConfig read_config(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  DitConfig c;
  c.mel = j.value("mel_dim", c.mel);
  c.hidden = j.value("hidden_size", c.hidden);
  c.layers = j.value("num_layers", c.layers);
  c.heads = j.value("num_heads", c.heads);
  c.ffn = j.value("intermediate_size", c.ffn);
  c.cond = j.value("cond_dim", c.cond);
  c.rope_theta = j.value("rope_theta", c.rope_theta);
  c.eps = j.value("rms_norm_eps", c.eps);
  c.rescale = j.value("rescale_cfg", c.rescale);
  if (j.value("use_embedding", false)) fail("use_embedding (an nn.Embedding cond_emb) is not the SVC checkpoint");
  if (j.value("cond_scale_factor", 1) != 1) fail("cond_scale_factor != 1 (resampling layers) is not supported");
  if (c.heads <= 0 || c.hidden != c.heads * k_head_dim) fail("hidden_size must be num_heads * 64");
  if (c.ffn != 4 * c.hidden) fail("intermediate_size must be 4 * hidden_size (DiffLlama)");
  if (c.mel <= 0 || c.cond <= 0 || c.layers <= 0 || !(c.rope_theta > 0.0f)) fail("invalid config");
  return c;
}

Rows rows_of(float* base, int groups, int ld, int stride) {
  Rows r;
  r.base = base;
  r.groups = groups;
  r.ld = ld;
  r.stride = stride;
  return r;
}

// Linear(in, ffn) + SiLU + Linear(ffn, out).
struct Mlp {
  nn::Weight w1;
  const float* b1 = nullptr;
  nn::Weight w2;
  const float* b2 = nullptr;
};

struct Layer {
  nn::Weight qkv;      // [3 hidden, hidden] = q_proj; k_proj; v_proj
  nn::Weight o;        // [hidden, hidden]
  nn::Weight gate_up;  // [2 ffn, hidden] = gate_proj; up_proj
  nn::Weight down;     // [hidden, ffn]
};

std::string layer_prefix(int l) { return k_est + "layers." + std::to_string(l) + "."; }

}  // namespace

struct Dit::Impl {
  DitConfig cfg;
  bool loaded = false;
  Storage storage = Storage::f32;
  cudaStream_t stream = nullptr;

  Arena params;
  nn::Gemm gemm;
  const float* emb_w = nullptr;  // FP32 in both storages (small)
  const float* emb_b = nullptr;
  Mlp cond_mlp, mel_mlp, out_mlp, step_mlp;
  nn::Weight ada_w;                  // every adaptive RMSNorm's to_weight: [norms hidden, hidden]
  const float* ada_b = nullptr;      // [norms hidden]
  const float* cond_bias = nullptr;  // cond_mlp.2.bias + mel_mlp.2.bias
  const float* inv_freq = nullptr;   // RoPE [64 / 2]
  const float* freqs = nullptr;      // SinusoidalPosEmb [hidden / 2]
  std::vector<Layer> layers;

  Arena work;
  int planned_rows = 0;
  float* feat = nullptr;
  float* cond_e = nullptr;
  float* cond_plus = nullptr;  // cond_mlp(cond_e) + mel_mlp.2.bias
  float* uncond = nullptr;     // cond_mlp(0) + mel_mlp.2.bias
  float* x_in = nullptr;
  float* h = nullptr;
  float* n = nullptr;
  float* qkv = nullptr;
  float* attn = nullptr;
  float* gu = nullptr;
  float* act = nullptr;
  float* scores = nullptr;
  float* out = nullptr;
  float* out_u = nullptr;
  float* temb_s = nullptr;
  float* temb_w = nullptr;
  float* temb = nullptr;
  float* ada = nullptr;
  float* stats = nullptr;
  std::uint16_t* narrow = nullptr;  // BF16 GEMM operand [rows, ffn], bf16 storage only

  int norms() const { return 2 * cfg.layers + 1; }

  void check_names(const Safetensors& sf) const;
  void load_params(const Safetensors& sf);
  void plan(int rows);
  void upload(float* dst, std::span<const float> src);
  std::vector<float> download(const float* src, std::size_t count);
  void embed_rows(int rows);
  void condition(int rows);
  void null_condition();
  void time(float t);
  void forward(const float* x, int rows, bool conditioned, float* y);
};

void Dit::Impl::check_names(const Safetensors& sf) const {
  std::set<std::string> known = {"cond_emb.weight", "cond_emb.bias", k_est + "norm.to_weight.weight",
                                 k_est + "norm.to_weight.bias"};
  for (const std::string& m : k_mlps)
    for (const char* f : {".0.weight", ".0.bias", ".2.weight", ".2.bias"}) known.insert(k_est + m + f);
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = layer_prefix(l);
    for (const char* f : {"q_proj", "k_proj", "v_proj", "o_proj"}) known.insert(p + "self_attn." + f + ".weight");
    for (const char* f : {"gate_proj", "up_proj", "down_proj"}) known.insert(p + "mlp." + f + ".weight");
    for (const char* f : {"input_layernorm", "post_attention_layernorm"}) {
      known.insert(p + f + ".to_weight.weight");
      known.insert(p + f + ".to_weight.bias");
    }
  }
  for (const std::string& name : sf.names())
    if (!known.contains(name)) fail("unsupported tensor " + name + " (not the SVC cfm_decoder layout)");
  if (sf.names().size() != known.size()) fail("tensor count differs from the DiffLlama layout");
}

void Dit::Impl::load_params(const Safetensors& sf) {
  const int H = cfg.hidden, F = cfg.ffn, M = cfg.mel;
  const std::size_t hh = std::size_t(H) * H, fh = std::size_t(F) * H;
  auto t = [&](const std::string& name, const Shape& shape) -> const TensorView& {
    return nn::tensor(sf, k_scope, name, shape);
  };
  const bool b16 = storage == Storage::bf16;
  nn::Staging s(k_scope);
  s.whole(t("cond_emb.weight", {H, cfg.cond}), &emb_w);
  s.whole(t("cond_emb.bias", {H}), &emb_b);
  auto mlp = [&](const std::string& name, int in, int out, Mlp& m) {
    const std::string p = k_est + name;
    s.whole(t(p + ".0.weight", {F, in}), &m.w1, b16);
    s.whole(t(p + ".0.bias", {F}), &m.b1);
    s.whole(t(p + ".2.weight", {out, F}), &m.w2, b16);
    s.whole(t(p + ".2.bias", {out}), &m.b2);
  };
  mlp("cond_mlp", H, H, cond_mlp);
  mlp("mel_mlp", M, H, mel_mlp);
  mlp("mel_out_mlp", H, M, out_mlp);
  mlp("diff_step_mlp", H, H, step_mlp);

  std::vector<float> bias = read_as<float>(sf, k_est + "cond_mlp.2.bias");
  const std::vector<float> mel_bias = read_as<float>(sf, k_est + "mel_mlp.2.bias");
  for (std::size_t i = 0; i < bias.size(); ++i) bias[i] += mel_bias[i];
  const std::size_t bias_n = bias.size();
  s.fill(s.block(bias_n, &cond_bias), 0, std::move(bias));

  const int ada = s.block(std::size_t(norms()) * hh, &ada_w, b16);
  const int ada_bias = s.block(std::size_t(norms()) * H, &ada_b);
  auto norm = [&](int index, const std::string& p) {
    s.fill(ada, std::size_t(index) * hh, t(p + ".to_weight.weight", {H, H}));
    s.fill(ada_bias, std::size_t(index) * H, t(p + ".to_weight.bias", {H}));
  };
  layers.assign(std::size_t(cfg.layers), Layer{});
  for (int l = 0; l < cfg.layers; ++l) {
    const std::string p = layer_prefix(l);
    Layer& L = layers[std::size_t(l)];
    const int qkv_block = s.block(3 * hh, &L.qkv, b16);
    s.fill(qkv_block, 0, t(p + "self_attn.q_proj.weight", {H, H}));
    s.fill(qkv_block, hh, t(p + "self_attn.k_proj.weight", {H, H}));
    s.fill(qkv_block, 2 * hh, t(p + "self_attn.v_proj.weight", {H, H}));
    s.whole(t(p + "self_attn.o_proj.weight", {H, H}), &L.o, b16);
    const int gu_block = s.block(2 * fh, &L.gate_up, b16);
    s.fill(gu_block, 0, t(p + "mlp.gate_proj.weight", {F, H}));
    s.fill(gu_block, fh, t(p + "mlp.up_proj.weight", {F, H}));
    s.whole(t(p + "mlp.down_proj.weight", {H, F}), &L.down, b16);
    norm(2 * l, p + "input_layernorm");
    norm(2 * l + 1, p + "post_attention_layernorm");
  }
  norm(norms() - 1, k_est + "norm");

  // LlamaRotaryEmbedding: 1 / theta^(2i / 64) in FP32; SinusoidalPosEmb: exp(-i log(1e4) / (half - 1)) in FP32.
  std::vector<float> rope(k_head_dim / 2);
  for (int i = 0; i < k_head_dim / 2; ++i)
    rope[std::size_t(i)] = 1.0f / std::pow(cfg.rope_theta, float(2 * i) / float(k_head_dim));
  const std::size_t rope_n = rope.size();
  s.fill(s.block(rope_n, &inv_freq), 0, std::move(rope));
  const int half = H / 2;
  const float step = float(-(std::log(10000.0) / double(half - 1)));
  std::vector<float> sin_freqs(static_cast<std::size_t>(half));
  for (int i = 0; i < half; ++i) sin_freqs[std::size_t(i)] = std::exp(float(i) * step);
  const std::size_t sin_n = sin_freqs.size();
  s.fill(s.block(sin_n, &freqs), 0, std::move(sin_freqs));

  s.upload(params, nn::k_blas_bytes, &gemm.workspace, stream);
  gemm.workspace_bytes = nn::k_blas_bytes;
  gemm.stream = stream;
}

void Dit::Impl::plan(int rows) {
  if (rows <= 0 || rows > k_max_rows) fail(std::to_string(rows) + " rows outside (0, " + std::to_string(k_max_rows) + "]");
  if (rows <= planned_rows) return;
  const std::size_t r = std::size_t(rows), H = std::size_t(cfg.hidden), F = std::size_t(cfg.ffn);
  const std::size_t M = std::size_t(cfg.mel);
  auto layout = [&](Bump& b) {
    feat = b.alloc<float>(r * std::size_t(cfg.cond));
    cond_e = b.alloc<float>(r * H);
    cond_plus = b.alloc<float>(r * H);
    uncond = b.alloc<float>(H);
    x_in = b.alloc<float>(r * M);
    h = b.alloc<float>(r * H);
    n = b.alloc<float>(r * H);
    qkv = b.alloc<float>(r * 3 * H);
    attn = b.alloc<float>(r * H);
    gu = b.alloc<float>(r * 2 * F);
    act = b.alloc<float>(r * F);
    scores = b.alloc<float>(r * std::size_t(nn::score_ld(rows)));
    out = b.alloc<float>(r * M);
    out_u = b.alloc<float>(r * M);
    temb_s = b.alloc<float>(H);
    temb_w = b.alloc<float>(F);
    temb = b.alloc<float>(H);
    ada = b.alloc<float>(std::size_t(norms()) * H);
    stats = b.alloc<float>(4);
    if (storage == Storage::bf16) narrow = b.alloc<std::uint16_t>(r * F);
  };
  Bump m = Bump::measure();
  layout(m);
  work.resize(m.bytes());
  Bump b = Bump::over(work.at(0), work.capacity());
  layout(b);
  gemm.narrow = storage == Storage::bf16 ? narrow : nullptr;
  gemm.narrow_elems = storage == Storage::bf16 ? r * F : 0;
  planned_rows = rows;
}

void Dit::Impl::upload(float* dst, std::span<const float> src) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src.data(), src.size_bytes(), cudaMemcpyHostToDevice, stream));
}

std::vector<float> Dit::Impl::download(const float* src, std::size_t count) {
  std::vector<float> host(count);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return host;
}

void Dit::Impl::embed_rows(int rows) {
  gemm.linear(feat, cfg.cond, emb_w, cfg.cond, rows, cfg.hidden, cfg.cond, cond_e, cfg.hidden);
  ops::bias_act(cond_e, cfg.hidden, rows, cfg.hidden, emb_b, ops::Act::none, stream);
}

void Dit::Impl::condition(int rows) {
  const int H = cfg.hidden, F = cfg.ffn;
  gemm.linear(cond_e, H, cond_mlp.w1, H, rows, F, H, act, F);
  ops::bias_act(act, F, rows, F, cond_mlp.b1, ops::Act::silu, stream);
  gemm.linear(act, F, cond_mlp.w2, F, rows, H, F, cond_plus, H);
  ops::bias_act(cond_plus, H, rows, H, cond_bias, ops::Act::none, stream);
}

// cond_mlp of the all-zero condition: Linear(0) is its bias, so one row W2 silu(b1) + b2 serves every position.
void Dit::Impl::null_condition() {
  const int H = cfg.hidden, F = cfg.ffn;
  CUDA_CHECK(cudaMemsetAsync(act, 0, std::size_t(F) * sizeof(float), stream));
  ops::bias_act(act, F, 1, F, cond_mlp.b1, ops::Act::silu, stream);
  gemm.linear(act, F, cond_mlp.w2, F, 1, H, F, uncond, H);
  ops::bias_act(uncond, H, 1, H, cond_bias, ops::Act::none, stream);
}

// diff_step_mlp(SinusoidalPosEmb(t)) and every adaptive RMSNorm weight of this t, shared by the CFG pair.
void Dit::Impl::time(float t) {
  const int H = cfg.hidden, F = cfg.ffn, wide = norms() * H;
  ops::sinusoid(t, freqs, H / 2, temb_s, stream);
  gemm.linear(temb_s, H, step_mlp.w1, H, 1, F, H, temb_w, F);
  ops::bias_act(temb_w, F, 1, F, step_mlp.b1, ops::Act::silu, stream);
  gemm.linear(temb_w, F, step_mlp.w2, F, 1, H, F, temb, H);
  ops::bias_act(temb, H, 1, H, step_mlp.b2, ops::Act::none, stream);
  gemm.linear(temb, H, ada_w, H, 1, wide, H, ada, wide);
  ops::bias_act(ada, wide, 1, wide, ada_b, ops::Act::none, stream);
}

void Dit::Impl::forward(const float* x, int rows, bool conditioned, float* y) {
  const perf::Range range("soulxsinger_dit_forward");
  const int H = cfg.hidden, F = cfg.ffn, M = cfg.mel, heads = cfg.heads;
  gemm.linear(x, M, mel_mlp.w1, M, rows, F, M, act, F);
  ops::bias_act(act, F, rows, F, mel_mlp.b1, ops::Act::silu, stream);
  if (conditioned) {
    CUDA_CHECK(cudaMemcpyAsync(h, cond_plus, std::size_t(rows) * H * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    gemm.linear(act, F, mel_mlp.w2, F, rows, H, F, h, H, 1.0f);
  } else {
    gemm.linear(act, F, mel_mlp.w2, F, rows, H, F, h, H);
    ops::bias_act(h, H, rows, H, uncond, ops::Act::none, stream);
  }
  const Rows hr = rows_of(h, 1, H, 0), nr = rows_of(n, 1, H, 0);
  const float scale = 1.0f / std::sqrt(float(k_head_dim));
  for (int l = 0; l < cfg.layers; ++l) {
    const Layer& L = layers[std::size_t(l)];
    qwen35::ops::rms_norm(hr, nr, ada + std::size_t(2 * l) * H, false, rows, H, cfg.eps, stream);
    gemm.linear(n, H, L.qkv, H, rows, 3 * H, H, qkv, 3 * H);
    qwen35::ops::rope(rows_of(qkv, heads, 3 * H, k_head_dim), rows * heads, k_head_dim, 0, inv_freq, stream);
    qwen35::ops::rope(rows_of(qkv + H, heads, 3 * H, k_head_dim), rows * heads, k_head_dim, 0, inv_freq, stream);
    nn::attention(gemm, qkv, qkv + H, qkv + 2 * H, 3 * H, rows, heads, k_head_dim, scale, scores, attn, H);
    gemm.linear(attn, H, L.o, H, rows, H, H, h, H, 1.0f);
    qwen35::ops::rms_norm(hr, nr, ada + std::size_t(2 * l + 1) * H, false, rows, H, cfg.eps, stream);
    gemm.linear(n, H, L.gate_up, H, rows, 2 * F, H, gu, 2 * F);
    qwen35::ops::silu_mul(gu, rows, F, act, stream);
    gemm.linear(act, F, L.down, F, rows, H, F, h, H, 1.0f);
  }
  qwen35::ops::rms_norm(hr, nr, ada + std::size_t(norms() - 1) * H, false, rows, H, cfg.eps, stream);
  gemm.linear(n, H, out_mlp.w1, H, rows, F, H, act, F);
  ops::bias_act(act, F, rows, F, out_mlp.b1, ops::Act::silu, stream);
  gemm.linear(act, F, out_mlp.w2, F, rows, M, F, y, M);
  ops::bias_act(y, M, rows, M, out_mlp.b2, ops::Act::none, stream);
}

Dit::Dit() : impl_(std::make_unique<Impl>()) {}
Dit::~Dit() = default;
Dit::Dit(Dit&&) noexcept = default;
Dit& Dit::operator=(Dit&&) noexcept = default;

void Dit::load(const std::filesystem::path& path, Storage storage) {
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

void Dit::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.params.release();
  m.work.release();
  m.layers.clear();
  m.planned_rows = 0;
  m.narrow = nullptr;
  m.gemm.narrow = nullptr;
  m.gemm.narrow_elems = 0;
}

bool Dit::loaded() const noexcept { return impl_ && impl_->loaded; }
Storage Dit::storage() const noexcept { return impl_->storage; }
const DitConfig& Dit::config() const noexcept { return impl_->cfg; }
std::size_t Dit::weights_bytes() const noexcept { return impl_->params.capacity(); }
std::size_t Dit::workspace_bytes() const noexcept { return impl_->work.capacity(); }

std::vector<float> Dit::embed(std::span<const float> features) {
  if (!loaded()) fail("embed before load");
  Impl& m = *impl_;
  const std::size_t width = std::size_t(m.cfg.cond);
  if (features.empty() || features.size() % width) fail("features must be [rows, " + std::to_string(width) + "]");
  const int rows = int(features.size() / width);
  m.plan(rows);
  m.upload(m.feat, features);
  m.embed_rows(rows);
  return m.download(m.cond_e, std::size_t(rows) * m.cfg.hidden);
}

std::vector<float> Dit::estimate(std::span<const float> x, float t, std::span<const float> cond) {
  if (!loaded()) fail("estimate before load");
  Impl& m = *impl_;
  const std::size_t mel = std::size_t(m.cfg.mel), hidden = std::size_t(m.cfg.hidden);
  if (x.empty() || x.size() % mel) fail("x must be [rows, " + std::to_string(mel) + "]");
  const int rows = int(x.size() / mel);
  if (!cond.empty() && cond.size() != std::size_t(rows) * hidden) fail("cond must be [rows, hidden] or empty");
  m.plan(rows);
  m.upload(m.x_in, x);
  if (cond.empty()) {
    m.null_condition();
  } else {
    m.upload(m.cond_e, cond);
    m.condition(rows);
  }
  m.time(t);
  m.forward(m.x_in, rows, !cond.empty(), m.out);
  return m.download(m.out, x.size());
}

std::vector<float> Dit::sample(std::span<const float> prompt, std::span<const float> features,
                               std::span<const float> noise, int steps, float cfg) {
  if (!loaded()) fail("sample before load");
  Impl& m = *impl_;
  const std::size_t mel = std::size_t(m.cfg.mel), width = std::size_t(m.cfg.cond);
  if (prompt.size() % mel || noise.empty() || noise.size() % mel) fail("prompt and noise must be [rows, mel]");
  if (features.size() % width) fail("features must be [rows, cond]");
  const int p = int(prompt.size() / mel), g = int(noise.size() / mel), rows = int(features.size() / width);
  if (p + g != rows) fail("features rows " + std::to_string(rows) + " != prompt " + std::to_string(p) + " + target " +
                          std::to_string(g));
  if (steps < 1) fail("steps must be >= 1");
  if (g < 2) fail("the target needs at least two frames (CFG rescale takes a std)");
  m.plan(rows);
  m.upload(m.feat, features);
  if (p) m.upload(m.x_in, prompt);
  m.upload(m.x_in + std::size_t(p) * mel, noise);
  m.embed_rows(rows);
  m.condition(rows);
  if (cfg > 0.0f) m.null_condition();

  const perf::Range range("soulxsinger_dit_sample");
  float* xt = m.x_in + std::size_t(p) * mel;
  const float* flow = m.out + std::size_t(p) * mel;
  const int n = g * int(mel);
  const double h = 1.0 / double(steps);
  for (int i = 0; i < steps; ++i) {
    m.time(float((double(i) + 0.5) * h));
    m.forward(m.x_in, rows, true, m.out);
    if (cfg > 0.0f) {
      m.forward(xt, g, false, m.out_u);
      ops::guide(flow, m.out_u, n, cfg, m.stream);
      ops::moments(flow, n, m.stats, m.stream);
      ops::moments(m.out_u, n, m.stats + 2, m.stream);
      ops::cfg_step(xt, m.out_u, n, m.stats + 1, m.stats + 3, m.cfg.rescale, float(h), m.stream);
    } else {
      ops::axpy(xt, flow, std::size_t(n), float(h), m.stream);
    }
  }
  return m.download(xt, std::size_t(n));
}

}  // namespace h3::soulxsinger
