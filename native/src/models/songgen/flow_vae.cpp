#include "h3/songgen_flow_vae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/audio_codec/oobleck.h"
#include "models/songgen/llama.h"
#include "models/songgen/ops.h"
#include "models/songgen/storage.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>

namespace h3::songgen::flow_vae {

namespace {

namespace fs = std::filesystem;

constexpr const char* k_vae_format = "tela.songgen.vae/1";
constexpr const char* k_flow_format = "tela.songgen.flow/1";
constexpr const char* k_est = "cfm_wrapper.estimator.";
constexpr std::size_t k_blas_bytes = 32ull << 20;
constexpr int k_max_frames = 1 << 16;
constexpr int k_max_steps = 64;
constexpr int k_mask_rows = 3;  // mask_emb: 0 = unused, 1 = in-context frame, 2 = generated frame

void fail(const std::string& what) { throw std::runtime_error("songgen flow_vae: " + what); }

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

nlohmann::json read_json(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  return nlohmann::json::parse(in);
}

const TensorView& shaped(const Safetensors& sf, const std::string& name, std::vector<std::int64_t> shape) {
  if (!sf.has(name)) fail("missing " + name + " (re-run tools/convert_songgen_weights.py)");
  const TensorView& v = sf.at(name);
  if (v.shape != shape) fail(name + ": unexpected shape");
  return v;
}

std::vector<float> read_f32(const Safetensors& sf, const std::string& name, std::vector<std::int64_t> shape) {
  shaped(sf, name, std::move(shape));
  return read_as<float>(sf, name);
}

// transformers Conv1D stores [in, out] (y = x @ W + b); the GEMM takes [out, in].
std::vector<float> conv1d_weight(const Safetensors& sf, const std::string& name, int in, int out) {
  const std::vector<float> w = read_f32(sf, name, {in, out});
  std::vector<float> t(w.size());
  constexpr int tile = 64;
  for (int i0 = 0; i0 < in; i0 += tile)
    for (int o0 = 0; o0 < out; o0 += tile)
      for (int i = i0; i < std::min(in, i0 + tile); ++i)
        for (int o = o0; o < std::min(out, o0 + tile); ++o)
          t[std::size_t(o) * in + i] = w[std::size_t(i) * out + o];
  return t;
}

// weight_g [out, 1, 1] * weight_v / ||weight_v[o]|| (torch weight_norm, dim 0) or a plain weight, as [out, in].
std::vector<float> folded(const Safetensors& sf, const std::string& prefix, int out, int in) {
  if (sf.has(prefix + ".weight_v")) {
    const TensorView& v = sf.at(prefix + ".weight_v");
    if (v.shape.size() != 3 || v.shape[0] != out || v.shape[1] != in || v.shape[2] != 1)
      fail(prefix + ".weight_v: expected [" + std::to_string(out) + ", " + std::to_string(in) + ", 1]");
    std::vector<float> w = read_as<float>(sf, prefix + ".weight_v");
    const std::vector<float> g = read_as<float>(sf, prefix + ".weight_g");
    if (int(g.size()) != out) fail(prefix + ".weight_g: expected " + std::to_string(out) + " entries");
    for (int o = 0; o < out; ++o) {
      double n2 = 0.0;
      for (int i = 0; i < in; ++i) n2 += double(w[std::size_t(o) * in + i]) * w[std::size_t(o) * in + i];
      const double scale = n2 > 0.0 ? g[std::size_t(o)] / std::sqrt(n2) : 0.0;
      for (int i = 0; i < in; ++i) w[std::size_t(o) * in + i] = float(w[std::size_t(o) * in + i] * scale);
    }
    return w;
  }
  if (!sf.has(prefix + ".weight")) fail("missing " + prefix + ".weight(_v)");
  std::vector<float> w = read_as<float>(sf, prefix + ".weight");
  if (w.size() != std::size_t(out) * in) fail(prefix + ".weight: unexpected size");
  return w;
}

// torch.linspace(0, 1, steps + 1) in FP32 (the kernel fills the first half forward and the second half backward).
std::vector<float> linspace01(int steps) {
  const int n = steps + 1;
  const float step = 1.0f / float(steps);
  std::vector<float> t(static_cast<std::size_t>(n));
  for (int i = 0; i < n; ++i) t[std::size_t(i)] = i < n / 2 ? step * float(i) : 1.0f - step * float(n - 1 - i);
  return t;
}

}  // namespace

// ---------------------------------------------------------------------------------------------------------- Vae

struct Vae::Impl {
  audio_codec::AutoencoderOobleck oobleck;
};

Vae::Vae() : impl_(std::make_unique<Impl>()) {}
Vae::~Vae() = default;
Vae::Vae(Vae&&) noexcept = default;
Vae& Vae::operator=(Vae&&) noexcept = default;

void Vae::load(const fs::path& vae_dir) {
  const nlohmann::json j = read_json(vae_dir / "config.json");
  if (j.value("format", std::string()) != k_vae_format)
    fail((vae_dir / "config.json").string() + ": format is not " + k_vae_format + " (run tools/convert_songgen_weights.py)");
  impl_->oobleck.load(vae_dir);
  if (impl_->oobleck.latent_channels() != j.value("latent_dim", impl_->oobleck.latent_channels()))
    fail("latent_dim differs from decoder_input_channels");
}

void Vae::release() { impl_->oobleck.release(); }
bool Vae::loaded() const noexcept { return impl_->oobleck.loaded(); }
int Vae::sample_rate() const { return impl_->oobleck.sample_rate(); }
int Vae::hop_length() const { return impl_->oobleck.hop_length(); }
int Vae::latent_channels() const { return impl_->oobleck.latent_channels(); }
int Vae::audio_channels() const { return impl_->oobleck.config().audio_channels; }
std::size_t Vae::weights_bytes() const noexcept { return impl_->oobleck.weights_bytes(); }

std::vector<float> Vae::decode(std::span<const float> latents, int frames, int* samples) {
  if (!loaded()) fail("decode before load");
  if (frames <= 0 || latents.size() != std::size_t(latent_channels()) * frames)
    fail("decode: latents must be [latent_channels, frames]");
  return impl_->oobleck.decode(latents.data(), latent_channels(), frames, samples);
}

std::vector<float> Vae::decode_chunked(std::span<const float> latents, int frames, int chunk_size, int overlap,
                                       int* samples) {
  if (!loaded()) fail("decode_chunked before load");
  const int lc = latent_channels(), ac = audio_channels(), spl = hop_length();
  if (latents.size() != std::size_t(lc) * frames) fail("decode_chunked: latents must be [latent_channels, frames]");
  if (overlap < 0 || chunk_size <= overlap || frames < chunk_size)
    fail("decode_chunked: needs 0 <= overlap < chunk_size <= frames");
  const int hop = chunk_size - overlap;
  std::vector<int> starts;
  for (int i = 0; i + chunk_size <= frames; i += hop) starts.push_back(i);
  if (starts.back() + chunk_size != frames) starts.push_back(frames - chunk_size);
  const std::size_t y_size = std::size_t(frames) * spl, ol = std::size_t(overlap / 2) * spl;
  std::vector<float> y(std::size_t(ac) * y_size, 0.0f), chunk(std::size_t(lc) * chunk_size);
  const int last = int(starts.size()) - 1;
  for (int ci = 0; ci <= last; ++ci) {
    for (int c = 0; c < lc; ++c)
      std::copy_n(latents.data() + std::size_t(c) * frames + starts[std::size_t(ci)], chunk_size,
                  chunk.data() + std::size_t(c) * chunk_size);
    int n = 0;
    const std::vector<float> part = impl_->oobleck.decode(chunk.data(), lc, chunk_size, &n);
    if (n != chunk_size * spl) fail("decode_chunked: the VAE returned an unexpected length");
    std::size_t t_start = 0, t_end = 0, c_start = 0, c_end = std::size_t(n);
    if (ci == last) {
      t_end = y_size;
      t_start = t_end - std::size_t(n);
    } else {
      t_start = std::size_t(ci) * hop * spl;
      t_end = t_start + std::size_t(chunk_size) * spl;
    }
    if (ci > 0) {
      t_start += ol;
      c_start += ol;
    }
    if (ci < last) {
      t_end -= ol;
      c_end -= ol;
    }
    if (t_end - t_start != c_end - c_start) fail("decode_chunked: chunk placement mismatch");
    for (int a = 0; a < ac; ++a)
      std::copy(part.begin() + std::ptrdiff_t(std::size_t(a) * n + c_start),
                part.begin() + std::ptrdiff_t(std::size_t(a) * n + c_end),
                y.begin() + std::ptrdiff_t(std::size_t(a) * y_size + t_start));
  }
  if (samples) *samples = int(y_size);
  return y;
}

std::vector<float> Vae::encode(std::span<const float> audio, int samples, int* frames) {
  if (!loaded()) fail("encode before load");
  if (samples <= 0 || audio.size() != std::size_t(audio_channels()) * samples)
    fail("encode: audio must be [audio_channels, samples]");
  return impl_->oobleck.encode(audio.data(), audio_channels(), samples, false, 0, frames);
}

// --------------------------------------------------------------------------------------------------------- Flow

FlowConfig read_flow_config(const fs::path& flow_dir) {
  const nlohmann::json j = read_json(flow_dir / "config.json");
  if (j.value("format", std::string()) != k_flow_format)
    fail((flow_dir / "config.json").string() + ": format is not " + k_flow_format);
  FlowConfig c;
  c.kind = j.value("kind", std::string());
  for (const auto& g : j.value("rvq", nlohmann::json::array())) {
    RvqGroup r;
    r.prefix = g.at("prefix").get<std::string>();
    r.n_q = g.at("n_q").get<int>();
    r.codebook_size = g.at("codebook_size").get<int>();
    r.codebook_dim = g.at("codebook_dim").get<int>();
    if (g.at("out_dim").is_null()) fail(r.prefix + ": RVQ group without out_proj");
    r.out_dim = g.at("out_dim").get<int>();
    if (r.n_q <= 0 || r.codebook_size <= 0 || r.codebook_dim <= 0 || r.out_dim <= 0) fail(r.prefix + ": bad RVQ dims");
    c.rvq.push_back(std::move(r));
  }
  if (j.contains("estimator")) {
    c.has_estimator = true;
    const auto& e = j.at("estimator");
    c.heads = e.at("heads").get<int>();
    c.layer_norm_eps = e.at("layer_norm_eps").get<float>();
    c.rope_theta = e.at("rope_theta").get<double>();
    c.timestep_channels = e.at("timestep_channels").get<int>();
    c.timestep_scale = e.at("timestep_scale").get<double>();
    if (e.at("activation").get<std::string>() != "gelu_tanh") fail("estimator.activation must be gelu_tanh");
    c.latent_dim = j.at("latent_dim").get<int>();
    c.vocal_prefix = j.at("tracks").at("vocal").get<std::string>();
    c.bgm_prefix = j.at("tracks").at("bgm").get<std::string>();
    c.fill_vocal = j.at("fill_codes").at("vocal").get<int>();
    c.fill_bgm = j.at("fill_codes").at("bgm").get<int>();
    const auto& d = j.at("decode");
    c.window = d.at("window").get<int>();
    c.hop = d.at("hop").get<int>();
    c.steps = d.at("steps").get<int>();
    c.guidance = d.at("guidance").get<double>();
    c.sigma_min = d.at("sigma_min").get<double>();
    c.normfeat_counts = j.value("normfeat_counts", 0.0);
    if (c.hop <= 0 || c.hop >= c.window) fail("decode.hop must lie in (0, window)");
  }
  return c;
}

struct Flow::Impl {
  FlowConfig cfg;
  bool loaded = false;
  cudaStream_t stream = nullptr;
  Arena weights;  // RVQ tables
  struct Group {
    const float* codebooks = nullptr;  // [n_q, codebook_size, codebook_dim]
    std::vector<const float*> proj;    // per q [out_dim, codebook_dim]
    std::vector<const float*> bias;    // per q [out_dim]
  };
  std::vector<Group> groups;
  Arena work;  // RVQ features scratch
  FlowTaps taps;

  // ---- estimator: GPT2Model (adaLN-single, interleaved RoPE, non-causal) ----
  struct Layer {
    const float *ln1_w = nullptr, *ln1_b = nullptr, *qkv = nullptr, *qkv_b = nullptr, *o = nullptr, *o_b = nullptr;
    const float *ln2_w = nullptr, *ln2_b = nullptr, *fc = nullptr, *fc_b = nullptr, *proj = nullptr;
    const float *proj_b = nullptr, *sst = nullptr;  // sst [6, width]: shift / scale / gate (attn), (mlp)
    const std::uint16_t* m16 = nullptr;  // 16-bit storage: [qkv, o, fc, proj] (the slot's offsets); null under f32
  };
  Storage storage = Storage::f32;
  float* slot = nullptr;  // 16-bit storage: every block's matrix pointers name this FP32 slot
  std::size_t matrix_elems = 0;
  Arena est;
  int width = 0, inner = 0, positions = 0, head_dim = 0, mask_dim = 0, feat_dim = 0;
  std::vector<Layer> layers;
  const float *wpe = nullptr, *t1_w = nullptr, *t1_b = nullptr, *t2_w = nullptr, *t2_b = nullptr;
  const float *ad_w = nullptr, *ad_b = nullptr, *sst_f = nullptr, *lnf_w = nullptr, *lnf_b = nullptr;
  const float *out_w = nullptr, *out_b = nullptr;  // the last latent_dim rows of proj_out
  const float* freq = nullptr;
  std::vector<float> mask_emb;       // host [3, mask_dim]
  std::vector<float> mean, std_dev;  // Feature1DProcessor statistics, host [latent_dim]

  Arena ws;
  int ws_rows = 0;
  float *x_in = nullptr, *h = nullptr, *n = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *attn = nullptr;
  float *y = nullptr, *f = nullptr, *vel = nullptr, *lat = nullptr, *noise = nullptr, *target = nullptr;
  float *emb = nullptr, *temb = nullptr, *temb_act = nullptr, *tmp = nullptr, *adaln = nullptr;
  void* blas = nullptr;

  void load_estimator(const Safetensors& sf);
  void plan_ws(int rows);
  void prepare_time(const std::vector<float>& ts);
  void forward(int step, int batches, int frames);
  int group_of(const std::string& prefix) const;
  void gemm(int rows, int out, int in, const float* x, const float* w, float* yy) const {
    llama::gemm(blas, k_blas_bytes, stream, rows, out, in, x, w, yy, 0.0f);
  }
};

int Flow::Impl::group_of(const std::string& prefix) const {
  for (std::size_t i = 0; i < cfg.rvq.size(); ++i)
    if (cfg.rvq[i].prefix == prefix) return int(i);
  fail(cfg.kind + " has no RVQ group " + prefix);
  return -1;
}

void Flow::Impl::load_estimator(const Safetensors& sf) {
  const std::string e = k_est;
  const TensorView& wpe_v = sf.at(e + "wpe.weight");
  if (wpe_v.shape.size() != 2) fail("wpe.weight: expected [positions, width]");
  positions = int(wpe_v.shape[0]);
  width = int(wpe_v.shape[1]);
  if (width % cfg.heads != 0 || (width / cfg.heads) % 2 != 0) fail("estimator width / heads must be an even head_dim");
  head_dim = width / cfg.heads;
  int count = 0;
  while (sf.has(e + "h." + std::to_string(count) + ".ln_1.weight")) ++count;
  if (count == 0) fail("no estimator blocks h.*");
  const TensorView& fc0 = sf.at(e + "h.0.mlp.c_fc.weight");
  if (fc0.shape.size() != 2 || fc0.shape[0] != width) fail("h.0.mlp.c_fc.weight: expected [width, inner]");
  inner = int(fc0.shape[1]);
  const TensorView& me = sf.at("mask_emb.weight");
  if (me.shape.size() != 2 || me.shape[0] != k_mask_rows) fail("mask_emb.weight: expected [3, dim]");
  mask_dim = int(me.shape[1]);
  mask_emb = read_as<float>(sf, "mask_emb.weight");
  feat_dim = cfg.rvq[std::size_t(group_of(cfg.vocal_prefix))].out_dim;
  if (cfg.rvq[std::size_t(group_of(cfg.bgm_prefix))].out_dim != feat_dim) fail("vocal / bgm feature widths differ");
  if (mask_dim + 2 * cfg.latent_dim + 2 * feat_dim != width)
    fail("estimator width != mask_emb + in-context latents + vocal / bgm features + latents");
  if (cfg.window > positions) fail("decode.window exceeds the estimator's positions");
  const int d = width, ts = cfg.timestep_channels, l = cfg.latent_dim;

  const std::size_t per_layer = std::size_t(4) * d + std::size_t(3 * d) * d + std::size_t(3) * d +
                                std::size_t(d) * d + d + std::size_t(inner) * d + inner + std::size_t(d) * inner + d +
                                std::size_t(6) * d;
  const std::size_t global = std::size_t(positions) * d + std::size_t(d) * ts + d + std::size_t(d) * d + d +
                             std::size_t(6 * d) * d + std::size_t(6) * d + std::size_t(2) * d + std::size_t(2) * d +
                             std::size_t(l) * d + l + std::size_t(head_dim / 2);
  const std::size_t tensors = std::size_t(count) * 13 + 13;  // 13 per block + 13 global, each padded to 256 B
  // 16-bit storage keeps each block's [qkv, o, fc, proj] as one 16-bit block and widens it into one FP32 slot.
  const bool narrow = storage != Storage::f32;
  const std::size_t off_o = std::size_t(3 * d) * d, off_fc = off_o + std::size_t(d) * d;
  const std::size_t off_proj = off_fc + std::size_t(inner) * d;
  matrix_elems = narrow ? off_proj + std::size_t(d) * inner : 0;
  const std::size_t narrow_bytes =
      narrow ? std::size_t(count) * matrix_elems * sizeof(std::uint16_t) + matrix_elems * sizeof(float) + 2 * 256 : 0;
  est.resize((std::size_t(count) * (per_layer - matrix_elems) + global) * sizeof(float) + tensors * 256 + narrow_bytes);
  Bump b = Bump::over(est.at(0), est.capacity());
  const auto up = [&](const std::vector<float>& host) {
    float* dev = b.alloc<float>(host.size());
    CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);  // host staging dies after this call
    return static_cast<const float*>(dev);
  };
  const auto vec = [&](const std::string& name, std::int64_t n) { return up(read_f32(sf, name, {n})); };
  std::uint16_t* packed = narrow ? b.alloc<std::uint16_t>(std::size_t(count) * matrix_elems) : nullptr;
  slot = narrow ? b.alloc<float>(matrix_elems) : nullptr;
  std::vector<float> staged(matrix_elems);
  std::vector<std::uint16_t> narrowed(matrix_elems);
  // f32: upload the matrix; 16-bit: stage it at its slot offset (uploaded with the block below).
  const auto matrix = [&](const std::vector<float>& host, std::size_t offset) {
    if (!narrow) return up(host);
    std::copy(host.begin(), host.end(), staged.begin() + std::ptrdiff_t(offset));
    return static_cast<const float*>(slot + offset);
  };

  layers.resize(std::size_t(count));
  for (int i = 0; i < count; ++i) {
    const std::string p = e + "h." + std::to_string(i) + ".";
    Layer& L = layers[std::size_t(i)];
    L.ln1_w = vec(p + "ln_1.weight", d);
    L.ln1_b = vec(p + "ln_1.bias", d);
    L.qkv = matrix(conv1d_weight(sf, p + "attn.c_attn.weight", d, 3 * d), 0);
    L.qkv_b = vec(p + "attn.c_attn.bias", 3 * d);
    L.o = matrix(conv1d_weight(sf, p + "attn.c_proj.weight", d, d), off_o);
    L.o_b = vec(p + "attn.c_proj.bias", d);
    L.ln2_w = vec(p + "ln_2.weight", d);
    L.ln2_b = vec(p + "ln_2.bias", d);
    L.fc = matrix(conv1d_weight(sf, p + "mlp.c_fc.weight", d, inner), off_fc);
    L.fc_b = vec(p + "mlp.c_fc.bias", inner);
    L.proj = matrix(conv1d_weight(sf, p + "mlp.c_proj.weight", inner, d), off_proj);
    L.proj_b = vec(p + "mlp.c_proj.bias", d);
    L.sst = up(read_f32(sf, p + "scale_shift_table", {6, d}));
    if (narrow) {
      songgen::storage::narrow(staged.data(), matrix_elems, storage, narrowed.data(), p + "*");
      std::uint16_t* block = packed + std::size_t(i) * matrix_elems;
      CUDA_CHECK(cudaMemcpyAsync(block, narrowed.data(), matrix_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                                 stream));
      gpu::sync_setup(stream);  // narrowed is reused by the next block
      L.m16 = block;
    }
  }
  wpe = up(read_f32(sf, e + "wpe.weight", {positions, d}));
  const std::string te = e + "adaln_single.emb.timestep_embedder.";
  t1_w = up(read_f32(sf, te + "linear_1.weight", {d, ts}));
  t1_b = vec(te + "linear_1.bias", d);
  t2_w = up(read_f32(sf, te + "linear_2.weight", {d, d}));
  t2_b = vec(te + "linear_2.bias", d);
  ad_w = up(read_f32(sf, e + "adaln_single.linear.weight", {6 * d, d}));
  ad_b = vec(e + "adaln_single.linear.bias", 6 * d);
  sst_f = up(read_f32(sf, e + "scale_shift_table", {2, d}));
  lnf_w = vec(e + "ln_f.weight", d);
  lnf_b = vec(e + "ln_f.bias", d);
  const std::vector<float> pw = read_f32(sf, e + "proj_out.weight", {d, d});
  const std::vector<float> pb = read_f32(sf, e + "proj_out.bias", {d});
  out_w = up(std::vector<float>(pw.end() - std::ptrdiff_t(std::size_t(l) * d), pw.end()));
  out_b = up(std::vector<float>(pb.end() - l, pb.end()));
  // precompute_freqs_cis: 1 / theta ** (arange(0, head_dim, 2) / head_dim) in FP32.
  std::vector<float> fr(std::size_t(head_dim / 2));
  for (std::size_t i = 0; i < fr.size(); ++i)
    fr[i] = 1.0f / std::pow(float(cfg.rope_theta), float(2 * i) / float(head_dim));
  freq = up(fr);

  // Feature1DProcessor: mean = sum_x / counts, std = sqrt(max(sum_x2 / counts - mean^2, 0)) (identity below 10).
  const std::vector<float> counts = read_f32(sf, "normfeat.counts", {1});
  const std::vector<float> sx = read_f32(sf, "normfeat.sum_x", {l});
  const std::vector<float> sx2 = read_f32(sf, "normfeat.sum_x2", {l});
  mean.assign(std::size_t(l), 0.0f);
  std_dev.assign(std::size_t(l), 1.0f);
  if (!(counts[0] < 10.0f)) {
    for (int c = 0; c < l; ++c) {
      mean[std::size_t(c)] = sx[std::size_t(c)] / counts[0];
      std_dev[std::size_t(c)] = std::sqrt(std::max(sx2[std::size_t(c)] / counts[0] - mean[std::size_t(c)] *
                                                                                        mean[std::size_t(c)], 0.0f));
    }
  }
  if (counts[0] < 100000.0f)
    std::fprintf(stderr,
                 "[songgen:warn] normfeat.counts=%.0f < 100000: the Python reference keeps updating its latent "
                 "statistics on every decode call; native decoding freezes the checkpoint's\n",
                 double(counts[0]));
}

void Flow::Impl::plan_ws(int rows) {
  if (rows <= ws_rows) return;
  const int d = width, l = cfg.latent_dim;
  const std::size_t r = std::size_t(rows), frames = std::size_t(positions);
  const auto lay = [&](Bump& m) {
    x_in = m.alloc<float>(r * d);
    h = m.alloc<float>(r * d);
    n = m.alloc<float>(r * d);
    q = m.alloc<float>(r * d);
    k = m.alloc<float>(r * d);
    v = m.alloc<float>(r * d);
    attn = m.alloc<float>(r * d);
    y = m.alloc<float>(r * d);
    f = m.alloc<float>(r * inner);
    vel = m.alloc<float>(r * l);
    lat = m.alloc<float>(frames * l);
    noise = m.alloc<float>(frames * l);
    target = m.alloc<float>(frames * l);
    emb = m.alloc<float>(std::size_t(k_max_steps) * cfg.timestep_channels);
    temb = m.alloc<float>(std::size_t(k_max_steps) * d);
    temb_act = m.alloc<float>(std::size_t(k_max_steps) * d);
    tmp = m.alloc<float>(std::size_t(k_max_steps) * d);
    adaln = m.alloc<float>(std::size_t(k_max_steps) * 6 * d);
    blas = m.alloc<std::byte>(k_blas_bytes);
  };
  Bump measure = Bump::measure();
  lay(measure);
  ws.resize(measure.offset);
  Bump real = Bump::over(ws.at(0), ws.capacity());
  lay(real);
  ws_rows = rows;
}

// temb[s] = TimestepEmbedding(sinusoid(t_s)) (embedded_timestep) and adaln[s] = linear(silu(temb[s])) for each step.
void Flow::Impl::prepare_time(const std::vector<float>& ts) {
  const int steps = int(ts.size()), d = width, ch = cfg.timestep_channels, half = ch / 2;
  if (steps <= 0 || steps > k_max_steps) fail("steps outside (0, 64]");
  // PixArtAlphaCombinedFlowEmbeddings.timestep_embedding: freqs = exp(-ln(10000) * arange(half) / half),
  // args = t * freqs * scale, [cos, sin] (FP32).
  std::vector<float> host(std::size_t(steps) * ch);
  const float neg_log = float(-std::log(10000.0)), scale = float(cfg.timestep_scale);
  for (int s = 0; s < steps; ++s)
    for (int i = 0; i < half; ++i) {
      const float fr = std::exp(neg_log * float(i) / float(half));
      const float a = ts[std::size_t(s)] * fr * scale;
      host[std::size_t(s) * ch + i] = std::cos(a);
      host[std::size_t(s) * ch + half + i] = std::sin(a);
    }
  CUDA_CHECK(cudaMemcpyAsync(emb, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  gemm(steps, d, ch, emb, t1_w, tmp);
  ops::bias_silu(tmp, t1_b, steps, d, temb_act, stream);
  gemm(steps, d, d, temb_act, t2_w, temb);
  ops::bias_silu(temb, t2_b, steps, d, temb_act, stream);
  gemm(steps, 6 * d, d, temb_act, ad_w, adaln);
  ops::bias_act(adaln, ad_b, steps, 6 * d, false, stream);
  gpu::sync_setup(stream);  // host embeddings are a temporary
}

// vel[batches * frames, latent_dim] = estimator(x_in, t_step)[..., -latent_dim:].
void Flow::Impl::forward(int step, int batches, int frames) {
  const perf::Range range("songgen_flow_estimator");
  const int d = width, rows = batches * frames;
  const float* ad = adaln + std::size_t(step) * 6 * d;
  const float* te = temb + std::size_t(step) * d;
  const auto mod = [&](const float* table, int j) { return table + std::size_t(j) * d; };
  ops::add_positions(h, x_in, wpe, rows, frames, d, stream);
  for (const Layer& L : layers) {
    if (L.m16) ops::widen(L.m16, matrix_elems, storage == Storage::f16, slot, stream);
    ops::ada_layer_norm(ops::AdaNorm{h, L.ln1_w, L.ln1_b, mod(L.sst, 1), mod(ad, 1), mod(L.sst, 0), mod(ad, 0), rows, d,
                                     cfg.layer_norm_eps, n},
                        stream);
    gemm(rows, d, d, n, L.qkv, q);
    gemm(rows, d, d, n, L.qkv + std::size_t(d) * d, k);
    gemm(rows, d, d, n, L.qkv + std::size_t(2 * d) * d, v);
    ops::bias_act(q, L.qkv_b, rows, d, false, stream);
    ops::bias_act(k, L.qkv_b + d, rows, d, false, stream);
    ops::bias_act(v, L.qkv_b + 2 * d, rows, d, false, stream);
    for (int b = 0; b < batches; ++b) {
      const std::size_t off = std::size_t(b) * frames * d;
      ops::rope_pairs(q + off, d, frames, cfg.heads, head_dim, 0, freq, stream);
      ops::rope_pairs(k + off, d, frames, cfg.heads, head_dim, 0, freq, stream);
      ops::Attention a;
      a.q = q + off;
      a.ld_q = d;
      a.keys = k + off;
      a.values = v + off;
      a.rows = frames;
      a.context = frames;
      a.heads = cfg.heads;
      a.kv_heads = cfg.heads;
      a.head_dim = head_dim;
      a.causal = false;
      a.out = attn + off;
      ops::attend(a, stream);
    }
    gemm(rows, d, d, attn, L.o, y);
    ops::gated_residual(h, y, L.o_b, mod(L.sst, 2), mod(ad, 2), rows, d, stream);
    ops::ada_layer_norm(ops::AdaNorm{h, L.ln2_w, L.ln2_b, mod(L.sst, 4), mod(ad, 4), mod(L.sst, 3), mod(ad, 3), rows, d,
                                     cfg.layer_norm_eps, n},
                        stream);
    gemm(rows, inner, d, n, L.fc, f);
    ops::bias_gelu_tanh(f, L.fc_b, rows, inner, stream);
    gemm(rows, d, inner, f, L.proj, y);
    ops::gated_residual(h, y, L.proj_b, mod(L.sst, 5), mod(ad, 5), rows, d, stream);
  }
  // GPT2Model tail: shift, scale = scale_shift_table + embedded_timestep; proj_out(ln_f(h) * (1 + scale) + shift).
  ops::ada_layer_norm(ops::AdaNorm{h, lnf_w, lnf_b, sst_f + d, te, sst_f, te, rows, d, cfg.layer_norm_eps, n}, stream);
  gemm(rows, cfg.latent_dim, d, n, out_w, vel);
  ops::bias_act(vel, out_b, rows, cfg.latent_dim, false, stream);
}

Flow::Flow() : impl_(std::make_unique<Impl>()) {}
Flow::~Flow() = default;
Flow::Flow(Flow&&) noexcept = default;
Flow& Flow::operator=(Flow&&) noexcept = default;

void Flow::load(const fs::path& flow_dir, Storage storage) {
  release();
  Impl& m = *impl_;
  m.storage = storage;
  m.cfg = read_flow_config(flow_dir);
  const Safetensors sf(flow_dir / "model.safetensors");
  std::vector<std::vector<float>> host;
  for (const RvqGroup& g : m.cfg.rvq) {
    std::vector<float> books;
    books.reserve(std::size_t(g.n_q) * g.codebook_size * g.codebook_dim);
    for (int q = 0; q < g.n_q; ++q) {
      const std::string p = g.prefix + ".quantizers." + std::to_string(q);
      const std::vector<float> one = read_f32(sf, p + ".codebook.weight", {g.codebook_size, g.codebook_dim});
      books.insert(books.end(), one.begin(), one.end());
    }
    host.push_back(std::move(books));
    for (int q = 0; q < g.n_q; ++q) {
      const std::string p = g.prefix + ".quantizers." + std::to_string(q) + ".out_proj";
      host.push_back(folded(sf, p, g.out_dim, g.codebook_dim));
      host.push_back(sf.has(p + ".bias") ? read_as<float>(sf, p + ".bias") : std::vector<float>(std::size_t(g.out_dim)));
      if (int(host.back().size()) != g.out_dim) fail(p + ".bias: bad size");
    }
  }
  Bump plan = Bump::measure();
  for (const auto& h : host) plan.alloc<float>(h.size());
  m.weights.resize(std::max<std::size_t>(plan.offset, 256));
  Bump b = Bump::over(m.weights.at(0), m.weights.capacity());
  std::size_t at = 0;
  for (const RvqGroup& g : m.cfg.rvq) {
    Impl::Group dev;
    const auto upload = [&](const std::vector<float>& h) {
      float* p = b.alloc<float>(h.size());
      CUDA_CHECK(cudaMemcpyAsync(p, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
      return static_cast<const float*>(p);
    };
    dev.codebooks = upload(host[at++]);
    for (int q = 0; q < g.n_q; ++q) {
      dev.proj.push_back(upload(host[at++]));
      dev.bias.push_back(upload(host[at++]));
    }
    m.groups.push_back(std::move(dev));
  }
  gpu::sync_setup(m.stream);  // host staging dies here
  if (m.cfg.has_estimator) {
    m.load_estimator(sf);
    m.plan_ws(2 * m.cfg.window);
  }
  sf.advise_dontneed();
  m.loaded = true;
}

void Flow::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.groups.clear();
  m.weights.release();
  m.work.release();
  m.layers.clear();
  m.est.release();
  m.slot = nullptr;
  m.matrix_elems = 0;
  m.ws.release();
  m.ws_rows = 0;
}

bool Flow::loaded() const noexcept { return impl_->loaded; }
Storage Flow::storage() const noexcept { return impl_->storage; }
const FlowConfig& Flow::config() const { return impl_->cfg; }
int Flow::group(const std::string& prefix) const { return impl_->group_of(prefix); }
std::size_t Flow::weights_bytes() const noexcept { return impl_->weights.capacity() + impl_->est.capacity(); }
FlowTaps& Flow::taps() { return impl_->taps; }

std::vector<float> Flow::features(int group, std::span<const std::int32_t> codes, int frames) {
  Impl& m = *impl_;
  if (!m.loaded) fail("features before load");
  if (group < 0 || group >= int(m.groups.size())) fail("RVQ group out of range");
  const RvqGroup& g = m.cfg.rvq[std::size_t(group)];
  if (frames <= 0 || frames > k_max_frames || codes.size() != std::size_t(g.n_q) * frames)
    fail("features: codes must be [n_q, frames] with 0 < frames <= 65536");
  for (std::int32_t c : codes)
    if (c < 0 || c >= g.codebook_size) fail("features: code outside the codebook");
  const std::size_t f = std::size_t(frames);
  Bump plan = Bump::measure();
  plan.alloc<std::int32_t>(codes.size());
  plan.alloc<float>(f * g.codebook_dim);
  plan.alloc<float>(f * g.out_dim);
  plan.alloc<std::byte>(k_blas_bytes);
  if (m.work.capacity() < plan.offset) m.work.resize(plan.offset);
  Bump b = Bump::over(m.work.at(0), m.work.capacity());
  auto* ids = b.alloc<std::int32_t>(codes.size());
  float* gathered = b.alloc<float>(f * g.codebook_dim);
  float* out = b.alloc<float>(f * g.out_dim);
  void* blas = b.alloc<std::byte>(k_blas_bytes);
  CUDA_CHECK(cudaMemcpyAsync(ids, codes.data(), codes.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, m.stream));
  const Impl::Group& dev = m.groups[std::size_t(group)];
  for (int q = 0; q < g.n_q; ++q) {
    ops::embed(dev.codebooks + std::size_t(q) * g.codebook_size * g.codebook_dim, g.codebook_size, g.codebook_dim,
               ids + std::size_t(q) * f, frames, false, gathered, nullptr, m.stream);
    llama::gemm(blas, k_blas_bytes, m.stream, frames, g.out_dim, g.codebook_dim, gathered, dev.proj[std::size_t(q)],
                out, q == 0 ? 0.0f : 1.0f);
    ops::bias_act(out, dev.bias[std::size_t(q)], frames, g.out_dim, false, m.stream);
  }
  std::vector<float> host(f * g.out_dim);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), out, host.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return host;
}

std::vector<float> Flow::velocity(std::span<const float> input, int batches, int frames, float t) {
  Impl& m = *impl_;
  if (!m.loaded || !m.cfg.has_estimator) fail("velocity needs a loaded flow_septoken estimator");
  if (batches < 1 || batches > 2 || frames <= 0 || frames > m.cfg.window)
    fail("velocity: batches must be 1 or 2 and frames in (0, window]");
  const std::size_t rows = std::size_t(batches) * frames;
  if (input.size() != rows * m.width) fail("velocity: input must be [batches * frames, width]");
  CUDA_CHECK(cudaMemcpyAsync(m.x_in, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  m.prepare_time({t});
  m.forward(0, batches, frames);
  std::vector<float> out(rows * m.cfg.latent_dim);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.vel, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

std::vector<float> Flow::window(std::span<const std::int32_t> vocal, std::span<const std::int32_t> bgm, int frames,
                                std::span<const float> incontext, int incontext_frames, std::span<const float> noise,
                                int steps, double guidance) {
  Impl& m = *impl_;
  const FlowConfig& c = m.cfg;
  if (!m.loaded || !c.has_estimator) fail("window needs a loaded flow_septoken estimator");
  if (frames <= 0 || frames > c.window) fail("window: frames outside (0, window]");
  if (vocal.size() != std::size_t(frames) || bgm.size() != std::size_t(frames)) fail("window: codes must be [frames]");
  const int l = c.latent_dim, d = m.width;
  if (incontext_frames < 0 || incontext_frames > frames ||
      incontext.size() != std::size_t(l) * std::size_t(incontext_frames))
    fail("window: incontext must be [latent_dim, incontext_frames] with incontext_frames <= frames");
  if (noise.size() != std::size_t(frames) * l) fail("window: noise must be [frames, latent_dim]");
  steps = steps > 0 ? steps : c.steps;
  guidance = guidance > 0.0 ? guidance : c.guidance;
  const int batches = guidance > 1.0 ? 2 : 1;
  const std::vector<float> fv = features(m.group_of(c.vocal_prefix), vocal, frames);
  const std::vector<float> fb = features(m.group_of(c.bgm_prefix), bgm, frames);

  // inference_codes: latent_masks = 2, the first incontext_frames = 1; in-context latents normalized and masked.
  std::vector<float> target(std::size_t(frames) * l, 0.0f);
  for (int t = 0; t < incontext_frames; ++t)
    for (int ch = 0; ch < l; ++ch) {
      const float rescale = 1.0f / std::max(m.std_dev[std::size_t(ch)], 1e-12f);
      target[std::size_t(t) * l + ch] =
          (incontext[std::size_t(ch) * incontext_frames + t] - m.mean[std::size_t(ch)]) * rescale;
    }
  // solve_euler's model_input = [mask_emb, incontext_x, mu (zeros for the uncond half), x] per frame.
  std::vector<float> x_in(std::size_t(batches) * frames * d, 0.0f);
  for (int b = 0; b < batches; ++b)
    for (int t = 0; t < frames; ++t) {
      float* row = x_in.data() + (std::size_t(b) * frames + t) * d;
      const float* me = m.mask_emb.data() + std::size_t(t < incontext_frames ? 1 : 2) * m.mask_dim;
      std::copy_n(me, m.mask_dim, row);
      std::copy_n(target.data() + std::size_t(t) * l, l, row + m.mask_dim);
      if (b == batches - 1) {
        std::copy_n(fv.data() + std::size_t(t) * m.feat_dim, m.feat_dim, row + m.mask_dim + l);
        std::copy_n(fb.data() + std::size_t(t) * m.feat_dim, m.feat_dim, row + m.mask_dim + l + m.feat_dim);
      }
    }
  const int x_col = d - l;
  CUDA_CHECK(cudaMemcpyAsync(m.x_in, x_in.data(), x_in.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  CUDA_CHECK(cudaMemcpyAsync(m.noise, noise.data(), noise.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  CUDA_CHECK(cudaMemcpyAsync(m.lat, noise.data(), noise.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  CUDA_CHECK(cudaMemcpyAsync(m.target, target.data(), target.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  const std::vector<float> ts = linspace01(steps);
  m.prepare_time(std::vector<float>(ts.begin(), ts.end() - 1));  // syncs: the host staging above is safe
  const std::size_t row_bytes = std::size_t(l) * sizeof(float), pitch = std::size_t(d) * sizeof(float);
  for (int i = 0; i < steps; ++i) {
    if (incontext_frames > 0)
      ops::incontext_mix(m.lat, m.noise, m.target, incontext_frames, l, ts[std::size_t(i)], float(c.sigma_min),
                         m.stream);
    for (int b = 0; b < batches; ++b)
      CUDA_CHECK(cudaMemcpy2DAsync(m.x_in + std::size_t(b) * frames * d + x_col, pitch, m.lat, row_bytes, row_bytes,
                                   std::size_t(frames), cudaMemcpyDeviceToDevice, m.stream));
    m.forward(i, batches, frames);
    if (i == 0 && m.taps.enabled) {
      m.taps.input.resize(std::size_t(batches) * frames * d);
      m.taps.velocity.resize(std::size_t(batches) * frames * l);
      CUDA_CHECK(cudaMemcpyAsync(m.taps.input.data(), m.x_in, m.taps.input.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost, m.stream));
      CUDA_CHECK(cudaMemcpyAsync(m.taps.velocity.data(), m.vel, m.taps.velocity.size() * sizeof(float),
                                 cudaMemcpyDeviceToHost, m.stream));
      gpu::sync_diagnostic(m.stream);
    }
    ops::euler_cfg(m.lat, m.vel, l, frames, l, batches, float(guidance), ts[std::size_t(i) + 1] - ts[std::size_t(i)],
                   m.stream);
  }
  if (incontext_frames > 0)
    CUDA_CHECK(cudaMemcpyAsync(m.lat, m.target, std::size_t(incontext_frames) * row_bytes, cudaMemcpyDeviceToDevice,
                               m.stream));
  std::vector<float> lat(std::size_t(frames) * l);
  CUDA_CHECK(cudaMemcpyAsync(lat.data(), m.lat, lat.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  // normfeat.return_sample: x * std + mean, as [latent_dim, frames].
  std::vector<float> out(lat.size());
  for (int t = 0; t < frames; ++t)
    for (int ch = 0; ch < l; ++ch)
      out[std::size_t(ch) * frames + t] =
          lat[std::size_t(t) * l + ch] * m.std_dev[std::size_t(ch)] + m.mean[std::size_t(ch)];
  return out;
}

// ------------------------------------------------------------------------------------------------ decode_tracks

std::vector<float> window_noise(std::uint64_t seed, int index, int frames, int channels) {
  std::mt19937_64 rng(seed ^ (0x9e3779b97f4a7c15ull * std::uint64_t(index + 1)));
  std::vector<float> out(std::size_t(frames) * channels);
  const auto uniform = [&] { return (double(rng() >> 11) + 0.5) * 0x1.0p-53; };
  for (std::size_t i = 0; i < out.size(); i += 2) {
    const double r = std::sqrt(-2.0 * std::log(uniform())), a = 6.283185307179586 * uniform();
    out[i] = float(r * std::cos(a));
    if (i + 1 < out.size()) out[i + 1] = float(r * std::sin(a));
  }
  return out;
}

DecodeResult decode_tracks(Flow& flow, Vae& vae, std::span<const std::int32_t> vocal,
                           std::span<const std::int32_t> bgm, int frames, const DecodeOptions& options) {
  const FlowConfig& c = flow.config();
  if (!flow.loaded() || !c.has_estimator) fail("decode_tracks needs the flow_septoken decoder");
  if (!vae.loaded()) fail("decode_tracks needs the VAE");
  if (frames <= 0 || vocal.size() != std::size_t(frames) || bgm.size() != std::size_t(frames))
    fail("decode_tracks: vocal / bgm codes must be [frames]");
  if (vae.latent_channels() != c.latent_dim) fail("VAE latent channels differ from the flow's latent_dim");
  const int win = c.window, hop = c.hop, ov = win - hop, l = c.latent_dim, sr = vae.sample_rate();
  // Tango.code2sound: tile (repeat) the codes to one window, then up to ov + a whole number of hops.
  int total = std::max(frames, win);
  if ((total - ov) % hop > 0) total = (total - ov + hop - 1) / hop * hop + ov;
  std::vector<std::int32_t> tv(static_cast<std::size_t>(total));
  std::vector<std::int32_t> tb(static_cast<std::size_t>(total));
  for (int i = 0; i < total; ++i) {
    tv[std::size_t(i)] = vocal[std::size_t(i % frames)];
    tb[std::size_t(i)] = bgm[std::size_t(i % frames)];
  }
  std::vector<int> starts;
  for (int s = 0; s < total - hop; s += hop) starts.push_back(s);
  if (!options.noise.empty() && options.noise.size() != starts.size())
    fail("decode_tracks: options.noise must hold one entry per window (" + std::to_string(starts.size()) + ")");

  const std::int64_t win_samples = std::int64_t(win) * sr / 1000 * 40, hop_samples = std::int64_t(hop) * sr / 1000 * 40;
  const std::size_t ov_samples = std::size_t(win_samples - hop_samples);
  const int ac = vae.audio_channels();
  std::vector<std::vector<float>> out(static_cast<std::size_t>(ac));
  std::vector<float> prev;
  const double step = ov_samples > 1 ? 1.0 / double(ov_samples - 1) : 0.0;
  DecodeResult res;
  res.windows = int(starts.size());
  for (std::size_t w = 0; w < starts.size(); ++w) {
    const int s = starts[w];
    std::vector<float> incontext;
    int in_frames = 0;
    if (w > 0) {
      in_frames = ov;
      incontext.resize(std::size_t(l) * ov);
      for (int ch = 0; ch < l; ++ch)
        std::copy_n(prev.data() + std::size_t(ch) * win + (win - ov), ov, incontext.data() + std::size_t(ch) * ov);
    }
    const std::vector<float> noise = options.noise.empty() ? window_noise(options.seed, int(w), win, l) : options.noise[w];
    const auto t0 = std::chrono::steady_clock::now();
    prev = flow.window(std::span<const std::int32_t>(tv.data() + s, std::size_t(win)),
                       std::span<const std::int32_t>(tb.data() + s, std::size_t(win)), win, incontext, in_frames, noise,
                       options.steps, options.guidance);
    res.flow_ms += ms_since(t0);
    const auto t1 = std::chrono::steady_clock::now();
    int n = 0;
    const std::vector<float> cur = vae.decode_chunked(prev, win, options.vae_chunk, options.vae_overlap, &n);
    res.vae_ms += ms_since(t1);
    if (std::int64_t(n) != win_samples) fail("decode_tracks: VAE window length differs from window * 40 ms");
    for (int a = 0; a < ac; ++a) {
      const float* src = cur.data() + std::size_t(a) * n;
      std::vector<float>& dst = out[std::size_t(a)];
      if (w == 0) {
        dst.assign(src, src + n);
        continue;
      }
      // ov_win = linspace(0, 1, ov) (float64): tail * (1 - ov_win) + head * ov_win, cast back to FP32.
      const std::size_t base = dst.size() - ov_samples;
      for (std::size_t j = 0; j < ov_samples; ++j) {
        const double fw = j + 1 == ov_samples ? 1.0 : double(j) * step;
        dst[base + j] = float(double(dst[base + j]) * (1.0 - fw) + double(src[j]) * fw);
      }
      dst.insert(dst.end(), src + ov_samples, src + n);
    }
  }
  const std::int64_t target = std::int64_t(double(frames) / 100.0 * 4.0 * double(sr));
  const std::size_t len = std::min<std::size_t>(out[0].size(), std::size_t(target));
  res.samples = int(len);
  res.audio.resize(std::size_t(ac) * len);
  for (int a = 0; a < ac; ++a) std::copy_n(out[std::size_t(a)].data(), len, res.audio.data() + std::size_t(a) * len);
  return res;
}

}  // namespace h3::songgen::flow_vae
