#include "h3/songgen_flow_vae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/audio_codec/oobleck.h"
#include "models/songgen/llama.h"
#include "models/songgen/ops.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

namespace h3::songgen::flow_vae {

namespace {

namespace fs = std::filesystem;

constexpr const char* k_vae_format = "tela.songgen.vae/1";
constexpr const char* k_flow_format = "tela.songgen.flow/1";
constexpr std::size_t k_blas_bytes = 32ull << 20;
constexpr int k_max_frames = 1 << 16;

void fail(const std::string& what) { throw std::runtime_error("songgen flow_vae: " + what); }

nlohmann::json read_json(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  return nlohmann::json::parse(in);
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
  return c;
}

struct Flow::Impl {
  FlowConfig cfg;
  bool loaded = false;
  cudaStream_t stream = nullptr;
  Arena weights;
  struct Group {
    const float* codebooks = nullptr;  // [n_q, codebook_size, codebook_dim]
    std::vector<const float*> proj;     // per q [out_dim, codebook_dim]
    std::vector<const float*> bias;     // per q [out_dim]
  };
  std::vector<Group> groups;
  Arena work;
  std::size_t work_frames = 0;
};

Flow::Flow() : impl_(std::make_unique<Impl>()) {}
Flow::~Flow() = default;
Flow::Flow(Flow&&) noexcept = default;
Flow& Flow::operator=(Flow&&) noexcept = default;

void Flow::load(const fs::path& flow_dir) {
  release();
  Impl& m = *impl_;
  m.cfg = read_flow_config(flow_dir);
  const Safetensors sf(flow_dir / "model.safetensors");
  std::vector<std::vector<float>> host;
  for (const RvqGroup& g : m.cfg.rvq) {
    std::vector<float> books;
    books.reserve(std::size_t(g.n_q) * g.codebook_size * g.codebook_dim);
    for (int q = 0; q < g.n_q; ++q) {
      const std::string p = g.prefix + ".quantizers." + std::to_string(q);
      const TensorView& cb = sf.at(p + ".codebook.weight");
      if (cb.shape != std::vector<std::int64_t>{g.codebook_size, g.codebook_dim}) fail(p + ".codebook.weight: bad shape");
      const std::vector<float> one = read_as<float>(sf, p + ".codebook.weight");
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
  sf.advise_dontneed();
  m.loaded = true;
}

void Flow::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.groups.clear();
  m.weights.release();
  m.work.release();
  m.work_frames = 0;
}

bool Flow::loaded() const noexcept { return impl_->loaded; }
const FlowConfig& Flow::config() const { return impl_->cfg; }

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

std::vector<float> Flow::latents(std::span<const std::int32_t>, int, std::uint64_t) {
  fail("the Flow1dVAE flow-matching estimator (" + impl_->cfg.kind +
       ") is not ported yet (M2: needs the reference estimator source and its key manifest); decode tokens with "
       "the Python reference or pass precomputed latents to Vae::decode");
  return {};
}

}  // namespace h3::songgen::flow_vae
