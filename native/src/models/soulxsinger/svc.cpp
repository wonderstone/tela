#include "h3/soulxsinger_svc.h"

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
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>

namespace h3::soulxsinger {

namespace {

namespace fs = std::filesystem;
using nn::Shape;

const std::string k_scope = "svc";
constexpr double k_f0_min = 32.7031956625;  // C1, the f0_to_coarse floor
constexpr double k_segment_seconds = 30.0;  // infer splits sources of this length or longer
constexpr int k_split_uv_frames = 10;
constexpr double k_split_min_seconds = 15.0;
constexpr double k_split_max_seconds = 30.0;
constexpr float k_mel_clamp = 1e-5f;
constexpr float k_mag_floor = 1e-9f;
constexpr double k_f0_max_seconds = Svc::k_max_f0_seconds;  // F0Extractor max_duration
constexpr int k_rmvpe_hz = 16000;
constexpr int k_rmvpe_hop = 160;

[[noreturn]] void fail(const std::string& what) { nn::fail(k_scope, what); }

SvcConfig read_config(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  const nlohmann::json j = nlohmann::json::parse(in);
  SvcConfig c;
  c.sample_rate = j.value("sample_rate", c.sample_rate);
  c.hop = j.value("hop_size", c.hop);
  c.n_fft = j.value("n_fft", c.n_fft);
  c.mels = j.value("num_mels", c.mels);
  c.mel_mean = j.value("mel_mean", c.mel_mean);
  c.mel_var = j.value("mel_var", c.mel_var);
  c.f0_bins = j.value("f0_bin", c.f0_bins);
  c.f0_dim = j.value("f0_dim", c.f0_dim);
  c.steps = j.value("n_steps", c.steps);
  c.cfg = j.value("cfg", c.cfg);
  if (j.value("win_size", c.n_fft) != c.n_fft) fail("win_size must equal n_fft");
  if (c.n_fft <= 0 || c.n_fft % 2 || c.hop <= 0 || (c.n_fft - c.hop) % 2 || c.sample_rate % c.hop)
    fail("invalid STFT config");
  if (c.mels <= 0 || c.f0_bins < 2 || c.f0_dim <= 0 || c.steps < 1 || !(c.mel_var > 0.0f)) fail("invalid config");
  return c;
}

// splitmix64 + Box-Muller: the same N(0, 1) draw on every platform for a seed.
std::vector<float> gaussian(std::size_t n, std::uint64_t seed) {
  std::uint64_t state = seed ^ 0x6A09E667F3BCC909ull;
  auto next = [&]() {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  };
  auto uniform = [&]() { return (double(next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); };
  std::vector<float> out(n);
  const double tau = 2.0 * 3.14159265358979323846;
  for (std::size_t i = 0; i < n; i += 2) {
    const double r = std::sqrt(-2.0 * std::log(uniform())), a = tau * uniform();
    out[i] = float(r * std::cos(a));
    if (i + 1 < n) out[i + 1] = float(r * std::sin(a));
  }
  return out;
}

// Python's round(): half to even (std::nearbyint under the default rounding mode).
long long round_even(double x) { return (long long)std::nearbyint(x); }

double lower_median(std::span<const float> f0) {
  std::vector<double> voiced;
  for (const float v : f0)
    if (v > 0.0f) voiced.push_back(double(v));
  if (voiced.empty()) return 0.0;
  const std::size_t mid = (voiced.size() - 1) / 2;
  std::nth_element(voiced.begin(), voiced.begin() + std::ptrdiff_t(mid), voiced.end());
  return voiced[mid];
}

// Rows [0, rows) of src [src_rows, width], zero rows past its end (F.pad then slice).
std::vector<float> fit_rows(std::span<const float> src, std::size_t width, std::size_t rows) {
  std::vector<float> out(rows * width, 0.0f);
  std::copy_n(src.begin(), std::min(src.size(), out.size()), out.begin());
  return out;
}

}  // namespace

std::vector<int> f0_coarse(std::span<const float> f0, int bins, int shift) {
  std::vector<int> out(f0.size(), 0);
  for (std::size_t i = 0; i < f0.size(); ++i) {
    const double v = double(f0[i]);
    if (!(v > 0.0)) continue;
    const double cents = 1200.0 * std::log2(std::max(v, k_f0_min) / k_f0_min);
    int c = int(std::clamp<long long>(round_even(cents / 20.0 + 1.0), 1, bins - 1));
    if (shift) c = std::clamp(c + shift, 1, bins - 1);
    out[i] = c;
  }
  return out;
}

int auto_shift(std::span<const float> prompt_f0, std::span<const float> target_f0) {
  const double pt = lower_median(prompt_f0), gt = lower_median(target_f0);
  if (!(pt > 0.0) || !(gt > 0.0)) return 0;
  return int(round_even(std::log2(pt / gt) * 1200.0 / 100.0));
}

namespace {

constexpr int k_lowpass = 6;
constexpr double k_rolloff = 0.99;

struct SincShape {
  int orig = 1, next = 1, width = 0, taps = 1;
  double base = 0.0;
};

SincShape sinc_shape(int from_hz, int to_hz) {
  SincShape s;
  const int g = std::gcd(from_hz, to_hz);
  s.orig = from_hz / g;
  s.next = to_hz / g;
  s.base = double(std::min(s.orig, s.next)) * k_rolloff;
  s.width = int(std::ceil(double(k_lowpass) * s.orig / s.base));
  s.taps = 2 * s.width + s.orig;
  return s;
}

}  // namespace

ResampleCost resample_cost(int from_hz, int to_hz) {
  if (from_hz <= 0 || to_hz <= 0) throw std::invalid_argument("soulxsinger: resample rates must be positive");
  if (from_hz == to_hz) return {};
  const SincShape s = sinc_shape(from_hz, to_hz);
  return {s.taps, static_cast<std::size_t>(s.next) * static_cast<std::size_t>(s.taps)};
}

bool resample_fits(int from_hz, int to_hz) {
  const ResampleCost c = resample_cost(from_hz, to_hz);
  return c.taps <= k_max_resample_taps && c.kernel_floats <= k_max_resample_kernel;
}

std::vector<float> resample(std::span<const float> pcm, int from_hz, int to_hz) {
  if (from_hz <= 0 || to_hz <= 0) fail("resample rates must be positive");
  if (from_hz == to_hz) return {pcm.begin(), pcm.end()};
  if (!resample_fits(from_hz, to_hz))
    throw std::invalid_argument("soulxsinger: resampling " + std::to_string(from_hz) + " -> " + std::to_string(to_hz) +
                                " Hz needs a sinc kernel above the work budget");
  const float pi = float(3.14159265358979323846);
  const SincShape shape = sinc_shape(from_hz, to_hz);
  const int orig = shape.orig, next = shape.next, width = shape.width, taps = shape.taps;
  const double base = shape.base;
  // _get_sinc_resample_kernel in FP32, op for op.
  std::vector<float> kernel(std::size_t(next) * taps);
  for (int p = 0; p < next; ++p)
    for (int k = 0; k < taps; ++k) {
      float t = float(-p) / float(next) + float(k - width) / float(orig);
      t *= float(base);
      t = std::clamp(t, -float(k_lowpass), float(k_lowpass));
      const float c = std::cos(t * pi / float(k_lowpass) / 2.0f);
      const float window = c * c;
      t *= pi;
      const float v = t == 0.0f ? 1.0f : std::sin(t) / t;
      kernel[std::size_t(p) * taps + k] = v * (window * float(base / orig));
    }
  const long long len = (long long)pcm.size();
  const long long frames = len / orig + 1, target = (len * next + orig - 1) / orig;
  std::vector<float> out(std::size_t(std::min(frames * next, target)));
  for (long long j = 0; j < frames; ++j)
    for (int p = 0; p < next; ++p) {
      const long long o = j * next + p;
      if (o >= (long long)out.size()) break;
      double acc = 0.0;
      for (int k = 0; k < taps; ++k) {
        const long long s = j * orig + k - width;
        if (s >= 0 && s < len) acc += double(kernel[std::size_t(p) * taps + k]) * double(pcm[std::size_t(s)]);
      }
      out[std::size_t(o)] = float(acc);
    }
  return out;
}

std::vector<float> interpolate_f0(std::span<const float> f0, std::size_t samples, int from_hz, int from_hop,
                                  int to_hz, int to_hop, double max_seconds) {
  const long long cap = (long long)(max_seconds * to_hz / to_hop);
  const double seconds = double(samples) / double(from_hz);
  const long long effective = (long long)(seconds * to_hz);
  const long long frames = std::min((effective + to_hop - 1) / to_hop, cap);
  std::vector<float> out(std::size_t(std::max(frames, 0LL)), 0.0f);
  if (f0.empty()) return out;
  const double dx = double(from_hop) / double(from_hz), dt = double(to_hop) / double(to_hz);
  const std::size_t n = f0.size();
  const double last = double(n - 1) * dx;
  for (std::size_t j = 0; j < out.size(); ++j) {
    const double x = double(j) * dt;
    if (x < 0.0 || x > last) continue;
    if (n == 1) {
      out[j] = f0[0];
      continue;
    }
    // scipy interp1d (linear): lo = searchsorted(xs, x, "left") - 1 clipped to [0, n - 2].
    std::size_t hi = std::size_t(std::ceil(x / dx));
    while (hi > 0 && double(hi - 1) * dx >= x) --hi;
    while (hi < n && double(hi) * dx < x) ++hi;
    hi = std::clamp<std::size_t>(hi, 1, n - 1);
    const std::size_t lo = hi - 1;
    const double x_lo = double(lo) * dx, x_hi = double(hi) * dx;
    const double slope = (double(f0[hi]) - double(f0[lo])) / (x_hi - x_lo);
    out[j] = float(slope * (x - x_lo) + double(f0[lo]));
  }
  return out;
}

VocalSegments vocal_segments(std::span<const float> f0, int rate, int uv_frames, double min_seconds,
                             double max_seconds, int overlaps, bool ignore_silent) {
  VocalSegments out;
  const long long total = (long long)f0.size();
  if (total == 0) return out;
  const long long min_frames = std::max(1LL, round_even(min_seconds * rate));
  const long long max_frames = std::max(1LL, round_even(max_seconds * rate));
  std::vector<long long> sp{0};
  auto split = [&](long long point) {
    point = std::max(0LL, std::min(point, total));
    while (point - sp.back() > max_frames) sp.push_back(sp.back() + max_frames);
    if (point > sp.back()) sp.push_back(point);
  };
  for (long long i = 0; i < total;) {
    if (f0[std::size_t(i)] != 0.0f) {
      ++i;
      continue;
    }
    const long long start = i;
    while (i < total && f0[std::size_t(i)] == 0.0f) ++i;
    if (i - start >= uv_frames) split(std::max(i - 5, (start + i) / 2));
  }
  split(total);

  const long long count = (long long)sp.size();
  std::vector<std::pair<double, double>> segments, overlap;
  auto append = [&](long long a, long long b) {
    segments.emplace_back(double(sp[std::size_t(a)]) / rate, double(sp[std::size_t(b)]) / rate);
    long long from = a;
    if (a > 0) {
      long long back = a - overlaps;
      if (back < 0) back += count;  // a Python negative index
      if (sp[std::size_t(b)] - sp[std::size_t(back)] <= max_frames) from = back;
    }
    overlap.emplace_back(double(sp[std::size_t(from)]) / rate, double(sp[std::size_t(b)]) / rate);
  };
  for (long long a = 0, b = 1; a < count - 1;) {
    while (b < count && sp[std::size_t(b)] - sp[std::size_t(a)] < min_frames) ++b;
    if (b >= count) {
      append(a, count - 1);
      break;
    }
    append(a, b);
    a = b;
    b = a + 1;
  }
  for (std::size_t i = 0; i < overlap.size(); ++i) {
    if (ignore_silent) {
      const long long s = (long long)(overlap[i].first * rate), e = (long long)(overlap[i].second * rate);
      long long voiced = 0;
      for (long long t = std::max(0LL, s); t < std::min(e, total); ++t) voiced += f0[std::size_t(t)] > 0.0f;
      if (e - s <= 0 || !(double(voiced) / double(e - s) > 0.05 && voiced >= 10)) continue;
    }
    out.overlap.push_back(overlap[i]);
    out.segments.push_back(segments[i]);
  }
  return out;
}

struct Svc::Impl {
  SvcConfig cfg;
  bool loaded = false;
  cudaStream_t stream = nullptr;

  Rmvpe rmvpe;
  Whisper whisper;
  Dit dit;
  Vocoder vocoder;
  std::vector<float> f0_table;  // f0_encoder.weight [f0_bins, f0_dim]

  Arena params;
  nn::Gemm gemm;
  const float* dft = nullptr;        // [n_fft, 2 bins]
  const float* mel_basis = nullptr;  // [mels, bins]
  Arena work;
  std::size_t planned_samples = 0;
  float* pcm = nullptr;
  float* framed = nullptr;
  float* spec = nullptr;
  float* mag = nullptr;
  float* out = nullptr;

  int bins() const { return cfg.n_fft / 2 + 1; }
  int pad() const { return (cfg.n_fft - cfg.hop) / 2; }
  int mel_frames(std::size_t samples) const { return int((samples + 2 * pad() - cfg.n_fft) / cfg.hop + 1); }
  void load_own(const fs::path& dir);
  void check_parts() const;
  void plan(std::size_t samples);
};

void Svc::Impl::load_own(const fs::path& dir) {
  const nn::Files files = nn::component(dir, k_scope);
  cfg = read_config(files.config);
  const Safetensors sf(files.weights);
  const std::set<std::string> known = {"f0_encoder.weight", "mel_basis", "hann_window"};
  for (const std::string& name : sf.names())
    if (!known.contains(name)) fail("unsupported tensor " + name + " in svc/weights.safetensors");
  nn::tensor(sf, k_scope, "f0_encoder.weight", {cfg.f0_bins, cfg.f0_dim});
  nn::tensor(sf, k_scope, "hann_window", {cfg.n_fft});
  f0_table = read_as<float>(sf, "f0_encoder.weight");
  nn::Staging s(k_scope);
  s.whole(nn::tensor(sf, k_scope, "mel_basis", {cfg.mels, bins()}), &mel_basis);
  s.fill(s.block(std::size_t(cfg.n_fft) * 2 * bins(), &dft), 0, nn::dft_basis(cfg.n_fft));
  s.upload(params, nn::k_blas_bytes, &gemm.workspace, stream);
  gemm.workspace_bytes = nn::k_blas_bytes;
  gemm.stream = stream;
}

void Svc::Impl::check_parts() const {
  if (dit.config().mel != cfg.mels || dit.config().cond != cfg.f0_dim) fail("dit mel / cond widths differ from svc");
  if (vocoder.config().mels != cfg.mels || vocoder.config().hop != cfg.hop) fail("vocoder mels / hop differ from svc");
  if (whisper.config().dim != cfg.f0_dim) fail("whisper width differs from the F0 embedding width");
  if (whisper.config().sample_rate != k_rmvpe_hz || rmvpe.config().sample_rate != k_rmvpe_hz ||
      rmvpe.config().hop != k_rmvpe_hop)
    fail("whisper / rmvpe must run at 16 kHz (rmvpe hop 160)");
}

void Svc::Impl::plan(std::size_t samples) {
  if (samples <= std::size_t(pad()) || samples + 2 * std::size_t(pad()) < std::size_t(cfg.n_fft))
    fail("a clip needs more than n_fft - hop samples");
  if (samples > k_max_samples) fail(std::to_string(samples) + " samples above " + std::to_string(k_max_samples));
  if (samples <= planned_samples) return;
  const std::size_t frames = std::size_t(mel_frames(samples)), nb = std::size_t(bins());
  auto layout = [&](Bump& b) {
    pcm = b.alloc<float>(samples);
    framed = b.alloc<float>(frames * cfg.n_fft);
    spec = b.alloc<float>(frames * 2 * nb);
    mag = b.alloc<float>(frames * nb);
    out = b.alloc<float>(frames * cfg.mels);
  };
  Bump m = Bump::measure();
  layout(m);
  work.resize(m.bytes());
  Bump b = Bump::over(work.at(0), work.capacity());
  layout(b);
  planned_samples = samples;
}

Svc::Svc() : impl_(std::make_unique<Impl>()) {}
Svc::~Svc() = default;
Svc::Svc(Svc&&) noexcept = default;
Svc& Svc::operator=(Svc&&) noexcept = default;

void Svc::load(const std::filesystem::path& dir, Storage storage) {
  release();
  Impl& m = *impl_;
  m.load_own(dir / "svc");
  m.rmvpe.load(dir / "rmvpe");
  m.whisper.load(dir / "whisper");
  m.dit.load(dir / "dit", storage);
  m.vocoder.load(dir / "vocoder", Storage::f32);  // BF16 Vocos fails its standalone bar; only the DiT takes storage
  m.check_parts();
  m.loaded = true;
}

void Svc::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.rmvpe.release();
  m.whisper.release();
  m.dit.release();
  m.vocoder.release();
  m.params.release();
  m.work.release();
  m.f0_table.clear();
  m.planned_samples = 0;
}

bool Svc::loaded() const noexcept { return impl_ && impl_->loaded; }
const SvcConfig& Svc::config() const noexcept { return impl_->cfg; }
std::size_t Svc::weights_bytes() const noexcept {
  const Impl& m = *impl_;
  return m.params.capacity() + m.rmvpe.weights_bytes() + m.whisper.weights_bytes() + m.dit.weights_bytes() +
         m.vocoder.weights_bytes();
}

Rmvpe& Svc::rmvpe() { return impl_->rmvpe; }
Whisper& Svc::whisper() { return impl_->whisper; }
Dit& Svc::dit() { return impl_->dit; }
Vocoder& Svc::vocoder() { return impl_->vocoder; }

std::vector<float> Svc::mel(std::span<const float> pcm) {
  if (!loaded()) fail("mel before load");
  Impl& m = *impl_;
  m.plan(pcm.size());
  const perf::Range range("soulxsinger_svc_mel");
  const int frames = m.mel_frames(pcm.size()), nb = m.bins(), n_fft = m.cfg.n_fft, mels = m.cfg.mels;
  CUDA_CHECK(cudaMemcpyAsync(m.pcm, pcm.data(), pcm.size_bytes(), cudaMemcpyHostToDevice, m.stream));
  ops::frame(m.pcm, int(pcm.size()), frames, m.cfg.hop, n_fft, m.pad(), m.framed, m.stream);
  m.gemm.plain(m.framed, n_fft, m.dft, 2 * nb, frames, 2 * nb, n_fft, m.spec, 2 * nb);
  ops::power(m.spec, frames, nb, k_mag_floor, true, m.mag, m.stream);
  m.gemm.linear(m.mag, nb, m.mel_basis, nb, frames, mels, nb, m.out, mels);
  const std::size_t count = std::size_t(frames) * mels;
  ops::log_norm(m.out, count, k_mel_clamp, m.cfg.mel_mean, float(std::sqrt(double(m.cfg.mel_var))), m.stream);
  std::vector<float> host(count);
  CUDA_CHECK(cudaMemcpyAsync(host.data(), m.out, count * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return host;
}

std::vector<float> Svc::f0(std::span<const float> pcm) {
  if (!loaded()) fail("f0 before load");
  Impl& m = *impl_;
  const std::vector<float> audio = resample(pcm, m.cfg.sample_rate, k_rmvpe_hz);
  const std::vector<float> track = m.rmvpe.f0(audio);
  return interpolate_f0(track, audio.size(), k_rmvpe_hz, k_rmvpe_hop, m.cfg.sample_rate, m.cfg.hop, k_f0_max_seconds);
}

std::vector<float> Svc::content(std::span<const float> pcm) {
  if (!loaded()) fail("content before load");
  return impl_->whisper.encode(resample(pcm, impl_->cfg.sample_rate, k_rmvpe_hz));
}

std::vector<float> Svc::features(const SvcSegment& seg) {
  if (!loaded()) fail("features before load");
  Impl& m = *impl_;
  const std::size_t mels = std::size_t(m.cfg.mels), dim = std::size_t(m.cfg.f0_dim);
  if (seg.prompt_mel.empty() || seg.prompt_mel.size() % mels) fail("prompt_mel must be [P, mels]");
  if (seg.prompt_content.size() % dim) fail("prompt_content must be [rows, f0_dim]");
  const std::size_t p = seg.prompt_mel.size() / mels, g = seg.target_f0.size();
  if (g == 0) fail("empty target F0");
  // infer_segment cuts the prompt F0 to the prompt mel; its F.pad pads the batch axis, so a short prompt F0 has no
  // reference behaviour and is zero-padded (unvoiced) here.
  const std::vector<float> pt_f0 = fit_rows(seg.prompt_f0, 1, p);
  const std::vector<int> coarse_pt = f0_coarse(pt_f0, m.cfg.f0_bins, 0);
  const std::vector<int> coarse_gt = f0_coarse(seg.target_f0, m.cfg.f0_bins, seg.pitch_shift * 5);
  const std::vector<float> content_pt = fit_rows(seg.prompt_content, dim, p);
  const std::vector<float> content_gt = fit_rows(content(seg.target), dim, g);
  std::vector<float> feats((p + g) * dim);
  for (std::size_t r = 0; r < p + g; ++r) {
    const float* c = r < p ? content_pt.data() + r * dim : content_gt.data() + (r - p) * dim;
    const float* e = m.f0_table.data() + std::size_t(r < p ? coarse_pt[r] : coarse_gt[r - p]) * dim;
    float* dst = feats.data() + r * dim;
    for (std::size_t i = 0; i < dim; ++i) dst[i] = c[i] + e[i];
  }
  return feats;
}

std::vector<float> Svc::segment(const SvcSegment& seg) {
  if (!loaded()) fail("segment before load");
  Impl& m = *impl_;
  const std::size_t mels = std::size_t(m.cfg.mels), g = seg.target_f0.size();
  const std::vector<float> feats = features(seg);
  std::vector<float> drawn;
  std::span<const float> noise = seg.noise;
  if (noise.empty()) {
    drawn = gaussian(g * mels, seg.seed);
    noise = drawn;
  }
  if (noise.size() != g * mels) fail("noise must be [G, mels]");
  const std::vector<float> mel = m.dit.sample(seg.prompt_mel, feats, noise, seg.steps, seg.cfg);
  std::vector<float> audio = m.vocoder.decode(mel);
  audio.resize(seg.target.size(), 0.0f);
  return audio;
}

SvcResult Svc::convert(std::span<const float> prompt, std::span<const float> target, const SvcOptions& options,
                       std::span<const float> prompt_f0, std::span<const float> target_f0) {
  if (!loaded()) fail("convert before load");
  Impl& m = *impl_;
  const perf::Range range("soulxsinger_svc_convert");
  const int sr = m.cfg.sample_rate, rate = m.cfg.sample_rate / m.cfg.hop;
  const std::vector<float> pt_f0 = prompt_f0.empty() ? f0(prompt) : std::vector<float>(prompt_f0.begin(), prompt_f0.end());
  const std::vector<float> gt_f0 = target_f0.empty() ? f0(target) : std::vector<float>(target_f0.begin(), target_f0.end());
  SvcResult result;
  result.pitch_shift = options.pitch_shift;
  if (options.auto_shift && options.pitch_shift == 0) result.pitch_shift = auto_shift(pt_f0, gt_f0);
  const std::vector<float> pt_mel = mel(prompt);
  const std::vector<float> pt_content = content(prompt);

  SvcSegment seg;
  seg.prompt_mel = pt_mel;
  seg.prompt_content = pt_content;
  seg.prompt_f0 = pt_f0;
  seg.pitch_shift = result.pitch_shift;
  seg.steps = options.steps > 0 ? options.steps : m.cfg.steps;
  seg.cfg = options.cfg >= 0.0f ? options.cfg : m.cfg.cfg;
  seg.seed = options.seed;
  if (double(target.size()) < k_segment_seconds * sr) {
    seg.target = target;
    seg.target_f0 = gt_f0;
    result.audio = segment(seg);
    return result;
  }

  const double seconds = double(target.size()) / sr;
  VocalSegments parts = vocal_segments(gt_f0, rate, k_split_uv_frames, k_split_min_seconds, k_split_max_seconds);
  if (parts.segments.empty()) {
    parts.segments = {{0.0, seconds}};
    parts.overlap = {{0.0, seconds}};
  }
  result.audio.assign(target.size(), 0.0f);
  const long long n = (long long)target.size(), frames = (long long)gt_f0.size();
  for (std::size_t i = 0; i < parts.segments.size(); ++i) {
    const auto [ov_start, ov_end] = parts.overlap[i];
    const auto [s_start, s_end] = parts.segments[i];
    const long long wav_start = std::clamp(round_even(ov_start * sr), 0LL, n);
    const long long wav_end = std::clamp(round_even(ov_end * sr), wav_start, n);
    const long long f0_start = std::clamp(round_even(ov_start * rate), 0LL, frames);
    const long long f0_end = std::clamp(round_even(ov_end * rate), f0_start, frames);
    seg.target = target.subspan(std::size_t(wav_start), std::size_t(wav_end - wav_start));
    seg.target_f0 = std::span<const float>(gt_f0).subspan(std::size_t(f0_start), std::size_t(f0_end - f0_start));
    seg.seed = options.seed + i;
    const std::vector<float> audio = segment(seg);
    const long long a = round_even(s_start * sr), b = std::min(round_even(s_end * sr), n);
    for (long long s = a; s < b; ++s) {
      const long long k = s - wav_start;
      if (k >= 0 && k < (long long)audio.size()) result.audio[std::size_t(s)] = audio[std::size_t(k)];
    }
  }
  return result;
}

}  // namespace h3::soulxsinger
