// ACE Music v1 Flash decoder parity against the FP32 PyTorch reference (ACEMUSIC_DECODER_HALF=0, ACEMUSIC_COMPILE=0,
// TF32 off): test_acemusic_decoder_parity --weights <decoder/weights.safetensors> --ref <acemusic_decoder_ref.safetensors>
// [--bench-30s] [--wav-out <file.wav>]. The ref holds latent_64 / latent_192 ([T, 128] frame-major, as passed to
// AceMusicFlashAudioDecoder.decode) and wav_64 / wav_192 ([T * 1920, 2], decode()'s output), all F32.
// Without --weights/--ref it reads $ACEMUSIC_DECODER_WEIGHTS / $ACEMUSIC_DECODER_REF and skips when they are unset.
#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "h3/acemusic_decoder.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr double k_min_snr_db = 55.0;
constexpr double k_max_abs_err = 1e-3;
constexpr int k_bench_frames = 750;

struct Args {
  fs::path weights, ref, wav_out;
  bool bench = false;
};

struct Vram {
  std::size_t baseline = 0, peak = 0;
  void sample() {
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) peak = std::max(peak, total_bytes - free_bytes);
  }
  double peak_mib() const { return double(peak > baseline ? peak - baseline : 0) / (1024.0 * 1024.0); }
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(flag + " needs a value");
      return argv[++i];
    };
    if (flag == "--weights") a.weights = next();
    else if (flag == "--ref") a.ref = next();
    else if (flag == "--wav-out") a.wav_out = next();
    else if (flag == "--bench-30s") a.bench = true;
    else throw std::runtime_error("unknown flag " + flag);
  }
  if (a.weights.empty()) a.weights = h3::os::env_var("ACEMUSIC_DECODER_WEIGHTS");
  if (a.ref.empty()) a.ref = h3::os::env_var("ACEMUSIC_DECODER_REF");
  if (a.weights.empty() || a.ref.empty()) throw check::Skip{"pass --weights and --ref (or set ACEMUSIC_DECODER_*)"};
  if (!fs::exists(a.weights)) throw check::Skip{"missing " + a.weights.string()};
  if (!fs::exists(a.ref)) throw check::Skip{"missing " + a.ref.string()};
  return a;
}

std::vector<std::int64_t> squeeze(std::vector<std::int64_t> shape) {
  while (shape.size() > 2 && shape.front() == 1) shape.erase(shape.begin());
  return shape;
}

std::vector<float> read_latent(const h3::Safetensors& sf, const std::string& name, int dim, int& frames) {
  const std::vector<std::int64_t> shape = squeeze(sf.at(name).shape);
  check::require(shape.size() == 2, name + ": expected a 2-D latent");
  std::vector<float> v = h3::read_as<float>(sf, name);
  if (shape[1] == dim) {
    frames = int(shape[0]);
    return v;
  }
  check::require(shape[0] == dim, name + ": no axis matches latent_dim");
  frames = int(shape[1]);
  std::vector<float> t(v.size());
  for (int f = 0; f < frames; ++f)
    for (int c = 0; c < dim; ++c) t[std::size_t(f) * dim + c] = v[std::size_t(c) * frames + f];
  return t;
}

std::vector<float> read_wav(const h3::Safetensors& sf, const std::string& name) {
  const std::vector<std::int64_t> shape = squeeze(sf.at(name).shape);
  check::require(shape.size() == 2 && (shape[1] == 2 || shape[0] == 2), name + ": expected [samples, 2]");
  std::vector<float> v = h3::read_as<float>(sf, name);
  if (shape[1] == 2) return v;
  const std::size_t n = std::size_t(shape[1]);
  std::vector<float> t(v.size());
  for (std::size_t i = 0; i < n; ++i) {
    t[i * 2] = v[i];
    t[i * 2 + 1] = v[n + i];
  }
  return t;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool compare(const std::string& label, const std::vector<float>& got, const std::vector<float>& ref, double decode_ms,
             double peak_mib) {
  check::require(got.size() == ref.size(), label + ": got " + std::to_string(got.size()) + " samples, ref " +
                                               std::to_string(ref.size()));
  double signal = 0.0, noise = 0.0, dot = 0.0, gg = 0.0, max_abs = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double r = ref[i], g = got[i], e = g - r;
    signal += r * r;
    noise += e * e;
    dot += r * g;
    gg += g * g;
    max_abs = std::max(max_abs, std::abs(e));
  }
  const double snr = noise > 0.0 ? 10.0 * std::log10(signal / noise) : 999.0;
  const double cos = dot / (std::sqrt(std::max(signal, 1e-30)) * std::sqrt(std::max(gg, 1e-30)));
  const bool ok = snr >= k_min_snr_db && max_abs < k_max_abs_err;
  std::printf("  %-9s SNR=%.2f dB max_abs_err=%.3e cos_sim=%.9f decode_ms=%.1f peak_vram_mib=%.0f %s\n", label.c_str(),
              snr, max_abs, cos, decode_ms, peak_mib, ok ? "PASS" : "FAIL");
  return ok;
}

bool parity(h3::acemusic::Decoder& dec, const h3::Safetensors& ref, int frames_label, Vram& vram,
            std::vector<float>* keep) {
  const std::string suffix = std::to_string(frames_label);
  int frames = 0;
  const std::vector<float> latent = read_latent(ref, "latent_" + suffix, dec.config().latent_dim, frames);
  const std::vector<float> wav = read_wav(ref, "wav_" + suffix);
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<float> got = dec.decode_pcm(latent.data(), frames);
  const double ms = ms_since(t0);
  vram.sample();
  const bool ok = compare("T=" + suffix, got, wav, ms, vram.peak_mib());
  if (keep) *keep = std::move(got);
  return ok;
}

void bench(h3::acemusic::Decoder& dec, const h3::Safetensors& ref, Vram& vram) {
  int frames = 0;
  const int dim = dec.config().latent_dim;
  const std::vector<float> seed = read_latent(ref, "latent_192", dim, frames);
  std::vector<float> latent(std::size_t(k_bench_frames) * dim);
  for (int f = 0; f < k_bench_frames; ++f)
    std::memcpy(latent.data() + std::size_t(f) * dim, seed.data() + std::size_t(f % frames) * dim, dim * sizeof(float));
  double best = 1e30;
  for (int run = 0; run < 2; ++run) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> pcm = dec.decode_pcm(latent.data(), k_bench_frames);
    const double ms = ms_since(t0);
    vram.sample();
    best = std::min(best, ms);
    check::require(pcm.size() == std::size_t(k_bench_frames) * dec.config().samples_per_latent * 2, "bench size");
    std::printf("  bench-30s run=%d T=%d decode_ms=%.1f\n", run, k_bench_frames, ms);
  }
  const double audio_s = double(k_bench_frames) * dec.config().samples_per_latent / dec.config().sample_rate;
  std::printf("  bench-30s audio_s=%.1f best_ms=%.1f rtf=%.4f peak_vram_mib=%.0f\n", audio_s, best,
              best / 1000.0 / audio_s, vram.peak_mib());
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("acemusic_decoder_parity", [&] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};
    const Args args = parse(argc, argv);

    Vram vram;
    CUDA_CHECK(cudaFree(nullptr));
    vram.sample();
    vram.baseline = vram.peak;

    h3::acemusic::Decoder dec;
    const auto t0 = std::chrono::steady_clock::now();
    dec.load(args.weights);
    const double load_ms = ms_since(t0);
    vram.sample();
    std::printf("  load_ms=%.1f weights_mib=%.0f workspace_mib=%.0f peak_vram_mib=%.0f\n", load_ms,
                dec.weights_bytes() / 1048576.0, dec.workspace_bytes() / 1048576.0, vram.peak_mib());

    const h3::Safetensors ref(args.ref);
    std::vector<float> wav192;
    const bool ok64 = parity(dec, ref, 64, vram, nullptr);
    const bool ok192 = parity(dec, ref, 192, vram, &wav192);
    if (!args.wav_out.empty()) {
      h3::acemusic::write_wav(args.wav_out, wav192, dec.config().sample_rate);
      std::printf("  wrote %s\n", args.wav_out.string().c_str());
    }
    if (args.bench) bench(dec, ref, vram);
    check::require(ok64 && ok192, "parity below SNR 55 dB / max_abs_err 1e-3");
  });
}
