// SoulX-Singer parity against the FP32 PyTorch reference (CPU, TF32 off) written by tools/dump_soulxsinger_parity.py:
// test_soulxsinger_parity --rmvpe <models/soulxsinger/rmvpe> --ref <soulxsinger_ref.safetensors> [--bench-seconds 30]
// The ref holds F32 rmvpe.audio [N] (16 kHz), rmvpe.mel [T, 128], rmvpe.hidden [T, 360] (mel2hidden salience) and
// rmvpe.f0 [T] (decode at rmvpe.threshold [1]). The salience bar runs on the reference mel, so each bar isolates its
// stage. Without flags it reads $SOULXSINGER_RMVPE_DIR / $SOULXSINGER_REF and skips when they are unset.
#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "h3/soulxsinger_rmvpe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace sx = h3::soulxsinger;

namespace {

constexpr double k_mel_snr_db = 60.0;
constexpr double k_salience_snr_db = 50.0;
constexpr double k_voicing_agreement = 0.99;
constexpr double k_mean_cents = 2.0;

struct Args {
  fs::path rmvpe, ref;
  double bench_seconds = 0.0;
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(flag + " needs a value");
      return argv[++i];
    };
    if (flag == "--rmvpe") a.rmvpe = next();
    else if (flag == "--ref") a.ref = next();
    else if (flag == "--bench-seconds") a.bench_seconds = std::stod(next());
    else throw std::runtime_error("unknown flag " + flag);
  }
  if (a.rmvpe.empty()) a.rmvpe = h3::os::env_var("SOULXSINGER_RMVPE_DIR");
  if (a.ref.empty()) a.ref = h3::os::env_var("SOULXSINGER_REF");
  if (a.rmvpe.empty() || a.ref.empty())
    throw check::Skip{"pass --rmvpe and --ref (or set SOULXSINGER_RMVPE_DIR / SOULXSINGER_REF)"};
  if (!fs::exists(a.rmvpe)) throw check::Skip{"missing " + a.rmvpe.string()};
  if (!fs::exists(a.ref)) throw check::Skip{"missing " + a.ref.string()};
  return a;
}

std::vector<float> read(const h3::Safetensors& sf, const std::string& name, std::size_t cols) {
  check::require(sf.has(name), "ref lacks " + name);
  std::vector<float> v = h3::read_as<float>(sf, name);
  check::require(!v.empty() && v.size() % cols == 0, name + ": expected [rows, " + std::to_string(cols) + "]");
  return v;
}

bool compare(const std::string& label, const std::vector<float>& got, const std::vector<float>& ref, double bar_db) {
  check::require(got.size() == ref.size(), label + ": size mismatch " + std::to_string(got.size()) + " vs " +
                                               std::to_string(ref.size()));
  double signal = 0.0, noise = 0.0, dot = 0.0, gg = 0.0, max_abs = 0.0;
  bool finite = true;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double r = ref[i], g = got[i], e = g - r;
    finite = finite && std::isfinite(g);
    signal += r * r;
    noise += e * e;
    dot += r * g;
    gg += g * g;
    max_abs = std::max(max_abs, std::abs(e));
  }
  const double snr = noise > 0.0 ? 10.0 * std::log10(signal / noise) : 999.0;
  const double cos = dot / (std::sqrt(std::max(signal, 1e-30)) * std::sqrt(std::max(gg, 1e-30)));
  const bool ok = finite && snr >= bar_db;
  std::printf("  %-12s SNR=%.2f dB (bar %.0f) max_abs_err=%.3e cos_sim=%.9f %s\n", label.c_str(), snr, bar_db, max_abs,
              cos, ok ? "PASS" : "FAIL");
  return ok;
}

// F0 tracks agree when the voicing decisions match and co-voiced frames are within a few cents on average.
bool compare_f0(const std::vector<float>& got, const std::vector<float>& ref) {
  check::require(got.size() == ref.size(), "f0: frame count differs");
  std::size_t agree = 0, voiced = 0;
  double cents_sum = 0.0, cents_max = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const bool gv = got[i] > 0.0f, rv = ref[i] > 0.0f;
    agree += gv == rv;
    if (!gv || !rv) continue;
    const double cents = std::abs(1200.0 * std::log2(double(got[i]) / double(ref[i])));
    cents_sum += cents;
    cents_max = std::max(cents_max, cents);
    ++voiced;
  }
  const double agreement = double(agree) / double(ref.size());
  const double mean = voiced ? cents_sum / double(voiced) : 0.0;
  const bool ok = agreement >= k_voicing_agreement && mean <= k_mean_cents;
  std::printf("  %-12s voicing_agreement=%.4f (bar %.2f) voiced=%zu mean_cents=%.4f (bar %.1f) max_cents=%.3f %s\n",
              "f0", agreement, k_voicing_agreement, voiced, mean, k_mean_cents, cents_max, ok ? "PASS" : "FAIL");
  return ok;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void bench(sx::Rmvpe& rmvpe, const std::vector<float>& audio, double seconds) {
  const std::size_t samples = std::size_t(seconds * rmvpe.config().sample_rate);
  std::vector<float> clip(samples);
  for (std::size_t i = 0; i < samples; ++i) clip[i] = audio[i % audio.size()];
  rmvpe.f0(clip);
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<float> f0 = rmvpe.f0(clip);
  const double ms = ms_since(t0);
  std::printf("  bench audio_s=%.1f frames=%zu f0_ms=%.1f rtf=%.5f workspace_mib=%.1f\n", seconds, f0.size(), ms,
              ms / 1000.0 / seconds, rmvpe.workspace_bytes() / 1048576.0);
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("soulxsinger_parity", [&] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};
    const Args args = parse(argc, argv);

    sx::Rmvpe rmvpe;
    auto t0 = std::chrono::steady_clock::now();
    rmvpe.load(args.rmvpe);
    std::printf("  rmvpe load_ms=%.1f weights_mib=%.1f threshold=%g frame_pad=%s\n", ms_since(t0),
                rmvpe.weights_bytes() / 1048576.0, double(rmvpe.config().threshold),
                rmvpe.config().reflect_pad ? "reflect" : "constant");

    const h3::Safetensors ref(args.ref);
    const std::vector<float> audio = read(ref, "rmvpe.audio", 1);
    const std::vector<float> mel_ref = read(ref, "rmvpe.mel", std::size_t(rmvpe.config().mels));
    const std::vector<float> hidden_ref = read(ref, "rmvpe.hidden", sx::Rmvpe::k_bins);
    const std::vector<float> f0_ref = read(ref, "rmvpe.f0", 1);
    const float threshold = ref.has("rmvpe.threshold") ? h3::read_as<float>(ref, "rmvpe.threshold").at(0)
                                                       : rmvpe.config().threshold;
    check::require(threshold == rmvpe.config().threshold, "ref threshold differs from rmvpe/config.json");
    std::printf("  samples=%zu frames=%zu\n", audio.size(), f0_ref.size());

    bool ok = true;
    ok &= compare("mel", rmvpe.mel(audio), mel_ref, k_mel_snr_db);
    t0 = std::chrono::steady_clock::now();
    const std::vector<float> hidden = rmvpe.salience(mel_ref);
    std::printf("  salience_ms=%.1f\n", ms_since(t0));
    ok &= compare("salience", hidden, hidden_ref, k_salience_snr_db);
    ok &= compare_f0(sx::decode_f0(hidden_ref, threshold), f0_ref);  // the decoder alone, on the reference salience
    ok &= compare_f0(rmvpe.f0(audio), f0_ref);                       // end to end
    if (args.bench_seconds > 0.0) bench(rmvpe, audio, args.bench_seconds);
    check::require(ok, "RMVPE parity below its bars (mel 60 dB, salience 50 dB, f0 voicing 0.99 / 2 cents)");
  });
}
