// ACE Music v1 Flash DiT parity against the FP32 PyTorch reference (AceMusicFlashDiT upcast to float32 on the CPU, torch
// GDN recurrence, SDPA, TF32 off): test_acemusic_dit_parity --dit <models/dit> --ref <acemusic_dit_ref.safetensors>
// [--f32-resident] [--bench] [--bench-frames 750] [--bench-prompt 64] [--bench-lyric 512] [--bench-steps 8]
// [--out-wav <file.wav>] [--decoder <models/decoder>]
// The ref holds I32 prompt_ids [P], lyric_ids [L], music_tokens [F]; I64 seed [1]; F32 noise [F, 128] (seeded_noise),
// prompt_hidden [P, 1024], lyric_hidden [L, 1024], value0 [M, 128] (the first model input, M = F + full-context
// padding), t0 [1], velocity0 [M, 128], latent [F, 128] (the full sample), shift [1]; I32 steps [1], full_context [1],
// flow [1] (0 euler, 1 ab3, 2 midpoint). The DiT stages run on the reference encodings, so each bar isolates its stage.
// Without --dit/--ref it reads $ACEMUSIC_DIT_DIR / $ACEMUSIC_DIT_REF and skips when they are unset.
#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "h3/acemusic_decoder.h"
#include "h3/acemusic_dit.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace ace = h3::acemusic;

namespace {

constexpr double k_encode_snr_db = 55.0;
constexpr double k_velocity_snr_db = 55.0;
constexpr double k_latent_snr_db = 50.0;
constexpr double k_noise_snr_db = 80.0;
constexpr int k_latent_dim = 128;

struct Args {
  fs::path dit, ref, out_wav, decoder;
  bool f32_resident = false, bench = false;
  int bench_frames = 750, bench_prompt = 64, bench_lyric = 512, bench_steps = 8;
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
    if (flag == "--dit") a.dit = next();
    else if (flag == "--ref") a.ref = next();
    else if (flag == "--out-wav") a.out_wav = next();
    else if (flag == "--decoder") a.decoder = next();
    else if (flag == "--f32-resident") a.f32_resident = true;
    else if (flag == "--bench") a.bench = true;
    else if (flag == "--bench-frames") a.bench_frames = std::stoi(next());
    else if (flag == "--bench-prompt") a.bench_prompt = std::stoi(next());
    else if (flag == "--bench-lyric") a.bench_lyric = std::stoi(next());
    else if (flag == "--bench-steps") a.bench_steps = std::stoi(next());
    else throw std::runtime_error("unknown flag " + flag);
  }
  if (a.dit.empty()) a.dit = h3::os::env_var("ACEMUSIC_DIT_DIR");
  if (a.ref.empty()) a.ref = h3::os::env_var("ACEMUSIC_DIT_REF");
  if (a.dit.empty() || a.ref.empty()) throw check::Skip{"pass --dit and --ref (or set ACEMUSIC_DIT_DIR / _REF)"};
  if (!fs::exists(a.dit)) throw check::Skip{"missing " + a.dit.string()};
  if (!fs::exists(a.ref)) throw check::Skip{"missing " + a.ref.string()};
  if (a.decoder.empty()) a.decoder = fs::path(a.dit).parent_path() / "decoder";
  check::require(a.bench_frames > 0 && a.bench_prompt > 0 && a.bench_lyric > 0 && a.bench_steps > 0,
                 "bench sizes must be positive");
  return a;
}

std::vector<std::int64_t> read_ints(const h3::Safetensors& sf, const std::string& name) {
  check::require(sf.has(name), "ref lacks " + name);
  const h3::TensorView& v = sf.at(name);
  std::size_t count = 1;
  for (const std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<std::int64_t> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (v.dtype == h3::Dtype::i32) {
      std::int32_t x = 0;
      std::memcpy(&x, v.data + i * 4, 4);
      out[i] = x;
    } else {
      check::require(v.dtype == h3::Dtype::i64, name + " must be I32 or I64");
      std::memcpy(&out[i], v.data + i * 8, 8);
    }
  }
  return out;
}

std::vector<std::int32_t> narrow(const std::vector<std::int64_t>& v) {
  std::vector<std::int32_t> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    check::require(v[i] >= INT32_MIN && v[i] <= INT32_MAX, "token id outside int32");
    out[i] = static_cast<std::int32_t>(v[i]);
  }
  return out;
}

std::vector<float> read_rows(const h3::Safetensors& sf, const std::string& name, int cols, int rows) {
  check::require(sf.has(name), "ref lacks " + name);
  std::vector<std::int64_t> shape = sf.at(name).shape;
  while (shape.size() > 2 && shape.front() == 1) shape.erase(shape.begin());
  check::require(shape.size() == 2 && shape[0] == rows && shape[1] == cols,
                 name + ": expected [" + std::to_string(rows) + ", " + std::to_string(cols) + "]");
  return h3::read_as<float>(sf, name);
}

float read_scalar(const h3::Safetensors& sf, const std::string& name) {
  check::require(sf.has(name), "ref lacks " + name);
  return h3::read_as<float>(sf, name).at(0);
}

bool compare(const std::string& label, const std::vector<float>& got, const std::vector<float>& ref, double bar_db) {
  check::require(got.size() == ref.size(), label + ": size mismatch");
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
  std::printf("  %-16s SNR=%.2f dB (bar %.0f) max_abs_err=%.3e cos_sim=%.9f %s\n", label.c_str(), snr, bar_db, max_abs,
              cos, ok ? "PASS" : "FAIL");
  return ok;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

ace::Flow flow_of(std::int64_t code) {
  check::require(code >= 0 && code <= 2, "flow must be 0 (euler), 1 (ab3) or 2 (midpoint)");
  return code == 0 ? ace::Flow::euler : code == 1 ? ace::Flow::ab3 : ace::Flow::midpoint;
}

struct Parity {
  bool ok = true;
  std::vector<float> latent;
};

Parity check_parity(ace::Dit& dit, const h3::Safetensors& ref) {
  Parity p;
  const int t = dit.text_hidden();
  const std::vector<std::int32_t> prompt_ids = narrow(read_ints(ref, "prompt_ids"));
  const std::vector<std::int32_t> lyric_ids = narrow(read_ints(ref, "lyric_ids"));
  const std::vector<std::int32_t> tokens = narrow(read_ints(ref, "music_tokens"));
  const int prompt_rows = int(prompt_ids.size()), lyric_rows = int(lyric_ids.size()), frames = int(tokens.size());
  const bool full_context = read_ints(ref, "full_context").at(0) != 0;
  const int model_frames = frames + (full_context ? frames % 2 : 0);
  std::printf("  prompt=%d lyric=%d frames=%d model_frames=%d\n", prompt_rows, lyric_rows, frames, model_frames);

  const std::vector<float> noise = read_rows(ref, "noise", k_latent_dim, frames);
  if (ref.has("seed")) {
    const std::uint64_t seed = std::uint64_t(read_ints(ref, "seed").at(0));
    p.ok &= compare("seeded_noise", ace::seeded_noise(frames, seed), noise, k_noise_snr_db);
  }
  const std::vector<float> prompt = read_rows(ref, "prompt_hidden", t, prompt_rows);
  const std::vector<float> lyric = read_rows(ref, "lyric_hidden", t, lyric_rows);
  p.ok &= compare("prompt_hidden", dit.encode(ace::Text::prompt, prompt_ids), prompt, k_encode_snr_db);
  p.ok &= compare("lyric_hidden", dit.encode(ace::Text::lyric, lyric_ids), lyric, k_encode_snr_db);

  dit.prepare({.prompt = prompt, .lyric = lyric, .music_tokens = tokens, .full_context = full_context});
  check::require(dit.model_frames() == model_frames, "model_frames differs from the reference's padding");
  const std::vector<float> value0 = read_rows(ref, "value0", k_latent_dim, model_frames);
  p.ok &= compare("velocity0", dit.velocity(value0, read_scalar(ref, "t0")),
                  read_rows(ref, "velocity0", k_latent_dim, model_frames), k_velocity_snr_db);

  const ace::Sampling sampling{.flow = flow_of(read_ints(ref, "flow").at(0)),
                               .forwards = int(read_ints(ref, "steps").at(0)),
                               .shift = read_scalar(ref, "shift")};
  const auto t0 = std::chrono::steady_clock::now();
  p.latent = dit.sample(noise, sampling);
  std::printf("  sample forwards=%d shift=%g sample_ms=%.1f\n", sampling.forwards, double(sampling.shift),
              ms_since(t0));
  p.ok &= compare("latent", p.latent, read_rows(ref, "latent", k_latent_dim, frames), k_latent_snr_db);
  return p;
}

std::vector<std::int32_t> cycle(const std::vector<std::int32_t>& from, int count) {
  std::vector<std::int32_t> out(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) out[std::size_t(i)] = from[std::size_t(i) % from.size()];
  return out;
}

std::vector<float> bench(ace::Dit& dit, const Args& args, const h3::Safetensors& ref, Vram& vram) {
  const std::vector<std::int32_t> prompt_ids = cycle(narrow(read_ints(ref, "prompt_ids")), args.bench_prompt);
  const std::vector<std::int32_t> lyric_ids = cycle(narrow(read_ints(ref, "lyric_ids")), args.bench_lyric);
  const std::vector<std::int32_t> tokens = cycle(narrow(read_ints(ref, "music_tokens")), args.bench_frames);
  auto t0 = std::chrono::steady_clock::now();
  const std::vector<float> prompt = dit.encode(ace::Text::prompt, prompt_ids);
  const std::vector<float> lyric = dit.encode(ace::Text::lyric, lyric_ids);
  const double encode_ms = ms_since(t0);
  vram.sample();
  t0 = std::chrono::steady_clock::now();
  dit.prepare({.prompt = prompt, .lyric = lyric, .music_tokens = tokens, .full_context = true});
  const double prepare_ms = ms_since(t0);
  vram.sample();
  const std::vector<float> noise = ace::seeded_noise(args.bench_frames, 42);
  std::vector<float> value(std::size_t(dit.model_frames()) * k_latent_dim, 0.0f);
  std::copy(noise.begin(), noise.end(), value.begin());
  dit.velocity(value, 1.0);
  t0 = std::chrono::steady_clock::now();
  dit.velocity(value, 1.0);
  const double step_ms = ms_since(t0);
  t0 = std::chrono::steady_clock::now();
  const std::vector<float> latent = dit.sample(noise, {.flow = ace::Flow::euler, .forwards = args.bench_steps,
                                                       .shift = dit.sampler().shift});
  const double sample_ms = ms_since(t0);
  vram.sample();
  const double audio_s = args.bench_frames / 25.0;
  std::printf("  bench audio_s=%.1f rows=%d encode_ms=%.1f prepare_ms=%.1f step_ms=%.1f sample%d_ms=%.1f rtf=%.4f\n",
              audio_s, args.bench_prompt + args.bench_lyric + 2 + dit.model_frames(), encode_ms, prepare_ms, step_ms,
              args.bench_steps, sample_ms, sample_ms / 1000.0 / audio_s);
  std::printf("  bench weights_mib=%.1f workspace_mib=%.1f peak_vram_mib=%.0f\n", dit.weights_bytes() / 1048576.0,
              dit.workspace_bytes() / 1048576.0, vram.peak_mib());
  return latent;
}

void write_wav(const Args& args, const std::vector<float>& latent) {
  check::require(fs::exists(args.decoder), "missing decoder " + args.decoder.string() + " (pass --decoder)");
  ace::Decoder decoder;
  decoder.load(args.decoder);
  const int frames = int(latent.size() / k_latent_dim);
  const std::vector<float> pcm = decoder.decode_pcm(latent.data(), frames);
  ace::write_wav(args.out_wav, pcm, decoder.config().sample_rate);
  std::printf("  wrote %s (%d frames, %.2f s)\n", args.out_wav.string().c_str(), frames,
              double(pcm.size() / 2) / decoder.config().sample_rate);
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("acemusic_dit_parity", [&] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};
    const Args args = parse(argc, argv);
    Vram vram;
    vram.sample();
    vram.baseline = vram.peak;

    ace::Dit dit;
    const auto t0 = std::chrono::steady_clock::now();
    dit.load(args.dit, {.resident_f32 = args.f32_resident});
    const double load_ms = ms_since(t0);
    vram.sample();
    std::printf("  load_ms=%.1f storage=%s weights_mib=%.1f hidden=%d text_hidden=%d sampler steps=%d shift=%g\n",
                load_ms, args.f32_resident ? "f32" : "bf16+widen", dit.weights_bytes() / 1048576.0, dit.hidden(),
                dit.text_hidden(), dit.sampler().num_steps, double(dit.sampler().shift));

    const h3::Safetensors ref(args.ref);
    const Parity parity = check_parity(dit, ref);
    vram.sample();
    std::printf("  parity workspace_mib=%.1f peak_vram_mib=%.0f\n", dit.workspace_bytes() / 1048576.0,
                vram.peak_mib());
    const std::vector<float> latent = args.bench ? bench(dit, args, ref, vram) : parity.latent;
    if (!args.out_wav.empty()) {
      dit.release();
      write_wav(args, latent);
    }
    check::require(parity.ok, "DiT parity below its SNR bars (encode/velocity 55 dB, latent 50 dB, noise 80 dB)");
  });
}
