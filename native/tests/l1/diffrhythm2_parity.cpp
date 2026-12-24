// DiffRhythm 2 parity against the FP32 PyTorch reference written by tools/dump_diffrhythm2_parity.py (TF32 off):
// test_diffrhythm2_parity --dit <dr2/dit> --vocoder <dr2/vocoder> --ref <diffrhythm2_ref.safetensors> [--wav-out f.wav]
// DiT section: I64 text_ids [T], max_frames [1], steps [1]; F32 style [512], cfg_strength [1], times [steps],
// noise [N, B, 64] (every block's draw), velocity_b0_cond / _uncond [B, 64] (block 0's first forward at times[0]),
// block0 [B, 64] (block 0 sampled), velocity_b1_cond / _uncond [B, 64] (block 1's first forward after block0 is
// cached; optional), latent [F, 64] (sample_block_cache's output). Vocoder section: voc_chunk_latent [C, 64] ->
// voc_chunk_wav [C * 9600] (one BigVGAN forward), voc_latent [F, 64] -> voc_wav [F * 9600] (decode_audio).
// Each stage runs on reference inputs so each bar isolates it. Without flags it reads $DIFFRHYTHM2_DIT_DIR,
// $DIFFRHYTHM2_VOCODER_DIR and $DIFFRHYTHM2_REF and skips when the ref or both models are missing.
#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "h3/diffrhythm2_dit.h"
#include "h3/diffrhythm2_vocoder.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace dr2 = h3::diffrhythm2;

namespace {

constexpr double k_grid_snr_db = 120.0;
constexpr double k_velocity_snr_db = 55.0;
constexpr double k_latent_snr_db = 50.0;
constexpr double k_wav_snr_db = 55.0;
constexpr double k_wav_max_abs = 1e-3;

struct Args {
  fs::path dit, vocoder, ref, wav_out;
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
    else if (flag == "--vocoder") a.vocoder = next();
    else if (flag == "--ref") a.ref = next();
    else if (flag == "--wav-out") a.wav_out = next();
    else throw std::runtime_error("unknown flag " + flag);
  }
  if (a.dit.empty()) a.dit = h3::os::env_var("DIFFRHYTHM2_DIT_DIR");
  if (a.vocoder.empty()) a.vocoder = h3::os::env_var("DIFFRHYTHM2_VOCODER_DIR");
  if (a.ref.empty()) a.ref = h3::os::env_var("DIFFRHYTHM2_REF");
  if (a.ref.empty()) throw check::Skip{"pass --ref (or set DIFFRHYTHM2_REF)"};
  if (!fs::exists(a.ref)) throw check::Skip{"missing " + a.ref.string()};
  if (!a.dit.empty() && !fs::exists(a.dit)) throw check::Skip{"missing " + a.dit.string()};
  if (!a.vocoder.empty() && !fs::exists(a.vocoder)) throw check::Skip{"missing " + a.vocoder.string()};
  if (a.dit.empty() && a.vocoder.empty()) throw check::Skip{"pass --dit and/or --vocoder"};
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

std::vector<float> read_floats(const h3::Safetensors& sf, const std::string& name, std::size_t count) {
  check::require(sf.has(name), "ref lacks " + name);
  std::vector<float> v = h3::read_as<float>(sf, name);
  check::require(v.size() == count, name + ": expected " + std::to_string(count) + " floats, got " +
                                        std::to_string(v.size()));
  return v;
}

std::vector<float> read_all(const h3::Safetensors& sf, const std::string& name) {
  check::require(sf.has(name), "ref lacks " + name);
  return h3::read_as<float>(sf, name);
}

bool compare(const std::string& label, const std::vector<float>& got, const std::vector<float>& ref, double bar_db,
             double max_abs_bar = 0.0) {
  check::require(got.size() == ref.size(), label + ": got " + std::to_string(got.size()) + " values, ref " +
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
  const double snr = noise > 0.0 ? 10.0 * std::log10(std::max(signal, 1e-30) / noise) : 999.0;
  const double cos = dot / (std::sqrt(std::max(signal, 1e-30)) * std::sqrt(std::max(gg, 1e-30)));
  const bool ok = finite && snr >= bar_db && (max_abs_bar <= 0.0 || max_abs < max_abs_bar);
  std::printf("  %-18s SNR=%.2f dB (bar %.0f) max_abs_err=%.3e cos_sim=%.9f %s\n", label.c_str(), snr, bar_db, max_abs,
              cos, ok ? "PASS" : "FAIL");
  return ok;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<float> slice(const std::vector<float>& v, std::size_t at, std::size_t count) {
  check::require(at + count <= v.size(), "slice outside the reference tensor");
  return std::vector<float>(v.begin() + std::ptrdiff_t(at), v.begin() + std::ptrdiff_t(at + count));
}

struct DitResult {
  bool ok = true;
  std::vector<float> latent;
};

DitResult check_dit(const fs::path& dir, const h3::Safetensors& ref) {
  DitResult res;
  dr2::Dit dit;
  auto t0 = std::chrono::steady_clock::now();
  dit.load(dir);
  const dr2::DitConfig& c = dit.config();
  std::printf("  dit load_ms=%.1f weights_mib=%.1f dim=%d depth=%d block=%d\n", ms_since(t0),
              dit.weights_bytes() / 1048576.0, c.dim, c.depth, c.block_size);

  std::vector<std::int32_t> text;
  for (const std::int64_t id : read_ints(ref, "text_ids")) text.push_back(std::int32_t(id));
  const std::vector<float> style = read_floats(ref, "style", std::size_t(c.cond_dim));
  const int max_frames = int(read_ints(ref, "max_frames").at(0));
  const int steps = int(read_ints(ref, "steps").at(0));
  const float cfg = read_all(ref, "cfg_strength").at(0);
  const std::size_t be = std::size_t(c.block_size) * c.mel_dim;
  const std::vector<float> noise = read_all(ref, "noise");
  check::require(!noise.empty() && noise.size() % be == 0, "noise must hold whole blocks");
  std::printf("  text=%zu max_frames=%d steps=%d cfg=%g noise_blocks=%zu\n", text.size(), max_frames, steps,
              double(cfg), noise.size() / be);

  res.ok &= compare("time_grid", dr2::time_grid(steps), read_floats(ref, "times", std::size_t(steps)), k_grid_snr_db);
  dr2::Song song;
  song.text = text;
  song.style = style;
  song.max_frames = max_frames;
  t0 = std::chrono::steady_clock::now();
  dit.prepare(song);
  std::printf("  prepare_ms=%.1f workspace_mib=%.1f\n", ms_since(t0), dit.workspace_bytes() / 1048576.0);
  const float t_first = read_all(ref, "times").at(0);
  const std::vector<float> x0 = slice(noise, 0, be);
  res.ok &= compare("velocity_b0_cond", dit.velocity(x0, t_first, dr2::Branch::cond),
                    read_floats(ref, "velocity_b0_cond", be), k_velocity_snr_db);
  res.ok &= compare("velocity_b0_uncond", dit.velocity(x0, t_first, dr2::Branch::uncond),
                    read_floats(ref, "velocity_b0_uncond", be), k_velocity_snr_db);
  if (ref.has("velocity_b1_cond") && noise.size() >= 2 * be) {
    dit.commit(read_floats(ref, "block0", be));
    const std::vector<float> x1 = slice(noise, be, be);
    res.ok &= compare("velocity_b1_cond", dit.velocity(x1, t_first, dr2::Branch::cond),
                      read_floats(ref, "velocity_b1_cond", be), k_velocity_snr_db);
    res.ok &= compare("velocity_b1_uncond", dit.velocity(x1, t_first, dr2::Branch::uncond),
                      read_floats(ref, "velocity_b1_uncond", be), k_velocity_snr_db);
  }

  dit.prepare(song);
  dr2::Sampling sampling;
  sampling.steps = steps;
  sampling.cfg_strength = cfg;
  sampling.noise = noise;
  t0 = std::chrono::steady_clock::now();
  res.latent = dit.sample(sampling);
  const double sample_ms = ms_since(t0);
  const std::vector<float> latent = read_all(ref, "latent");
  std::printf("  sample frames=%zu (ref %zu) sample_ms=%.1f\n", res.latent.size() / c.mel_dim,
              latent.size() / c.mel_dim, sample_ms);
  res.ok &= compare("latent", res.latent, latent, k_latent_snr_db);
  return res;
}

bool check_vocoder(dr2::Vocoder& voc, const h3::Safetensors& ref) {
  const int in = voc.config().in_channels;
  const std::size_t spl = std::size_t(voc.config().samples_per_latent());
  bool ok = true;
  const std::vector<float> chunk = read_all(ref, "voc_chunk_latent");
  check::require(chunk.size() % std::size_t(in) == 0, "voc_chunk_latent must be [frames, in_channels]");
  const int chunk_frames = int(chunk.size() / std::size_t(in));
  auto t0 = std::chrono::steady_clock::now();
  const std::vector<float> one = voc.forward(chunk.data(), chunk_frames);
  std::printf("  vocoder forward frames=%d ms=%.1f\n", chunk_frames, ms_since(t0));
  ok &= compare("voc_chunk_wav", one, read_floats(ref, "voc_chunk_wav", std::size_t(chunk_frames) * spl),
                k_wav_snr_db, k_wav_max_abs);

  const std::vector<float> latent = read_all(ref, "voc_latent");
  check::require(latent.size() % std::size_t(in) == 0, "voc_latent must be [frames, in_channels]");
  const int frames = int(latent.size() / std::size_t(in));
  t0 = std::chrono::steady_clock::now();
  const std::vector<float> wav = voc.decode(latent.data(), frames);
  const double ms = ms_since(t0);
  const double audio_s = double(wav.size()) / voc.config().sample_rate;
  std::printf("  vocoder decode frames=%d audio_s=%.2f ms=%.1f rtf=%.4f\n", frames, audio_s, ms, ms / 1000.0 / audio_s);
  ok &= compare("voc_wav", wav, read_floats(ref, "voc_wav", std::size_t(frames) * spl), k_wav_snr_db, k_wav_max_abs);
  return ok;
}

void write_song(dr2::Vocoder& voc, const std::vector<float>& latent, const fs::path& out) {
  const int frames = int(latent.size() / std::size_t(voc.config().in_channels));
  check::require(frames >= voc.config().chunk_frames, "the sampled latent is shorter than one vocoder chunk");
  const std::vector<float> mono = voc.decode(latent.data(), frames);
  dr2::write_audio(out, dr2::fake_stereo(mono, voc.config().sample_rate), 2, voc.config().sample_rate);
  std::printf("  wrote %s (%d frames, %.2f s)\n", out.string().c_str(), frames,
              double(mono.size()) / voc.config().sample_rate);
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("diffrhythm2_parity", [&] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};
    const Args args = parse(argc, argv);
    const h3::Safetensors ref(args.ref);
    bool ok = true, ran = false;
    DitResult dit;
    if (!args.dit.empty() && ref.has("text_ids")) {
      dit = check_dit(args.dit, ref);
      ok &= dit.ok;
      ran = true;
    }
    if (!args.vocoder.empty() && (ref.has("voc_latent") || !args.wav_out.empty())) {
      dr2::Vocoder voc;
      const auto t0 = std::chrono::steady_clock::now();
      voc.load(args.vocoder);
      std::printf("  vocoder load_ms=%.1f weights_mib=%.1f workspace_mib=%.1f\n", ms_since(t0),
                  voc.weights_bytes() / 1048576.0, voc.workspace_bytes() / 1048576.0);
      if (ref.has("voc_latent")) {
        ok &= check_vocoder(voc, ref);
        ran = true;
      }
      if (!args.wav_out.empty() && !dit.latent.empty()) write_song(voc, dit.latent, args.wav_out);
    }
    if (!ran) throw check::Skip{"the ref holds no section for the models given"};
    check::require(ok, "DiffRhythm 2 parity below its bars (velocity 55 dB, latent 50 dB, wav 55 dB / 1e-3)");
  });
}
