// SoulX-Singer parity against the FP32 PyTorch reference (CPU, TF32 off) written by tools/dump_soulxsinger_parity.py:
// test_soulxsinger_parity [--rmvpe <models/soulxsinger/rmvpe> --ref <soulxsinger_ref.safetensors>]
//                         [--svc <models/soulxsinger> --svc-ref <svc_ref.safetensors>] [--bench-seconds 30]
//                         [--out-wav converted.wav] [--dtype fp32|bf16 (DiT storage; Vocos is always FP32)]
// rmvpe: mel 60 dB, salience 50 dB (on the reference mel), f0 voicing / cents, each bar isolating its stage.
// svc: every stage of SoulXSingerSVC.infer fed the reference's own input (prompt mel, Whisper features and rows,
// F0 bins, content + F0 features, cond_emb, the conditioned and CFG diff_estimator calls, the 32-step sampler from the
// reference noise, the vocoder on the reference mel) and then infer_segment end to end with the reference F0 and noise.
// Unset flags fall back to $SOULXSINGER_RMVPE_DIR / $SOULXSINGER_REF / $SOULXSINGER_DIR / $SOULXSINGER_SVC_REF; the test
// skips when neither pair is available.
#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "h3/soulxsinger_rmvpe.h"
#include "h3/soulxsinger_svc.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace sx = h3::soulxsinger;

namespace {

constexpr double k_mel_snr_db = 60.0;
constexpr double k_salience_snr_db = 50.0;
constexpr double k_voicing_agreement = 0.99;
constexpr double k_mean_cents = 2.0;

// Prototype SVC bars, FP32 cuBLAS (no TF32) against the CPU reference; to be tightened to measured margins.
constexpr double k_svc_mel_db = 60.0;
constexpr double k_whisper_features_db = 50.0;
constexpr double k_whisper_encoder_db = 50.0;
constexpr double k_content_db = 40.0;
constexpr double k_features_db = 40.0;
constexpr double k_cond_db = 60.0;
constexpr double k_estimate_db = 50.0;
constexpr double k_sample_db = 30.0;
constexpr double k_vocoder_db = 40.0;
constexpr double k_segment_db = 20.0;

// --dtype bf16 stores only the DiT in BF16 (BF16-rounded GEMM activations); Svc::load keeps Vocos FP32 (BF16 Vocos
// measured 12.07 dB standalone on the RTX 3090), so the vocoder keeps its FP32 bar (79.27 dB measured) and the FP32
// front end keeps its bars. BF16 DiT measured 50.28 dB mel sampling; because Vocos predicts instantaneous phase from
// mel, that tiny 50 dB mel perturbation shifts waveform phase slightly (7.70 dB / cos_sim=0.916 measured on RTX 3090).
constexpr double k_bf16_estimate_db = 35.0;
constexpr double k_bf16_sample_db = 35.0;
constexpr double k_bf16_segment_db = 6.0;

struct Args {
  fs::path rmvpe, ref, svc, svc_ref, out_wav;
  double bench_seconds = 0.0;
  sx::Storage storage = sx::Storage::f32;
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
    else if (flag == "--svc") a.svc = next();
    else if (flag == "--svc-ref") a.svc_ref = next();
    else if (flag == "--bench-seconds") a.bench_seconds = std::stod(next());
    else if (flag == "--out-wav") a.out_wav = next();
    else if (flag == "--dtype") {
      const std::string v = next();
      if (!sx::parse_storage(v, a.storage)) throw std::runtime_error("--dtype must be fp32 or bf16, got " + v);
    } else throw std::runtime_error("unknown flag " + flag);
  }
  if (a.rmvpe.empty()) a.rmvpe = h3::os::env_var("SOULXSINGER_RMVPE_DIR");
  if (a.ref.empty()) a.ref = h3::os::env_var("SOULXSINGER_REF");
  if (a.svc.empty()) a.svc = h3::os::env_var("SOULXSINGER_DIR");
  if (a.svc_ref.empty()) a.svc_ref = h3::os::env_var("SOULXSINGER_SVC_REF");
  const bool has_rmvpe = !a.rmvpe.empty() && !a.ref.empty() && fs::exists(a.rmvpe) && fs::exists(a.ref);
  const bool has_svc = !a.svc.empty() && !a.svc_ref.empty() && fs::exists(a.svc) && fs::exists(a.svc_ref);
  if (!has_rmvpe) a.rmvpe.clear();
  if (!has_svc) a.svc.clear();
  if (!has_rmvpe && !has_svc)
    throw check::Skip{"pass --rmvpe/--ref and/or --svc/--svc-ref (or set SOULXSINGER_RMVPE_DIR / SOULXSINGER_REF / "
                      "SOULXSINGER_DIR / SOULXSINGER_SVC_REF) to existing paths"};
  return a;
}

std::vector<float> read(const h3::Safetensors& sf, const std::string& name, std::size_t cols) {
  check::require(sf.has(name), "ref lacks " + name);
  std::vector<float> v = h3::read_as<float>(sf, name);
  check::require(!v.empty() && v.size() % cols == 0, name + ": expected [rows, " + std::to_string(cols) + "]");
  return v;
}

float scalar(const h3::Safetensors& sf, const std::string& name) { return read(sf, name, 1).at(0); }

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
  std::printf("  %-14s SNR=%.2f dB (bar %.0f) max_abs_err=%.3e cos_sim=%.9f %s\n", label.c_str(), snr, bar_db, max_abs,
              cos, ok ? "PASS" : "FAIL");
  return ok;
}

// F0 tracks agree when the voicing decisions match and co-voiced frames are within a few cents on average.
bool compare_f0(const std::string& label, const std::vector<float>& got, const std::vector<float>& ref,
                double agreement_bar, double cents_bar) {
  check::require(got.size() == ref.size(), label + ": frame count differs " + std::to_string(got.size()) + " vs " +
                                               std::to_string(ref.size()));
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
  const bool ok = agreement >= agreement_bar && mean <= cents_bar;
  std::printf("  %-14s voicing_agreement=%.4f (bar %.2f) voiced=%zu mean_cents=%.4f (bar %.1f) max_cents=%.3f %s\n",
              label.c_str(), agreement, agreement_bar, voiced, mean, cents_bar, cents_max, ok ? "PASS" : "FAIL");
  return ok;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void write_wav(const fs::path& path, const std::vector<float>& pcm, int rate) {
  std::ofstream out(path, std::ios::binary);
  check::require(bool(out), "cannot write " + path.string());
  const std::uint32_t data = std::uint32_t(pcm.size() * 4);
  auto u32 = [&](std::uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); };
  auto u16 = [&](std::uint16_t v) { out.write(reinterpret_cast<const char*>(&v), 2); };
  out.write("RIFF", 4);
  u32(36 + data);
  out.write("WAVEfmt ", 8);
  u32(16);
  u16(3);  // IEEE float
  u16(1);
  u32(std::uint32_t(rate));
  u32(std::uint32_t(rate) * 4);
  u16(4);
  u16(32);
  out.write("data", 4);
  u32(data);
  out.write(reinterpret_cast<const char*>(pcm.data()), std::streamsize(data));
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

bool run_rmvpe(const Args& args) {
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
  const float threshold = ref.has("rmvpe.threshold") ? scalar(ref, "rmvpe.threshold") : rmvpe.config().threshold;
  check::require(threshold == rmvpe.config().threshold, "ref threshold differs from rmvpe/config.json");
  std::printf("  samples=%zu frames=%zu\n", audio.size(), f0_ref.size());

  bool ok = true;
  ok &= compare("mel", rmvpe.mel(audio), mel_ref, k_mel_snr_db);
  t0 = std::chrono::steady_clock::now();
  const std::vector<float> hidden = rmvpe.salience(mel_ref);
  std::printf("  salience_ms=%.1f\n", ms_since(t0));
  ok &= compare("salience", hidden, hidden_ref, k_salience_snr_db);
  ok &= compare_f0("f0.decode", sx::decode_f0(hidden_ref, threshold), f0_ref, k_voicing_agreement, k_mean_cents);
  ok &= compare_f0("f0", rmvpe.f0(audio), f0_ref, k_voicing_agreement, k_mean_cents);
  if (args.bench_seconds > 0.0) bench(rmvpe, audio, args.bench_seconds);
  return ok;
}

std::vector<float> head_rows(const std::vector<float>& v, std::size_t width, std::size_t rows) {
  check::require(v.size() >= width * rows, "fewer rows than expected");
  return std::vector<float>(v.begin(), v.begin() + std::ptrdiff_t(width * rows));
}

bool run_svc(const Args& args) {
  sx::Svc svc;
  auto t0 = std::chrono::steady_clock::now();
  svc.load(args.svc, args.storage);
  const bool b16 = args.storage == sx::Storage::bf16;
  const double estimate_db = b16 ? k_bf16_estimate_db : k_estimate_db;
  const double sample_db = b16 ? k_bf16_sample_db : k_sample_db;
  const double segment_db = b16 ? k_bf16_segment_db : k_segment_db;
  check::require(svc.dit().storage() == args.storage, "the DiT takes the requested storage");
  check::require(svc.vocoder().storage() == sx::Storage::f32, "Vocos stays FP32 under every --dtype");
  const sx::SvcConfig& c = svc.config();
  std::printf("  svc dtype=%s load_ms=%.1f weights_mib=%.1f (dit %.1f, vocoder %.1f, whisper %.1f, rmvpe %.1f)\n",
              sx::storage_name(args.storage), ms_since(t0), svc.weights_bytes() / 1048576.0, svc.dit().weights_bytes() / 1048576.0,
              svc.vocoder().weights_bytes() / 1048576.0, svc.whisper().weights_bytes() / 1048576.0,
              svc.rmvpe().weights_bytes() / 1048576.0);

  const h3::Safetensors ref(args.svc_ref);
  const std::size_t mels = std::size_t(c.mels), dim = std::size_t(c.f0_dim);
  const std::size_t hidden = std::size_t(svc.dit().config().hidden);
  const std::size_t wmels = std::size_t(svc.whisper().config().mels), wdim = std::size_t(svc.whisper().config().dim);
  const std::vector<float> prompt = read(ref, "svc.prompt_wav", 1), target = read(ref, "svc.target_wav", 1);
  const std::vector<float> prompt_f0 = read(ref, "svc.prompt_f0", 1), target_f0 = read(ref, "svc.target_f0", 1);
  const std::vector<float> prompt_mel = read(ref, "svc.prompt_mel", mels);
  const std::vector<float> coarse_ref = read(ref, "svc.coarse", 1), features = read(ref, "svc.features", dim);
  const std::vector<float> cond = read(ref, "svc.cond", hidden);
  const std::vector<float> est_x = read(ref, "svc.est.x", mels), est_out = read(ref, "svc.est.out", mels);
  const std::vector<float> est_ux = read(ref, "svc.est_u.x", mels), est_uout = read(ref, "svc.est_u.out", mels);
  const std::vector<float> noise = read(ref, "svc.noise", mels), mel_out = read(ref, "svc.mel_out", mels);
  const std::vector<float> vocoder_out = read(ref, "svc.vocoder_out", 1), audio_ref = read(ref, "svc.audio", 1);
  const float t = scalar(ref, "svc.est.t");
  const int shift = int(scalar(ref, "svc.pitch_shift")), steps = int(scalar(ref, "svc.steps"));
  const float cfg = scalar(ref, "svc.cfg");
  const std::size_t p = prompt_mel.size() / mels, g = target_f0.size();
  std::printf("  prompt_samples=%zu target_samples=%zu prompt_frames=%zu target_frames=%zu shift=%d steps=%d cfg=%g\n",
              prompt.size(), target.size(), p, g, shift, steps, double(cfg));

  bool ok = true;
  ok &= compare("svc.mel", svc.mel(prompt), prompt_mel, k_svc_mel_db);

  const char* names[2] = {"pt", "gt"};
  const std::vector<float>* clips[2] = {&prompt, &target};
  std::vector<float> rows_ref[2];
  for (int i = 0; i < 2; ++i) {
    const std::string k = std::to_string(i), n = names[i];
    const std::vector<float> feats_ref = read(ref, "svc.whisper_input." + k, wmels);
    rows_ref[i] = read(ref, "svc.whisper_out." + k, wdim);
    const std::vector<float> pcm16 = sx::resample(*clips[i], c.sample_rate, svc.whisper().config().sample_rate);
    ok &= compare("wh.feat." + n, svc.whisper().features(pcm16), feats_ref, k_whisper_features_db);
    ok &= compare("wh.enc." + n, head_rows(svc.whisper().encode_features(feats_ref), wdim, rows_ref[i].size() / wdim),
                  rows_ref[i], k_whisper_encoder_db);
    ok &= compare("content." + n, svc.content(*clips[i]), rows_ref[i], k_content_db);
  }

  std::vector<int> coarse = sx::f0_coarse(std::vector<float>(prompt_f0.begin(), prompt_f0.begin() +
                                                             std::ptrdiff_t(std::min(p, prompt_f0.size()))),
                                          c.f0_bins, 0);
  coarse.resize(p, 0);
  const std::vector<int> coarse_gt = sx::f0_coarse(target_f0, c.f0_bins, shift * 5);
  coarse.insert(coarse.end(), coarse_gt.begin(), coarse_gt.end());
  check::require(coarse.size() == coarse_ref.size(), "coarse length differs");
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < coarse.size(); ++i) mismatched += coarse[i] != int(coarse_ref[i]);
  std::printf("  %-14s mismatched=%zu / %zu %s\n", "f0_coarse", mismatched, coarse.size(), mismatched ? "FAIL" : "PASS");
  ok &= mismatched == 0;

  sx::SvcSegment seg;
  seg.prompt_mel = prompt_mel;
  seg.prompt_content = rows_ref[0];
  seg.prompt_f0 = prompt_f0;
  seg.target = target;
  seg.target_f0 = target_f0;
  seg.pitch_shift = shift;
  seg.steps = steps;
  seg.cfg = cfg;
  seg.noise = noise;
  ok &= compare("features", svc.features(seg), features, k_features_db);
  ok &= compare("cond_emb", svc.dit().embed(features), cond, k_cond_db);
  ok &= compare("dit.cond", svc.dit().estimate(est_x, t, cond), est_out, estimate_db);
  ok &= compare("dit.uncond", svc.dit().estimate(est_ux, t, {}), est_uout, estimate_db);
  t0 = std::chrono::steady_clock::now();
  const std::vector<float> sampled = svc.dit().sample(prompt_mel, features, noise, steps, cfg);
  const double sample_ms = ms_since(t0);
  ok &= compare("dit.sample", sampled, mel_out, sample_db);
  ok &= compare("vocoder", svc.vocoder().decode(mel_out), vocoder_out, k_vocoder_db);
  t0 = std::chrono::steady_clock::now();
  const std::vector<float> converted = svc.segment(seg);
  const double segment_ms = ms_since(t0);
  ok &= compare("segment", converted, audio_ref, segment_db);
  const double seconds = double(target.size()) / c.sample_rate;
  std::printf("  timing sample_ms=%.1f segment_ms=%.1f rtf=%.4f dit_workspace_mib=%.1f\n", sample_ms, segment_ms,
              segment_ms / 1000.0 / seconds, svc.dit().workspace_bytes() / 1048576.0);

  // Report only: the native F0 path resamples with torchaudio's kernel where F0Extractor uses librosa (soxr).
  const std::vector<float> native_f0 = svc.f0(prompt);
  const std::size_t frames = std::min(native_f0.size(), prompt_f0.size());
  std::printf("  f0.native frames=%zu ref_frames=%zu (report only)\n", native_f0.size(), prompt_f0.size());
  compare_f0("f0.native.pt", head_rows(native_f0, 1, frames), head_rows(prompt_f0, 1, frames), 0.0, 1e9);
  if (!args.out_wav.empty()) {
    write_wav(args.out_wav, converted, c.sample_rate);
    std::printf("  wrote %s\n", args.out_wav.string().c_str());
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("soulxsinger_parity", [&] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};
    const Args args = parse(argc, argv);
    bool ok = true;
    if (!args.rmvpe.empty()) ok &= run_rmvpe(args);
    if (!args.svc.empty()) ok &= run_svc(args);
    check::require(ok, "SoulX-Singer parity below its bars");
  });
}
