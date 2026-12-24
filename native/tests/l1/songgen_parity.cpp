// SongGeneration (LeVo) parity against the FP32 Python reference fixtures of tools/dump_songgen_parity.py:
//   test_songgen_parity [--lm <root/lm> --lm-ref songgen_lm_ref.safetensors]
//                       [--vae <root/vae> --vae-ref songgen_vae_ref.safetensors]
//                       [--flow-root <root> --rvq-ref songgen_rvq_ref.safetensors --flow-ref songgen_flow_ref.safetensors]
//                       [--root <root> --conditions songgen_conditions.safetensors --seconds 10
//                        --tokens-out tokens.safetensors --audio-out audio.safetensors --tokens-only]
//                       [--dtype f32|bf16|f16]   (LM layers + flow estimator storage; f32 default = the bars below)
// LM: call 0 (the reference's primary + track condition rows and the first column) and each recorded decode call
// (codes embedded here) must match the reference's logits on every codebook (>= 55 dB, top-1 equal), and the
// bridge-derived secondary inputs the reference's transformer2 inputs (>= 55 dB). A multi-row step must match the
// one-row decode (>= 55 dB). VAE: Stable Audio decode of the reference latents (>= 55 dB). RVQ: from_codes features
// per group (>= 60 dB). Flow1dVAESeparate: one estimator call on the reference inputs (>= 55 dB), the first call's
// assembled inputs (>= 60 dB), inference_codes latents without / with 250 in-context frames under the reference noise
// (>= 50 dB), and with --vae a full code2sound decode (chunked VAE + crossfade) against the reference audio (>= 40 dB).
// Sections run when their flags are given; without any (or $SONGGEN_ROOT / $SONGGEN_REF unset) the test skips.
#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "h3/songgen_e2e.h"
#include "h3/songgen_flow_vae.h"
#include "h3/songgen_lm.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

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
namespace lm = h3::songgen::lm;
namespace fv = h3::songgen::flow_vae;

namespace {

constexpr double k_logits_db = 55.0;
constexpr double k_rows_db = 55.0;
constexpr double k_audio_db = 55.0;
constexpr double k_features_db = 60.0;
constexpr double k_velocity_db = 55.0;
constexpr double k_latents_db = 50.0;  // 10 Euler steps of a 16-layer estimator: FP32 reassociation compounds
constexpr double k_song_db = 40.0;     // windows x (10 steps + chunked VAE decode)

// The bars that depend on the weight storage. FP32 is the parity tier; bf16 / f16 round the LM layers' and the flow
// estimator's matrices (FP32 math), so their bars measure the rounding and top-1 agreement is reported, not required.
struct Bars {
  double logits = k_logits_db, rows = k_rows_db, velocity = k_velocity_db, latents = k_latents_db, song = k_song_db;
  bool require_top1 = true;
};
Bars bars;

Bars bars_for(h3::songgen::Storage storage) {
  Bars b;
  if (storage == h3::songgen::Storage::f32) return b;
  b.logits = 30.0;
  b.rows = 30.0;
  b.velocity = 35.0;
  b.latents = 25.0;
  b.song = 20.0;
  b.require_top1 = false;
  return b;
}

struct Args {
  fs::path lm, lm_ref, vae, vae_ref, flow_root, rvq_ref, flow_ref, root, conditions, tokens_out, audio_out;
  double seconds = 10.0;
  std::uint64_t seed = 1234;
  bool tokens_only = false;
  h3::songgen::Storage storage = h3::songgen::Storage::f32;  // --dtype: the LM layers and the flow estimator
};

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(flag + " needs a value");
      return argv[++i];
    };
    if (flag == "--lm") a.lm = next();
    else if (flag == "--lm-ref") a.lm_ref = next();
    else if (flag == "--vae") a.vae = next();
    else if (flag == "--vae-ref") a.vae_ref = next();
    else if (flag == "--flow-root") a.flow_root = next();
    else if (flag == "--rvq-ref") a.rvq_ref = next();
    else if (flag == "--flow-ref") a.flow_ref = next();
    else if (flag == "--root") a.root = next();
    else if (flag == "--conditions") a.conditions = next();
    else if (flag == "--tokens-out") a.tokens_out = next();
    else if (flag == "--audio-out") a.audio_out = next();
    else if (flag == "--tokens-only") a.tokens_only = true;
    else if (flag == "--seconds") a.seconds = std::stod(next());
    else if (flag == "--seed") a.seed = std::stoull(next());
    else if (flag == "--dtype") a.storage = h3::songgen::parse_storage(next());
    else throw std::runtime_error("unknown flag " + flag);
  }
  const std::string root = h3::os::env_var("SONGGEN_ROOT"), ref = h3::os::env_var("SONGGEN_REF");
  if (!root.empty() && !ref.empty() && a.lm.empty() && a.vae.empty() && a.flow_root.empty()) {
    a.lm = fs::path(root) / "lm";
    a.lm_ref = fs::path(ref) / "songgen_lm_ref.safetensors";
    a.vae = fs::path(root) / "vae";
    a.vae_ref = fs::path(ref) / "songgen_vae_ref.safetensors";
    a.flow_root = root;
    a.rvq_ref = fs::path(ref) / "songgen_rvq_ref.safetensors";
    a.flow_ref = fs::path(ref) / "songgen_flow_ref.safetensors";
  }
  return a;
}

bool ready(const fs::path& model, const fs::path& ref) {
  return !model.empty() && !ref.empty() && fs::exists(model) && fs::exists(ref);
}

struct Bar {
  double snr = 0.0;
  bool ok = false;
};

Bar compare(const std::string& label, const float* got, const float* ref, std::size_t n, double bar_db) {
  double signal = 0.0, noise = 0.0, max_abs = 0.0;
  bool finite = true;
  for (std::size_t i = 0; i < n; ++i) {
    const double r = ref[i], g = got[i], e = g - r;
    finite = finite && std::isfinite(g);
    if (!std::isfinite(r)) continue;
    signal += r * r;
    noise += e * e;
    max_abs = std::max(max_abs, std::abs(e));
  }
  Bar b;
  b.snr = noise > 0.0 ? 10.0 * std::log10(signal / noise) : 999.0;
  b.ok = finite && b.snr >= bar_db;
  std::printf("  %-34s SNR=%7.2f dB (bar %.0f) max_abs_err=%.3e %s\n", label.c_str(), b.snr, bar_db, max_abs,
              b.ok ? "PASS" : "FAIL");
  return b;
}

std::vector<std::int64_t> shape_of(const h3::Safetensors& sf, const std::string& name) {
  check::require(sf.has(name), "ref lacks " + name);
  return sf.at(name).shape;
}

std::vector<std::int32_t> read_i32(const h3::Safetensors& sf, const std::string& name) {
  const h3::TensorView& v = sf.at(name);
  std::size_t n = 1;
  for (auto d : v.shape) n *= std::size_t(d);
  std::vector<std::int32_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (v.dtype == h3::Dtype::i32) {
      std::memcpy(&out[i], v.data + 4 * i, 4);
    } else {
      check::require(v.dtype == h3::Dtype::i64, name + " must be I32 or I64");
      std::int64_t x = 0;
      std::memcpy(&x, v.data + 8 * i, 8);
      out[i] = std::int32_t(x);
    }
  }
  return out;
}

// Rows [b, r0, r0 + rows) of a [B, R, D] tensor.
std::vector<float> batch_rows(const std::vector<float>& all, const std::vector<std::int64_t>& shape, int b, int r0,
                              int rows) {
  const std::size_t r = std::size_t(shape[1]), d = std::size_t(shape[2]);
  const auto first = all.begin() + std::ptrdiff_t((std::size_t(b) * r + std::size_t(r0)) * d);
  return std::vector<float>(first, first + std::ptrdiff_t(std::size_t(rows) * d));
}

// The reference's [B, K, L, V] logits of batch b, last `keep` rows, transposed to our [keep, K, V].
std::vector<float> ref_logits(const h3::Safetensors& sf, const std::string& name, int b, int keep, int depth, int v) {
  const std::vector<std::int64_t> s = shape_of(sf, name);
  check::require(s.size() == 4 && s[1] == depth && s[3] == v && s[2] >= keep, name + ": expected [B, K, >=keep, V]");
  const std::vector<float> all = h3::read_as<float>(sf, name);
  const std::size_t l = std::size_t(s[2]);
  std::vector<float> out(std::size_t(keep) * depth * v);
  for (int r = 0; r < keep; ++r)
    for (int k = 0; k < depth; ++k) {
      const float* src = all.data() + ((std::size_t(b) * depth + k) * l + (l - keep + r)) * v;
      std::copy(src, src + v, out.begin() + std::ptrdiff_t((std::size_t(r) * depth + k) * v));
    }
  return out;
}

bool top1(const std::string& label, const std::vector<float>& got, const std::vector<float>& ref, int v) {
  int agree = 0, rows = int(got.size() / std::size_t(v));
  for (int r = 0; r < rows; ++r) {
    const float* g = got.data() + std::size_t(r) * v;
    const float* f = ref.data() + std::size_t(r) * v;
    agree += (std::max_element(g, g + v) - g) == (std::max_element(f, f + v) - f);
  }
  const bool ok = agree == rows || !bars.require_top1;
  std::printf("  %-34s top1 %d / %d %s\n", label.c_str(), agree, rows,
              agree == rows ? "PASS" : (ok ? "INFO (16-bit storage)" : "FAIL"));
  return ok;
}

bool check_slot(lm::Model& model, const h3::Safetensors& ref, int b, int calls) {
  const lm::Config& cfg = model.config();
  const int depth = cfg.code_depth, v = cfg.vocab_out, d = cfg.dim;
  bool ok = true;
  model.reset(b);
  model.taps().enabled = true;
  const std::vector<std::int64_t> s0 = shape_of(ref, "call0.primary_in");
  check::require(s0.size() == 3 && s0[2] == d, "call0.primary_in: expected [B, R, dim]");
  const int r0 = int(s0[1]);
  const int keep0 = std::min<int>(int(shape_of(ref, "call0.logits")[2]), r0);
  const std::vector<float> p0 = batch_rows(h3::read_as<float>(ref, "call0.primary_in"), s0, b, 0, r0);
  const std::vector<std::int64_t> st = shape_of(ref, "call0.track_in");  // re-run the dumper if absent (R2)
  check::require(st == s0, "call0.track_in: expected the shape of call0.primary_in");
  const std::vector<float> t0 = batch_rows(h3::read_as<float>(ref, "call0.track_in"), st, b, 0, r0);
  const std::string tag = "[b" + std::to_string(b) + "] ";
  std::vector<float> logits = model.append(b, p0, t0, keep0);
  if (ref.has("call0.secondary_in")) {
    const std::vector<float> s_ref =
        batch_rows(h3::read_as<float>(ref, "call0.secondary_in"), shape_of(ref, "call0.secondary_in"), b, 0, r0);
    ok &= compare(tag + "call0 secondary_in (bridge)", model.taps().secondary_in.data(), s_ref.data(), s_ref.size(),
                  bars.rows).ok;
  }
  std::vector<float> want = ref_logits(ref, "call0.logits", b, keep0, depth, v);
  ok &= compare(tag + "call0 logits", logits.data(), want.data(), want.size(), bars.logits).ok;
  ok &= top1(tag + "call0 logits", logits, want, v);

  std::vector<std::int32_t> columns;
  std::vector<float> stepped;
  for (int i = 1; i < calls; ++i) {
    const std::string c = "call" + std::to_string(i);
    const std::vector<std::int64_t> ss = shape_of(ref, c + ".sequence");
    const std::vector<std::int32_t> seq = read_i32(ref, c + ".sequence");
    std::vector<std::int32_t> col(static_cast<std::size_t>(depth));
    for (int k = 0; k < depth; ++k)
      col[std::size_t(k)] = seq[(std::size_t(b) * depth + k) * std::size_t(ss[2]) + std::size_t(ss[2] - 1)];
    columns.insert(columns.end(), col.begin(), col.end());
    logits = model.step(b, col, 1);
    stepped.insert(stepped.end(), logits.begin(), logits.end());
    const std::vector<std::int64_t> sp = shape_of(ref, c + ".primary_in");
    const std::vector<float> p_ref = batch_rows(h3::read_as<float>(ref, c + ".primary_in"), sp, b, int(sp[1]) - 1, 1);
    ok &= compare(tag + c + " primary_in (embed)", model.taps().primary_in.data(), p_ref.data(), p_ref.size(),
                  bars.rows).ok;
    if (ref.has(c + ".track_in")) {
      const std::vector<std::int64_t> sk = shape_of(ref, c + ".track_in");
      const std::vector<float> k_ref = batch_rows(h3::read_as<float>(ref, c + ".track_in"), sk, b, int(sk[1]) - 1, 1);
      ok &= compare(tag + c + " track_in (embed)", model.taps().track_in.data(), k_ref.data(), k_ref.size(),
                    bars.rows).ok;
    }
    if (ref.has(c + ".secondary_in")) {
      const std::vector<std::int64_t> sq = shape_of(ref, c + ".secondary_in");
      const std::vector<float> s_ref = batch_rows(h3::read_as<float>(ref, c + ".secondary_in"), sq, b, int(sq[1]) - 1, 1);
      ok &= compare(tag + c + " secondary_in (bridge)", model.taps().secondary_in.data(), s_ref.data(), s_ref.size(),
                    bars.rows).ok;
    }
    want = ref_logits(ref, c + ".logits", b, 1, depth, v);
    ok &= compare(tag + c + " logits", logits.data(), want.data(), want.size(), bars.logits).ok;
    ok &= top1(tag + c + " logits", logits, want, v);
  }
  model.taps().enabled = false;
  if (calls > 2) {  // the same columns as one multi-row step over the same prefix
    model.reset(b);
    model.append(b, p0, t0, 0);
    const int n = calls - 1;
    const std::vector<float> multi = model.step(b, columns, n);
    ok &= compare(tag + "multi-row step vs decode", multi.data(), stepped.data(), stepped.size(), k_logits_db).ok;
  }
  return ok;
}

bool run_lm(const Args& a) {
  std::printf("LM parity: %s vs %s\n", a.lm.string().c_str(), a.lm_ref.string().c_str());
  lm::Model model;
  const auto t0 = std::chrono::steady_clock::now();
  lm::Options options;
  options.storage = a.storage;
  model.load(a.lm, options);
  const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const lm::Config& cfg = model.config();
  std::printf("  load_ms=%.0f storage=%s weights_mib=%.0f workspace_mib=%.0f dim=%d heads=%d K=%d vocab_in=%d "
              "vocab_out=%d\n",
              load_ms, h3::songgen::storage_name(model.storage()), model.weights_bytes() / 1048576.0,
              model.workspace_bytes() / 1048576.0, cfg.dim, cfg.heads, cfg.code_depth, cfg.vocab_in, cfg.vocab_out);
  const h3::Safetensors ref(a.lm_ref);
  int calls = 0;
  while (ref.has("call" + std::to_string(calls) + ".logits")) ++calls;
  check::require(calls > 0, "lm ref has no call0.logits");
  const int batches = int(shape_of(ref, "call0.primary_in")[0]);
  bool ok = true;
  for (int b = 0; b < std::min(batches, lm::k_slots); ++b) ok &= check_slot(model, ref, b, calls);
  return ok;
}

bool run_vae(const Args& a) {
  std::printf("VAE parity: %s vs %s\n", a.vae.string().c_str(), a.vae_ref.string().c_str());
  fv::Vae vae;
  vae.load(a.vae);
  const h3::Safetensors ref(a.vae_ref);
  const std::vector<std::int64_t> ls = shape_of(ref, "latents");
  check::require(ls.size() == 2 && ls[0] == vae.latent_channels(), "latents: expected [latent_channels, T]");
  const std::vector<float> latents = h3::read_as<float>(ref, "latents");
  const std::vector<float> want = h3::read_as<float>(ref, "audio");
  int samples = 0;
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<float> audio = vae.decode(latents, int(ls[1]), &samples);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("  frames=%lld samples=%d decode_ms=%.1f\n", static_cast<long long>(ls[1]), samples, ms);
  check::require(audio.size() == want.size(), "decoded audio length differs from the reference");
  return compare("vae decode", audio.data(), want.data(), want.size(), k_audio_db).ok;
}

bool run_rvq(const Args& a) {
  std::printf("RVQ parity: %s vs %s\n", a.flow_root.string().c_str(), a.rvq_ref.string().c_str());
  const h3::Safetensors ref(a.rvq_ref);
  check::require(ref.metadata().count("meta") > 0, "rvq ref lacks its meta");
  const nlohmann::json meta = nlohmann::json::parse(ref.metadata().at("meta"));
  bool ok = true;
  for (const auto& g : meta.at("groups")) {
    const std::string folder = g.at("folder").get<std::string>() == "model_1rvq" ? "flow_1rvq" : "flow_septoken";
    fv::Flow flow;
    flow.load(a.flow_root / folder);
    const std::string prefix = g.at("prefix").get<std::string>();
    int index = -1;
    for (std::size_t i = 0; i < flow.config().rvq.size(); ++i)
      if (flow.config().rvq[i].prefix == prefix) index = int(i);
    check::require(index >= 0, folder + " has no RVQ group " + prefix);
    const std::string key = "rvq" + std::to_string(g.at("group").get<int>());
    const std::vector<std::int64_t> cs = shape_of(ref, key + ".codes");
    const std::vector<float> got = flow.features(index, read_i32(ref, key + ".codes"), int(cs[1]));
    const std::vector<float> want = h3::read_as<float>(ref, key + ".features");
    check::require(got.size() == want.size(), key + ": feature size differs");
    ok &= compare(folder + ":" + prefix, got.data(), want.data(), want.size(), k_features_db).ok;
  }
  return ok;
}

std::vector<float> slice(const std::vector<float>& all, std::size_t first, std::size_t n) {
  check::require(first + n <= all.size(), "fixture slice out of range");
  return std::vector<float>(all.begin() + std::ptrdiff_t(first), all.begin() + std::ptrdiff_t(first + n));
}

bool run_flow(const Args& a) {
  std::printf("Flow1dVAE parity: %s vs %s\n", (a.flow_root / "flow_septoken").string().c_str(),
              a.flow_ref.string().c_str());
  fv::Flow flow;
  flow.load(a.flow_root / "flow_septoken", a.storage);
  const fv::FlowConfig& cfg = flow.config();
  check::require(cfg.has_estimator, "flow_septoken has no estimator: re-run tools/convert_songgen_weights.py");
  const int l = cfg.latent_dim;
  std::printf("  storage=%s weights_mib=%.0f normfeat_counts=%.0f steps=%d guidance=%.2f\n",
              h3::songgen::storage_name(flow.storage()), flow.weights_bytes() / 1048576.0, cfg.normfeat_counts,
              cfg.steps, cfg.guidance);
  const h3::Safetensors ref(a.flow_ref);
  const std::vector<std::int64_t> ns = shape_of(ref, "flow.noise");
  check::require(ns.size() == 2 && ns[1] == l, "flow.noise: expected [T, latent_dim]");
  const int frames = int(ns[0]);
  const std::vector<std::int32_t> cv = read_i32(ref, "flow.codes_vocal"), cb = read_i32(ref, "flow.codes_bgm");
  check::require(int(cv.size()) == frames && int(cb.size()) == frames, "flow codes must have T frames");
  bool ok = true;

  // One estimator call on the reference's own inputs isolates the GPT2 + adaLN stack.
  const std::vector<std::int64_t> is = shape_of(ref, "flow.est_in");
  check::require(is.size() == 2 && is[0] == 2 * frames, "flow.est_in: expected [2T, width]");
  const std::vector<float> est_in = h3::read_as<float>(ref, "flow.est_in");
  const std::vector<float> est_v = h3::read_as<float>(ref, "flow.est_v");
  const float t0 = h3::read_as<float>(ref, "flow.est_t").at(0);
  auto start = std::chrono::steady_clock::now();
  const std::vector<float> v = flow.velocity(est_in, 2, frames, t0);
  const double v_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  std::printf("  frames=%d width=%lld t=%.4f velocity_ms=%.1f\n", frames, static_cast<long long>(is[1]), t0, v_ms);
  check::require(v.size() == est_v.size(), "velocity size differs from flow.est_v");
  ok &= compare("estimator velocity (ref inputs)", v.data(), est_v.data(), v.size(), bars.velocity).ok;

  // inference_codes without in-context frames: input assembly (RVQ, normfeat, mask_emb) and the CFG Euler ODE.
  const std::vector<float> noise = h3::read_as<float>(ref, "flow.noise");
  flow.taps().enabled = true;
  start = std::chrono::steady_clock::now();
  const std::vector<float> lat = flow.window(cv, cb, frames, {}, 0, noise);
  const double w_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  flow.taps().enabled = false;
  std::printf("  window_ms=%.1f (%d steps, CFG batch 2)\n", w_ms, cfg.steps);
  check::require(flow.taps().input.size() == est_in.size(), "window input tap size differs from flow.est_in");
  ok &= compare("window step-0 inputs", flow.taps().input.data(), est_in.data(), est_in.size(), k_features_db).ok;
  ok &= compare("window step-0 velocity", flow.taps().velocity.data(), est_v.data(), est_v.size(), bars.velocity).ok;
  const std::vector<float> want = h3::read_as<float>(ref, "flow.latents");
  check::require(lat.size() == want.size(), "latents size differs from flow.latents");
  ok &= compare("inference_codes latents", lat.data(), want.data(), want.size(), bars.latents).ok;

  if (ref.has("flow.latents2")) {  // the next-window case: 250 in-context frames pinned and mixed into x
    const std::vector<std::int64_t> cs = shape_of(ref, "flow.incontext");
    check::require(cs.size() == 2 && cs[0] == l, "flow.incontext: expected [latent_dim, frames]");
    const std::vector<float> lat2 = flow.window(cv, cb, frames, h3::read_as<float>(ref, "flow.incontext"), int(cs[1]),
                                                h3::read_as<float>(ref, "flow.noise2"));
    const std::vector<float> want2 = h3::read_as<float>(ref, "flow.latents2");
    check::require(lat2.size() == want2.size(), "latents2 size differs from flow.latents2");
    ok &= compare("inference_codes latents (in-context)", lat2.data(), want2.data(), want2.size(), bars.latents).ok;
  }

  if (ref.has("audio.wav") && ready(a.vae, a.flow_ref)) {  // Tango.code2sound end to end under the reference noise
    fv::Vae vae;
    vae.load(a.vae);
    const std::vector<std::int32_t> av = read_i32(ref, "audio.codes_vocal"), ab = read_i32(ref, "audio.codes_bgm");
    const std::vector<std::int64_t> ws = shape_of(ref, "audio.noise");
    check::require(ws.size() == 3 && ws[1] == cfg.window && ws[2] == l, "audio.noise: expected [W, window, latent]");
    const std::vector<float> all = h3::read_as<float>(ref, "audio.noise");
    fv::DecodeOptions opt;
    const std::size_t per = std::size_t(cfg.window) * std::size_t(l);
    for (std::int64_t w = 0; w < ws[0]; ++w) opt.noise.push_back(slice(all, std::size_t(w) * per, per));
    const fv::DecodeResult res = fv::decode_tracks(flow, vae, av, ab, int(av.size()), opt);
    std::printf("  code2sound: frames=%zu windows=%d samples=%d flow_ms=%.0f vae_ms=%.0f\n", av.size(), res.windows,
                res.samples, res.flow_ms, res.vae_ms);
    check::require(res.windows == int(ws[0]), "decode_tracks ran a different window count than the reference");
    const std::vector<float> wav = h3::read_as<float>(ref, "audio.wav");
    check::require(res.audio.size() == wav.size(), "decoded song length differs from audio.wav");
    ok &= compare("code2sound audio", res.audio.data(), wav.data(), wav.size(), bars.song).ok;
  }
  return ok;
}

void write_audio(const fs::path& file, const std::vector<float>& planar, int samples) {
  const std::vector<std::pair<std::string, h3::TensorView>> tensors = {
      {"audio", h3::TensorView{h3::Dtype::f32, {std::int64_t(planar.size() / std::size_t(samples)), samples},
                               reinterpret_cast<const std::byte*>(planar.data()), planar.size() * sizeof(float)}}};
  h3::write_safetensors(file, tensors);
}

void run_e2e(const Args& a) {
  h3::songgen::Pipeline pipeline;
  h3::songgen::PipelineOptions options;
  options.load_vae = !a.tokens_only;
  options.load_flow = !a.tokens_only;
  options.lm.storage = a.storage;
  options.flow_storage = a.storage;
  pipeline.load(a.root, options);
  h3::songgen::SongRequest req;
  req.conditions = a.conditions;
  req.duration_seconds = a.seconds;
  req.seed = a.seed;
  req.decode_audio = !a.tokens_only;
  req.decode.seed = a.seed;
  const auto t0 = std::chrono::steady_clock::now();
  const h3::songgen::SongResult res = pipeline.generate(req);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("E2E: frames=%d finish=%s steps=%d prefill_ms=%.0f decode_ms=%.0f (%.2f ms/step) total_ms=%.0f stage=%s\n",
              res.tokens.frames, res.tokens.finish.c_str(), res.tokens.steps, res.tokens.prefill_ms,
              res.tokens.decode_ms, res.tokens.decode_ms / std::max(1, res.tokens.steps), ms, res.stage_reached.c_str());
  if (res.samples > 0)
    std::printf("  audio: samples=%d (%.2f s at %d Hz) flow_ms=%.0f vae_ms=%.0f\n", res.samples,
                double(res.samples) / res.sample_rate, res.sample_rate, res.flow_ms, res.vae_ms);
  if (!a.tokens_out.empty())
    h3::songgen::write_tokens(a.tokens_out, res.tokens, pipeline.lm().config().frame_rate);
  if (!a.audio_out.empty() && res.samples > 0) write_audio(a.audio_out, res.audio, res.samples);
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("songgen_parity", [&] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};
    const Args a = parse(argc, argv);
    bars = bars_for(a.storage);
    if (a.storage != h3::songgen::Storage::f32)
      std::printf("storage=%s: LM logits/rows %.0f dB, flow velocity %.0f / latents %.0f / song %.0f dB, top-1 "
                  "reported\n",
                  h3::songgen::storage_name(a.storage), bars.logits, bars.velocity, bars.latents, bars.song);
    const bool do_lm = ready(a.lm, a.lm_ref), do_vae = ready(a.vae, a.vae_ref), do_rvq = ready(a.flow_root, a.rvq_ref);
    const bool do_flow = ready(a.flow_root, a.flow_ref);
    const bool do_e2e = !a.root.empty() && !a.conditions.empty();
    if (!do_lm && !do_vae && !do_rvq && !do_flow && !do_e2e)
      throw check::Skip{"pass --lm/--lm-ref, --vae/--vae-ref, --flow-root/--rvq-ref/--flow-ref or --root/--conditions "
                        "(or set SONGGEN_ROOT and SONGGEN_REF)"};
    bool ok = true;
    if (do_vae) ok &= run_vae(a);
    if (do_rvq) ok &= run_rvq(a);
    if (do_flow) ok &= run_flow(a);
    if (do_lm) ok &= run_lm(a);
    if (do_e2e) run_e2e(a);
    check::require(ok, "SongGeneration parity below its bars (logits/rows 55 dB, top-1 equal, VAE 55 dB, RVQ 60 dB, "
                       "flow velocity 55 / inputs 60 / latents 50 dB, code2sound 40 dB)");
  });
}
