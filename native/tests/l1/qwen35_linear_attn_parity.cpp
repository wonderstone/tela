// Qwen3.5 hybrid layer parity against the FP32 CPU PyTorch reference (Transformers Qwen3_5DecoderLayer, TF32 off):
// test_qwen35_linear_attn_parity --weights <dit/weights.safetensors> --ref <qwen35_attn_ref.safetensors>
// [--loop <lm/loop/weights.safetensors>] [--config <dit/config.json>] [--section text_tower]
// [--prefix lyrics_encoder.transformer.layers.] [--linear-layer 0] [--full-layer 3] [--bench]
// The ref holds, all F32 [T, hidden]: hidden_in, linear_mix, linear_mix_reverse, linear_layer, full_mix_causal,
// full_mix_bidir, full_layer; and [rows, 2048]: loop_hidden, loop_state, loop_write, loop_out, plus ortho_eps [1]
// (NaN = additive injection). Besides the prefill parity it checks that a cached decode (half prefill, then one token
// per call) reproduces the full-sequence prefill of both mixers. Without --weights/--ref it reads
// $QWEN35_ATTN_WEIGHTS / $QWEN35_ATTN_REF and skips when they are unset.
#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/qwen35/qwen35.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace q35 = h3::qwen35;

namespace {

constexpr double k_min_snr_db = 55.0;
constexpr double k_max_abs_err = 1e-3;
constexpr double k_max_decode_err = 1e-4;
constexpr int k_bench_rows = 2048;
constexpr int k_bench_steps = 128;
constexpr int k_bench_runs = 5;

struct Args {
  fs::path weights, ref, loop, config;
  std::string section = "text_tower";
  std::string prefix = "lyrics_encoder.transformer.layers.";
  int linear_layer = 0, full_layer = 3;
  bool bench = false;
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
    else if (flag == "--loop") a.loop = next();
    else if (flag == "--config") a.config = next();
    else if (flag == "--section") a.section = next();
    else if (flag == "--prefix") a.prefix = next();
    else if (flag == "--linear-layer") a.linear_layer = std::stoi(next());
    else if (flag == "--full-layer") a.full_layer = std::stoi(next());
    else if (flag == "--bench") a.bench = true;
    else throw std::runtime_error("unknown flag " + flag);
  }
  if (a.weights.empty()) a.weights = h3::os::env_var("QWEN35_ATTN_WEIGHTS");
  if (a.ref.empty()) a.ref = h3::os::env_var("QWEN35_ATTN_REF");
  if (a.weights.empty() || a.ref.empty()) throw check::Skip{"pass --weights and --ref (or set QWEN35_ATTN_*)"};
  if (!fs::exists(a.weights)) throw check::Skip{"missing " + a.weights.string()};
  if (!fs::exists(a.ref)) throw check::Skip{"missing " + a.ref.string()};
  if (a.config.empty()) a.config = a.weights.parent_path() / "config.json";
  if (a.loop.empty()) a.loop = a.weights.parent_path().parent_path() / "lm" / "loop" / "weights.safetensors";
  return a;
}

struct Device {
  h3::Arena arena;
  float* data = nullptr;
  std::size_t count = 0;

  explicit Device(std::size_t n) : count(n) {
    arena.resize(std::max<std::size_t>(n, 1) * sizeof(float));
    data = reinterpret_cast<float*>(arena.at(0));
  }
  void upload(const std::vector<float>& host) {
    check::require(host.size() <= count, "upload larger than the device buffer");
    CUDA_CHECK(cudaMemcpy(data, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
  }
  std::vector<float> download(std::size_t n) const {
    std::vector<float> host(n);
    h3::gpu::sync_download(nullptr);
    CUDA_CHECK(cudaMemcpy(host.data(), data, n * sizeof(float), cudaMemcpyDeviceToHost));
    return host;
  }
};

// A [rows, cols] tensor (leading unit axes squeezed).
std::vector<float> read_matrix(const h3::Safetensors& sf, const std::string& name, int cols, int& rows) {
  check::require(sf.has(name), "ref lacks " + name);
  std::vector<std::int64_t> shape = sf.at(name).shape;
  while (shape.size() > 2 && shape.front() == 1) shape.erase(shape.begin());
  check::require(shape.size() == 2 && shape[1] == cols, name + ": expected [rows, " + std::to_string(cols) + "]");
  rows = int(shape[0]);
  return h3::read_as<float>(sf, name);
}

std::vector<float> read_like(const h3::Safetensors& sf, const std::string& name, int cols, int rows) {
  int got = 0;
  std::vector<float> v = read_matrix(sf, name, cols, got);
  check::require(got == rows, name + ": " + std::to_string(got) + " rows, expected " + std::to_string(rows));
  return v;
}

bool compare(const std::string& label, const std::vector<float>& got, const std::vector<float>& ref, double max_abs_bar,
             bool snr_bar) {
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
  const bool ok = finite && max_abs < max_abs_bar && (!snr_bar || snr >= k_min_snr_db);
  std::printf("  %-22s SNR=%.2f dB max_abs_err=%.3e cos_sim=%.9f %s\n", label.c_str(), snr, max_abs, cos,
              ok ? "PASS" : "FAIL");
  return ok;
}

double elapsed_ms(cudaEvent_t a, cudaEvent_t b) {
  float ms = 0.0f;
  CUDA_CHECK(cudaEventSynchronize(b));
  CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
  return ms;
}

struct Fixture {
  q35::Config cfg;
  q35::Weights weights;
  q35::Workspace ws;
  const q35::Layer* linear = nullptr;
  const q35::Layer* full = nullptr;
};

// mix(input_norm(x)) over all rows, without state.
std::vector<float> run_mix(Fixture& f, const q35::Layer& layer, const Device& x, int rows, q35::Pass pass,
                           Device& normed, Device& y) {
  q35::norm(f.cfg, layer.input_norm, x.data, rows, normed.data, nullptr);
  pass.rows = rows;
  q35::mix(f.cfg, layer, f.ws, normed.data, pass, y.data, 0.0f);
  return y.download(std::size_t(rows) * f.cfg.hidden);
}

std::vector<float> run_layer(Fixture& f, const q35::Layer& layer, const Device& x, int rows, Device& h) {
  const std::size_t n = std::size_t(rows) * f.cfg.hidden;
  CUDA_CHECK(cudaMemcpy(h.data, x.data, n * sizeof(float), cudaMemcpyDeviceToDevice));
  q35::forward(f.cfg, layer, f.ws, h.data, {.rows = rows});
  return h.download(n);
}

// First half as one cached prefill, then one token per call; returns the concatenated mixer outputs.
std::vector<float> run_decode(Fixture& f, const q35::Layer& layer, q35::State& state, const Device& normed, int rows,
                              Device& y) {
  const int hidden = f.cfg.hidden, half = rows / 2;
  state.length = 0;
  int at = 0;
  while (at < rows) {
    const int n = at == 0 && half > 0 ? half : 1;
    q35::mix(f.cfg, layer, f.ws, normed.data + std::size_t(at) * hidden,
             {.rows = n, .pos0 = at, .causal = true, .state = &state}, y.data + std::size_t(at) * hidden, 0.0f);
    at += n;
  }
  return y.download(std::size_t(rows) * hidden);
}

bool check_towers(Fixture& f, const h3::Safetensors& ref) {
  const int hidden = f.cfg.hidden;
  int rows = 0;
  const std::vector<float> hidden_in = read_matrix(ref, "hidden_in", hidden, rows);
  check::require(rows >= 2 && rows <= f.ws.max_rows, "hidden_in rows outside [2, workspace rows]");
  const std::size_t n = std::size_t(rows) * hidden;
  Device x(n), normed(n), y(n), h(n);
  x.upload(hidden_in);
  std::printf("  T=%d hidden=%d\n", rows, hidden);

  bool ok = true;
  const std::vector<float> linear_mix = run_mix(f, *f.linear, x, rows, {}, normed, y);
  ok &= compare("linear_mix", linear_mix, read_like(ref, "linear_mix", hidden, rows), k_max_abs_err, true);
  ok &= compare("linear_mix_reverse", run_mix(f, *f.linear, x, rows, {.reverse = true}, normed, y),
                read_like(ref, "linear_mix_reverse", hidden, rows), k_max_abs_err, true);
  ok &= compare("linear_layer", run_layer(f, *f.linear, x, rows, h), read_like(ref, "linear_layer", hidden, rows),
                k_max_abs_err, true);
  ok &= compare("full_mix_bidir", run_mix(f, *f.full, x, rows, {.causal = false}, normed, y),
                read_like(ref, "full_mix_bidir", hidden, rows), k_max_abs_err, true);
  const std::vector<float> full_mix = run_mix(f, *f.full, x, rows, {.causal = true}, normed, y);
  ok &= compare("full_mix_causal", full_mix, read_like(ref, "full_mix_causal", hidden, rows), k_max_abs_err, true);
  ok &= compare("full_layer", run_layer(f, *f.full, x, rows, h), read_like(ref, "full_layer", hidden, rows),
                k_max_abs_err, true);

  const q35::Mixer visits[] = {q35::Mixer::linear, q35::Mixer::full};
  q35::Cache cache;
  cache.plan(f.cfg, visits, rows, nullptr);
  q35::norm(f.cfg, f.linear->input_norm, x.data, rows, normed.data, nullptr);
  ok &= compare("linear_decode_vs_prefill", run_decode(f, *f.linear, cache.at(0), normed, rows, y), linear_mix,
                k_max_decode_err, false);
  q35::norm(f.cfg, f.full->input_norm, x.data, rows, normed.data, nullptr);
  ok &= compare("full_decode_vs_prefill", run_decode(f, *f.full, cache.at(1), normed, rows, y), full_mix,
                k_max_decode_err, false);
  return ok;
}

bool check_loop(const Args& args, const h3::Safetensors& ref) {
  if (!ref.has("loop_hidden")) {
    std::printf("  loop: ref has no loop_hidden, skipped\n");
    return true;
  }
  check::require(fs::exists(args.loop), "missing loop weights " + args.loop.string() + " (pass --loop)");
  const h3::Safetensors loop_sf(args.loop);
  const int width = int(loop_sf.at("dt_bias").shape.at(0));
  std::optional<float> eps;
  if (ref.has("ortho_eps")) {
    const float e = h3::read_as<float>(ref, "ortho_eps").at(0);
    if (std::isfinite(e)) eps = e;
  }
  q35::Injection injection;
  injection.load(args.loop, width, eps, nullptr);
  int rows = 0;
  const std::vector<float> hidden = read_matrix(ref, "loop_hidden", width, rows);
  const std::size_t n = std::size_t(rows) * width;
  Device hid(n), state(n), write(n), out(n);
  hid.upload(hidden);
  state.upload(read_like(ref, "loop_state", width, rows));
  injection.write(hid.data, rows, write.data, nullptr);
  injection.apply(state.data, write.data, rows, out.data, nullptr);
  std::printf("  loop width=%d rows=%d ortho=%s eps=%g\n", width, rows, eps ? "yes" : "no", eps.value_or(0.0f));
  bool ok = compare("loop_write", write.download(n), read_like(ref, "loop_write", width, rows), k_max_abs_err, true);
  ok &= compare("loop_out", out.download(n), read_like(ref, "loop_out", width, rows), k_max_abs_err, true);
  return ok;
}

void bench(Fixture& f) {
  const int rows = k_bench_rows, hidden = f.cfg.hidden;
  const std::size_t n = std::size_t(rows) * hidden;
  std::vector<float> host(n);
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  for (float& v : host) v = normal(rng);
  Device x(n), y(n);
  x.upload(host);
  cudaEvent_t a = nullptr, b = nullptr;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  const q35::Mixer visits[] = {q35::Mixer::linear, q35::Mixer::full};
  q35::Cache cache;
  cache.plan(f.cfg, visits, rows + k_bench_steps, nullptr);
  int index = 0;
  for (const q35::Layer* layer : {f.linear, f.full}) {
    const char* name = layer == f.linear ? "linear" : "full";
    q35::mix(f.cfg, *layer, f.ws, x.data, {.rows = rows}, y.data, 0.0f);
    CUDA_CHECK(cudaEventRecord(a));
    for (int r = 0; r < k_bench_runs; ++r) q35::mix(f.cfg, *layer, f.ws, x.data, {.rows = rows}, y.data, 0.0f);
    CUDA_CHECK(cudaEventRecord(b));
    const double prefill_ms = elapsed_ms(a, b) / k_bench_runs;

    q35::State& st = cache.at(index++);
    st.length = 0;
    q35::mix(f.cfg, *layer, f.ws, x.data, {.rows = rows, .state = &st}, y.data, 0.0f);
    CUDA_CHECK(cudaEventRecord(a));
    for (int s = 0; s < k_bench_steps; ++s)
      q35::mix(f.cfg, *layer, f.ws, x.data + std::size_t(s) * hidden, {.rows = 1, .pos0 = st.length, .state = &st},
               y.data, 0.0f);
    CUDA_CHECK(cudaEventRecord(b));
    const double step_ms = elapsed_ms(a, b) / k_bench_steps;
    std::printf("  bench %-6s prefill T=%d %.3f ms (%.1f tok/s) decode@%d %.4f ms/token\n", name, rows, prefill_ms,
                rows / (prefill_ms / 1000.0), rows, step_ms);
  }
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("qwen35_linear_attn_parity", [&] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};
    const Args args = parse(argc, argv);
    check::require(fs::exists(args.config), "missing " + args.config.string() + " (pass --config)");

    Fixture f;
    f.cfg = q35::load_config(args.config, args.section);
    const int max_layer = int(f.cfg.layers.size());
    check::require(args.linear_layer < max_layer && f.cfg.layers[args.linear_layer] == q35::Mixer::linear,
                   "--linear-layer is not a linear_attention layer");
    check::require(args.full_layer < max_layer && f.cfg.layers[args.full_layer] == q35::Mixer::full,
                   "--full-layer is not a full_attention layer");
    std::printf("  config hidden=%d heads=%d/%d head_dim=%d rotary=%d theta=%g linear=%dx%d/%dx%d conv=%d eps=%g\n",
                f.cfg.hidden, f.cfg.heads, f.cfg.kv_heads, f.cfg.head_dim, f.cfg.rotary_dim, f.cfg.rope_theta,
                f.cfg.k_heads, f.cfg.k_dim, f.cfg.v_heads, f.cfg.v_dim, f.cfg.conv_kernel, f.cfg.eps);

    const auto t0 = std::chrono::steady_clock::now();
    const h3::Safetensors sf(args.weights);
    const int layers[] = {args.linear_layer, args.full_layer};
    f.weights.load(sf, f.cfg, args.prefix, layers, {}, nullptr);
    f.linear = &f.weights.layers()[0];
    f.full = &f.weights.layers()[1];
    f.ws.plan(f.cfg, k_bench_rows, k_bench_rows + k_bench_steps, nullptr);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  load_ms=%.1f weights_mib=%.1f workspace_mib=%.1f\n", load_ms, f.weights.bytes() / 1048576.0,
                f.ws.arena.capacity() / 1048576.0);

    const h3::Safetensors ref(args.ref);
    const bool towers_ok = check_towers(f, ref);
    const bool loop_ok = check_loop(args, ref);
    if (args.bench) bench(f);
    check::require(towers_ok && loop_ok, "parity below SNR 55 dB / max_abs_err 1e-3 or decode drift >= 1e-4");
  });
}
