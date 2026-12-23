// ACE Music v1 Flash looped LM parity against the FP32 PyTorch reference (lm_transformers.load_looped_model upcast to
// float32 on the CPU, Transformers DynamicCache): test_acemusic_lm_parity --lm <models/lm> --ref <acemusic_lm_ref.safetensors>
// [--f32-resident] [--bench] [--bench-prompt 512] [--bench-decode 64]
// The ref holds I32 prompt_ids [P], decode_ids [D] (the greedy tokens fed one at a time), F32 prefill_logits [P, V]
// (every prompt row), decode_logits [D, V] (each decode step's row) and optionally full_logits [D, V] (the same rows
// from one prefill over prompt + decode ids: the cached decode's own consistency), U8 tok_text + I32 tok_ids (the
// tokenizer check). Without --lm/--ref it reads $ACEMUSIC_LM_DIR / $ACEMUSIC_LM_REF and skips when they are unset.
#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "h3/acemusic_lm.h"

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
namespace lm = h3::acemusic::lm;

namespace {

constexpr double k_logits_snr_db = 55.0;

struct Args {
  fs::path lm, ref;
  bool f32_resident = false, bench = false;
  int bench_prompt = 512, bench_decode = 64;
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
    if (flag == "--lm") a.lm = next();
    else if (flag == "--ref") a.ref = next();
    else if (flag == "--f32-resident") a.f32_resident = true;
    else if (flag == "--bench") a.bench = true;
    else if (flag == "--bench-prompt") a.bench_prompt = std::stoi(next());
    else if (flag == "--bench-decode") a.bench_decode = std::stoi(next());
    else throw std::runtime_error("unknown flag " + flag);
  }
  if (a.lm.empty()) a.lm = h3::os::env_var("ACEMUSIC_LM_DIR");
  if (a.ref.empty()) a.ref = h3::os::env_var("ACEMUSIC_LM_REF");
  if (a.lm.empty() || a.ref.empty()) throw check::Skip{"pass --lm and --ref (or set ACEMUSIC_LM_DIR / _REF)"};
  if (!fs::exists(a.lm)) throw check::Skip{"missing " + a.lm.string()};
  if (!fs::exists(a.ref)) throw check::Skip{"missing " + a.ref.string()};
  check::require(a.bench_prompt > 0 && a.bench_decode > 0, "bench sizes must be positive");
  return a;
}

std::vector<std::int32_t> read_ids(const h3::Safetensors& sf, const std::string& name) {
  check::require(sf.has(name), "ref lacks " + name);
  const h3::TensorView& v = sf.at(name);
  std::size_t count = 1;
  for (const std::int64_t d : v.shape) count *= std::size_t(d);
  std::vector<std::int32_t> out(count);
  for (std::size_t i = 0; i < count; ++i) {
    if (v.dtype == h3::Dtype::i32) {
      std::memcpy(&out[i], v.data + i * 4, 4);
    } else {
      check::require(v.dtype == h3::Dtype::i64, name + " must be I32 or I64");
      std::int64_t x = 0;
      std::memcpy(&x, v.data + i * 8, 8);
      check::require(x >= INT32_MIN && x <= INT32_MAX, name + " holds an id outside int32");
      out[i] = static_cast<std::int32_t>(x);
    }
  }
  return out;
}

std::vector<float> read_rows(const h3::Safetensors& sf, const std::string& name, int rows, int cols) {
  check::require(sf.has(name), "ref lacks " + name);
  std::vector<std::int64_t> shape = sf.at(name).shape;
  while (shape.size() > 2 && shape.front() == 1) shape.erase(shape.begin());
  check::require(shape.size() == 2 && shape[0] == rows && shape[1] == cols,
                 name + ": expected [" + std::to_string(rows) + ", " + std::to_string(cols) + "]");
  return h3::read_as<float>(sf, name);
}

struct Bar {
  double snr = 0.0, max_abs = 0.0;
  bool ok = false;
};

Bar compare(const std::string& label, const float* got, const float* ref, std::size_t n, double bar_db) {
  double signal = 0.0, noise = 0.0, max_abs = 0.0;
  bool finite = true;
  for (std::size_t i = 0; i < n; ++i) {
    const double r = ref[i], g = got[i], e = g - r;
    finite = finite && std::isfinite(g);
    signal += r * r;
    noise += e * e;
    max_abs = std::max(max_abs, std::abs(e));
  }
  Bar b;
  b.snr = noise > 0.0 ? 10.0 * std::log10(signal / noise) : 999.0;
  b.max_abs = max_abs;
  b.ok = finite && b.snr >= bar_db;
  std::printf("  %-22s SNR=%.2f dB (bar %.0f) max_abs_err=%.3e %s\n", label.c_str(), b.snr, bar_db, max_abs,
              b.ok ? "PASS" : "FAIL");
  return b;
}

std::int32_t argmax(const float* row, int vocab) {
  return std::int32_t(std::max_element(row, row + vocab) - row);
}

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

bool check_tokenizer(const lm::Vocab& vocab, const h3::Safetensors& ref) {
  if (!ref.has("tok_text") || !ref.has("tok_ids")) return true;
  const h3::TensorView& t = ref.at("tok_text");
  const std::string text(reinterpret_cast<const char*>(t.data), std::size_t(t.shape.at(0)));
  const std::vector<std::int32_t> want = read_ids(ref, "tok_ids");
  const std::vector<std::int32_t> got = vocab.encode(text);
  std::size_t same = 0;
  while (same < std::min(want.size(), got.size()) && want[same] == got[same]) ++same;
  const bool ok = got == want;  // the round trip is informational: NFC may legitimately rewrite the text
  std::printf("  tokenizer             %zu ids, %zu match, letter_marks=%d roundtrip=%d %s\n", want.size(), same,
              int(vocab.letter_marks()), int(vocab.decode(got) == text), ok ? "PASS" : "FAIL");
  return ok;
}

bool check_parity(lm::Model& model, const h3::Safetensors& ref) {
  const int vocab = model.vocab();
  const std::vector<std::int32_t> prompt = read_ids(ref, "prompt_ids");
  const std::vector<std::int32_t> decode = read_ids(ref, "decode_ids");
  const int p = int(prompt.size()), d = int(decode.size());
  std::printf("  prompt=%d decode=%d vocab=%d visits=%d depth=%d\n", p, d, vocab, model.visits(), model.depth());
  const std::vector<float> prefill_ref = read_rows(ref, "prefill_logits", p, vocab);
  const std::vector<float> decode_ref = read_rows(ref, "decode_logits", d, vocab);

  model.reserve(p + d);
  model.reset();
  bool ok = true;
  int top1 = 0, top1_total = 0;
  const std::vector<float> prefill = model.forward(prompt, p);
  ok &= compare("prefill_logits", prefill.data(), prefill_ref.data(), prefill.size(), k_logits_snr_db).ok;
  for (int r = 0; r < p; ++r, ++top1_total)
    top1 += argmax(prefill.data() + std::size_t(r) * vocab, vocab) ==
            argmax(prefill_ref.data() + std::size_t(r) * vocab, vocab);

  std::vector<float> decoded(std::size_t(d) * vocab);
  for (int i = 0; i < d; ++i) {
    const std::vector<float> row = model.forward(std::span(&decode[std::size_t(i)], 1), 1);
    std::copy(row.begin(), row.end(), decoded.begin() + std::ptrdiff_t(i) * vocab);
    const float* want = decode_ref.data() + std::size_t(i) * vocab;
    ok &= compare("decode_logits[" + std::to_string(i) + "]", row.data(), want, row.size(), k_logits_snr_db).ok;
    top1 += argmax(row.data(), vocab) == argmax(want, vocab);
    ++top1_total;
  }
  const bool top1_ok = top1 == top1_total;
  std::printf("  top1                   %d / %d rows agree %s\n", top1, top1_total, top1_ok ? "PASS" : "FAIL");
  ok &= top1_ok;

  if (ref.has("full_logits")) {
    // Diagnostic only: the reference's cached decode against its own full prefill, and ours against the reference's.
    const std::vector<float> full = read_rows(ref, "full_logits", d, vocab);
    compare("ref decode vs ref full", decode_ref.data(), full.data(), full.size(), k_logits_snr_db);
    compare("decode vs ref full", decoded.data(), full.data(), full.size(), k_logits_snr_db);
  }
  // Our cached decode against our own one-pass prefill of the same tokens.
  std::vector<std::int32_t> all = prompt;
  all.insert(all.end(), decode.begin(), decode.end());
  model.reset();
  const std::vector<float> self = model.forward(all, d);
  ok &= compare("decode vs own prefill", decoded.data(), self.data(), self.size(), k_logits_snr_db).ok;
  return ok;
}

void bench(lm::Model& model, const Args& args, const std::vector<std::int32_t>& seed_ids, Vram& vram) {
  std::vector<std::int32_t> prompt(std::size_t(args.bench_prompt));
  for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = seed_ids[i % seed_ids.size()];
  model.reserve(args.bench_prompt + args.bench_decode);
  model.reset();
  model.forward(std::span(prompt.data(), std::min<std::size_t>(8, prompt.size())), 1);  // warm-up: cuBLASLt, first touch
  model.reset();
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<float> logits = model.forward(prompt, 1);
  const double prefill_ms = ms_since(t0);
  vram.sample();
  std::int32_t token = argmax(logits.data(), model.vocab());
  const auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < args.bench_decode; ++i) {
    logits = model.forward(std::span(&token, 1), 1);
    token = argmax(logits.data(), model.vocab());
  }
  const double decode_ms = ms_since(t1);
  vram.sample();
  std::printf("  bench prefill=%d tok in %.1f ms (%.1f tok/s) decode=%d tok in %.1f ms (%.2f tok/s, %.2f ms/tok)\n",
              args.bench_prompt, prefill_ms, args.bench_prompt / (prefill_ms / 1000.0), args.bench_decode, decode_ms,
              args.bench_decode / (decode_ms / 1000.0), decode_ms / args.bench_decode);
  std::printf("  bench weights_mib=%.1f workspace_mib=%.1f peak_vram_mib=%.0f\n", model.weights_bytes() / 1048576.0,
              model.workspace_bytes() / 1048576.0, vram.peak_mib());
}

}  // namespace

int main(int argc, char** argv) {
  return check::run("acemusic_lm_parity", [&] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};
    const Args args = parse(argc, argv);
    Vram vram;
    vram.sample();
    vram.baseline = vram.peak;

    lm::Vocab vocab;
    vocab.load(args.lm / "tokenizer.json");
    lm::Model model;
    const auto t0 = std::chrono::steady_clock::now();
    model.load(args.lm, {.resident_f32 = args.f32_resident});
    const double load_ms = ms_since(t0);
    vram.sample();
    std::printf("  load_ms=%.1f storage=%s weights_mib=%.1f hidden=%d vocab=%d visits=%d position_rows=%d\n", load_ms,
                args.f32_resident ? "f32" : "bf16+widen", model.weights_bytes() / 1048576.0, model.hidden(),
                model.vocab(), model.visits(), model.max_capacity());

    const h3::Safetensors ref(args.ref);
    bool ok = check_tokenizer(vocab, ref);
    ok &= check_parity(model, ref);
    vram.sample();
    std::printf("  parity workspace_mib=%.1f peak_vram_mib=%.0f\n", model.workspace_bytes() / 1048576.0,
                vram.peak_mib());
    if (args.bench) bench(model, args, read_ids(ref, "prompt_ids"), vram);
    check::require(ok, "LM parity below its bars (logits 55 dB, top-1 100%, tokenizer exact)");
  });
}
