#include "check.h"
// L0: BF16 FlashAttention-2 across all three users (LM causal+prefix d=128, vision segments d=72, VAE decoder d=64):
// FP64 oracle accuracy (built-in + golden files), bit-exact segment isolation, prefix batch identity, regression
// hashes, and H3_BENCH=1 timing.
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/flash/flash.h"

#include <cuda_bf16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace h3;
using json = nlohmann::json;

template <class T>
struct DevBuf {
  T* ptr = nullptr;
  std::size_t n = 0;
  DevBuf() = default;
  explicit DevBuf(std::size_t count) : n(count) {
    if (count > 0) CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
  }
  ~DevBuf() {
    if (ptr) cudaFree(ptr);
  }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  void upload(const T* src, std::size_t count) {
    CUDA_CHECK(cudaMemcpy(ptr, src, count * sizeof(T), cudaMemcpyHostToDevice));
  }
  void download(T* dst, std::size_t count) const {
    CUDA_CHECK(cudaMemcpy(dst, ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
  }
};

struct Rng {
  std::uint64_t s;
  explicit Rng(std::uint64_t seed) : s(seed) {}
  double u01() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (double(s >> 11) + 0.5) * 0x1p-53;
  }
  float gauss() {
    const double u1 = std::max(u01(), 1e-12), u2 = u01();
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
  }
};

std::uint64_t fnv1a_bf16(const std::vector<__nv_bfloat16>& v) {
  std::uint64_t h = 14695981039346656037ull;
  const auto* p = reinterpret_cast<const std::uint8_t*>(v.data());
  const std::size_t bytes = v.size() * sizeof(__nv_bfloat16);
  for (std::size_t i = 0; i < bytes; ++i) {
    h ^= p[i];
    h *= 1099511628211ull;
  }
  return h;
}

// ---- Exact FP64 oracle for strided QKV with optional RMSNorm, split-half RoPE, prefix, and segments.
void oracle_prepare_vec(std::vector<double>& vec, flash::Norm norm, const __nv_bfloat16* w, double eps,
                        const float2* rope_row, int rope_pairs) {
  const int d = int(vec.size());
  if (norm != flash::Norm::none) {
    double ss = 0.0;
    for (int i = 0; i < d; ++i) ss += vec[i] * vec[i];
    const double inv = 1.0 / std::sqrt(ss / double(d) + eps);
    for (int i = 0; i < d; ++i) {
      vec[i] *= inv;
      if (norm == flash::Norm::rms_weight) vec[i] *= double(float(w[i]));
    }
  }
  if (rope_row != nullptr && rope_pairs > 0) {
    for (int j = 0; j < rope_pairs; ++j) {
      const double c = double(rope_row[j].x), s = double(rope_row[j].y);
      const double x1 = vec[j], x2 = vec[j + rope_pairs];
      vec[j] = x1 * c - x2 * s;
      vec[j + rope_pairs] = x2 * c + x1 * s;
    }
  }
}

struct HostCase {
  int rows = 0, q_heads = 0, kv_heads = 0, head_dim = 0;
  long long row_stride = 0, head_stride = 0;
  long long k_offset = 0, v_offset = 0;
  flash::Norm norm = flash::Norm::none;
  float eps = 0.f;
  int rope_pairs = 0;
  flash::Mask mask = flash::Mask::causal;
  std::vector<__nv_bfloat16> qkv;
  std::vector<__nv_bfloat16> q_norm, k_norm;
  std::vector<float2> rope;
  std::vector<std::int32_t> segments;
  int prefix_rows = 0;
  std::vector<__nv_bfloat16> prefix_qkv;
  std::vector<float2> prefix_rope;
};

std::vector<double> run_fp64_oracle(const HostCase& c) {
  const int D = c.head_dim;
  const int group = c.q_heads / c.kv_heads;
  const double scale = 1.0 / std::sqrt(double(D));
  const std::vector<std::int32_t> segs = c.segments.empty() ? std::vector<std::int32_t>{0, c.rows} : c.segments;

  auto prep_all = [&](const std::vector<__nv_bfloat16>& buf, int rows, const std::vector<float2>& rope,
                      std::vector<double>& q64, std::vector<double>& k64, std::vector<double>& v64) {
    q64.resize(std::size_t(rows) * c.q_heads * D);
    k64.resize(std::size_t(rows) * c.kv_heads * D);
    v64.resize(std::size_t(rows) * c.kv_heads * D);
    std::vector<double> tmp(D);
    for (int r = 0; r < rows; ++r) {
      const float2* rp = rope.empty() ? nullptr : (rope.data() + std::size_t(r) * c.rope_pairs);
      for (int h = 0; h < c.q_heads; ++h) {
        const __nv_bfloat16* p = buf.data() + std::size_t(r) * c.row_stride + std::size_t(h) * c.head_stride;
        for (int d = 0; d < D; ++d) tmp[d] = double(float(p[d]));
        oracle_prepare_vec(tmp, c.norm, c.q_norm.empty() ? nullptr : c.q_norm.data(), c.eps, rp, c.rope_pairs);
        std::copy(tmp.begin(), tmp.end(), q64.begin() + (std::size_t(r) * c.q_heads + h) * D);
      }
      for (int h = 0; h < c.kv_heads; ++h) {
        const __nv_bfloat16* pk = buf.data() + c.k_offset + std::size_t(r) * c.row_stride + std::size_t(h) * c.head_stride;
        for (int d = 0; d < D; ++d) tmp[d] = double(float(pk[d]));
        oracle_prepare_vec(tmp, c.norm, c.k_norm.empty() ? nullptr : c.k_norm.data(), c.eps, rp, c.rope_pairs);
        std::copy(tmp.begin(), tmp.end(), k64.begin() + (std::size_t(r) * c.kv_heads + h) * D);
        const __nv_bfloat16* pv = buf.data() + c.v_offset + std::size_t(r) * c.row_stride + std::size_t(h) * c.head_stride;
        for (int d = 0; d < D; ++d) v64[(std::size_t(r) * c.kv_heads + h) * D + d] = double(float(pv[d]));
      }
    }
  };

  std::vector<double> q64, k64, v64, pq64, pk64, pv64;
  prep_all(c.qkv, c.rows, c.rope, q64, k64, v64);
  if (c.prefix_rows > 0 && c.mask == flash::Mask::causal) prep_all(c.prefix_qkv, c.prefix_rows, c.prefix_rope, pq64, pk64, pv64);

  std::vector<double> out(std::size_t(c.rows) * c.q_heads * D, 0.0);
  const int P = (c.mask == flash::Mask::causal) ? c.prefix_rows : 0;

  for (std::size_t s = 0; s + 1 < segs.size(); ++s) {
    const int sb = segs[s], se = segs[s + 1], slen = se - sb;
    const int lk = P + slen;
    std::vector<double> scores(lk);
    for (int h = 0; h < c.q_heads; ++h) {
      const int kvh = h / group;
      for (int qi = 0; qi < slen; ++qi) {
        const double* qv = &q64[(std::size_t(sb + qi) * c.q_heads + h) * D];
        const int k_end = (c.mask == flash::Mask::causal) ? (P + qi + 1) : lk;
        double peak = -INFINITY;
        for (int ki = 0; ki < k_end; ++ki) {
          const double* kv =
              (ki < P) ? &pk64[(std::size_t(ki) * c.kv_heads + kvh) * D] : &k64[(std::size_t(sb + ki - P) * c.kv_heads + kvh) * D];
          double dot = 0.0;
          for (int d = 0; d < D; ++d) dot += qv[d] * kv[d];
          scores[ki] = dot * scale;
          if (scores[ki] > peak) peak = scores[ki];
        }
        double sum = 0.0;
        double* ov = &out[(std::size_t(sb + qi) * c.q_heads + h) * D];
        for (int ki = 0; ki < k_end; ++ki) {
          const double w = std::exp(scores[ki] - peak);
          sum += w;
          const double* vv =
              (ki < P) ? &pv64[(std::size_t(ki) * c.kv_heads + kvh) * D] : &v64[(std::size_t(sb + ki - P) * c.kv_heads + kvh) * D];
          for (int d = 0; d < D; ++d) ov[d] += w * vv[d];
        }
        for (int d = 0; d < D; ++d) ov[d] /= sum;
      }
    }
  }
  return out;
}

struct ErrStats {
  double median = 0.0, max = 0.0;
};

template <class OracleT>
ErrStats per_head_rel_l2(const std::vector<__nv_bfloat16>& got, const OracleT* oracle, int rows, int heads, int D) {
  std::vector<double> vals(heads);
  for (int h = 0; h < heads; ++h) {
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r) {
      const std::size_t base = (std::size_t(r) * heads + h) * D;
      for (int d = 0; d < D; ++d) {
        const double o = double(oracle[base + d]);
        const double diff = double(float(got[base + d])) - o;
        num += diff * diff;
        den += o * o;
      }
    }
    vals[h] = std::sqrt(num) / std::max(std::sqrt(den), 1e-30);
  }
  std::sort(vals.begin(), vals.end());
  const double med = (heads % 2 == 1) ? vals[heads / 2] : 0.5 * (vals[heads / 2 - 1] + vals[heads / 2]);
  return {med, vals.back()};
}

std::vector<__nv_bfloat16> run_gpu(const HostCase& c) {
  DevBuf<__nv_bfloat16> d_qkv(c.qkv.size());
  d_qkv.upload(c.qkv.data(), c.qkv.size());
  DevBuf<__nv_bfloat16> d_qn(c.q_norm.size()), d_kn(c.k_norm.size());
  if (!c.q_norm.empty()) d_qn.upload(c.q_norm.data(), c.q_norm.size());
  if (!c.k_norm.empty()) d_kn.upload(c.k_norm.data(), c.k_norm.size());
  DevBuf<float2> d_rope(c.rope.size());
  if (!c.rope.empty()) d_rope.upload(c.rope.data(), c.rope.size());
  DevBuf<std::int32_t> d_segs(c.segments.size());
  if (!c.segments.empty()) d_segs.upload(c.segments.data(), c.segments.size());

  DevBuf<__nv_bfloat16> d_kv_cache(c.prefix_rows > 0 ? std::size_t(2) * c.kv_heads * c.prefix_rows * c.head_dim : 0);
  if (c.prefix_rows > 0) {
    DevBuf<__nv_bfloat16> d_pqkv(c.prefix_qkv.size());
    d_pqkv.upload(c.prefix_qkv.data(), c.prefix_qkv.size());
    DevBuf<float2> d_prope(c.prefix_rope.size());
    if (!c.prefix_rope.empty()) d_prope.upload(c.prefix_rope.data(), c.prefix_rope.size());
    DevBuf<__nv_bfloat16> d_pout(std::size_t(c.prefix_rows) * c.q_heads * c.head_dim);
    flash::Args pa{};
    pa.q = d_pqkv.ptr;
    pa.k = d_pqkv.ptr + c.k_offset;
    pa.v = d_pqkv.ptr + c.v_offset;
    pa.row_stride = c.row_stride;
    pa.head_stride = c.head_stride;
    pa.rows = c.prefix_rows;
    pa.q_heads = c.q_heads;
    pa.kv_heads = c.kv_heads;
    pa.head_dim = c.head_dim;
    pa.norm = c.norm;
    pa.q_norm = d_qn.ptr;
    pa.k_norm = d_kn.ptr;
    pa.eps = c.eps;
    pa.rope = d_prope.ptr;
    pa.rope_pairs = c.rope_pairs;
    pa.mask = flash::Mask::causal;
    pa.kv_out = d_kv_cache.ptr;
    pa.out = d_pout.ptr;
    flash::attend(pa, nullptr);
  }

  DevBuf<__nv_bfloat16> d_out(std::size_t(c.rows) * c.q_heads * c.head_dim);
  flash::Args a{};
  a.q = d_qkv.ptr;
  a.k = d_qkv.ptr + c.k_offset;
  a.v = d_qkv.ptr + c.v_offset;
  a.row_stride = c.row_stride;
  a.head_stride = c.head_stride;
  a.rows = c.rows;
  a.q_heads = c.q_heads;
  a.kv_heads = c.kv_heads;
  a.head_dim = c.head_dim;
  a.norm = c.norm;
  a.q_norm = d_qn.ptr;
  a.k_norm = d_kn.ptr;
  a.eps = c.eps;
  a.rope = d_rope.ptr;
  a.rope_pairs = c.rope_pairs;
  a.mask = c.mask;
  a.segments = d_segs.ptr;
  a.segment_count = c.segments.empty() ? 1 : int(c.segments.size()) - 1;
  a.prefix = c.prefix_rows > 0 ? d_kv_cache.ptr : nullptr;
  a.prefix_rows = c.prefix_rows;
  a.out = d_out.ptr;
  flash::attend(a, nullptr);
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<__nv_bfloat16> out(std::size_t(c.rows) * c.q_heads * c.head_dim);
  d_out.download(out.data(), out.size());
  return out;
}

HostCase make_random_case(std::uint64_t seed, int rows, int qh, int kvh, int D, bool interleaved_qkv, flash::Norm norm,
                          float eps, int rope_pairs, flash::Mask mask, std::vector<std::int32_t> segs, int prefix_rows = 0) {
  Rng rng(seed);
  HostCase c;
  c.rows = rows;
  c.q_heads = qh;
  c.kv_heads = kvh;
  c.head_dim = D;
  c.row_stride = interleaved_qkv ? long(qh) * 3 * D : long(qh + 2 * kvh) * D;
  c.head_stride = interleaved_qkv ? 3 * D : D;
  c.k_offset = interleaved_qkv ? D : long(qh) * D;
  c.v_offset = interleaved_qkv ? 2 * D : long(qh + kvh) * D;
  c.norm = norm;
  c.eps = eps;
  c.rope_pairs = rope_pairs;
  c.mask = mask;
  c.segments = std::move(segs);
  c.prefix_rows = prefix_rows;

  c.qkv.resize(std::size_t(rows) * c.row_stride);
  for (auto& x : c.qkv) x = __float2bfloat16_rn(rng.gauss());
  if (norm == flash::Norm::rms_weight) {
    c.q_norm.resize(D);
    c.k_norm.resize(D);
    for (int d = 0; d < D; ++d) {
      c.q_norm[d] = __float2bfloat16_rn(1.0f + 0.2f * rng.gauss());
      c.k_norm[d] = __float2bfloat16_rn(1.0f + 0.2f * rng.gauss());
    }
  }
  auto make_rope = [&](int n, int pos0) {
    std::vector<float2> r(std::size_t(n) * rope_pairs);
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < rope_pairs; ++j) {
        const float freq = 1.0f / std::pow(10000.0f, float(2 * j) / float(2 * rope_pairs));
        const float ang = float(pos0 + i) * freq;
        r[std::size_t(i) * rope_pairs + j] = make_float2(std::cos(ang), std::sin(ang));
      }
    }
    return r;
  };
  if (rope_pairs > 0) c.rope = make_rope(rows, prefix_rows);
  if (prefix_rows > 0) {
    c.prefix_qkv.resize(std::size_t(prefix_rows) * c.row_stride);
    for (auto& x : c.prefix_qkv) x = __float2bfloat16_rn(rng.gauss());
    if (rope_pairs > 0) c.prefix_rope = make_rope(prefix_rows, 0);
  }
  return c;
}

void check_or_die(bool cond, const std::string& msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

void test_builtin_oracles() {
  std::printf("=== Built-in FP64 oracle tests (all 3 users + edge cases) ===\n");
  struct Spec {
    const char* name;
    HostCase c;
    double bar;
  };
  std::vector<Spec> specs;
  // 1. LM causal GQA + rms_weight + RoPE (head_dim 128, non-multiple of 64)
  specs.push_back({"builtin_lm_causal_195",
                   make_random_case(101, 195, 64, 8, 128, false, flash::Norm::rms_weight, 1e-6f, 64, flash::Mask::causal, {0, 195}),
                   1.5e-2});
  // 2. LM causal + prefix (partial prefix 75, segments including 1-row & partial tails)
  specs.push_back({"builtin_lm_prefix_segs",
                   make_random_case(102, 203, 64, 8, 128, false, flash::Norm::rms_weight, 1e-6f, 64, flash::Mask::causal,
                                    {0, 67, 68, 203}, 75),
                   1.5e-2});
  // 3. Vision segments (head_dim 72, 16 heads, 1-row segment + non-multiple tails, Norm::none + 36 RoPE pairs)
  specs.push_back({"builtin_vision_72_1row",
                   make_random_case(103, 213, 16, 16, 72, false, flash::Norm::none, 0.f, 36, flash::Mask::full,
                                    {0, 1, 17, 81, 82, 213}),
                   1.5e-2});
  // 4. VAE decoder (head_dim 64, 32 heads, interleaved [q|k|v], Norm::rms eps 1e-5, 24 RoPE pairs, partial tails)
  specs.push_back({"builtin_vae_64_rms_rope24",
                   make_random_case(104, 261, 32, 32, 64, true, flash::Norm::rms, 1e-5f, 24, flash::Mask::full, {0, 131, 132, 261}),
                   1.5e-2});
  // 5. No-prepare fast path (Norm::none, rope=nullptr, kv_out=nullptr)
  specs.push_back({"builtin_noprep_64",
                   make_random_case(105, 133, 8, 8, 64, false, flash::Norm::none, 0.f, 0, flash::Mask::full, {0, 133}),
                   1.5e-2});

  for (const auto& sp : specs) {
    const auto oracle = run_fp64_oracle(sp.c);
    const auto got = run_gpu(sp.c);
    const auto err = per_head_rel_l2(got, oracle.data(), sp.c.rows, sp.c.q_heads, sp.c.head_dim);
    const auto hash = fnv1a_bf16(got);
    std::printf("  %-26s med=%.5e max=%.5e bar=%.2e hash=%016llx\n", sp.name, err.median, err.max, sp.bar,
                (unsigned long long)hash);
    check_or_die(std::isfinite(err.max) && err.max <= sp.bar, std::string(sp.name) + " exceeded FP64 oracle bar");
    // Regression bit-lock hashes per GPU (one causal, one vision, one decoder)
    const int cc = gpu::read(0).cc;
    if (cc == 86 || cc == 89) {
      if (std::strcmp(sp.name, "builtin_lm_causal_195") == 0)
        check_or_die(hash == 0xc7d62ec80adfb4d8ull, "regression bit-lock mismatch on builtin_lm_causal_195 (sm_86/sm_89)");
      if (std::strcmp(sp.name, "builtin_vision_72_1row") == 0)
        check_or_die(hash == 0x5ea9bd2eb22d12e9ull, "regression bit-lock mismatch on builtin_vision_72_1row (sm_86/sm_89)");
      if (std::strcmp(sp.name, "builtin_vae_64_rms_rope24") == 0)
        check_or_die(hash == 0xc5c3989b58dedb7eull, "regression bit-lock mismatch on builtin_vae_64_rms_rope24 (sm_86/sm_89)");
    }
  }
}

void test_isolation_and_batch_identity() {
  std::printf("=== Bit-exact segment isolation & prefix batch identity ===\n");

  // 1. LM 2880 split as prefix 926 + suffix 1954 vs single 2880 call, AND suffix alone vs 3rd of 4 clips (bit-exact!)
  {
    const int p_rows = 926, c_rows = 1954, full_rows = p_rows + c_rows;
    auto full = make_random_case(2026, full_rows, 64, 8, 128, false, flash::Norm::rms_weight, 1e-6f, 64, flash::Mask::causal,
                                 {0, full_rows});
    const auto out_full = run_gpu(full);

    // Split call: prefix 926 -> kv_out, then suffix 1954 alone reading prefix
    HostCase split = full;
    split.rows = c_rows;
    split.prefix_rows = p_rows;
    split.segments = {0, c_rows};
    split.prefix_qkv.assign(full.qkv.begin(), full.qkv.begin() + std::size_t(p_rows) * full.row_stride);
    split.prefix_rope.assign(full.rope.begin(), full.rope.begin() + std::size_t(p_rows) * 64);
    split.qkv.assign(full.qkv.begin() + std::size_t(p_rows) * full.row_stride, full.qkv.end());
    split.rope.assign(full.rope.begin() + std::size_t(p_rows) * 64, full.rope.end());
    const auto out_split_alone = run_gpu(split);

    // Compare suffix of one-call vs split-call (both BF16)
    std::vector<double> full_suffix(std::size_t(c_rows) * 64 * 128);
    const std::size_t off = std::size_t(p_rows) * 64 * 128;
    for (std::size_t i = 0; i < full_suffix.size(); ++i) full_suffix[i] = double(float(out_full[off + i]));
    const auto diff = per_head_rel_l2(out_split_alone, full_suffix.data(), c_rows, 64, 128);
    std::printf("  LM split(926+1954) vs single(2880): med=%.5e max=%.5e\n", diff.median, diff.max);
    check_or_die(diff.max <= 5e-3, "LM prefix split diverged from single-call 2880");

    // Place the exact same suffix clip as the 3rd of 4 clips (index 2) in a 4-clip batch!
    HostCase batch = split;
    batch.rows = 4 * c_rows;
    batch.segments = {0, c_rows, 2 * c_rows, 3 * c_rows, 4 * c_rows};
    Rng rng(7777);
    batch.qkv.resize(std::size_t(batch.rows) * batch.row_stride);
    for (auto& x : batch.qkv) x = __float2bfloat16_rn(rng.gauss());
    batch.rope.resize(std::size_t(batch.rows) * 64);
    for (int cl = 0; cl < 4; ++cl)
      std::copy(split.rope.begin(), split.rope.end(), batch.rope.begin() + std::size_t(cl) * c_rows * 64);
    // Copy target clip into slot 2 (3rd clip)
    std::copy(split.qkv.begin(), split.qkv.end(), batch.qkv.begin() + std::size_t(2 * c_rows) * batch.row_stride);
    const auto out_batch = run_gpu(batch);

    const std::size_t clip_elems = std::size_t(c_rows) * 64 * 128;
    const bool exact = std::memcmp(out_split_alone.data(), out_batch.data() + 2 * clip_elems, clip_elems * 2) == 0;
    std::printf("  LM clip 3 of 4 bit-identical to solo: %s (hash=%016llx)\n", exact ? "YES" : "NO",
                (unsigned long long)fnv1a_bf16(out_split_alone));
    check_or_die(exact, "LM 4-clip batch clip 3 is NOT bit-identical to solo clip");
  }

  // 2. VAE decoder isolation: 1 segment of 1797 rows alone vs segment 13 among 24 different segments
  {
    const int tile = 1797;
    auto solo = make_random_case(3030, tile, 32, 32, 64, true, flash::Norm::rms, 1e-5f, 24, flash::Mask::full, {0, tile});
    const auto out_solo = run_gpu(solo);

    HostCase b24 = solo;
    b24.rows = 24 * tile;
    b24.segments.resize(25);
    for (int i = 0; i <= 24; ++i) b24.segments[i] = i * tile;
    Rng rng(3031);
    b24.qkv.resize(std::size_t(b24.rows) * b24.row_stride);
    for (auto& x : b24.qkv) x = __float2bfloat16_rn(rng.gauss());
    b24.rope.resize(std::size_t(b24.rows) * 24);
    for (int i = 0; i < 24; ++i)
      std::copy(solo.rope.begin(), solo.rope.end(), b24.rope.begin() + std::size_t(i) * tile * 24);
    const int slot = 13;
    std::copy(solo.qkv.begin(), solo.qkv.end(), b24.qkv.begin() + std::size_t(slot * tile) * b24.row_stride);
    const auto out_b24 = run_gpu(b24);

    const std::size_t elems = std::size_t(tile) * 32 * 64;
    const bool exact = std::memcmp(out_solo.data(), out_b24.data() + slot * elems, elems * 2) == 0;
    std::printf("  VAE decoder tile %d of 24 bit-identical to solo: %s (hash=%016llx)\n", slot, exact ? "YES" : "NO",
                (unsigned long long)fnv1a_bf16(out_solo));
    check_or_die(exact, "VAE decoder 24-tile batch is NOT bit-identical to solo tile");
  }

  // 3. Vision isolation: 960-row segment alone vs segment 2 inside [3672, 960, 960, 960, 960]
  {
    const int seg_len = 960;
    auto solo = make_random_case(4040, seg_len, 16, 16, 72, false, flash::Norm::none, 0.f, 36, flash::Mask::full, {0, seg_len});
    const auto out_solo = run_gpu(solo);

    HostCase multi = solo;
    multi.segments = {0, 3672, 4632, 5592, 6552, 7512};
    multi.rows = 7512;
    Rng rng(4041);
    multi.qkv.resize(std::size_t(multi.rows) * multi.row_stride);
    for (auto& x : multi.qkv) x = __float2bfloat16_rn(rng.gauss());
    multi.rope.resize(std::size_t(multi.rows) * 36);
    for (auto& cs : multi.rope) cs = make_float2(1.f, 0.f);
    std::copy(solo.qkv.begin(), solo.qkv.end(), multi.qkv.begin() + std::size_t(4632) * multi.row_stride);
    std::copy(solo.rope.begin(), solo.rope.end(), multi.rope.begin() + std::size_t(4632) * 36);
    const auto out_multi = run_gpu(multi);

    const std::size_t elems = std::size_t(seg_len) * 16 * 72;
    const bool exact = std::memcmp(out_solo.data(), out_multi.data() + std::size_t(4632) * 16 * 72, elems * 2) == 0;
    std::printf("  Vision 960-row seg 2 of 5 bit-identical to solo: %s (hash=%016llx)\n", exact ? "YES" : "NO",
                (unsigned long long)fnv1a_bf16(out_solo));
    check_or_die(exact, "Vision segment isolation is NOT bit-identical");
  }

  // 4. uniform_seg_len with non-divisible tail + trailing empty segment (D=64 Br=128 full & D=128 Br=64 causal)
  {
    struct UniformSpec {
      const char* name;
      int rows;
      int seg_len;
      int seg_count;
      int qh;
      int kvh;
      int D;
      flash::Mask mask;
    };
    const UniformSpec uspecs[] = {
        {"uniform_tail_d64_full", 285, 130, 4, 8, 8, 64, flash::Mask::full},
        {"uniform_tail_d128_causal", 150, 70, 3, 8, 4, 128, flash::Mask::causal},
    };
    for (const auto& u : uspecs) {
      std::vector<std::int32_t> oracle_segs = {0};
      for (int s = 0; s < u.seg_count; ++s) {
        const int sb = std::min(u.rows, s * u.seg_len);
        const int se = std::min(u.rows, sb + u.seg_len);
        if (se > sb) oracle_segs.push_back(se);
      }
      HostCase c = make_random_case(5050 + u.D, u.rows, u.qh, u.kvh, u.D, false, flash::Norm::none, 0.f, 0, u.mask,
                                    oracle_segs);
      const auto oracle = run_fp64_oracle(c);

      DevBuf<__nv_bfloat16> d_qkv(c.qkv.size()), d_out(std::size_t(u.rows) * u.qh * u.D);
      d_qkv.upload(c.qkv.data(), c.qkv.size());
      flash::Args a{};
      a.q = d_qkv.ptr;
      a.k = d_qkv.ptr + c.k_offset;
      a.v = d_qkv.ptr + c.v_offset;
      a.row_stride = c.row_stride;
      a.head_stride = c.head_stride;
      a.rows = u.rows;
      a.q_heads = u.qh;
      a.kv_heads = u.kvh;
      a.head_dim = u.D;
      a.mask = u.mask;
      a.segment_count = u.seg_count;
      a.uniform_seg_len = u.seg_len;
      a.out = d_out.ptr;
      flash::attend(a, nullptr);
      CUDA_CHECK(cudaDeviceSynchronize());

      std::vector<__nv_bfloat16> got(std::size_t(u.rows) * u.qh * u.D);
      d_out.download(got.data(), got.size());
      const auto err = per_head_rel_l2(got, oracle.data(), u.rows, u.qh, u.D);
      std::printf("  %-26s med=%.5e max=%.5e\n", u.name, err.median, err.max);
      check_or_die(std::isfinite(err.max) && err.max <= 1.5e-2,
                   std::string(u.name) + " exceeded FP64 oracle bar");
    }
  }
}

fs::path find_repo_root() {
  fs::path p = fs::current_path();
  for (int i = 0; i < 6; ++i) {
    if (fs::exists(p / "results/R3-TE")) return p;
    if (!p.has_parent_path()) break;
    p = p.parent_path();
  }
  return fs::current_path();
}

void test_golden_files() {
  const fs::path data_root = check::data_root();
  if (data_root.empty()) {
    std::printf("=== Golden files skipped (H3_DATA is not set) ===\n");
    return;
  }
  const fs::path gdir = data_root / "R3-TE/flash";
  const fs::path bar_path = find_repo_root() / "results/R3-TE/flash-errors-4090.json";
  if (!fs::exists(gdir) || !fs::exists(bar_path)) {
    std::printf("=== Golden files skipped (missing %s or %s) ===\n", gdir.c_str(), bar_path.c_str());
    return;
  }

  std::printf("=== Golden cases from %s (bars: %s) ===\n", gdir.c_str(), bar_path.c_str());
  json bars;
  {
    std::ifstream f(bar_path);
    f >> bars;
  }

  for (auto& [name, meta] : bars["cases"].items()) {
    const fs::path sf_path = gdir / (name + ".safetensors");
    if (!fs::exists(sf_path)) {
      std::printf("  [skip missing] %s\n", name.c_str());
      continue;
    }
    Safetensors sf(sf_path);
    HostCase c;
    c.rows = meta["rows"].get<int>();
    c.q_heads = meta["q_heads"].get<int>();
    c.kv_heads = meta["kv_heads"].get<int>();
    c.head_dim = meta["head_dim"].get<int>();
    const bool interleaved = meta.contains("head_stride") && meta["head_stride"].get<int>() == 3 * c.head_dim;
    c.row_stride = meta.value("row_stride", long(c.q_heads + 2 * c.kv_heads) * c.head_dim);
    c.head_stride = meta.value("head_stride", c.head_dim);
    c.k_offset = interleaved ? c.head_dim : long(c.q_heads) * c.head_dim;
    c.v_offset = interleaved ? 2 * c.head_dim : long(c.q_heads + c.kv_heads) * c.head_dim;
    const std::string nm = meta["norm"].get<std::string>();
    c.norm = (nm == "rms") ? flash::Norm::rms : (nm == "rms_weight" ? flash::Norm::rms_weight : flash::Norm::none);
    c.eps = meta["eps"].get<float>();
    c.rope_pairs = meta["rope_pairs"].get<int>();
    c.mask = (meta["mask"].get<std::string>() == "causal") ? flash::Mask::causal : flash::Mask::full;
    c.prefix_rows = meta.value("prefix_rows", 0);

    auto copy_bf16 = [&](const char* key) {
      const auto& t = sf.at(key);
      std::vector<__nv_bfloat16> out(t.bytes / 2);
      std::memcpy(out.data(), t.data, t.bytes);
      return out;
    };
    auto copy_f2 = [&](const char* key) {
      const auto& t = sf.at(key);
      std::vector<float2> out(t.bytes / sizeof(float2));
      std::memcpy(out.data(), t.data, t.bytes);
      return out;
    };
    c.qkv = copy_bf16("qkv");
    if (c.norm == flash::Norm::rms_weight) {
      c.q_norm = copy_bf16("q_norm");
      c.k_norm = copy_bf16("k_norm");
    }
    if (c.rope_pairs > 0) c.rope = copy_f2("rope");
    {
      const auto& ts = sf.at("segments");
      c.segments.resize(ts.bytes / 4);
      std::memcpy(c.segments.data(), ts.data, ts.bytes);
    }
    if (c.prefix_rows > 0) {
      c.prefix_qkv = copy_bf16("prefix_qkv");
      if (c.rope_pairs > 0) c.prefix_rope = copy_f2("prefix_rope");
    }

    const auto got = run_gpu(c);
    const auto& torc = sf.at("oracle");
    const auto* orc = reinterpret_cast<const float*>(torc.data);
    const auto err = per_head_rel_l2(got, orc, c.rows, c.q_heads, c.head_dim);
    const double ref_med = meta["sdpa_error"]["median"].get<double>();
    const double ref_max = meta["sdpa_error"]["max"].get<double>();
    const double med_bar = ref_med * 1.10 + 1e-6;
    const double max_bar = ref_max * 1.10 + 1e-6;
    const auto hash = fnv1a_bf16(got);
    std::printf("  %-18s med=%.5e (bar %.5e) max=%.5e (bar %.5e) hash=%016llx\n", name.c_str(), err.median, med_bar, err.max,
                max_bar, (unsigned long long)hash);
    check_or_die(std::isfinite(err.max) && err.median <= med_bar && err.max <= max_bar,
                 name + " exceeded reference SDPA error bar (+10%)");
  }
}

void run_benchmarks() {
  std::printf("=== Speed benchmarks (median of 5 after 2 warm-ups) ===\n");
  auto bench = [](const char* label, const flash::Args& a, const std::vector<__nv_bfloat16>& init_qkv, double flops) {
    // Re-upload qkv before every call so in-place prepare never compounds across iterations
    DevBuf<__nv_bfloat16> d_clean(init_qkv.size());
    d_clean.upload(init_qkv.data(), init_qkv.size());
    auto reset = [&] { CUDA_CHECK(cudaMemcpy(a.q, d_clean.ptr, init_qkv.size() * 2, cudaMemcpyDeviceToDevice)); };

    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    for (int i = 0; i < 2; ++i) {
      reset();
      flash::attend(a, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times(5);
    for (int i = 0; i < 5; ++i) {
      reset();
      CUDA_CHECK(cudaDeviceSynchronize());
      CUDA_CHECK(cudaEventRecord(s));
      flash::attend(a, nullptr);
      CUDA_CHECK(cudaEventRecord(e));
      CUDA_CHECK(cudaEventSynchronize(e));
      CUDA_CHECK(cudaEventElapsedTime(&times[i], s, e));
    }
    std::sort(times.begin(), times.end());
    const float med_ms = times[2];
    const double tflops = flops / (double(med_ms) * 1e9);
    std::printf("  %-34s %7.3f ms   %7.2f TFLOPS\n", label, med_ms, tflops);
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
  };

  // 1. LM causal 2880 (64/8 x 128)
  {
    auto c = make_random_case(9001, 2880, 64, 8, 128, false, flash::Norm::rms_weight, 1e-6f, 64, flash::Mask::causal, {0, 2880});
    DevBuf<__nv_bfloat16> dqkv(c.qkv.size()), dqn(128), dkn(128), dout(std::size_t(2880) * 64 * 128);
    DevBuf<float2> drope(c.rope.size());
    dqn.upload(c.q_norm.data(), 128);
    dkn.upload(c.k_norm.data(), 128);
    drope.upload(c.rope.data(), c.rope.size());
    flash::Args a{.q = dqkv.ptr, .k = dqkv.ptr + c.k_offset, .v = dqkv.ptr + c.v_offset, .row_stride = c.row_stride,
                  .head_stride = c.head_stride, .rows = 2880, .q_heads = 64, .kv_heads = 8, .head_dim = 128,
                  .norm = flash::Norm::rms_weight, .q_norm = dqn.ptr, .k_norm = dkn.ptr, .eps = 1e-6f, .rope = drope.ptr,
                  .rope_pairs = 64, .mask = flash::Mask::causal, .out = dout.ptr};
    const double flops = 2.0 * 2880.0 * 2880.0 * 128.0 * 64.0;
    bench("LM 2880 causal (prep+attn)", a, c.qkv, flops);
    a.norm = flash::Norm::none;
    a.rope = nullptr;
    a.rope_pairs = 0;
    bench("LM 2880 causal (attn only)", a, c.qkv, flops);
  }

  // 2. LM prefix 926 + 4 x 1954 clips
  {
    auto c = make_random_case(9002, 4 * 1954, 64, 8, 128, false, flash::Norm::rms_weight, 1e-6f, 64, flash::Mask::causal,
                              {0, 1954, 3908, 5862, 7816}, 926);
    DevBuf<__nv_bfloat16> dqkv(c.qkv.size()), dqn(128), dkn(128), dout(std::size_t(c.rows) * 64 * 128);
    DevBuf<__nv_bfloat16> dprefix(std::size_t(2) * 8 * 926 * 128);
    DevBuf<float2> drope(c.rope.size());
    DevBuf<std::int32_t> dsegs(c.segments.size());
    dqn.upload(c.q_norm.data(), 128);
    dkn.upload(c.k_norm.data(), 128);
    drope.upload(c.rope.data(), c.rope.size());
    dsegs.upload(c.segments.data(), c.segments.size());
    flash::Args a{.q = dqkv.ptr, .k = dqkv.ptr + c.k_offset, .v = dqkv.ptr + c.v_offset, .row_stride = c.row_stride,
                  .head_stride = c.head_stride, .rows = c.rows, .q_heads = 64, .kv_heads = 8, .head_dim = 128,
                  .norm = flash::Norm::rms_weight, .q_norm = dqn.ptr, .k_norm = dkn.ptr, .eps = 1e-6f, .rope = drope.ptr,
                  .rope_pairs = 64, .mask = flash::Mask::causal, .segments = dsegs.ptr, .segment_count = 4,
                  .prefix = dprefix.ptr, .prefix_rows = 926, .out = dout.ptr};
    const double flops = 4.0 * (4.0 * 1954.0 * 926.0 + 2.0 * 1954.0 * 1954.0) * 128.0 * 64.0;
    bench("LM prefix 926 + 4x1954 (prep+attn)", a, c.qkv, flops);
  }

  // 3. Vision segments [3672, 960, 960, 960, 960] (16 x 72)
  {
    auto c = make_random_case(9003, 7512, 16, 16, 72, false, flash::Norm::none, 0.f, 36, flash::Mask::full,
                              {0, 3672, 4632, 5592, 6552, 7512});
    DevBuf<__nv_bfloat16> dqkv(c.qkv.size()), dout(std::size_t(c.rows) * 16 * 72);
    DevBuf<float2> drope(c.rope.size());
    DevBuf<std::int32_t> dsegs(c.segments.size());
    drope.upload(c.rope.data(), c.rope.size());
    dsegs.upload(c.segments.data(), c.segments.size());
    flash::Args a{.q = dqkv.ptr, .k = dqkv.ptr + c.k_offset, .v = dqkv.ptr + c.v_offset, .row_stride = c.row_stride,
                  .head_stride = c.head_stride, .rows = c.rows, .q_heads = 16, .kv_heads = 16, .head_dim = 72,
                  .norm = flash::Norm::none, .rope = drope.ptr, .rope_pairs = 36, .mask = flash::Mask::full,
                  .segments = dsegs.ptr, .segment_count = 5, .out = dout.ptr};
    const double flops = (4.0 * 3672.0 * 3672.0 + 4.0 * 4.0 * 960.0 * 960.0) * 72.0 * 16.0;
    bench("Vision [3672,960x4] d=72 (prep+a)", a, c.qkv, flops);
    a.rope = nullptr;
    a.rope_pairs = 0;
    bench("Vision [3672,960x4] d=72 (attn)", a, c.qkv, flops);
  }

  // 4. VAE decoder 24 x 1797 (32 x 64, interleaved [q|k|v], Norm::rms eps 1e-5, 24 RoPE pairs)
  {
    const int tile = 1797, batch = 24, rows = tile * batch;
    std::vector<std::int32_t> segs(batch + 1);
    for (int i = 0; i <= batch; ++i) segs[i] = i * tile;
    auto c = make_random_case(9004, rows, 32, 32, 64, true, flash::Norm::rms, 1e-5f, 24, flash::Mask::full, segs);
    DevBuf<__nv_bfloat16> dqkv(c.qkv.size()), dout(std::size_t(rows) * 32 * 64);
    DevBuf<float2> drope(c.rope.size());
    DevBuf<std::int32_t> dsegs(segs.size());
    drope.upload(c.rope.data(), c.rope.size());
    dsegs.upload(segs.data(), segs.size());
    flash::Args a{.q = dqkv.ptr, .k = dqkv.ptr + c.k_offset, .v = dqkv.ptr + c.v_offset, .row_stride = c.row_stride,
                  .head_stride = c.head_stride, .rows = rows, .q_heads = 32, .kv_heads = 32, .head_dim = 64,
                  .norm = flash::Norm::rms, .eps = 1e-5f, .rope = drope.ptr, .rope_pairs = 24, .mask = flash::Mask::full,
                  .segments = dsegs.ptr, .segment_count = batch, .out = dout.ptr};
    const double flops = double(batch) * 4.0 * double(tile) * double(tile) * 64.0 * 32.0;
    bench("VAE 24x1797 d=64 (prep+attn)", a, c.qkv, flops);
    a.norm = flash::Norm::none;
    a.rope = nullptr;
    a.rope_pairs = 0;
    bench("VAE 24x1797 d=64 (attn only)", a, c.qkv, flops);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const auto facts = gpu::read(0);
  std::printf("GPU cc=%d sms=%d smem_per_sm=%zu KB\n", facts.cc, facts.sms, facts.smem_per_sm / 1024);

  if (argc > 1 && std::strcmp(argv[1], "--isolation") == 0) {
    test_isolation_and_batch_identity();
    std::printf("PASS: kernels_flash (isolation)\n");
    return 0;
  }

  test_builtin_oracles();
  test_isolation_and_batch_identity();
  test_golden_files();
  if (std::getenv("H3_BENCH") && std::string(std::getenv("H3_BENCH")) == "1") run_benchmarks();
  std::printf("PASS: kernels_flash\n");
  return 0;
}
