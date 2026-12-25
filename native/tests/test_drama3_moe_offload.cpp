#include "models/drama3/moe_offload.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace h3::drama3;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
}

template <class Fn>
void require_throws(Fn&& fn, const std::string& msg) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  if (!threw) throw std::runtime_error("Expected exception: " + msg);
}

float det_val(std::uint64_t seed) {
  seed += 0x9e3779b97f4a7c15ull;
  seed = (seed ^ (seed >> 30)) * 0xbf58476d1ce4e5b9ull;
  seed = (seed ^ (seed >> 27)) * 0x94d049bb133111ebull;
  seed ^= (seed >> 31);
  const double u = static_cast<double>(seed & 0xffffffffu) / 4294967296.0;
  return static_cast<float>(u * 2.0 - 1.0);
}

std::vector<float> naive_swiglu_fp64(const float* x, int num_tokens, int hidden_dim, int inter_dim,
                                     const float* w_gate, const float* w_up, const float* w_down) {
  std::vector<float> out(static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(hidden_dim),
                         0.0f);
  std::vector<double> act(static_cast<std::size_t>(inter_dim), 0.0);
  for (int t = 0; t < num_tokens; ++t) {
    const float* xr = x + static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden_dim);
    for (int i = 0; i < inter_dim; ++i) {
      double g = 0.0;
      double u = 0.0;
      const float* wg = w_gate + static_cast<std::size_t>(i) * static_cast<std::size_t>(hidden_dim);
      const float* wu = w_up + static_cast<std::size_t>(i) * static_cast<std::size_t>(hidden_dim);
      for (int h = 0; h < hidden_dim; ++h) {
        g += static_cast<double>(xr[h]) * static_cast<double>(wg[h]);
        u += static_cast<double>(xr[h]) * static_cast<double>(wu[h]);
      }
      act[static_cast<std::size_t>(i)] = (g / (1.0 + std::exp(-g))) * u;
    }
    float* yr = out.data() + static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden_dim);
    for (int h = 0; h < hidden_dim; ++h) {
      double s = 0.0;
      const float* wd = w_down + static_cast<std::size_t>(h) * static_cast<std::size_t>(inter_dim);
      for (int i = 0; i < inter_dim; ++i) {
        s += act[static_cast<std::size_t>(i)] * static_cast<double>(wd[i]);
      }
      yr[h] = static_cast<float>(s);
    }
  }
  return out;
}

// Mock symmetric int8-per-row quantized provider simulating an M2 quantized plugin (Q4_K_M / Q8_0).
class MockQuantWeightProvider final : public WeightProvider {
 public:
  MockQuantWeightProvider(int num_experts, int hidden_dim, int inter_dim, bool enable_direct_gemm)
      : num_experts_(num_experts), enable_direct_gemm_(enable_direct_gemm) {
    layout_.dtype = WeightDtype::q8_0;
    layout_.hidden_dim = hidden_dim;
    layout_.inter_dim = inter_dim;
    const std::size_t gate_bytes = mat_bytes(inter_dim, hidden_dim);
    const std::size_t down_bytes = mat_bytes(hidden_dim, inter_dim);
    layout_.gate_offset_bytes = 0;
    layout_.gate_bytes = gate_bytes;
    layout_.up_offset_bytes = align_up_bytes(gate_bytes, k_slot_align_bytes);
    layout_.up_bytes = gate_bytes;
    layout_.down_offset_bytes = align_up_bytes(layout_.up_offset_bytes + gate_bytes, k_slot_align_bytes);
    layout_.down_bytes = down_bytes;
    layout_.total_bytes = align_up_bytes(layout_.down_offset_bytes + down_bytes, k_slot_align_bytes);

    blobs_.resize(static_cast<std::size_t>(num_experts) * layout_.total_bytes, std::byte{0});
  }

  static std::size_t row_bytes(int cols) noexcept {
    return sizeof(float) + static_cast<std::size_t>(cols) * sizeof(std::int8_t);
  }

  static std::size_t mat_bytes(int rows, int cols) noexcept {
    return static_cast<std::size_t>(rows) * row_bytes(cols);
  }

  void set_matrix(int expert_id, std::size_t offset, const float* src, int rows, int cols,
                  std::vector<float>* out_dequant_ref = nullptr) {
    std::byte* dst =
        blobs_.data() + static_cast<std::size_t>(expert_id) * layout_.total_bytes + offset;
    if (out_dequant_ref != nullptr) {
      out_dequant_ref->resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols));
    }
    const std::size_t stride = row_bytes(cols);
    for (int r = 0; r < rows; ++r) {
      const float* row_in = src + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
      float amax = 0.0f;
      for (int c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(row_in[c]));
      const float scale = amax > 0.0f ? (amax / 127.0f) : 1.0f;
      std::byte* row_out = dst + static_cast<std::size_t>(r) * stride;
      std::memcpy(row_out, &scale, sizeof(float));
      auto* q = reinterpret_cast<std::int8_t*>(row_out + sizeof(float));
      for (int c = 0; c < cols; ++c) {
        const int v = static_cast<int>(std::lround(row_in[c] / scale));
        const int clamped = std::max(-127, std::min(127, v));
        q[c] = static_cast<std::int8_t>(clamped);
        if (out_dequant_ref != nullptr) {
          (*out_dequant_ref)[static_cast<std::size_t>(r) * static_cast<std::size_t>(cols) +
                             static_cast<std::size_t>(c)] = static_cast<float>(clamped) * scale;
        }
      }
    }
  }

  ExpertWeightLayout expert_layout(ExpertKey key) const override {
    require(key.layer_idx == 0 && key.expert_id >= 0 && key.expert_id < num_experts_,
            "MockQuantWeightProvider: key out of range");
    return layout_;
  }

  bool read_expert_packed(ExpertKey key, std::byte* dst, std::size_t dst_bytes) const override {
    if (key.layer_idx != 0 || key.expert_id < 0 || key.expert_id >= num_experts_ ||
        dst == nullptr || dst_bytes < layout_.total_bytes) {
      return false;
    }
    std::memcpy(dst, blobs_.data() + static_cast<std::size_t>(key.expert_id) * layout_.total_bytes,
                layout_.total_bytes);
    return true;
  }

  bool dequantize_matrix_f32(const TensorSlice& src, float* dst_f32,
                             std::size_t dst_elems) const override {
    if (src.dtype != WeightDtype::q8_0 || src.data == nullptr || dst_f32 == nullptr) return false;
    const std::size_t elems = static_cast<std::size_t>(src.rows) * static_cast<std::size_t>(src.cols);
    if (dst_elems < elems || src.bytes < mat_bytes(src.rows, src.cols)) return false;
    const std::size_t stride = row_bytes(src.cols);
    for (int r = 0; r < src.rows; ++r) {
      const std::byte* row_ptr = src.data + static_cast<std::size_t>(r) * stride;
      float scale = 0.0f;
      std::memcpy(&scale, row_ptr, sizeof(float));
      const auto* q = reinterpret_cast<const std::int8_t*>(row_ptr + sizeof(float));
      float* out_row = dst_f32 + static_cast<std::size_t>(r) * static_cast<std::size_t>(src.cols);
      for (int c = 0; c < src.cols; ++c) {
        out_row[c] = static_cast<float>(q[c]) * scale;
      }
    }
    ++dequant_calls;
    return true;
  }

  bool try_expert_gemm_cpu(const TensorSlice& weight, const float* x_mk, int m,
                           float* y_mn) const override {
    if (!enable_direct_gemm_ || weight.dtype != WeightDtype::q8_0) return false;
    const std::size_t stride = row_bytes(weight.cols);
    for (int t = 0; t < m; ++t) {
      const float* x_row = x_mk + static_cast<std::size_t>(t) * static_cast<std::size_t>(weight.cols);
      float* y_row = y_mn + static_cast<std::size_t>(t) * static_cast<std::size_t>(weight.rows);
      for (int r = 0; r < weight.rows; ++r) {
        const std::byte* row_ptr = weight.data + static_cast<std::size_t>(r) * stride;
        float scale = 0.0f;
        std::memcpy(&scale, row_ptr, sizeof(float));
        const auto* q = reinterpret_cast<const std::int8_t*>(row_ptr + sizeof(float));
        double acc = 0.0;
        for (int c = 0; c < weight.cols; ++c) {
          acc += static_cast<double>(x_row[c]) * static_cast<double>(q[c]);
        }
        y_row[r] = static_cast<float>(acc * static_cast<double>(scale));
      }
    }
    ++direct_gemm_calls;
    return true;
  }

  mutable std::uint64_t dequant_calls = 0;
  mutable std::uint64_t direct_gemm_calls = 0;

 private:
  int num_experts_ = 0;
  bool enable_direct_gemm_ = false;
  ExpertWeightLayout layout_{};
  std::vector<std::byte> blobs_;
};

void test_router_topk_256_math() {
  constexpr int E = 256;
  constexpr int K = 8;
  constexpr int T = 16;

  std::vector<float> logits(static_cast<std::size_t>(T) * E);
  for (int t = 0; t < T; ++t) {
    for (int e = 0; e < E; ++e) {
      logits[static_cast<std::size_t>(t) * E + e] = 3.5f * det_val(static_cast<std::uint64_t>(t * 1009 + e * 37));
    }
  }

  RouterConfig cfg{};
  cfg.num_experts = E;
  cfg.top_k = K;
  cfg.normalize_weights = true;
  cfg.route_scale = 1.0f;
  cfg.temperature = 1.0f;

  RouteOutput out{};
  RouterLoadStats stats{};
  route_topk_cpu(logits.data(), T, cfg, out, &stats);

  require(out.num_tokens == T && out.top_k == K, "route output shape mismatch");
  require(stats.total_tokens == T, "stats total_tokens mismatch");
  require(stats.active_experts > 0 && stats.active_experts <= E, "active_experts out of range");

  for (int t = 0; t < T; ++t) {
    std::vector<double> probs(E);
    double m = -1e300;
    for (int e = 0; e < E; ++e) m = std::max(m, static_cast<double>(logits[static_cast<std::size_t>(t) * E + e]));
    double sum = 0.0;
    for (int e = 0; e < E; ++e) {
      probs[e] = std::exp(static_cast<double>(logits[static_cast<std::size_t>(t) * E + e]) - m);
      sum += probs[e];
    }
    for (int e = 0; e < E; ++e) probs[e] /= sum;

    std::vector<int> idx(E);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) {
      return probs[a] != probs[b] ? probs[a] > probs[b] : a < b;
    });

    double top_sum = 0.0;
    for (int k = 0; k < K; ++k) top_sum += probs[idx[k]];

    double w_sum = 0.0;
    for (int k = 0; k < K; ++k) {
      require(out.expert_at(t, k) == idx[k], "router top-k expert_id mismatch");
      const double expected_w = probs[idx[k]] / top_sum;
      const double diff = std::fabs(static_cast<double>(out.weight_at(t, k)) - expected_w);
      require(diff < 1e-6, "router normalized weight mismatch");
      w_sum += out.weight_at(t, k);
    }
    require(std::fabs(w_sum - 1.0) < 1e-5, "normalized weights must sum to 1");
  }

  // Extreme logits stability + deterministic tie-breaking.
  std::vector<float> extreme(E, -1000.0f);
  extreme[42] = 1000.0f;
  extreme[17] = 1000.0f;
  extreme[99] = 1000.0f;
  extreme[5] = 1000.0f;
  extreme[128] = 999.0f;
  extreme[200] = 999.0f;
  extreme[3] = 999.0f;
  extreme[255] = 999.0f;
  extreme[10] = 999.0f;
  RouteOutput ext_out{};
  route_topk_cpu(extreme.data(), 1, cfg, ext_out, nullptr);
  const int expected_tie[K] = {5, 17, 42, 99, 3, 10, 128, 200};
  for (int k = 0; k < K; ++k) {
    require(ext_out.expert_at(0, k) == expected_tie[k], "tie-break ordering mismatch");
    require(std::isfinite(ext_out.weight_at(0, k)), "extreme logit produced non-finite weight");
  }

  // Unnormalized + route_scale check.
  RouterConfig unnorm_cfg = cfg;
  unnorm_cfg.normalize_weights = false;
  unnorm_cfg.route_scale = 2.5f;
  RouteOutput unnorm_out{};
  route_topk_cpu(logits.data(), 1, unnorm_cfg, unnorm_out, nullptr);
  double raw_sum = 0.0;
  for (int k = 0; k < K; ++k) raw_sum += unnorm_out.weight_at(0, k);
  require(raw_sum > 0.0 && raw_sum < 2.5, "unnormalized route_scale range check failed");

  // Perfectly uniform load stats check (aux_loss == 1.0, max_over_mean == 1.0).
  std::vector<float> uniform_logits(static_cast<std::size_t>(E) * E, 0.0f);
  for (int t = 0; t < E; ++t) {
    for (int k = 0; k < K; ++k) {
      uniform_logits[static_cast<std::size_t>(t) * E + ((t + k) % E)] = 10.0f;
    }
  }
  RouterLoadStats u_stats{};
  RouteOutput u_out{};
  route_topk_cpu(uniform_logits.data(), E, cfg, u_out, &u_stats);
  require(u_stats.active_experts == E, "uniform routing must activate all 256 experts");
  require(std::fabs(u_stats.max_over_mean_load - 1.0) < 1e-6, "uniform max_over_mean_load != 1.0");
  require(std::fabs(u_stats.load_balance_aux_loss - 1.0) < 1e-4, "uniform aux loss != 1.0");

  // Collapsed routing check (all tokens route to experts 0..7).
  std::vector<float> collapsed(static_cast<std::size_t>(32) * E, -5.0f);
  for (int t = 0; t < 32; ++t) {
    for (int k = 0; k < K; ++k) collapsed[static_cast<std::size_t>(t) * E + k] = 5.0f;
  }
  RouterLoadStats c_stats{};
  route_topk_cpu(collapsed.data(), 32, cfg, u_out, &c_stats);
  require(c_stats.active_experts == K, "collapsed active_experts != top_k");
  require(std::fabs(c_stats.max_over_mean_load - 32.0) < 1e-6, "collapsed max_over_mean_load != 32");
  require(c_stats.load_balance_aux_loss > 30.0, "collapsed aux loss must reflect severe imbalance");
}

void test_expert_cache_lru_tight_budget() {
  const ExpertWeightLayout layout = make_dense_expert_layout(16, 24, WeightDtype::fp32);
  InMemoryWeightProvider provider(2, 16, layout);
  for (int layer = 0; layer < 2; ++layer) {
    for (int e = 0; e < 16; ++e) {
      std::byte* ptr = provider.mutable_expert_bytes(ExpertKey{layer, e});
      std::memset(ptr, (layer * 31 + e + 1) & 0xff, layout.total_bytes);
    }
  }

  ExpertCacheConfig cfg{};
  cfg.slot_bytes = layout.total_bytes;
  cfg.vram_budget_bytes = layout.total_bytes * 4;
  cfg.reserved_vram_bytes = std::size_t(4) * 1024u * 1024u * 1024u;
  cfg.pinned_host_budget_bytes = layout.total_bytes * 6;
  cfg.max_slots_override = 4;
  cfg.backend = Backend::cpu;

  ExpertCache cache(cfg);
  require(cache.capacity_slots() == 4, "expected 4 cache slots");

  // Preload 6 experts into bounded host backing store (7th must cleanly stop at budget).
  std::vector<ExpertKey> preload_keys;
  for (int e = 0; e < 8; ++e) preload_keys.push_back(ExpertKey{0, e});
  const int loaded = cache.preload_host_store(preload_keys.data(), 8, provider);
  require(loaded == 6, "host backing store should cap at 6 experts");
  require(cache.has_host_backing(ExpertKey{0, 5}), "expert 5 should be host-backed");
  require(!cache.has_host_backing(ExpertKey{0, 6}), "expert 6 should exceed host budget");

  // Cold fill 0, 1, 2, 3 -> 4 misses, 0 evictions.
  for (int e = 0; e < 4; ++e) {
    auto lease = cache.acquire(ExpertKey{0, e}, provider);
    require(lease.valid(), "lease invalid");
    const auto first_byte = static_cast<unsigned char>(lease.view.base[0]);
    require(first_byte == static_cast<unsigned char>(e + 1), "slot payload corrupted");
  }
  auto st = cache.stats();
  require(st.misses == 4 && st.hits == 0 && st.evictions == 0 && st.occupied_slots == 4,
          "cold fill stats mismatch");

  // Touch 0 -> hit; LRU order becomes MRU [0, 3, 2, 1] LRU.
  {
    auto lease = cache.acquire(ExpertKey{0, 0}, provider);
    require(lease.valid(), "touch 0 failed");
  }
  st = cache.stats();
  require(st.hits == 1 && st.misses == 4 && st.evictions == 0, "hit stats mismatch");

  // Acquire 4 -> evicts LRU victim 1.
  {
    auto lease = cache.acquire(ExpertKey{0, 4}, provider);
    require(lease.valid(), "acquire 4 failed");
  }
  require(!cache.contains(ExpertKey{0, 1}), "LRU victim 1 should have been evicted");
  require(cache.contains(ExpertKey{0, 0}) && cache.contains(ExpertKey{0, 2}) &&
              cache.contains(ExpertKey{0, 3}) && cache.contains(ExpertKey{0, 4}),
          "resident set after eviction mismatch");
  require(cache.stats().evictions == 1, "expected 1 eviction");

  // Pin 2, 3, 4; acquiring 5 must evict unpinned 0 even though 0 is not tail.
  {
    auto p2 = cache.acquire(ExpertKey{0, 2}, provider);
    auto p3 = cache.acquire(ExpertKey{0, 3}, provider);
    auto p4 = cache.acquire(ExpertKey{0, 4}, provider);
    require(cache.stats().pinned_slots == 3, "pinned_slots should be 3");
    auto p5 = cache.acquire(ExpertKey{0, 5}, provider);
    require(!cache.contains(ExpertKey{0, 0}), "only unpinned slot 0 should be evicted");
    require(cache.stats().pinned_slots == 4, "pinned_slots should be 4");

    // All 4 slots pinned -> acquiring 6 must fail closed without corrupting residents.
    require_throws([&]() { (void)cache.acquire(ExpertKey{0, 6}, provider); },
                   "all slots pinned should throw");
    require(cache.contains(ExpertKey{0, 2}) && cache.contains(ExpertKey{0, 3}) &&
                cache.contains(ExpertKey{0, 4}) && cache.contains(ExpertKey{0, 5}),
            "pinned slots corrupted after failed eviction");
  }
  require(cache.stats().pinned_slots == 0, "all leases released -> pinned_slots must be 0");

  // Multi-layer key isolation: (layer=0, expert=2) vs (layer=1, expert=2).
  {
    auto l0 = cache.acquire(ExpertKey{0, 2}, provider);
    auto l1 = cache.acquire(ExpertKey{1, 2}, provider);
    require(l0.slot_idx != l1.slot_idx, "distinct layers collided on same cache slot");
    require(static_cast<unsigned char>(l0.view.base[0]) == static_cast<unsigned char>(3),
            "layer 0 payload wrong");
    require(static_cast<unsigned char>(l1.view.base[0]) == static_cast<unsigned char>(34),
            "layer 1 payload wrong");
  }

  // 20 GiB RTX 3090 VRAM ceiling must be enforced fail-closed.
  ExpertCacheConfig over_budget = cfg;
  over_budget.reserved_vram_bytes = std::size_t(12) * 1024u * 1024u * 1024u;
  over_budget.vram_budget_bytes = std::size_t(9) * 1024u * 1024u * 1024u;
  require_throws([&]() { ExpertCache bad(over_budget); }, "exceeding 20 GiB VRAM must throw");

  cache.reset_stats();
  require(cache.stats().lookups == 0 && cache.stats().evictions == 0, "reset_stats failed");
}

void test_swiglu_numerical_accuracy() {
  constexpr int T = 4;
  constexpr int H = 32;
  constexpr int I = 48;

  std::vector<float> x(T * H);
  std::vector<float> w_gate(I * H);
  std::vector<float> w_up(I * H);
  std::vector<float> w_down(H * I);
  for (int i = 0; i < T * H; ++i) x[i] = 0.75f * det_val(100 + i);
  for (int i = 0; i < I * H; ++i) {
    w_gate[i] = 0.5f * det_val(2000 + i);
    w_up[i] = 0.5f * det_val(5000 + i);
    w_down[i] = 0.5f * det_val(9000 + i);
  }

  std::vector<float> s_gate, s_up, s_deq;
  std::vector<float> y(T * H, 0.0f);

  // 1) FP32 exact accuracy vs FP64 naive reference.
  {
    const ExpertWeightLayout layout = make_dense_expert_layout(H, I, WeightDtype::fp32);
    InMemoryWeightProvider prov(1, 1, layout);
    std::byte* base = prov.mutable_expert_bytes(ExpertKey{0, 0});
    std::memcpy(base + layout.gate_offset_bytes, w_gate.data(), layout.gate_bytes);
    std::memcpy(base + layout.up_offset_bytes, w_up.data(), layout.up_bytes);
    std::memcpy(base + layout.down_offset_bytes, w_down.data(), layout.down_bytes);

    swiglu_expert_ffn_cpu(x.data(), T, prov.host_packed_view(ExpertKey{0, 0}), &prov, y.data(),
                          s_gate, s_up, s_deq);
    const std::vector<float> ref =
        naive_swiglu_fp64(x.data(), T, H, I, w_gate.data(), w_up.data(), w_down.data());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < y.size(); ++i) max_err = std::max(max_err, std::fabs(y[i] - ref[i]));
    require(max_err < 1e-5f, "FP32 SwiGLU max_err too large: " + std::to_string(max_err));
  }

  // 2) BF16 accuracy vs FP64 oracle on BF16-rounded weights.
  {
    const ExpertWeightLayout layout = make_dense_expert_layout(H, I, WeightDtype::bf16);
    InMemoryWeightProvider prov(1, 1, layout);
    std::byte* base = prov.mutable_expert_bytes(ExpertKey{0, 0});
    std::vector<float> g_q(I * H), u_q(I * H), d_q(H * I);
    auto pack_bf16 = [](const std::vector<float>& src, std::byte* dst, std::vector<float>& decoded) {
      for (std::size_t i = 0; i < src.size(); ++i) {
        const std::uint16_t b = f32_to_bf16_bits(src[i]);
        std::memcpy(dst + i * sizeof(std::uint16_t), &b, sizeof(std::uint16_t));
        decoded[i] = bf16_bits_to_f32(b);
      }
    };
    pack_bf16(w_gate, base + layout.gate_offset_bytes, g_q);
    pack_bf16(w_up, base + layout.up_offset_bytes, u_q);
    pack_bf16(w_down, base + layout.down_offset_bytes, d_q);

    swiglu_expert_ffn_cpu(x.data(), T, prov.host_packed_view(ExpertKey{0, 0}), &prov, y.data(),
                          s_gate, s_up, s_deq);
    const std::vector<float> ref =
        naive_swiglu_fp64(x.data(), T, H, I, g_q.data(), u_q.data(), d_q.data());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < y.size(); ++i) max_err = std::max(max_err, std::fabs(y[i] - ref[i]));
    require(max_err < 1e-5f, "BF16 SwiGLU max_err too large: " + std::to_string(max_err));
  }

  // 3) FP16 accuracy vs FP64 oracle on FP16-rounded weights.
  {
    const ExpertWeightLayout layout = make_dense_expert_layout(H, I, WeightDtype::fp16);
    InMemoryWeightProvider prov(1, 1, layout);
    std::byte* base = prov.mutable_expert_bytes(ExpertKey{0, 0});
    std::vector<float> g_q(I * H), u_q(I * H), d_q(H * I);
    auto pack_fp16 = [](const std::vector<float>& src, std::byte* dst, std::vector<float>& decoded) {
      for (std::size_t i = 0; i < src.size(); ++i) {
        const std::uint16_t b = f32_to_fp16_bits(src[i]);
        std::memcpy(dst + i * sizeof(std::uint16_t), &b, sizeof(std::uint16_t));
        decoded[i] = fp16_bits_to_f32(b);
      }
    };
    pack_fp16(w_gate, base + layout.gate_offset_bytes, g_q);
    pack_fp16(w_up, base + layout.up_offset_bytes, u_q);
    pack_fp16(w_down, base + layout.down_offset_bytes, d_q);

    swiglu_expert_ffn_cpu(x.data(), T, prov.host_packed_view(ExpertKey{0, 0}), &prov, y.data(),
                          s_gate, s_up, s_deq);
    const std::vector<float> ref =
        naive_swiglu_fp64(x.data(), T, H, I, g_q.data(), u_q.data(), d_q.data());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < y.size(); ++i) max_err = std::max(max_err, std::fabs(y[i] - ref[i]));
    require(max_err < 1e-5f, "FP16 SwiGLU max_err too large: " + std::to_string(max_err));
  }

  // 4) Custom quantized WeightProvider: both dequantize_matrix_f32 and try_expert_gemm_cpu paths.
  for (bool direct_gemm : {false, true}) {
    MockQuantWeightProvider qprov(1, H, I, direct_gemm);
    const ExpertWeightLayout qlay = qprov.expert_layout(ExpertKey{0, 0});
    std::vector<float> g_q, u_q, d_q;
    qprov.set_matrix(0, qlay.gate_offset_bytes, w_gate.data(), I, H, &g_q);
    qprov.set_matrix(0, qlay.up_offset_bytes, w_up.data(), I, H, &u_q);
    qprov.set_matrix(0, qlay.down_offset_bytes, w_down.data(), H, I, &d_q);

    std::vector<std::byte> packed(qlay.total_bytes);
    require(qprov.read_expert_packed(ExpertKey{0, 0}, packed.data(), packed.size()),
            "quant read_expert_packed failed");
    ExpertWeightsView view{ExpertKey{0, 0}, packed.data(), qlay, false};
    swiglu_expert_ffn_cpu(x.data(), T, view, &qprov, y.data(), s_gate, s_up, s_deq);

    if (direct_gemm) {
      require(qprov.direct_gemm_calls == 3 && qprov.dequant_calls == 0,
              "direct quantized GEMM hook was not invoked");
    } else {
      require(qprov.dequant_calls == 3 && qprov.direct_gemm_calls == 0,
              "dequantize_matrix_f32 hook was not invoked");
    }
    const std::vector<float> ref =
        naive_swiglu_fp64(x.data(), T, H, I, g_q.data(), u_q.data(), d_q.data());
    float max_err = 0.0f;
    for (std::size_t i = 0; i < y.size(); ++i) max_err = std::max(max_err, std::fabs(y[i] - ref[i]));
    require(max_err < 1e-5f, "Quantized SwiGLU max_err too large: " + std::to_string(max_err));
  }
}

void test_moe_engine_end_to_end_256_experts() {
  constexpr int E = 256;
  constexpr int K = 8;
  constexpr int H = 32;
  constexpr int I = 48;
  constexpr int T = 6;

  const ExpertWeightLayout layout = make_dense_expert_layout(H, I, WeightDtype::fp32);
  InMemoryWeightProvider provider(1, E, layout);

  std::vector<std::vector<float>> all_gate(E, std::vector<float>(I * H));
  std::vector<std::vector<float>> all_up(E, std::vector<float>(I * H));
  std::vector<std::vector<float>> all_down(E, std::vector<float>(H * I));
  for (int e = 0; e < E; ++e) {
    for (int i = 0; i < I * H; ++i) {
      all_gate[e][i] = 0.25f * det_val(static_cast<std::uint64_t>(e) * 100003ull + i);
      all_up[e][i] = 0.25f * det_val(static_cast<std::uint64_t>(e) * 200003ull + i);
      all_down[e][i] = 0.25f * det_val(static_cast<std::uint64_t>(e) * 300007ull + i);
    }
    std::byte* base = provider.mutable_expert_bytes(ExpertKey{0, e});
    std::memcpy(base + layout.gate_offset_bytes, all_gate[e].data(), layout.gate_bytes);
    std::memcpy(base + layout.up_offset_bytes, all_up[e].data(), layout.up_bytes);
    std::memcpy(base + layout.down_offset_bytes, all_down[e].data(), layout.down_bytes);
  }

  std::vector<float> hidden(T * H);
  for (int i = 0; i < T * H; ++i) hidden[i] = 0.6f * det_val(7777 + i);

  std::vector<float> gate_w(E * H);
  std::vector<float> gate_b(E);
  for (int i = 0; i < E * H; ++i) gate_w[i] = 0.4f * det_val(88888 + i);
  for (int e = 0; e < E; ++e) gate_b[e] = 0.1f * det_val(99999 + e);

  // Brute-force FP64 oracle for all T tokens.
  std::vector<float> logits_ref(T * E);
  compute_router_logits_cpu(hidden.data(), gate_w.data(), gate_b.data(), T, H, E, logits_ref.data());
  RouterConfig rcfg{};
  rcfg.num_experts = E;
  rcfg.top_k = K;
  RouteOutput ref_route{};
  route_topk_cpu(logits_ref.data(), T, rcfg, ref_route, nullptr);

  std::vector<float> ref_out(T * H, 0.0f);
  for (int t = 0; t < T; ++t) {
    for (int k = 0; k < K; ++k) {
      const int eid = ref_route.expert_at(t, k);
      const float w = ref_route.weight_at(t, k);
      const std::vector<float> ey = naive_swiglu_fp64(
          hidden.data() + static_cast<std::size_t>(t) * H, 1, H, I,
          all_gate[eid].data(), all_up[eid].data(), all_down[eid].data());
      for (int h = 0; h < H; ++h) ref_out[static_cast<std::size_t>(t) * H + h] += w * ey[h];
    }
  }

  // Test 3 cache budgets: extreme 1-slot, tight 12-slot (heavy evictions), and resident 256-slot.
  std::vector<float> prev_out;
  for (int slots : {1, 12, 256}) {
    MoeEngineConfig ecfg{};
    ecfg.router = rcfg;
    ecfg.hidden_dim = H;
    ecfg.inter_dim = I;
    ecfg.enable_prefetch = true;
    ecfg.cache.slot_bytes = layout.total_bytes;
    ecfg.cache.vram_budget_bytes = layout.total_bytes * static_cast<std::size_t>(slots);
    ecfg.cache.pinned_host_budget_bytes = layout.total_bytes * 64;
    ecfg.cache.max_slots_override = slots;
    ecfg.cache.prefetch_depth = 2;
    ecfg.cache.backend = Backend::cpu;

    MoeOffloadEngine engine(ecfg);
    std::vector<int> preload_ids(32);
    std::iota(preload_ids.begin(), preload_ids.end(), 0);
    require(engine.preload_experts(0, preload_ids.data(), 32, provider) == 32,
            "preload_experts count mismatch");

    std::vector<float> out(T * H, 0.0f);
    RouteOutput route{};
    RouterLoadStats load_stats{};
    engine.forward_from_gate_cpu(0, hidden.data(), gate_w.data(), gate_b.data(), T, provider,
                                 out.data(), &route, &load_stats);

    float max_err = 0.0f;
    for (std::size_t i = 0; i < out.size(); ++i) {
      max_err = std::max(max_err, std::fabs(out[i] - ref_out[i]));
    }
    require(max_err < 1e-4f, "MoE 256-expert output error too large for slots=" +
                                 std::to_string(slots) + ": " + std::to_string(max_err));

    if (!prev_out.empty()) {
      for (std::size_t i = 0; i < out.size(); ++i) {
        require(std::fabs(out[i] - prev_out[i]) < 1e-6f,
                "Cache slot budget altered numerical output");
      }
    }
    prev_out = out;

    const ExpertCacheStats cs = engine.cache_stats();
    require(cs.pinned_slots == 0, "leaked pinned slot after forward_cpu");
    if (slots == 256) {
      require(cs.evictions == 0, "256-slot cache should have zero evictions");
    } else if (slots == 1) {
      require(cs.evictions > 0, "1-slot cache must exercise eviction path");
    }

    // Also verify single-token autoregressive decode (T=1).
    std::vector<float> out1(H, 0.0f);
    engine.forward_cpu(0, hidden.data(), logits_ref.data(), 1, provider, out1.data());
    float max_err_t1 = 0.0f;
    for (int h = 0; h < H; ++h) max_err_t1 = std::max(max_err_t1, std::fabs(out1[h] - ref_out[h]));
    require(max_err_t1 < 1e-4f, "T=1 decode mismatch");
  }
}

void test_bounds_and_invalid_inputs() {
  // Odd non-SIMD dimensions + sentinel guard bands before/after output buffer.
  constexpr int E = 13;
  constexpr int K = 3;
  constexpr int H = 17;
  constexpr int I = 23;
  constexpr int T = 5;
  constexpr float kSentinel = 123456.25f;

  const ExpertWeightLayout layout = make_dense_expert_layout(H, I, WeightDtype::fp32);
  InMemoryWeightProvider provider(1, E, layout);
  for (int e = 0; e < E; ++e) {
    std::byte* base = provider.mutable_expert_bytes(ExpertKey{0, e});
    auto fill = [&](std::size_t off, int n, std::uint64_t seed) {
      std::vector<float> tmp(static_cast<std::size_t>(n));
      for (int i = 0; i < n; ++i) tmp[static_cast<std::size_t>(i)] = 0.2f * det_val(seed + i);
      std::memcpy(base + off, tmp.data(), static_cast<std::size_t>(n) * sizeof(float));
    };
    fill(layout.gate_offset_bytes, I * H, static_cast<std::uint64_t>(e) * 1000 + 1);
    fill(layout.up_offset_bytes, I * H, static_cast<std::uint64_t>(e) * 1000 + 500);
    fill(layout.down_offset_bytes, H * I, static_cast<std::uint64_t>(e) * 1000 + 900);
  }

  MoeEngineConfig ecfg{};
  ecfg.router.num_experts = E;
  ecfg.router.top_k = K;
  ecfg.hidden_dim = H;
  ecfg.inter_dim = I;
  ecfg.cache.slot_bytes = layout.total_bytes;
  ecfg.cache.vram_budget_bytes = layout.total_bytes * 3;
  ecfg.cache.max_slots_override = 3;
  ecfg.cache.backend = Backend::cpu;

  MoeOffloadEngine engine(ecfg);
  std::vector<float> x(T * H, 0.5f);
  std::vector<float> logits(T * E);
  for (int i = 0; i < T * E; ++i) logits[i] = det_val(4242 + i);

  constexpr std::size_t kGuard = 64;
  std::vector<float> guarded_out(kGuard + T * H + kGuard, kSentinel);
  engine.forward(0, x.data(), logits.data(), T, provider, guarded_out.data() + kGuard);

  for (std::size_t i = 0; i < kGuard; ++i) {
    require(guarded_out[i] == kSentinel, "buffer underflow detected before output");
    require(guarded_out[kGuard + T * H + i] == kSentinel, "buffer overflow detected after output");
  }
  for (int i = 0; i < T * H; ++i) {
    require(std::isfinite(guarded_out[kGuard + i]), "non-finite MoE output");
  }

  // Invalid configurations & null pointers must fail closed.
  RouterConfig bad_r{};
  bad_r.num_experts = 0;
  RouteOutput dummy_route{};
  require_throws([&]() { route_topk_cpu(logits.data(), 1, bad_r, dummy_route); },
                 "num_experts == 0");
  bad_r.num_experts = 8;
  bad_r.top_k = 9;
  require_throws([&]() { route_topk_cpu(logits.data(), 1, bad_r, dummy_route); },
                 "top_k > num_experts");
  bad_r.top_k = 2;
  bad_r.temperature = 0.0f;
  require_throws([&]() { route_topk_cpu(logits.data(), 1, bad_r, dummy_route); },
                 "temperature == 0");
  require_throws([&]() { engine.forward_cpu(0, nullptr, logits.data(), T, provider, guarded_out.data() + kGuard); },
                 "null hidden_states");
  require_throws([&]() { engine.forward_cpu(-1, x.data(), logits.data(), T, provider, guarded_out.data() + kGuard); },
                 "negative layer_idx");

  if (!MoeOffloadEngine::cuda_compiled()) {
    require_throws([&]() {
      engine.forward_cuda(0, x.data(), logits.data(), T, provider, guarded_out.data() + kGuard,
                          nullptr);
    }, "forward_cuda without CUDA must fail closed");
  }

  // Blocker #4 regression tests: provider dim mismatch, misaligned dense slice, truncated slice, overflow align.
  {
    const ExpertWeightLayout wrong_layout = make_dense_expert_layout(H + 1, I, WeightDtype::fp32);
    InMemoryWeightProvider wrong_provider(1, E, wrong_layout);
    for (int e = 0; e < E; ++e) {
      std::memset(wrong_provider.mutable_expert_bytes(ExpertKey{0, e}), 0, wrong_layout.total_bytes);
    }
    MoeEngineConfig mismatch_cfg = ecfg;
    mismatch_cfg.cache.slot_bytes = wrong_layout.total_bytes;
    mismatch_cfg.cache.vram_budget_bytes = wrong_layout.total_bytes * 3;
    MoeOffloadEngine mismatch_engine(mismatch_cfg);
    require_throws([&]() {
      mismatch_engine.forward_cpu(0, x.data(), logits.data(), T, wrong_provider,
                                  guarded_out.data() + kGuard);
    }, "provider hidden_dim mismatch must fail closed");

    std::vector<std::byte> raw_buf(layout.total_bytes + 8, std::byte{0});
    TensorSlice misaligned{raw_buf.data() + 1, layout.gate_bytes, I, H, WeightDtype::fp32};
    require_throws([&]() { validate_dense_slice_for_backend(misaligned, I, H); },
                   "misaligned fp32 slice must fail closed");

    TensorSlice truncated{raw_buf.data(), layout.gate_bytes - 4, I, H, WeightDtype::fp32};
    require_throws([&]() { validate_dense_slice_for_backend(truncated, I, H); },
                   "truncated fp32 slice must fail closed");

    require_throws([&]() { (void)checked_align_up_bytes(std::numeric_limits<std::size_t>::max(), 256); },
                   "checked_align_up_bytes overflow must throw");

    ExpertCacheConfig ovf_cache = ecfg.cache;
    ovf_cache.slot_bytes = std::numeric_limits<std::size_t>::max();
    ovf_cache.vram_budget_bytes = std::numeric_limits<std::size_t>::max();
    ovf_cache.max_total_vram_bytes = std::numeric_limits<std::size_t>::max();
    require_throws([&]() { ExpertCache bad_cache(ovf_cache); },
                   "overflowing slot_bytes in ExpertCache must throw");
  }
}

}  // namespace

int main() {
  try {
    test_router_topk_256_math();
    std::printf("[PASS] test_router_topk_256_math\n");

    test_expert_cache_lru_tight_budget();
    std::printf("[PASS] test_expert_cache_lru_tight_budget\n");

    test_swiglu_numerical_accuracy();
    std::printf("[PASS] test_swiglu_numerical_accuracy\n");

    test_moe_engine_end_to_end_256_experts();
    std::printf("[PASS] test_moe_engine_end_to_end_256_experts\n");

    test_bounds_and_invalid_inputs();
    std::printf("[PASS] test_bounds_and_invalid_inputs\n");

    std::printf("test_drama3_moe_offload: ALL 5 SUITES PASSED\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_drama3_moe_offload FAILED: %s\n", e.what());
    return 1;
  }
}
