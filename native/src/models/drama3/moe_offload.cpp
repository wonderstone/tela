#include "models/drama3/moe_offload.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace h3::drama3 {
namespace {

constexpr bool is_power_of_two(std::size_t v) noexcept { return v > 0 && (v & (v - 1)) == 0; }

std::size_t next_power_of_two(std::size_t v) noexcept {
  std::size_t p = 1;
  while (p < v && p < (std::size_t(1) << 62)) p <<= 1;
  return p;
}

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("drama3: size overflow in ") + what);
  }
  return a * b;
}

std::size_t checked_add_size(std::size_t a, std::size_t b, const char* what) {
  if (b > std::numeric_limits<std::size_t>::max() - a) {
    throw std::overflow_error(std::string("drama3: size overflow in ") + what);
  }
  return a + b;
}

std::size_t hash_key(std::uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return static_cast<std::size_t>(x ^ (x >> 31));
}

bool builtin_dequantize_f32(const TensorSlice& src, float* dst_f32, std::size_t dst_elems) {
  if (src.data == nullptr || dst_f32 == nullptr || src.rows <= 0 || src.cols <= 0) return false;
  if (static_cast<std::size_t>(src.rows) >
      std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(src.cols)) {
    return false;
  }
  const std::size_t expected_elems =
      static_cast<std::size_t>(src.rows) * static_cast<std::size_t>(src.cols);
  if (dst_elems < expected_elems) return false;

  if (src.dtype == WeightDtype::fp32) {
    if (expected_elems > std::numeric_limits<std::size_t>::max() / sizeof(float)) return false;
    const std::size_t need_bytes = expected_elems * sizeof(float);
    if (src.bytes < need_bytes) return false;
    std::memcpy(dst_f32, src.data, need_bytes);
    return true;
  }
  if (src.dtype == WeightDtype::bf16) {
    if (expected_elems > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
      return false;
    }
    const std::size_t need_bytes = expected_elems * sizeof(std::uint16_t);
    if (src.bytes < need_bytes) return false;
    for (std::size_t i = 0; i < expected_elems; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src.data + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
      dst_f32[i] = bf16_bits_to_f32(bits);
    }
    return true;
  }
  if (src.dtype == WeightDtype::fp16) {
    if (expected_elems > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
      return false;
    }
    const std::size_t need_bytes = expected_elems * sizeof(std::uint16_t);
    if (src.bytes < need_bytes) return false;
    for (std::size_t i = 0; i < expected_elems; ++i) {
      std::uint16_t bits = 0;
      std::memcpy(&bits, src.data + i * sizeof(std::uint16_t), sizeof(std::uint16_t));
      dst_f32[i] = fp16_bits_to_f32(bits);
    }
    return true;
  }
  return false;
}

void dense_gemm_f32_cpu(const float* x_mk, const float* w_nk, float* y_mn, int m, int n, int k) {
  for (int row = 0; row < m; ++row) {
    const float* x_row = x_mk + static_cast<std::size_t>(row) * static_cast<std::size_t>(k);
    float* y_row = y_mn + static_cast<std::size_t>(row) * static_cast<std::size_t>(n);
    for (int col = 0; col < n; ++col) {
      const float* w_row = w_nk + static_cast<std::size_t>(col) * static_cast<std::size_t>(k);
      double acc = 0.0;
      for (int kk = 0; kk < k; ++kk) {
        acc += static_cast<double>(x_row[kk]) * static_cast<double>(w_row[kk]);
      }
      y_row[col] = static_cast<float>(acc);
    }
  }
}

void expert_linear_cpu(const TensorSlice& slice, const WeightProvider* provider, const float* x_mk,
                       int m, int expected_rows, int expected_cols, float* y_mn,
                       std::vector<float>& scratch_dequant) {
  if (slice.data == nullptr || x_mk == nullptr || y_mn == nullptr || m <= 0) {
    throw std::invalid_argument("drama3: invalid arguments to expert_linear_cpu");
  }
  if (slice.rows != expected_rows || slice.cols != expected_cols || slice.rows <= 0 ||
      slice.cols <= 0) {
    throw std::invalid_argument("drama3: expert weight slice dimensions mismatch");
  }
  if (dtype_elem_bytes(slice.dtype) > 0) {
    validate_dense_slice_for_backend(slice, expected_rows, expected_cols);
  }
  if (provider != nullptr && provider->try_expert_gemm_cpu(slice, x_mk, m, y_mn)) {
    return;
  }
  const std::size_t elems = checked_mul_size(static_cast<std::size_t>(slice.rows),
                                             static_cast<std::size_t>(slice.cols),
                                             "expert_linear_cpu elems");
  if (slice.dtype == WeightDtype::fp32) {
    const auto* w_f32 = reinterpret_cast<const float*>(slice.data);
    dense_gemm_f32_cpu(x_mk, w_f32, y_mn, m, slice.rows, slice.cols);
    return;
  }

  if (scratch_dequant.size() < elems) scratch_dequant.resize(elems);
  const bool ok = provider != nullptr
                      ? provider->dequantize_matrix_f32(slice, scratch_dequant.data(), elems)
                      : builtin_dequantize_f32(slice, scratch_dequant.data(), elems);
  if (!ok) {
    throw std::runtime_error("drama3: failed to dequantize expert weight slice");
  }
  dense_gemm_f32_cpu(x_mk, scratch_dequant.data(), y_mn, m, slice.rows, slice.cols);
}

}  // namespace

void validate_router_config(const RouterConfig& cfg) {
  if (cfg.num_experts < 1 || cfg.num_experts > k_max_experts) {
    throw std::invalid_argument("drama3::RouterConfig: num_experts out of range");
  }
  if (cfg.top_k < 1 || cfg.top_k > cfg.num_experts || cfg.top_k > k_max_top_k) {
    throw std::invalid_argument("drama3::RouterConfig: top_k out of range");
  }
  if (!std::isfinite(cfg.temperature) || cfg.temperature <= 0.0f) {
    throw std::invalid_argument("drama3::RouterConfig: temperature must be finite and > 0");
  }
  if (!std::isfinite(cfg.route_scale)) {
    throw std::invalid_argument("drama3::RouterConfig: route_scale must be finite");
  }
}

void validate_expert_layout(const ExpertWeightLayout& layout, std::size_t max_slot_bytes) {
  if (layout.hidden_dim <= 0 || layout.inter_dim <= 0 || layout.total_bytes == 0) {
    throw std::invalid_argument("drama3: invalid expert weight layout dimensions");
  }
  if (layout.total_bytes > max_slot_bytes) {
    throw std::invalid_argument("drama3: expert payload exceeds cache slot_bytes");
  }
  auto fits = [&](std::size_t off, std::size_t bytes) {
    return bytes > 0 && off <= layout.total_bytes && bytes <= layout.total_bytes - off;
  };
  if (!fits(layout.gate_offset_bytes, layout.gate_bytes) ||
      !fits(layout.up_offset_bytes, layout.up_bytes) ||
      !fits(layout.down_offset_bytes, layout.down_bytes)) {
    throw std::invalid_argument("drama3: expert tensor slice out of layout bounds");
  }
  const std::size_t elem_bytes = dtype_elem_bytes(layout.dtype);
  if (elem_bytes > 0) {
    const std::size_t mat_elems = checked_mul_size(static_cast<std::size_t>(layout.hidden_dim),
                                                   static_cast<std::size_t>(layout.inter_dim),
                                                   "validate_expert_layout mat_elems");
    const std::size_t need_bytes =
        checked_mul_size(mat_elems, elem_bytes, "validate_expert_layout mat_bytes");
    if (layout.gate_bytes < need_bytes || layout.up_bytes < need_bytes ||
        layout.down_bytes < need_bytes) {
      throw std::invalid_argument("drama3: dense expert tensor slice smaller than dims require");
    }
    if ((layout.gate_offset_bytes % elem_bytes) != 0 ||
        (layout.up_offset_bytes % elem_bytes) != 0 ||
        (layout.down_offset_bytes % elem_bytes) != 0) {
      throw std::invalid_argument("drama3: dense expert tensor slice offset is misaligned");
    }
  }
}

void validate_expert_view_for_engine(const ExpertWeightsView& view, int expected_hidden_dim,
                                     int expected_inter_dim) {
  if (view.base == nullptr) {
    throw std::invalid_argument("drama3: expert weights view has null base pointer");
  }
  if (expected_hidden_dim <= 0 || expected_inter_dim <= 0) {
    throw std::invalid_argument("drama3: invalid expected engine dimensions");
  }
  if (view.layout.hidden_dim != expected_hidden_dim ||
      view.layout.inter_dim != expected_inter_dim) {
    throw std::invalid_argument(
        "drama3: provider expert layout hidden_dim/inter_dim does not match engine config");
  }
  validate_expert_layout(view.layout, view.layout.total_bytes);
  if (dtype_elem_bytes(view.layout.dtype) > 0) {
    validate_dense_slice_for_backend(view.gate_slice(), expected_inter_dim, expected_hidden_dim);
    validate_dense_slice_for_backend(view.up_slice(), expected_inter_dim, expected_hidden_dim);
    validate_dense_slice_for_backend(view.down_slice(), expected_hidden_dim, expected_inter_dim);
  }
}

void validate_dense_slice_for_backend(const TensorSlice& slice, int expected_rows,
                                      int expected_cols) {
  if (slice.data == nullptr) {
    throw std::invalid_argument("drama3: dense tensor slice has null data pointer");
  }
  if (expected_rows <= 0 || expected_cols <= 0 || slice.rows != expected_rows ||
      slice.cols != expected_cols) {
    throw std::invalid_argument("drama3: dense tensor slice shape mismatch");
  }
  const std::size_t elem_bytes = dtype_elem_bytes(slice.dtype);
  if (elem_bytes == 0) {
    throw std::invalid_argument("drama3: non-dense dtype passed to dense slice validator");
  }
  const std::size_t req_align =
      (slice.dtype == WeightDtype::fp32) ? alignof(float) : alignof(std::uint16_t);
  if ((reinterpret_cast<std::uintptr_t>(slice.data) % req_align) != 0) {
    throw std::invalid_argument("drama3: dense tensor slice pointer is misaligned for dtype");
  }
  const std::size_t elems = checked_mul_size(static_cast<std::size_t>(slice.rows),
                                             static_cast<std::size_t>(slice.cols),
                                             "validate_dense_slice_for_backend elems");
  const std::size_t need_bytes =
      checked_mul_size(elems, elem_bytes, "validate_dense_slice_for_backend bytes");
  if (slice.bytes < need_bytes) {
    throw std::invalid_argument("drama3: dense tensor slice byte extent smaller than required");
  }
}

void RouterLoadStats::reset(int experts) {
  if (experts < 1 || experts > k_max_experts) {
    throw std::invalid_argument("drama3::RouterLoadStats::reset: experts out of range");
  }
  num_experts = experts;
  total_tokens = 0;
  token_counts.assign(static_cast<std::size_t>(experts), 0);
  prob_mass_sum.assign(static_cast<std::size_t>(experts), 0.0);
  load_balance_aux_loss = 0.0;
  entropy_sum = 0.0;
  entropy_mean = 0.0;
  max_over_mean_load = 0.0;
  active_experts = 0;
}

std::size_t dtype_elem_bytes(WeightDtype dtype) noexcept {
  switch (dtype) {
    case WeightDtype::fp32:
      return 4;
    case WeightDtype::bf16:
    case WeightDtype::fp16:
      return 2;
    case WeightDtype::q4_k_m:
    case WeightDtype::q8_0:
    case WeightDtype::custom_quant:
      return 0;
  }
  return 0;
}

std::size_t align_up_bytes(std::size_t bytes, std::size_t align_bytes) noexcept {
  if (align_bytes <= 1) return bytes;
  const std::size_t rem = bytes % align_bytes;
  if (rem == 0) return bytes;
  const std::size_t add = align_bytes - rem;
  if (bytes > std::numeric_limits<std::size_t>::max() - add) return 0;
  return bytes + add;
}

std::size_t checked_align_up_bytes(std::size_t bytes, std::size_t align_bytes) {
  if (align_bytes == 0) {
    throw std::invalid_argument("drama3::checked_align_up_bytes: alignment must be > 0");
  }
  if (align_bytes == 1) return bytes;
  const std::size_t rem = bytes % align_bytes;
  if (rem == 0) return bytes;
  const std::size_t add = align_bytes - rem;
  return checked_add_size(bytes, add, "checked_align_up_bytes");
}

ExpertWeightLayout make_dense_expert_layout(int hidden_dim, int inter_dim, WeightDtype dtype,
                                            std::size_t tensor_align_bytes) {
  const std::size_t elem_bytes = dtype_elem_bytes(dtype);
  if (hidden_dim <= 0 || inter_dim <= 0 || elem_bytes == 0 || !is_power_of_two(tensor_align_bytes)) {
    throw std::invalid_argument("drama3::make_dense_expert_layout: invalid dense layout args");
  }
  const std::size_t mat_elems = checked_mul_size(static_cast<std::size_t>(hidden_dim),
                                                 static_cast<std::size_t>(inter_dim),
                                                 "make_dense_expert_layout mat_elems");
  const std::size_t mat_bytes =
      checked_mul_size(mat_elems, elem_bytes, "make_dense_expert_layout mat_bytes");

  ExpertWeightLayout layout{};
  layout.dtype = dtype;
  layout.hidden_dim = hidden_dim;
  layout.inter_dim = inter_dim;
  layout.gate_offset_bytes = 0;
  layout.gate_bytes = mat_bytes;
  layout.up_offset_bytes = checked_align_up_bytes(
      checked_add_size(layout.gate_offset_bytes, layout.gate_bytes, "up_offset"),
      tensor_align_bytes);
  layout.up_bytes = mat_bytes;
  layout.down_offset_bytes = checked_align_up_bytes(
      checked_add_size(layout.up_offset_bytes, layout.up_bytes, "down_offset"),
      tensor_align_bytes);
  layout.down_bytes = mat_bytes;
  layout.total_bytes = checked_align_up_bytes(
      checked_add_size(layout.down_offset_bytes, layout.down_bytes, "total_bytes"),
      tensor_align_bytes);
  return layout;
}

float bf16_bits_to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float out = 0.0f;
  std::memcpy(&out, &u, sizeof(out));
  return out;
}

std::uint16_t f32_to_bf16_bits(float value) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &value, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
  }
  const std::uint32_t rounding = 0x7fffu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>((u + rounding) >> 16);
}

float fp16_bits_to_f32(std::uint16_t bits) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
  const std::uint32_t exp = (bits >> 10) & 0x1fu;
  const std::uint32_t mant = bits & 0x03ffu;
  std::uint32_t f_bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      f_bits = sign;
    } else {
      std::uint32_t m = mant;
      int e = -14;
      while ((m & 0x0400u) == 0) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      f_bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31) {
    f_bits = sign | 0x7f800000u | (mant << 13);
  } else {
    f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &f_bits, sizeof(out));
  return out;
}

std::uint16_t f32_to_fp16_bits(float value) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &value, sizeof(u));
  const std::uint16_t sign = static_cast<std::uint16_t>((u >> 16) & 0x8000u);
  const int exp = static_cast<int>((u >> 23) & 0xffu) - 127;
  const std::uint32_t mant = u & 0x007fffffu;

  if (exp == 128) {
    if (mant == 0) return static_cast<std::uint16_t>(sign | 0x7c00u);
    return static_cast<std::uint16_t>(sign | 0x7e00u | static_cast<std::uint16_t>(mant >> 13));
  }
  if (exp > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
  if (exp >= -14) {
    const std::uint32_t half_exp = static_cast<std::uint32_t>(exp + 15) << 10;
    const std::uint32_t round_bit = 0x00001000u;
    const std::uint32_t rounded = mant + round_bit;
    if ((rounded & 0x00800000u) != 0) {
      return static_cast<std::uint16_t>(sign | (half_exp + 0x0400u));
    }
    return static_cast<std::uint16_t>(sign | half_exp | (rounded >> 13));
  }
  if (exp < -24) return sign;
  const std::uint32_t full_mant = mant | 0x00800000u;
  const int shift = -14 - exp + 13;
  const std::uint32_t half_mant = (full_mant + (1u << (shift - 1))) >> shift;
  return static_cast<std::uint16_t>(sign | half_mant);
}

float silu_f32(float x) noexcept {
  const double dx = static_cast<double>(x);
  return static_cast<float>(dx / (1.0 + std::exp(-dx)));
}

bool WeightProvider::dequantize_matrix_f32(const TensorSlice& src, float* dst_f32,
                                           std::size_t dst_elems) const {
  return builtin_dequantize_f32(src, dst_f32, dst_elems);
}

InMemoryWeightProvider::InMemoryWeightProvider(int num_layers, int num_experts,
                                               const ExpertWeightLayout& layout)
    : num_layers_(num_layers), num_experts_(num_experts), layout_(layout) {
  if (num_layers <= 0 || num_experts <= 0) {
    throw std::invalid_argument("drama3::InMemoryWeightProvider: invalid layer/expert counts");
  }
  validate_expert_layout(layout, layout.total_bytes);
  const std::size_t total_experts = checked_mul_size(static_cast<std::size_t>(num_layers),
                                                     static_cast<std::size_t>(num_experts),
                                                     "InMemoryWeightProvider total_experts");
  const std::size_t storage_bytes =
      checked_mul_size(total_experts, layout.total_bytes, "InMemoryWeightProvider storage_bytes");
  storage_.assign(storage_bytes, std::byte{0});
  populated_.assign(total_experts, 0);
}

std::size_t InMemoryWeightProvider::expert_index(ExpertKey key) const {
  if (key.layer_idx < 0 || key.layer_idx >= num_layers_ || key.expert_id < 0 ||
      key.expert_id >= num_experts_) {
    throw std::out_of_range("drama3::InMemoryWeightProvider: expert key out of range");
  }
  return static_cast<std::size_t>(key.layer_idx) * static_cast<std::size_t>(num_experts_) +
         static_cast<std::size_t>(key.expert_id);
}

void InMemoryWeightProvider::set_expert_bytes(ExpertKey key, const std::byte* data,
                                              std::size_t bytes) {
  if (data == nullptr || bytes != layout_.total_bytes) {
    throw std::invalid_argument("drama3::InMemoryWeightProvider::set_expert_bytes: size mismatch");
  }
  const std::size_t idx = expert_index(key);
  std::memcpy(storage_.data() + idx * layout_.total_bytes, data, bytes);
  populated_[idx] = 1;
}

std::byte* InMemoryWeightProvider::mutable_expert_bytes(ExpertKey key) {
  const std::size_t idx = expert_index(key);
  populated_[idx] = 1;
  return storage_.data() + idx * layout_.total_bytes;
}

ExpertWeightLayout InMemoryWeightProvider::expert_layout(ExpertKey key) const {
  (void)expert_index(key);
  return layout_;
}

bool InMemoryWeightProvider::read_expert_packed(ExpertKey key, std::byte* dst,
                                                std::size_t dst_bytes) const {
  if (dst == nullptr || dst_bytes < layout_.total_bytes) return false;
  const std::size_t idx = expert_index(key);
  if (populated_[idx] == 0) return false;
  std::memcpy(dst, storage_.data() + idx * layout_.total_bytes, layout_.total_bytes);
  return true;
}

ExpertWeightsView InMemoryWeightProvider::host_packed_view(ExpertKey key) const {
  const std::size_t idx = expert_index(key);
  if (populated_[idx] == 0) return {};
  return ExpertWeightsView{key, storage_.data() + idx * layout_.total_bytes, layout_, false};
}

ExpertCache::Lease::~Lease() { release(); }

ExpertCache::Lease::Lease(Lease&& other) noexcept
    : cache(other.cache), slot_idx(other.slot_idx), view(other.view), stream(other.stream) {
  other.cache = nullptr;
  other.slot_idx = -1;
  other.view = {};
  other.stream = nullptr;
}

ExpertCache::Lease& ExpertCache::Lease::operator=(Lease&& other) noexcept {
  if (this != &other) {
    release();
    cache = other.cache;
    slot_idx = other.slot_idx;
    view = other.view;
    stream = other.stream;
    other.cache = nullptr;
    other.slot_idx = -1;
    other.view = {};
    other.stream = nullptr;
  }
  return *this;
}

void ExpertCache::Lease::release() noexcept {
  if (cache != nullptr && slot_idx >= 0) {
    cache->release_slot(slot_idx, stream);
  }
  cache = nullptr;
  slot_idx = -1;
  view = {};
  stream = nullptr;
}

ExpertCache::ExpertCache(const ExpertCacheConfig& cfg) : cfg_(cfg) {
  if (cfg_.slot_bytes == 0 || !is_power_of_two(cfg_.slot_align_bytes)) {
    throw std::invalid_argument("drama3::ExpertCache: invalid slot_bytes or slot_align_bytes");
  }
  if (cfg_.max_total_vram_bytes == 0 || cfg_.reserved_vram_bytes > cfg_.max_total_vram_bytes ||
      cfg_.vram_budget_bytes == 0 ||
      cfg_.vram_budget_bytes > cfg_.max_total_vram_bytes - cfg_.reserved_vram_bytes) {
    throw std::invalid_argument("drama3::ExpertCache: VRAM budget exceeds max_total_vram_bytes");
  }
  if (cfg_.prefetch_depth < 1) {
    throw std::invalid_argument("drama3::ExpertCache: prefetch_depth must be >= 1");
  }

  aligned_slot_bytes_ = checked_align_up_bytes(cfg_.slot_bytes, cfg_.slot_align_bytes);
  if (aligned_slot_bytes_ == 0) {
    throw std::overflow_error("drama3::ExpertCache: aligned slot_bytes overflow");
  }
  std::size_t computed_slots = cfg_.vram_budget_bytes / aligned_slot_bytes_;
  if (cfg_.max_slots_override > 0) {
    computed_slots = std::min(computed_slots, static_cast<std::size_t>(cfg_.max_slots_override));
  }
  if (computed_slots == 0 || computed_slots > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
    throw std::invalid_argument("drama3::ExpertCache: vram_budget_bytes cannot fit even one slot");
  }
  slot_count_ = static_cast<int>(computed_slots);

#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
  using_cuda_ = (cfg_.backend != Backend::cpu);
#else
  if (cfg_.backend == Backend::cuda) {
    throw std::runtime_error("drama3::ExpertCache: Backend::cuda requested but built without CUDA");
  }
  using_cuda_ = false;
#endif

  slots_.resize(static_cast<std::size_t>(slot_count_));
  for (int i = 0; i < slot_count_; ++i) {
    slots_[static_cast<std::size_t>(i)].next = (i + 1 < slot_count_) ? (i + 1) : -1;
  }
  free_head_ = 0;

  const std::size_t min_table_cap = checked_mul_size(static_cast<std::size_t>(slot_count_), 2u,
                                                     "ExpertCache hash table capacity");
  const std::size_t table_cap = next_power_of_two(std::max<std::size_t>(8, min_table_cap));
  if (table_cap < min_table_cap) {
    throw std::overflow_error("drama3::ExpertCache: hash table capacity overflow");
  }
  hash_table_.assign(table_cap, HashBucket{});
  hash_mask_ = table_cap - 1;

  stats_.capacity_slots = slot_count_;

  const std::size_t total_pool_bytes = checked_mul_size(
      static_cast<std::size_t>(slot_count_), aligned_slot_bytes_, "ExpertCache total_pool_bytes");
  if (using_cuda_) {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
    cuda_state_ = cuda_detail::create_cache_state(
        slot_count_, aligned_slot_bytes_, cfg_.prefetch_depth, cfg_.pinned_host_budget_bytes,
        stats_.vram_allocated_bytes, stats_.host_pinned_bytes);
    host_backing_cap_bytes_ = cuda_detail::cache_host_backing_cap_bytes(cuda_state_);
#endif
  } else {
    cpu_vram_sim_.assign(total_pool_bytes, std::byte{0});
    cpu_staging_.assign(aligned_slot_bytes_, std::byte{0});
    stats_.vram_allocated_bytes = total_pool_bytes;
    host_backing_cap_bytes_ = cfg_.pinned_host_budget_bytes;
    if (host_backing_cap_bytes_ > 0) {
      cpu_host_backing_.assign(host_backing_cap_bytes_, std::byte{0});
      stats_.host_pinned_bytes = host_backing_cap_bytes_;
    }
  }
}

ExpertCache::~ExpertCache() {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
  if (cuda_state_ != nullptr) {
    cuda_detail::destroy_cache_state(cuda_state_);
    cuda_state_ = nullptr;
  }
#else
  (void)cuda_state_;
#endif
}

int ExpertCache::hash_find(std::uint64_t packed_key) const noexcept {
  std::size_t idx = hash_key(packed_key) & hash_mask_;
  while (hash_table_[idx].occupied) {
    if (hash_table_[idx].packed_key == packed_key) return hash_table_[idx].slot_idx;
    idx = (idx + 1) & hash_mask_;
  }
  return -1;
}

void ExpertCache::hash_insert(std::uint64_t packed_key, int slot_idx) noexcept {
  std::size_t idx = hash_key(packed_key) & hash_mask_;
  while (hash_table_[idx].occupied) {
    if (hash_table_[idx].packed_key == packed_key) {
      hash_table_[idx].slot_idx = slot_idx;
      return;
    }
    idx = (idx + 1) & hash_mask_;
  }
  hash_table_[idx] = HashBucket{packed_key, slot_idx, true};
}

void ExpertCache::hash_erase(std::uint64_t packed_key) noexcept {
  std::size_t idx = hash_key(packed_key) & hash_mask_;
  while (hash_table_[idx].occupied && hash_table_[idx].packed_key != packed_key) {
    idx = (idx + 1) & hash_mask_;
  }
  if (!hash_table_[idx].occupied) return;

  // Backward-shift deletion preserves O(1) lookup with zero tombstones.
  std::size_t hole = idx;
  std::size_t scan = (hole + 1) & hash_mask_;
  while (hash_table_[scan].occupied) {
    const std::size_t ideal = hash_key(hash_table_[scan].packed_key) & hash_mask_;
    const std::size_t dist_scan = (scan - ideal) & hash_mask_;
    const std::size_t dist_hole = (hole - ideal) & hash_mask_;
    if (dist_hole < dist_scan) {
      hash_table_[hole] = hash_table_[scan];
      hole = scan;
    }
    scan = (scan + 1) & hash_mask_;
  }
  hash_table_[hole] = HashBucket{};
}

void ExpertCache::lru_detach(int slot_idx) noexcept {
  SlotEntry& entry = slots_[static_cast<std::size_t>(slot_idx)];
  if (entry.prev != -1) {
    slots_[static_cast<std::size_t>(entry.prev)].next = entry.next;
  } else {
    lru_head_ = entry.next;
  }
  if (entry.next != -1) {
    slots_[static_cast<std::size_t>(entry.next)].prev = entry.prev;
  } else {
    lru_tail_ = entry.prev;
  }
  entry.prev = -1;
  entry.next = -1;
}

void ExpertCache::lru_push_front(int slot_idx) noexcept {
  SlotEntry& entry = slots_[static_cast<std::size_t>(slot_idx)];
  entry.prev = -1;
  entry.next = lru_head_;
  if (lru_head_ != -1) {
    slots_[static_cast<std::size_t>(lru_head_)].prev = slot_idx;
  } else {
    lru_tail_ = slot_idx;
  }
  lru_head_ = slot_idx;
}

const std::byte* ExpertCache::find_host_backing(std::uint64_t packed_key,
                                                ExpertWeightLayout* out_layout) const noexcept {
  for (const HostBackingEntry& entry : host_entries_) {
    if (entry.packed_key == packed_key) {
      if (out_layout != nullptr) *out_layout = entry.layout;
      if (using_cuda_) {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
        return cuda_detail::cache_host_backing_ptr(cuda_state_, entry.offset_bytes);
#else
        return nullptr;
#endif
      }
      return cpu_host_backing_.data() + entry.offset_bytes;
    }
  }
  return nullptr;
}

std::byte* ExpertCache::cpu_slot_ptr(int slot_idx) noexcept {
  return cpu_vram_sim_.data() + static_cast<std::size_t>(slot_idx) * aligned_slot_bytes_;
}

const std::byte* ExpertCache::cpu_slot_ptr(int slot_idx) const noexcept {
  return cpu_vram_sim_.data() + static_cast<std::size_t>(slot_idx) * aligned_slot_bytes_;
}

bool ExpertCache::contains(ExpertKey key) const noexcept {
  return key.valid() && hash_find(key.packed()) >= 0;
}

bool ExpertCache::has_host_backing(ExpertKey key) const noexcept {
  return key.valid() && find_host_backing(key.packed()) != nullptr;
}

bool ExpertCache::register_host_expert(ExpertKey key, const WeightProvider& provider) {
  if (!key.valid()) throw std::invalid_argument("drama3::ExpertCache::register_host_expert: invalid key");
  const std::uint64_t packed = key.packed();
  if (find_host_backing(packed) != nullptr) return true;

  const ExpertWeightLayout layout = provider.expert_layout(key);
  validate_expert_layout(layout, aligned_slot_bytes_);

  if (host_backing_cap_bytes_ == 0 ||
      host_backing_used_bytes_ > host_backing_cap_bytes_ ||
      aligned_slot_bytes_ > host_backing_cap_bytes_ - host_backing_used_bytes_) {
    return false;
  }

  std::byte* dst = nullptr;
  if (using_cuda_) {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
    dst = cuda_detail::cache_host_backing_ptr(cuda_state_, host_backing_used_bytes_);
#endif
  } else {
    dst = cpu_host_backing_.data() + host_backing_used_bytes_;
  }
  if (dst == nullptr) return false;

  if (!provider.read_expert_packed(key, dst, layout.total_bytes)) {
    throw std::runtime_error("drama3::ExpertCache::register_host_expert: provider read failed");
  }
  host_entries_.push_back(HostBackingEntry{packed, host_backing_used_bytes_, layout});
  host_backing_used_bytes_ += aligned_slot_bytes_;
  return true;
}

int ExpertCache::preload_host_store(const ExpertKey* keys, int count,
                                    const WeightProvider& provider) {
  if (count < 0 || (count > 0 && keys == nullptr)) {
    throw std::invalid_argument("drama3::ExpertCache::preload_host_store: invalid keys span");
  }
  int loaded = 0;
  for (int i = 0; i < count; ++i) {
    if (!register_host_expert(keys[i], provider)) break;
    ++loaded;
  }
  return loaded;
}

int ExpertCache::allocate_or_evict_slot(ExpertKey incoming_key) {
  (void)incoming_key;
  if (free_head_ != -1) {
    const int slot_idx = free_head_;
    free_head_ = slots_[static_cast<std::size_t>(slot_idx)].next;
    slots_[static_cast<std::size_t>(slot_idx)].next = -1;
    slots_[static_cast<std::size_t>(slot_idx)].prev = -1;
    ++stats_.occupied_slots;
    return slot_idx;
  }

  int victim = lru_tail_;
  while (victim != -1 && slots_[static_cast<std::size_t>(victim)].pin_count > 0) {
    victim = slots_[static_cast<std::size_t>(victim)].prev;
  }
  if (victim == -1) {
    return -1;
  }

  SlotEntry& entry = slots_[static_cast<std::size_t>(victim)];
  lru_detach(victim);
  hash_erase(entry.key.packed());
  entry.occupied = false;
  entry.transfer_pending = false;
  entry.key = ExpertKey{};
  ++stats_.evictions;
  return victim;
}

int ExpertCache::lookup_or_load_slot(ExpertKey key, const WeightProvider& provider,
                                     StreamHandle stream, bool is_prefetch) {
  if (!key.valid()) {
    throw std::invalid_argument("drama3::ExpertCache: invalid ExpertKey");
  }
  if (using_cuda_) {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
    cuda_detail::cache_bind_or_check_stream(cuda_state_, stream);
#endif
  }
  const std::uint64_t packed = key.packed();
  const int existing = hash_find(packed);
  if (existing >= 0) {
    lru_detach(existing);
    lru_push_front(existing);
    if (!is_prefetch) {
      ++stats_.hits;
    }
    return existing;
  }

  ExpertWeightLayout layout{};
  const std::byte* host_backed = find_host_backing(packed, &layout);
  if (host_backed == nullptr) {
    layout = provider.expert_layout(key);
  }
  validate_expert_layout(layout, aligned_slot_bytes_);

  const int slot_idx = allocate_or_evict_slot(key);
  if (slot_idx < 0) {
    if (is_prefetch) return -1;
    throw std::runtime_error("drama3::ExpertCache: all slots are pinned; cannot evict");
  }

  try {
    if (using_cuda_) {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
      const std::byte* pinned_src = host_backed;
      if (pinned_src == nullptr) {
        std::byte* stage = cuda_detail::cache_next_staging_ptr(cuda_state_, stream);
        if (!provider.read_expert_packed(key, stage, layout.total_bytes)) {
          throw std::runtime_error("drama3::ExpertCache: provider read_expert_packed failed");
        }
        pinned_src = stage;
      }
      cuda_detail::cache_async_h2d_slot(cuda_state_, slot_idx, pinned_src, layout.total_bytes,
                                        stream);
      slots_[static_cast<std::size_t>(slot_idx)].transfer_pending = true;
#endif
    } else {
      std::byte* dst = cpu_slot_ptr(slot_idx);
      if (host_backed != nullptr) {
        std::memcpy(dst, host_backed, layout.total_bytes);
      } else {
        const ExpertWeightsView direct = provider.host_packed_view(key);
        if (direct.base != nullptr && !direct.on_device &&
            direct.layout.total_bytes == layout.total_bytes) {
          std::memcpy(dst, direct.base, layout.total_bytes);
        } else {
          if (!provider.read_expert_packed(key, cpu_staging_.data(), layout.total_bytes)) {
            throw std::runtime_error("drama3::ExpertCache: provider read_expert_packed failed");
          }
          std::memcpy(dst, cpu_staging_.data(), layout.total_bytes);
        }
      }
      slots_[static_cast<std::size_t>(slot_idx)].transfer_pending = false;
      (void)stream;
    }
  } catch (...) {
    SlotEntry& failed = slots_[static_cast<std::size_t>(slot_idx)];
    failed = SlotEntry{};
    failed.next = free_head_;
    free_head_ = slot_idx;
    --stats_.occupied_slots;
    throw;
  }

  SlotEntry& entry = slots_[static_cast<std::size_t>(slot_idx)];
  entry.key = key;
  entry.layout = layout;
  entry.occupied = true;
  hash_insert(packed, slot_idx);
  lru_push_front(slot_idx);

  if (is_prefetch) {
    ++stats_.prefetches;
  } else {
    ++stats_.misses;
  }
  ++stats_.h2d_transfers;
  stats_.h2d_bytes += layout.total_bytes;
  return slot_idx;
}

void ExpertCache::prefetch(ExpertKey key, const WeightProvider& provider, StreamHandle stream) {
  (void)lookup_or_load_slot(key, provider, stream, true);
}

ExpertCache::Lease ExpertCache::acquire(ExpertKey key, const WeightProvider& provider,
                                        StreamHandle stream) {
  ++stats_.lookups;
  const int slot_idx = lookup_or_load_slot(key, provider, stream, false);
  SlotEntry& entry = slots_[static_cast<std::size_t>(slot_idx)];
  if (entry.pin_count == 0) {
    ++stats_.pinned_slots;
  }
  ++entry.pin_count;

  const std::byte* base_ptr = nullptr;
  if (using_cuda_) {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
    if (entry.transfer_pending) {
      cuda_detail::cache_wait_slot_ready(cuda_state_, slot_idx, stream);
      entry.transfer_pending = false;
    }
    base_ptr = cuda_detail::cache_slot_device_ptr(cuda_state_, slot_idx);
#endif
  } else {
    base_ptr = cpu_slot_ptr(slot_idx);
  }

  Lease lease;
  lease.cache = this;
  lease.slot_idx = slot_idx;
  lease.view = ExpertWeightsView{key, base_ptr, entry.layout, using_cuda_};
  lease.stream = stream;
  return lease;
}

void ExpertCache::release_slot(int slot_idx, StreamHandle stream) noexcept {
  if (slot_idx < 0 || slot_idx >= slot_count_) return;
  SlotEntry& entry = slots_[static_cast<std::size_t>(slot_idx)];
  if (entry.pin_count <= 0) return;
  --entry.pin_count;
  if (entry.pin_count == 0) {
    --stats_.pinned_slots;
    if (using_cuda_) {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
      cuda_detail::cache_record_slot_freed(cuda_state_, slot_idx, stream);
#else
      (void)stream;
#endif
    }
  }
}

void ExpertCache::clear() noexcept {
  for (int i = 0; i < slot_count_; ++i) {
    slots_[static_cast<std::size_t>(i)] = SlotEntry{};
    slots_[static_cast<std::size_t>(i)].next = (i + 1 < slot_count_) ? (i + 1) : -1;
  }
  std::fill(hash_table_.begin(), hash_table_.end(), HashBucket{});
  lru_head_ = -1;
  lru_tail_ = -1;
  free_head_ = (slot_count_ > 0) ? 0 : -1;
  stats_.occupied_slots = 0;
  stats_.pinned_slots = 0;
}

void ExpertCache::reset_stats() noexcept {
  stats_.lookups = 0;
  stats_.hits = 0;
  stats_.misses = 0;
  stats_.evictions = 0;
  stats_.prefetches = 0;
  stats_.h2d_transfers = 0;
  stats_.h2d_bytes = 0;
}

ExpertCacheStats ExpertCache::stats() const noexcept { return stats_; }

void compute_router_logits_cpu(const float* hidden_states, const float* gate_weight,
                               const float* gate_bias, int num_tokens, int hidden_dim,
                               int num_experts, float* out_logits) {
  if (hidden_states == nullptr || gate_weight == nullptr || out_logits == nullptr) {
    throw std::invalid_argument("drama3::compute_router_logits_cpu: null buffer");
  }
  if (num_tokens <= 0 || hidden_dim <= 0 || num_experts <= 0 || num_experts > k_max_experts) {
    throw std::invalid_argument("drama3::compute_router_logits_cpu: invalid dimensions");
  }
  for (int t = 0; t < num_tokens; ++t) {
    const float* x = hidden_states + static_cast<std::size_t>(t) * static_cast<std::size_t>(hidden_dim);
    float* dst = out_logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(num_experts);
    for (int e = 0; e < num_experts; ++e) {
      const float* w = gate_weight + static_cast<std::size_t>(e) * static_cast<std::size_t>(hidden_dim);
      double acc = gate_bias != nullptr ? static_cast<double>(gate_bias[e]) : 0.0;
      for (int h = 0; h < hidden_dim; ++h) {
        acc += static_cast<double>(x[h]) * static_cast<double>(w[h]);
      }
      dst[e] = static_cast<float>(acc);
    }
  }
}

void route_topk_cpu(const float* logits, int num_tokens, const RouterConfig& cfg, RouteOutput& out,
                    RouterLoadStats* stats) {
  validate_router_config(cfg);
  if (logits == nullptr || num_tokens <= 0) {
    throw std::invalid_argument("drama3::route_topk_cpu: invalid logits or num_tokens");
  }

  const int e_count = cfg.num_experts;
  const int k_count = cfg.top_k;
  out.num_tokens = num_tokens;
  out.top_k = k_count;
  out.expert_ids.resize(static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(k_count));
  out.expert_weights.resize(static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(k_count));

  if (stats != nullptr && stats->num_experts != e_count) {
    stats->reset(e_count);
  }

  std::array<double, k_max_experts> probs{};
  std::array<double, k_max_top_k> best_scores{};
  std::array<std::int32_t, k_max_top_k> best_ids{};
  const double inv_temp = 1.0 / static_cast<double>(cfg.temperature);

  for (int t = 0; t < num_tokens; ++t) {
    const float* row = logits + static_cast<std::size_t>(t) * static_cast<std::size_t>(e_count);
    double max_val = -std::numeric_limits<double>::infinity();
    for (int e = 0; e < e_count; ++e) {
      const double v = static_cast<double>(row[e]) * inv_temp;
      if (v > max_val) max_val = v;
    }

    double sum_exp = 0.0;
    if (std::isfinite(max_val)) {
      for (int e = 0; e < e_count; ++e) {
        const double v = static_cast<double>(row[e]) * inv_temp;
        const double ex = std::exp(v - max_val);
        probs[static_cast<std::size_t>(e)] = ex;
        sum_exp += ex;
      }
    }

    if (sum_exp > 0.0 && std::isfinite(sum_exp)) {
      const double inv_sum = 1.0 / sum_exp;
      for (int e = 0; e < e_count; ++e) {
        probs[static_cast<std::size_t>(e)] *= inv_sum;
      }
    } else {
      const double uniform = 1.0 / static_cast<double>(e_count);
      for (int e = 0; e < e_count; ++e) {
        probs[static_cast<std::size_t>(e)] = uniform;
      }
    }

    for (int k = 0; k < k_count; ++k) {
      best_scores[static_cast<std::size_t>(k)] = -1.0;
      best_ids[static_cast<std::size_t>(k)] = -1;
    }

    for (int e = 0; e < e_count; ++e) {
      const double p = probs[static_cast<std::size_t>(e)];
      int insert_pos = k_count;
      while (insert_pos > 0) {
        const double prev_p = best_scores[static_cast<std::size_t>(insert_pos - 1)];
        const std::int32_t prev_id = best_ids[static_cast<std::size_t>(insert_pos - 1)];
        const bool beats = (p > prev_p) || (p == prev_p && (prev_id < 0 || e < prev_id));
        if (!beats) break;
        --insert_pos;
      }
      if (insert_pos < k_count) {
        for (int shift = k_count - 1; shift > insert_pos; --shift) {
          best_scores[static_cast<std::size_t>(shift)] = best_scores[static_cast<std::size_t>(shift - 1)];
          best_ids[static_cast<std::size_t>(shift)] = best_ids[static_cast<std::size_t>(shift - 1)];
        }
        best_scores[static_cast<std::size_t>(insert_pos)] = p;
        best_ids[static_cast<std::size_t>(insert_pos)] = e;
      }
    }

    double top_sum = 0.0;
    for (int k = 0; k < k_count; ++k) top_sum += best_scores[static_cast<std::size_t>(k)];

    const std::size_t out_base =
        static_cast<std::size_t>(t) * static_cast<std::size_t>(k_count);
    for (int k = 0; k < k_count; ++k) {
      const std::int32_t id = best_ids[static_cast<std::size_t>(k)];
      double w = best_scores[static_cast<std::size_t>(k)];
      if (cfg.normalize_weights) {
        w = top_sum > 0.0 ? (w / top_sum) : (1.0 / static_cast<double>(k_count));
      }
      w *= static_cast<double>(cfg.route_scale);
      out.expert_ids[out_base + static_cast<std::size_t>(k)] = id;
      out.expert_weights[out_base + static_cast<std::size_t>(k)] = static_cast<float>(w);
      if (stats != nullptr && id >= 0 && id < e_count) {
        ++stats->token_counts[static_cast<std::size_t>(id)];
      }
    }

    if (stats != nullptr) {
      double token_entropy = 0.0;
      for (int e = 0; e < e_count; ++e) {
        const double p = probs[static_cast<std::size_t>(e)];
        stats->prob_mass_sum[static_cast<std::size_t>(e)] += p;
        if (p > 0.0) token_entropy -= p * std::log(p);
      }
      stats->entropy_sum += token_entropy;
    }
  }

  if (stats != nullptr) {
    stats->total_tokens += static_cast<std::uint64_t>(num_tokens);
    const double total_t = static_cast<double>(stats->total_tokens);
    const double total_assignments = total_t * static_cast<double>(k_count);
    const double mean_load = total_assignments / static_cast<double>(e_count);
    std::uint64_t max_count = 0;
    int active = 0;
    double aux_sum = 0.0;
    for (int e = 0; e < e_count; ++e) {
      const std::uint64_t cnt = stats->token_counts[static_cast<std::size_t>(e)];
      if (cnt > 0) ++active;
      if (cnt > max_count) max_count = cnt;
      const double f_i = static_cast<double>(cnt) / total_assignments;
      const double p_i = stats->prob_mass_sum[static_cast<std::size_t>(e)] / total_t;
      aux_sum += f_i * p_i;
    }
    stats->active_experts = active;
    stats->load_balance_aux_loss = static_cast<double>(e_count) * aux_sum;
    stats->entropy_mean = stats->entropy_sum / total_t;
    stats->max_over_mean_load = mean_load > 0.0 ? static_cast<double>(max_count) / mean_load : 0.0;
  }
}

void swiglu_expert_ffn_cpu(const float* x, int num_tokens, const ExpertWeightsView& weights,
                           const WeightProvider* provider, float* out,
                           std::vector<float>& scratch_gate, std::vector<float>& scratch_up,
                           std::vector<float>& scratch_dequant) {
  if (x == nullptr || out == nullptr || weights.base == nullptr || weights.on_device) {
    throw std::invalid_argument("drama3::swiglu_expert_ffn_cpu: invalid host buffers");
  }
  if (num_tokens <= 0) {
    throw std::invalid_argument("drama3::swiglu_expert_ffn_cpu: num_tokens must be > 0");
  }
  validate_expert_layout(weights.layout, weights.layout.total_bytes);

  const int inter_dim = weights.layout.inter_dim;
  const int hidden_dim = weights.layout.hidden_dim;
  const std::size_t inter_elems = checked_mul_size(static_cast<std::size_t>(num_tokens),
                                                   static_cast<std::size_t>(inter_dim),
                                                   "swiglu_expert_ffn_cpu inter_elems");
  if (scratch_gate.size() < inter_elems) scratch_gate.resize(inter_elems);
  if (scratch_up.size() < inter_elems) scratch_up.resize(inter_elems);

  expert_linear_cpu(weights.gate_slice(), provider, x, num_tokens, inter_dim, hidden_dim,
                    scratch_gate.data(), scratch_dequant);
  expert_linear_cpu(weights.up_slice(), provider, x, num_tokens, inter_dim, hidden_dim,
                    scratch_up.data(), scratch_dequant);

  for (std::size_t i = 0; i < inter_elems; ++i) {
    scratch_gate[i] = silu_f32(scratch_gate[i]) * scratch_up[i];
  }

  expert_linear_cpu(weights.down_slice(), provider, scratch_gate.data(), num_tokens, hidden_dim,
                    inter_dim, out, scratch_dequant);
}

MoeOffloadEngine::MoeOffloadEngine(const MoeEngineConfig& cfg) : cfg_(cfg), cache_(cfg.cache) {
  validate_router_config(cfg_.router);
  if (cfg_.hidden_dim <= 0 || cfg_.inter_dim <= 0) {
    throw std::invalid_argument("drama3::MoeOffloadEngine: hidden_dim and inter_dim must be > 0");
  }
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
  if (cache_.using_cuda()) {
    cuda_ws_ = cuda_detail::create_engine_workspace(cfg_.hidden_dim, cfg_.inter_dim,
                                                    cfg_.router.num_experts, cfg_.router.top_k);
  }
#endif
}

MoeOffloadEngine::~MoeOffloadEngine() {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
  if (cuda_ws_ != nullptr) {
    cuda_detail::destroy_engine_workspace(cuda_ws_);
    cuda_ws_ = nullptr;
  }
#else
  (void)cuda_ws_;
#endif
}

bool MoeOffloadEngine::cuda_compiled() noexcept {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
  return true;
#else
  return false;
#endif
}

int MoeOffloadEngine::preload_experts(int layer_idx, const int* expert_ids, int count,
                                      const WeightProvider& provider) {
  if (layer_idx < 0 || count < 0 || (count > 0 && expert_ids == nullptr)) {
    throw std::invalid_argument("drama3::MoeOffloadEngine::preload_experts: invalid args");
  }
  std::vector<ExpertKey> keys(static_cast<std::size_t>(count));
  for (int i = 0; i < count; ++i) {
    if (expert_ids[i] < 0 || expert_ids[i] >= cfg_.router.num_experts) {
      throw std::out_of_range("drama3::MoeOffloadEngine::preload_experts: expert_id out of range");
    }
    const ExpertKey key{layer_idx, expert_ids[i]};
    const ExpertWeightLayout layout = provider.expert_layout(key);
    if (layout.hidden_dim != cfg_.hidden_dim || layout.inter_dim != cfg_.inter_dim) {
      throw std::invalid_argument(
          "drama3::MoeOffloadEngine::preload_experts: provider layout dims mismatch engine config");
    }
    keys[static_cast<std::size_t>(i)] = key;
  }
  return cache_.preload_host_store(keys.data(), count, provider);
}

void MoeOffloadEngine::forward_cpu(int layer_idx, const float* hidden_states,
                                   const float* router_logits, int num_tokens,
                                   const WeightProvider& provider, float* out_hidden,
                                   RouteOutput* out_route, RouterLoadStats* out_load_stats) {
  if (layer_idx < 0 || hidden_states == nullptr || router_logits == nullptr ||
      out_hidden == nullptr || num_tokens <= 0) {
    throw std::invalid_argument("drama3::MoeOffloadEngine::forward_cpu: invalid arguments");
  }
  if (cache_.using_cuda()) {
    throw std::logic_error("drama3::MoeOffloadEngine::forward_cpu: cache initialized for CUDA");
  }

  route_topk_cpu(router_logits, num_tokens, cfg_.router, scratch_route_, out_load_stats);

  const int h_dim = cfg_.hidden_dim;
  const int e_count = cfg_.router.num_experts;
  const int top_k = cfg_.router.top_k;
  const std::size_t out_elems =
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(h_dim);
  std::fill(out_hidden, out_hidden + out_elems, 0.0f);

  std::array<int, k_max_experts> expert_counts{};
  std::array<int, k_max_experts> expert_order_pos{};
  expert_order_pos.fill(-1);
  scratch_unique_experts_.clear();

  const std::size_t total_assign =
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(top_k);
  for (std::size_t i = 0; i < total_assign; ++i) {
    const int eid = scratch_route_.expert_ids[i];
    if (expert_order_pos[static_cast<std::size_t>(eid)] < 0) {
      expert_order_pos[static_cast<std::size_t>(eid)] = static_cast<int>(scratch_unique_experts_.size());
      scratch_unique_experts_.push_back(eid);
    }
    ++expert_counts[static_cast<std::size_t>(eid)];
  }

  const std::size_t unique_count = scratch_unique_experts_.size();
  scratch_group_offsets_.resize(unique_count + 1);
  int running = 0;
  for (std::size_t u = 0; u < unique_count; ++u) {
    scratch_group_offsets_[u] = running;
    running += expert_counts[static_cast<std::size_t>(scratch_unique_experts_[u])];
  }
  scratch_group_offsets_[unique_count] = running;

  scratch_group_tokens_.resize(total_assign);
  scratch_group_weights_.resize(total_assign);
  std::vector<int> write_cursor(scratch_group_offsets_.begin(),
                                scratch_group_offsets_.begin() + static_cast<std::ptrdiff_t>(unique_count));

  for (int t = 0; t < num_tokens; ++t) {
    for (int k = 0; k < top_k; ++k) {
      const int eid = scratch_route_.expert_at(t, k);
      const float w = scratch_route_.weight_at(t, k);
      const std::size_t u = static_cast<std::size_t>(expert_order_pos[static_cast<std::size_t>(eid)]);
      const std::size_t dst = static_cast<std::size_t>(write_cursor[u]++);
      scratch_group_tokens_[dst] = t;
      scratch_group_weights_[dst] = w;
    }
  }

  const bool allow_prefetch = cfg_.enable_prefetch && cache_.capacity_slots() > 1;
  const int prefetch_window = std::min(cfg_.cache.prefetch_depth, cache_.capacity_slots() - 1);

  for (std::size_t u = 0; u < unique_count; ++u) {
    const int eid = scratch_unique_experts_[u];
    const ExpertKey key{layer_idx, eid};
    ExpertCache::Lease lease = cache_.acquire(key, provider, nullptr);
    validate_expert_view_for_engine(lease.view, cfg_.hidden_dim, cfg_.inter_dim);

    if (allow_prefetch) {
      for (int p = 1; p <= prefetch_window && (u + static_cast<std::size_t>(p)) < unique_count; ++p) {
        const ExpertKey next_key{layer_idx, scratch_unique_experts_[u + static_cast<std::size_t>(p)]};
        cache_.prefetch(next_key, provider, nullptr);
      }
    }

    const int begin = scratch_group_offsets_[u];
    const int end = scratch_group_offsets_[u + 1];
    const int group_n = end - begin;
    const std::size_t group_elems =
        static_cast<std::size_t>(group_n) * static_cast<std::size_t>(h_dim);
    if (scratch_grouped_out_.size() < group_elems) scratch_grouped_out_.resize(group_elems);

    const float* x_in = nullptr;
    if (group_n == 1) {
      const int tok = scratch_group_tokens_[static_cast<std::size_t>(begin)];
      x_in = hidden_states + static_cast<std::size_t>(tok) * static_cast<std::size_t>(h_dim);
    } else {
      if (scratch_grouped_in_.size() < group_elems) scratch_grouped_in_.resize(group_elems);
      for (int g = 0; g < group_n; ++g) {
        const int tok = scratch_group_tokens_[static_cast<std::size_t>(begin + g)];
        std::memcpy(scratch_grouped_in_.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(h_dim),
                    hidden_states + static_cast<std::size_t>(tok) * static_cast<std::size_t>(h_dim),
                    static_cast<std::size_t>(h_dim) * sizeof(float));
      }
      x_in = scratch_grouped_in_.data();
    }

    swiglu_expert_ffn_cpu(x_in, group_n, lease.view, &provider, scratch_grouped_out_.data(),
                          scratch_gate_, scratch_up_, scratch_dequant_);

    for (int g = 0; g < group_n; ++g) {
      const int tok = scratch_group_tokens_[static_cast<std::size_t>(begin + g)];
      const float w = scratch_group_weights_[static_cast<std::size_t>(begin + g)];
      const float* src =
          scratch_grouped_out_.data() + static_cast<std::size_t>(g) * static_cast<std::size_t>(h_dim);
      float* dst = out_hidden + static_cast<std::size_t>(tok) * static_cast<std::size_t>(h_dim);
      for (int h = 0; h < h_dim; ++h) {
        dst[h] += w * src[h];
      }
    }
  }

  if (out_route != nullptr) {
    *out_route = scratch_route_;
  }
  (void)e_count;
}

void MoeOffloadEngine::forward_from_gate_cpu(int layer_idx, const float* hidden_states,
                                             const float* gate_weight, const float* gate_bias,
                                             int num_tokens, const WeightProvider& provider,
                                             float* out_hidden, RouteOutput* out_route,
                                             RouterLoadStats* out_load_stats) {
  if (num_tokens <= 0) {
    throw std::invalid_argument("drama3::MoeOffloadEngine::forward_from_gate_cpu: num_tokens <= 0");
  }
  const std::size_t logits_elems =
      static_cast<std::size_t>(num_tokens) * static_cast<std::size_t>(cfg_.router.num_experts);
  if (scratch_logits_.size() < logits_elems) scratch_logits_.resize(logits_elems);
  compute_router_logits_cpu(hidden_states, gate_weight, gate_bias, num_tokens, cfg_.hidden_dim,
                            cfg_.router.num_experts, scratch_logits_.data());
  forward_cpu(layer_idx, hidden_states, scratch_logits_.data(), num_tokens, provider, out_hidden,
              out_route, out_load_stats);
}

void MoeOffloadEngine::forward_cuda(int layer_idx, const float* d_hidden_states,
                                    const float* d_router_logits, int num_tokens,
                                    const WeightProvider& provider, float* d_out_hidden,
                                    StreamHandle stream, RouteOutput* out_route,
                                    RouterLoadStats* out_load_stats) {
#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
  if (!cache_.using_cuda() || cuda_ws_ == nullptr) {
    throw std::logic_error("drama3::MoeOffloadEngine::forward_cuda: engine initialized for CPU");
  }
  cuda_detail::engine_forward_cuda(cuda_ws_, cache_, layer_idx, cfg_, d_hidden_states,
                                   d_router_logits, num_tokens, provider, d_out_hidden, stream,
                                   out_route, out_load_stats);
#else
  (void)layer_idx;
  (void)d_hidden_states;
  (void)d_router_logits;
  (void)num_tokens;
  (void)provider;
  (void)d_out_hidden;
  (void)stream;
  (void)out_route;
  (void)out_load_stats;
  throw std::runtime_error(
      "drama3::MoeOffloadEngine::forward_cuda: built without CUDA (define TELA_HAS_CUDA)");
#endif
}

void MoeOffloadEngine::forward(int layer_idx, const float* hidden_states,
                               const float* router_logits, int num_tokens,
                               const WeightProvider& provider, float* out_hidden,
                               StreamHandle stream, RouteOutput* out_route,
                               RouterLoadStats* out_load_stats) {
  if (cache_.using_cuda()) {
    forward_cuda(layer_idx, hidden_states, router_logits, num_tokens, provider, out_hidden, stream,
                 out_route, out_load_stats);
  } else {
    forward_cpu(layer_idx, hidden_states, router_logits, num_tokens, provider, out_hidden,
                out_route, out_load_stats);
  }
}

}  // namespace h3::drama3
