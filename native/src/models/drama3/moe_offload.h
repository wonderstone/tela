#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace h3::drama3 {

inline constexpr int k_default_num_experts = 256;
inline constexpr int k_default_top_k = 8;
inline constexpr int k_max_experts = 512;
inline constexpr int k_max_top_k = 32;
inline constexpr std::size_t k_rtx3090_vram_budget_bytes =
    std::size_t(20) * 1024u * 1024u * 1024u;
inline constexpr std::size_t k_slot_align_bytes = 256;

using StreamHandle = void*;

enum class Backend : std::uint8_t {
  auto_select = 0,
  cpu = 1,
  cuda = 2,
};

enum class WeightDtype : std::uint8_t {
  fp32 = 0,
  bf16 = 1,
  fp16 = 2,
  q4_k_m = 3,
  q8_0 = 4,
  custom_quant = 5,
};

struct ExpertKey {
  std::int32_t layer_idx = 0;
  std::int32_t expert_id = -1;

  constexpr bool valid() const noexcept { return layer_idx >= 0 && expert_id >= 0; }

  constexpr std::uint64_t packed() const noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(layer_idx)) << 32) |
           static_cast<std::uint32_t>(expert_id);
  }

  constexpr bool operator==(const ExpertKey& other) const noexcept {
    return layer_idx == other.layer_idx && expert_id == other.expert_id;
  }

  constexpr bool operator!=(const ExpertKey& other) const noexcept { return !(*this == other); }
};

struct RouterConfig {
  int num_experts = k_default_num_experts;
  int top_k = k_default_top_k;
  bool normalize_weights = true;
  float route_scale = 1.0f;
  float temperature = 1.0f;
};

struct RouteOutput {
  int num_tokens = 0;
  int top_k = 0;
  std::vector<std::int32_t> expert_ids;
  std::vector<float> expert_weights;

  std::int32_t expert_at(int token_idx, int k_idx) const noexcept {
    return expert_ids[static_cast<std::size_t>(token_idx) * static_cast<std::size_t>(top_k) +
                      static_cast<std::size_t>(k_idx)];
  }

  float weight_at(int token_idx, int k_idx) const noexcept {
    return expert_weights[static_cast<std::size_t>(token_idx) * static_cast<std::size_t>(top_k) +
                          static_cast<std::size_t>(k_idx)];
  }
};

struct RouterLoadStats {
  int num_experts = 0;
  std::uint64_t total_tokens = 0;
  std::vector<std::uint64_t> token_counts;
  std::vector<double> prob_mass_sum;
  double load_balance_aux_loss = 0.0;
  double entropy_sum = 0.0;
  double entropy_mean = 0.0;
  double max_over_mean_load = 0.0;
  int active_experts = 0;

  void reset(int experts);
};

struct TensorSlice {
  const std::byte* data = nullptr;
  std::size_t bytes = 0;
  int rows = 0;
  int cols = 0;
  WeightDtype dtype = WeightDtype::fp32;
};

struct ExpertWeightLayout {
  std::size_t gate_offset_bytes = 0;
  std::size_t gate_bytes = 0;
  std::size_t up_offset_bytes = 0;
  std::size_t up_bytes = 0;
  std::size_t down_offset_bytes = 0;
  std::size_t down_bytes = 0;
  std::size_t total_bytes = 0;
  WeightDtype dtype = WeightDtype::fp32;
  int hidden_dim = 0;
  int inter_dim = 0;
};

struct ExpertWeightsView {
  ExpertKey key{};
  const std::byte* base = nullptr;
  ExpertWeightLayout layout{};
  bool on_device = false;

  const std::byte* gate_ptr() const noexcept {
    return base ? base + layout.gate_offset_bytes : nullptr;
  }

  const std::byte* up_ptr() const noexcept {
    return base ? base + layout.up_offset_bytes : nullptr;
  }

  const std::byte* down_ptr() const noexcept {
    return base ? base + layout.down_offset_bytes : nullptr;
  }

  TensorSlice gate_slice() const noexcept {
    return TensorSlice{gate_ptr(), layout.gate_bytes, layout.inter_dim, layout.hidden_dim,
                       layout.dtype};
  }

  TensorSlice up_slice() const noexcept {
    return TensorSlice{up_ptr(), layout.up_bytes, layout.inter_dim, layout.hidden_dim,
                       layout.dtype};
  }

  TensorSlice down_slice() const noexcept {
    return TensorSlice{down_ptr(), layout.down_bytes, layout.hidden_dim, layout.inter_dim,
                       layout.dtype};
  }
};

std::size_t dtype_elem_bytes(WeightDtype dtype) noexcept;
std::size_t align_up_bytes(std::size_t bytes, std::size_t align_bytes) noexcept;
std::size_t checked_align_up_bytes(std::size_t bytes, std::size_t align_bytes);
void validate_router_config(const RouterConfig& cfg);
void validate_expert_layout(const ExpertWeightLayout& layout, std::size_t max_slot_bytes);
void validate_expert_view_for_engine(const ExpertWeightsView& view, int expected_hidden_dim,
                                     int expected_inter_dim);
void validate_dense_slice_for_backend(const TensorSlice& slice, int expected_rows,
                                      int expected_cols);
ExpertWeightLayout make_dense_expert_layout(int hidden_dim, int inter_dim, WeightDtype dtype,
                                            std::size_t tensor_align_bytes = k_slot_align_bytes);

float bf16_bits_to_f32(std::uint16_t bits) noexcept;
std::uint16_t f32_to_bf16_bits(float value) noexcept;
float fp16_bits_to_f32(std::uint16_t bits) noexcept;
std::uint16_t f32_to_fp16_bits(float value) noexcept;
float silu_f32(float x) noexcept;

class WeightProvider {
 public:
  virtual ~WeightProvider() = default;

  virtual ExpertWeightLayout expert_layout(ExpertKey key) const = 0;
  virtual bool read_expert_packed(ExpertKey key, std::byte* dst, std::size_t dst_bytes) const = 0;

  virtual ExpertWeightsView host_packed_view(ExpertKey key) const {
    (void)key;
    return {};
  }

  virtual bool dequantize_matrix_f32(const TensorSlice& src, float* dst_f32,
                                     std::size_t dst_elems) const;

  virtual bool try_expert_gemm_cpu(const TensorSlice& weight, const float* x_mk, int m,
                                   float* y_mn) const {
    (void)weight;
    (void)x_mk;
    (void)m;
    (void)y_mn;
    return false;
  }

  virtual bool try_expert_gemm_cuda(const TensorSlice& weight_dev, const float* d_x_mk, int m,
                                    float* d_y_mn, StreamHandle stream) const {
    (void)weight_dev;
    (void)d_x_mk;
    (void)m;
    (void)d_y_mn;
    (void)stream;
    return false;
  }
};

class InMemoryWeightProvider final : public WeightProvider {
 public:
  InMemoryWeightProvider(int num_layers, int num_experts, const ExpertWeightLayout& layout);

  void set_expert_bytes(ExpertKey key, const std::byte* data, std::size_t bytes);
  std::byte* mutable_expert_bytes(ExpertKey key);

  ExpertWeightLayout expert_layout(ExpertKey key) const override;
  bool read_expert_packed(ExpertKey key, std::byte* dst, std::size_t dst_bytes) const override;
  ExpertWeightsView host_packed_view(ExpertKey key) const override;

 private:
  std::size_t expert_index(ExpertKey key) const;

  int num_layers_ = 0;
  int num_experts_ = 0;
  ExpertWeightLayout layout_{};
  std::vector<std::byte> storage_;
  std::vector<std::uint8_t> populated_;
};

struct ExpertCacheConfig {
  std::size_t slot_bytes = 0;
  std::size_t vram_budget_bytes = 0;
  std::size_t reserved_vram_bytes = 0;
  std::size_t max_total_vram_bytes = k_rtx3090_vram_budget_bytes;
  std::size_t pinned_host_budget_bytes = 0;
  int max_slots_override = 0;
  int prefetch_depth = 2;
  std::size_t slot_align_bytes = k_slot_align_bytes;
  Backend backend = Backend::auto_select;
};

struct ExpertCacheStats {
  std::uint64_t lookups = 0;
  std::uint64_t hits = 0;
  std::uint64_t misses = 0;
  std::uint64_t evictions = 0;
  std::uint64_t prefetches = 0;
  std::uint64_t h2d_transfers = 0;
  std::uint64_t h2d_bytes = 0;
  int capacity_slots = 0;
  int occupied_slots = 0;
  int pinned_slots = 0;
  std::size_t vram_allocated_bytes = 0;
  std::size_t host_pinned_bytes = 0;

  double hit_rate() const noexcept {
    return lookups > 0 ? static_cast<double>(hits) / static_cast<double>(lookups) : 0.0;
  }
};

class ExpertCache {
 public:
  struct Lease {
    ExpertCache* cache = nullptr;
    int slot_idx = -1;
    ExpertWeightsView view{};
    StreamHandle stream = nullptr;

    Lease() = default;
    ~Lease();
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&& other) noexcept;
    Lease& operator=(Lease&& other) noexcept;

    bool valid() const noexcept { return cache != nullptr && slot_idx >= 0; }
    void release() noexcept;
  };

  explicit ExpertCache(const ExpertCacheConfig& cfg);
  ~ExpertCache();
  ExpertCache(const ExpertCache&) = delete;
  ExpertCache& operator=(const ExpertCache&) = delete;

  bool using_cuda() const noexcept { return using_cuda_; }
  int capacity_slots() const noexcept { return slot_count_; }
  std::size_t aligned_slot_bytes() const noexcept { return aligned_slot_bytes_; }

  bool contains(ExpertKey key) const noexcept;
  bool has_host_backing(ExpertKey key) const noexcept;

  bool register_host_expert(ExpertKey key, const WeightProvider& provider);
  int preload_host_store(const ExpertKey* keys, int count, const WeightProvider& provider);

  void prefetch(ExpertKey key, const WeightProvider& provider, StreamHandle stream = nullptr);
  Lease acquire(ExpertKey key, const WeightProvider& provider, StreamHandle stream = nullptr);

  void clear() noexcept;
  void reset_stats() noexcept;
  ExpertCacheStats stats() const noexcept;

 private:
  struct SlotEntry {
    ExpertKey key{};
    ExpertWeightLayout layout{};
    int prev = -1;
    int next = -1;
    int pin_count = 0;
    bool occupied = false;
    bool transfer_pending = false;
  };

  struct HashBucket {
    std::uint64_t packed_key = 0;
    int slot_idx = -1;
    bool occupied = false;
  };

  struct HostBackingEntry {
    std::uint64_t packed_key = 0;
    std::size_t offset_bytes = 0;
    ExpertWeightLayout layout{};
  };

  int hash_find(std::uint64_t packed_key) const noexcept;
  void hash_insert(std::uint64_t packed_key, int slot_idx) noexcept;
  void hash_erase(std::uint64_t packed_key) noexcept;

  void lru_detach(int slot_idx) noexcept;
  void lru_push_front(int slot_idx) noexcept;
  int allocate_or_evict_slot(ExpertKey incoming_key);
  int lookup_or_load_slot(ExpertKey key, const WeightProvider& provider, StreamHandle stream,
                          bool is_prefetch);
  void release_slot(int slot_idx, StreamHandle stream) noexcept;
  const std::byte* find_host_backing(std::uint64_t packed_key,
                                     ExpertWeightLayout* out_layout = nullptr) const noexcept;
  std::byte* cpu_slot_ptr(int slot_idx) noexcept;
  const std::byte* cpu_slot_ptr(int slot_idx) const noexcept;

  ExpertCacheConfig cfg_{};
  bool using_cuda_ = false;
  std::size_t aligned_slot_bytes_ = 0;
  int slot_count_ = 0;

  std::vector<SlotEntry> slots_;
  std::vector<HashBucket> hash_table_;
  std::size_t hash_mask_ = 0;
  int lru_head_ = -1;
  int lru_tail_ = -1;
  int free_head_ = -1;

  std::vector<std::byte> cpu_vram_sim_;
  std::vector<std::byte> cpu_host_backing_;
  std::vector<std::byte> cpu_staging_;
  std::size_t host_backing_used_bytes_ = 0;
  std::size_t host_backing_cap_bytes_ = 0;
  std::vector<HostBackingEntry> host_entries_;

  void* cuda_state_ = nullptr;
  ExpertCacheStats stats_{};
};

void compute_router_logits_cpu(const float* hidden_states, const float* gate_weight,
                               const float* gate_bias, int num_tokens, int hidden_dim,
                               int num_experts, float* out_logits);

void route_topk_cpu(const float* logits, int num_tokens, const RouterConfig& cfg, RouteOutput& out,
                    RouterLoadStats* stats = nullptr);

void swiglu_expert_ffn_cpu(const float* x, int num_tokens, const ExpertWeightsView& weights,
                           const WeightProvider* provider, float* out,
                           std::vector<float>& scratch_gate, std::vector<float>& scratch_up,
                           std::vector<float>& scratch_dequant);

struct MoeEngineConfig {
  RouterConfig router{};
  ExpertCacheConfig cache{};
  int hidden_dim = 0;
  int inter_dim = 0;
  bool enable_prefetch = true;
};

class MoeOffloadEngine {
 public:
  explicit MoeOffloadEngine(const MoeEngineConfig& cfg);
  ~MoeOffloadEngine();
  MoeOffloadEngine(const MoeOffloadEngine&) = delete;
  MoeOffloadEngine& operator=(const MoeOffloadEngine&) = delete;

  static bool cuda_compiled() noexcept;

  const MoeEngineConfig& config() const noexcept { return cfg_; }
  ExpertCache& cache() noexcept { return cache_; }
  const ExpertCache& cache() const noexcept { return cache_; }
  ExpertCacheStats cache_stats() const noexcept { return cache_.stats(); }
  void reset_stats() noexcept { cache_.reset_stats(); }

  int preload_experts(int layer_idx, const int* expert_ids, int count,
                      const WeightProvider& provider);

  void forward_cpu(int layer_idx, const float* hidden_states, const float* router_logits,
                   int num_tokens, const WeightProvider& provider, float* out_hidden,
                   RouteOutput* out_route = nullptr, RouterLoadStats* out_load_stats = nullptr);

  void forward_from_gate_cpu(int layer_idx, const float* hidden_states, const float* gate_weight,
                             const float* gate_bias, int num_tokens, const WeightProvider& provider,
                             float* out_hidden, RouteOutput* out_route = nullptr,
                             RouterLoadStats* out_load_stats = nullptr);

  void forward_cuda(int layer_idx, const float* d_hidden_states, const float* d_router_logits,
                    int num_tokens, const WeightProvider& provider, float* d_out_hidden,
                    StreamHandle stream, RouteOutput* out_route = nullptr,
                    RouterLoadStats* out_load_stats = nullptr);

  void forward(int layer_idx, const float* hidden_states, const float* router_logits,
               int num_tokens, const WeightProvider& provider, float* out_hidden,
               StreamHandle stream = nullptr, RouteOutput* out_route = nullptr,
               RouterLoadStats* out_load_stats = nullptr);

 private:
  MoeEngineConfig cfg_{};
  ExpertCache cache_;

  std::vector<float> scratch_logits_;
  std::vector<float> scratch_gate_;
  std::vector<float> scratch_up_;
  std::vector<float> scratch_dequant_;
  std::vector<float> scratch_grouped_in_;
  std::vector<float> scratch_grouped_out_;
  std::vector<int> scratch_group_offsets_;
  std::vector<int> scratch_group_tokens_;
  std::vector<float> scratch_group_weights_;
  std::vector<int> scratch_unique_experts_;
  RouteOutput scratch_route_;

  void* cuda_ws_ = nullptr;
};

#if defined(TELA_HAS_CUDA) || defined(__CUDACC__)
namespace cuda_detail {

void* create_cache_state(int slot_count, std::size_t aligned_slot_bytes, int prefetch_depth,
                         std::size_t pinned_host_budget_bytes, std::size_t& out_vram_bytes,
                         std::size_t& out_host_pinned_bytes);
void destroy_cache_state(void* state) noexcept;
const std::byte* cache_slot_device_ptr(const void* state, int slot_idx) noexcept;
std::byte* cache_host_backing_ptr(void* state, std::size_t offset_bytes) noexcept;
const std::byte* cache_host_backing_ptr(const void* state, std::size_t offset_bytes) noexcept;
std::size_t cache_host_backing_cap_bytes(const void* state) noexcept;
void cache_bind_or_check_stream(void* state, StreamHandle compute_stream);
std::byte* cache_next_staging_ptr(void* state, StreamHandle compute_stream);
void cache_async_h2d_slot(void* state, int slot_idx, const std::byte* host_src,
                          std::size_t payload_bytes, StreamHandle compute_stream);
void cache_wait_slot_ready(void* state, int slot_idx, StreamHandle compute_stream);
void cache_record_slot_freed(void* state, int slot_idx, StreamHandle compute_stream) noexcept;

void* create_engine_workspace(int hidden_dim, int inter_dim, int max_experts, int top_k);
void destroy_engine_workspace(void* ws) noexcept;
void engine_forward_cuda(void* ws, ExpertCache& cache, int layer_idx,
                         const MoeEngineConfig& cfg, const float* d_hidden_states,
                         const float* d_router_logits, int num_tokens,
                         const WeightProvider& provider, float* d_out_hidden,
                         StreamHandle stream, RouteOutput* out_route,
                         RouterLoadStats* out_load_stats);

}  // namespace cuda_detail

namespace cuda_ops {

void route_topk_f32(const float* d_logits, int num_tokens, const RouterConfig& cfg,
                    std::int32_t* d_expert_ids, float* d_expert_weights, StreamHandle stream);

void row_major_gemm_f32(const float* d_x_mk, const float* d_w_nk, float* d_y_mn, int m, int n,
                        int k, StreamHandle stream);

void row_major_gemm_bf16_to_f32(const std::uint16_t* d_w_nk_bf16, const float* d_x_mk,
                                float* d_y_mn, int m, int n, int k, StreamHandle stream);

void row_major_gemm_fp16_to_f32(const std::uint16_t* d_w_nk_fp16, const float* d_x_mk,
                                float* d_y_mn, int m, int n, int k, StreamHandle stream);

void swiglu_f32(const float* d_gate, const float* d_up, float* d_act, std::size_t count,
                StreamHandle stream);

void gather_rows_f32(const float* d_src, const std::int32_t* d_row_indices, int num_rows, int dim,
                     float* d_dst, StreamHandle stream);

void weighted_scatter_add_f32(const float* d_src, const std::int32_t* d_row_indices,
                              const float* d_weights, int num_rows, int dim, float* d_dst,
                              StreamHandle stream);

}  // namespace cuda_ops
#endif

}  // namespace h3::drama3
