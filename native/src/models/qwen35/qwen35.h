// Qwen3.5 hybrid decoder layers in exact FP32 (no TF32): Gated DeltaNet linear attention (prefill scan, reverse scan,
// cached recurrent decode), gated GQA full attention with partial rotary (bidirectional, causal, KV-cached), SwiGLU
// MLP, and the Flash loop's learned (orthogonal) injection. Shared by the ACE Music v1 Flash lm, dit.tower and
// text towers.
#pragma once

#include "core/arena.h"
#include "core/safetensors.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::qwen35 {

enum class Mixer : std::uint8_t { linear, full };

struct Config {
  int hidden = 0, intermediate = 0;
  int heads = 0, kv_heads = 0, head_dim = 0, rotary_dim = 0;
  int k_heads = 0, v_heads = 0, k_dim = 0, v_dim = 0, conv_kernel = 0;
  float eps = 1e-6f;
  double rope_theta = 0.0;
  std::vector<Mixer> layers;

  int key_width() const { return k_heads * k_dim; }
  int value_width() const { return v_heads * v_dim; }
  int conv_width() const { return 2 * key_width() + value_width(); }
  int linear_proj_width() const { return conv_width() + value_width() + 2 * v_heads; }
  int query_width() const { return heads * head_dim; }
  int kv_width() const { return kv_heads * head_dim; }
  int full_proj_width() const { return 2 * query_width() + 2 * kv_width(); }
};

// A Qwen3_5TextConfig as JSON; section names the sub-object ("text_tower", "tower", "text_config"), "" for the root.
Config load_config(const std::filesystem::path& config_json, std::string_view section);
void validate(const Config& cfg);

// Device FP32 weights of one decoder layer. in_proj packs the mixer's input projections row-wise:
// linear = [in_proj_qkv; in_proj_z; in_proj_b; in_proj_a], full = [q_proj (q and gate interleaved per head); k; v].
// gate_up = [mlp.gate_proj; mlp.up_proj].
struct Layer {
  Mixer mixer = Mixer::linear;
  const float* input_norm = nullptr;
  const float* post_norm = nullptr;
  const float* in_proj = nullptr;
  const float* out_proj = nullptr;
  const float* conv = nullptr;       // [conv_width, conv_kernel]
  const float* a_log = nullptr;      // [v_heads]
  const float* dt_bias = nullptr;    // [v_heads]
  const float* gate_norm = nullptr;  // [v_dim]
  const float* q_norm = nullptr;     // [head_dim]
  const float* k_norm = nullptr;     // [head_dim]
  const float* gate_up = nullptr;
  const float* down = nullptr;
};

// f32 keeps every layer FP32 on the GPU. bf16 keeps the checkpoint's BF16 bits and widens one layer at a time into a
// shared FP32 slot; widening is exact, so both run the same FP32 math.
enum class Storage : std::uint8_t { f32, bf16 };

struct LoadOptions {
  Storage storage = Storage::f32;
  std::vector<std::string> foreign;  // per-layer tensor names (after the layer prefix) that the caller loads itself
};

class Weights {
 public:
  // Loads `<prefix><index>.` for each index (e.g. prefix "lyrics_encoder.transformer.layers."), checking every shape;
  // final_norm names the tower's last RMSNorm weight, empty to skip it.
  void load(const Safetensors& sf, const Config& cfg, const std::string& prefix, std::span<const int> indices,
            const std::string& final_norm, cudaStream_t stream, const LoadOptions& options = {});
  void release();

  // Layer i ready to run. With bf16 storage every layer's pointers alias the one slot: valid until the next stage().
  const Layer& stage(std::size_t index, cudaStream_t stream) const;

  std::span<const Layer> layers() const { return layers_; }
  const float* final_norm() const { return final_norm_; }
  Storage storage() const { return storage_; }
  std::size_t bytes() const { return arena_.capacity(); }

 private:
  Arena arena_;
  std::vector<Layer> layers_;
  const float* final_norm_ = nullptr;
  Storage storage_ = Storage::f32;
  const std::uint16_t* packed_ = nullptr;
  float* slot_ = nullptr;
  std::vector<std::size_t> block_begin_, block_elems_;
};

// Per-sequence decode state of one logical layer visit: conv tail [conv_width, K - 1] and recurrent state
// [v_heads, k_dim, v_dim] for a linear mixer, K/V rows [capacity, kv_width] for a full one; length = tokens consumed.
struct State {
  Mixer mixer = Mixer::linear;
  float* conv = nullptr;
  float* recurrent = nullptr;
  float* keys = nullptr;
  float* values = nullptr;
  int capacity = 0;
  int length = 0;
};

class Cache {
 public:
  void plan(const Config& cfg, std::span<const Mixer> visits, int capacity, cudaStream_t stream);
  void reset(cudaStream_t stream);
  void release();

  State& at(int visit) { return states_.at(std::size_t(visit)); }
  int visits() const { return int(states_.size()); }
  std::size_t bytes() const { return arena_.capacity(); }

 private:
  Arena arena_;
  std::vector<State> states_;
};

// Scratch for one layer call of up to max_rows rows attending over up to max_context keys.
struct Workspace {
  Arena arena;
  cudaStream_t stream = nullptr;
  int max_rows = 0, max_context = 0;
  float* normed = nullptr;
  float* proj = nullptr;
  float* mixed = nullptr;
  float* g = nullptr;
  float* beta = nullptr;
  float* core = nullptr;
  float* scores = nullptr;
  float* inv_freq = nullptr;
  void* blas = nullptr;
  std::size_t blas_bytes = 0;

  void plan(const Config& cfg, int rows, int context, cudaStream_t s);
  void release();
};

// One call over `rows` consecutive tokens. With a state the call continues that sequence (pos0 must equal
// state->length) and advances it; without one it starts at pos0 from zero state. causal selects the full-attention
// mask (linear mixers are always causal in their scan direction); reverse scans a linear mixer from the last row
// (bidirectional DiT odd layers; no state).
struct Pass {
  int rows = 0;
  int pos0 = 0;
  bool causal = true;
  bool reverse = false;
  State* state = nullptr;
};

// y = beta * y + mixer(x); x is [rows, hidden] (already input-normalized), y may not alias x.
void mix(const Config& cfg, const Layer& layer, Workspace& ws, const float* x, const Pass& pass, float* y, float beta);

// hidden = hidden + mixer(input_norm(hidden)); hidden = hidden + mlp(post_norm(hidden)).
void forward(const Config& cfg, const Layer& layer, Workspace& ws, float* hidden, const Pass& pass);

// hidden = hidden + down(silu(gate) * up)(post_norm(hidden)), the second half of forward().
void mlp(const Config& cfg, const Layer& layer, Workspace& ws, float* hidden, int rows);

// y = rms_norm(x) * (1 + w), the zero-centered Qwen3_5RMSNorm (in place when x == y).
void norm(const Config& cfg, const float* w, const float* x, int rows, float* y, cudaStream_t stream);

// The Flash loop boundary: write = (hidden @ projection^T) * softplus(dt_bias); a core visit then starts from
// inject(state) = r + write with r = state * exp(-softplus(dt_bias) * exp(log_a)), minus r's component along write
// when ortho_eps is set (orthogonal injection).
class Injection {
 public:
  void load(const std::filesystem::path& weights, int width, std::optional<float> ortho_eps, cudaStream_t stream);
  void release();

  void write(const float* hidden, int rows, float* out, cudaStream_t stream) const;
  void apply(const float* state, const float* write, int rows, float* out, cudaStream_t stream) const;

  int width() const { return width_; }
  std::optional<float> ortho_eps() const { return ortho_eps_; }

 private:
  Arena arena_;
  int width_ = 0;
  std::optional<float> ortho_eps_;
  const float* projection_ = nullptr;
  const float* scale_ = nullptr;
  const float* decay_ = nullptr;
  void* blas_ = nullptr;
  std::size_t blas_bytes_ = 0;
};

}  // namespace h3::qwen35
