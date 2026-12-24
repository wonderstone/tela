// Plain Llama decoder stack (LlamaRMSNorm, rotate_half RoPE over the full head, GQA, SwiGLU, no biases) in exact
// FP32 with a K/V cache per sequence: LeLM's primary (mixed-token) and secondary (dual-track) transformers.
#pragma once

#include "core/arena.h"
#include "core/bump.h"
#include "core/safetensors.h"
#include "h3/songgen_storage.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace h3::songgen::llama {

struct Config {
  int hidden = 0, intermediate = 0, heads = 0, kv_heads = 0, head_dim = 0, layers = 0;
  float eps = 1e-6f;
  double rope_theta = 10000.0;

  int q_width() const { return heads * head_dim; }
  int kv_width() const { return kv_heads * head_dim; }
  int qkv_width() const { return q_width() + 2 * kv_width(); }
};

// Canonical tensors `<prefix>layers.<i>.{attn_norm,q,k,v,o,mlp_norm,gate,up,down}` and `<prefix>norm`; layers,
// intermediate and kv_heads come from the file (shapes checked), heads / eps / rope_theta from the caller.
Config infer(const Safetensors& sf, const std::string& prefix, int hidden, int heads, float eps, double rope_theta);

// Under 16-bit storage the matrix pointers name the stack's shared FP32 slot (valid after Stack::stage) and the *16
// pointers the layer's own 16-bit copy; under f32 the matrix pointers are resident and the *16 pointers null. The norms
// are FP32 and resident in every mode.
struct Layer {
  const float* attn_norm = nullptr;
  const float* qkv = nullptr;  // [q; k; v] rows, [qkv_width, hidden]
  const float* o = nullptr;    // [hidden, q_width]
  const float* mlp_norm = nullptr;
  const float* gate_up = nullptr;  // [gate; up] rows, [2 * intermediate, hidden]
  const float* down = nullptr;     // [hidden, intermediate]
  const std::uint16_t* qkv16 = nullptr;
  const std::uint16_t* o16 = nullptr;
  const std::uint16_t* gate_up16 = nullptr;
  const std::uint16_t* down16 = nullptr;
};

class Stack {
 public:
  void load(const Safetensors& sf, const std::string& prefix, const Config& cfg, cudaStream_t stream,
            Storage storage = Storage::f32);
  void release();

  const Config& config() const { return cfg_; }
  const std::vector<Layer>& layers() const { return layers_; }
  const float* norm() const { return norm_; }
  const float* inv_freq() const { return inv_freq_; }
  std::size_t bytes() const { return arena_.capacity(); }
  Storage storage() const { return storage_; }
  bool narrow() const { return storage_ != Storage::f32; }
  // 16-bit storage: widens layer `layer`'s matrices into the slot its FP32 pointers name. A no-op under f32.
  void stage(int layer, cudaStream_t stream) const;

 private:
  void load_narrow(const Safetensors& sf, const std::string& prefix, Bump& b, cudaStream_t stream);

  Config cfg_;
  Arena arena_;
  std::vector<Layer> layers_;
  const float* norm_ = nullptr;
  float* inv_freq_ = nullptr;
  Storage storage_ = Storage::f32;
  const std::uint16_t* packed_ = nullptr;  // layer l's matrices at packed_ + l * matrix_elems_
  float* slot_ = nullptr;
  std::size_t matrix_elems_ = 0;
};

// One sequence's K/V rows per layer, [capacity, kv_width] each, and an additive key bias row (0 or -inf).
class Cache {
 public:
  void plan(const Config& cfg, int capacity, cudaStream_t stream);
  void reset(cudaStream_t stream);
  void release();
  // Marks rows [length, length + rows) masked (-inf) or visible as keys before they are appended.
  void mask(const unsigned char* valid_host, int rows, cudaStream_t stream);

  int capacity() const { return capacity_; }
  int length() const { return length_; }
  std::size_t bytes() const { return arena_.capacity(); }
  float* keys(int layer) const { return keys_.at(std::size_t(layer)); }
  float* values(int layer) const { return values_.at(std::size_t(layer)); }
  const float* key_bias() const { return key_bias_; }
  void advance(int rows);

 private:
  Arena arena_;
  std::vector<float*> keys_, values_;
  float* key_bias_ = nullptr;
  int capacity_ = 0, length_ = 0, kv_width_ = 0;
};

struct Workspace {
  Arena arena;
  cudaStream_t stream = nullptr;
  int max_rows = 0;
  float* normed = nullptr;
  float* qkv = nullptr;
  float* attn = nullptr;
  float* gate_up = nullptr;
  float* act = nullptr;
  void* blas = nullptr;
  std::size_t blas_bytes = 0;

  void plan(const Config& cfg, int rows, cudaStream_t s);
  void release();
};

// Row-major y[m, n] = beta * y + x[m, k] @ w[n, k]^T (FP32, no TF32) with a caller-owned cuBLASLt workspace.
void gemm(void* blas, std::size_t blas_bytes, cudaStream_t stream, int rows, int out, int in, const float* x,
          const float* w, float* y, float beta);
void project(const Workspace& ws, int rows, int out, int in, const float* x, const float* w, float* y, float beta);

// hidden [rows, hidden] continues the cache's sequence (positions cache.length .. + rows) through every layer, in
// place; the final norm is not applied. Under 16-bit storage a pass of at most ops::k_gemv16_rows rows reads the 16-bit
// matrices directly (gemv16); a longer one widens each layer into the slot and runs the FP32 GEMMs.
void forward(const Stack& stack, Workspace& ws, float* hidden, int rows, Cache& cache);

}  // namespace h3::songgen::llama
