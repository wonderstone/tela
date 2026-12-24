#include "models/songgen/llama.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "kernels/linear/blas.h"
#include "models/songgen/ops.h"
#include "models/songgen/storage.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::songgen::llama {

namespace {

constexpr std::size_t k_blas_bytes = 32ull << 20;
const char* const k_leaves[] = {"attn_norm", "q", "k", "v", "o", "mlp_norm", "gate", "up", "down"};

void fail(const std::string& what) { throw std::runtime_error("songgen llama: " + what); }

const TensorView& tensor(const Safetensors& sf, const std::string& name, std::vector<std::int64_t> shape) {
  if (!sf.has(name)) fail("missing " + name + " (re-run tools/convert_songgen_weights.py)");
  const TensorView& v = sf.at(name);
  if (v.shape != shape) {
    std::string want, got;
    for (auto d : shape) want += std::to_string(d) + ",";
    for (auto d : v.shape) got += std::to_string(d) + ",";
    fail(name + ": shape [" + got + "] != expected [" + want + "]");
  }
  return v;
}

std::size_t elems(const TensorView& v) {
  std::size_t n = 1;
  for (auto d : v.shape) n *= std::size_t(d);
  return n;
}

std::uint32_t alignment_of(const void* p) {
  const auto bits = reinterpret_cast<std::uintptr_t>(p);
  const std::uintptr_t low = bits & (~bits + 1);
  return std::uint32_t(std::min<std::uintptr_t>(low ? low : 256, 256));
}

}  // namespace

Config infer(const Safetensors& sf, const std::string& prefix, int hidden, int heads, float eps, double rope_theta) {
  Config c;
  c.hidden = hidden;
  c.heads = heads;
  c.eps = eps;
  c.rope_theta = rope_theta;
  if (hidden <= 0 || heads <= 0 || hidden % heads != 0) fail("hidden must be a positive multiple of heads");
  c.head_dim = hidden / heads;
  while (sf.has(prefix + "layers." + std::to_string(c.layers) + ".q")) ++c.layers;
  if (c.layers == 0) fail("no " + prefix + "layers.*");
  const std::string l0 = prefix + "layers.0.";
  const TensorView& k = sf.at(l0 + "k");
  if (k.shape.size() != 2 || k.shape[1] != hidden || k.shape[0] % c.head_dim != 0) fail(l0 + "k: bad shape");
  c.kv_heads = int(k.shape[0] / c.head_dim);
  if (c.kv_heads <= 0 || heads % c.kv_heads != 0) fail(l0 + "k: kv heads do not divide heads");
  const TensorView& gate = sf.at(l0 + "gate");
  if (gate.shape.size() != 2 || gate.shape[1] != hidden) fail(l0 + "gate: bad shape");
  c.intermediate = int(gate.shape[0]);
  return c;
}

namespace {

// The final norm and the RoPE inverse frequencies, shared by both storage layouts.
void load_tail(const Safetensors& sf, const std::string& prefix, const Config& cfg, Bump& b, cudaStream_t stream,
               const float*& norm_out, float*& inv_out) {
  const std::int64_t h = cfg.hidden;
  const std::string norm_name = prefix + "norm";
  tensor(sf, norm_name, {h});
  std::vector<float> norm(static_cast<std::size_t>(h));
  read_into(sf, norm_name, norm.data(), norm.size());
  float* norm_dev = b.alloc<float>(std::size_t(h));
  CUDA_CHECK(cudaMemcpyAsync(norm_dev, norm.data(), norm.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  norm_out = norm_dev;

  std::vector<float> inv(static_cast<std::size_t>(cfg.head_dim / 2));
  for (std::size_t i = 0; i < inv.size(); ++i) {
    const float exponent = float(2 * i) / float(cfg.head_dim);
    inv[i] = 1.0f / float(std::pow(double(float(cfg.rope_theta)), double(exponent)));
  }
  inv_out = b.alloc<float>(inv.size());
  CUDA_CHECK(cudaMemcpyAsync(inv_out, inv.data(), inv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);  // norm and inv are stack temporaries
}

}  // namespace

void Stack::load(const Safetensors& sf, const std::string& prefix, const Config& cfg, cudaStream_t stream,
                 Storage storage) {
  release();
  cfg_ = cfg;
  storage_ = storage;
  const std::int64_t h = cfg.hidden, qw = cfg.q_width(), kvw = cfg.kv_width(), in = cfg.intermediate;
  if (storage != Storage::f32) {
    matrix_elems_ = std::size_t(cfg.qkv_width()) * h + std::size_t(h) * qw + std::size_t(3 * in) * h;
    Bump plan = Bump::measure();
    for (int i = 0; i < cfg.layers; ++i) plan.alloc<float>(std::size_t(2 * h));
    plan.alloc<float>(std::size_t(h));
    plan.alloc<float>(std::size_t(cfg.head_dim / 2));
    plan.alloc<std::uint16_t>(std::size_t(cfg.layers) * matrix_elems_);
    plan.alloc<float>(matrix_elems_);
    arena_.resize(plan.offset);
    Bump b = Bump::over(arena_.at(0), arena_.capacity());
    load_narrow(sf, prefix, b, stream);
    sf.advise_dontneed();
    return;
  }
  const std::size_t layer_floats =
      std::size_t(2 * h) + std::size_t(cfg.qkv_width()) * h + std::size_t(h) * qw + std::size_t(3 * in) * h;
  Bump plan = Bump::measure();
  for (int i = 0; i < cfg.layers; ++i) plan.alloc<float>(layer_floats);
  plan.alloc<float>(std::size_t(h));
  plan.alloc<float>(std::size_t(cfg.head_dim / 2));
  arena_.resize(plan.offset);
  Bump b = Bump::over(arena_.at(0), arena_.capacity());

  std::vector<float> staged(layer_floats);
  layers_.resize(std::size_t(cfg.layers));
  for (int i = 0; i < cfg.layers; ++i) {
    const std::string p = prefix + "layers." + std::to_string(i) + ".";
    const std::vector<std::vector<std::int64_t>> shapes = {{h}, {qw, h}, {kvw, h}, {kvw, h}, {h, qw},
                                                           {h}, {in, h}, {in, h}, {h, in}};
    float* dst = staged.data();
    for (std::size_t t = 0; t < shapes.size(); ++t) {
      const std::string name = p + k_leaves[t];
      const TensorView& v = tensor(sf, name, shapes[t]);
      read_into(sf, name, dst, elems(v));
      dst += elems(v);
    }
    float* dev = b.alloc<float>(layer_floats);
    CUDA_CHECK(cudaMemcpyAsync(dev, staged.data(), layer_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);  // staged is reused by the next layer
    Layer& l = layers_[std::size_t(i)];
    l.attn_norm = dev;
    l.qkv = dev + h;  // q, k, v are contiguous in the staged order
    l.o = l.qkv + std::size_t(cfg.qkv_width()) * h;
    l.mlp_norm = l.o + std::size_t(h) * qw;
    l.gate_up = l.mlp_norm + h;  // gate then up, contiguous
    l.down = l.gate_up + std::size_t(2 * in) * h;
  }
  load_tail(sf, prefix, cfg, b, stream, norm_, inv_freq_);
  sf.advise_dontneed();
}

// 16-bit layout: per layer the two FP32 norms, then the final norm and inv_freq, then every layer's matrices
// [q; k; v, o, gate; up, down] rounded to 16 bits (the FP32 slot's in-layer offsets), then the one FP32 slot.
void Stack::load_narrow(const Safetensors& sf, const std::string& prefix, Bump& b, cudaStream_t stream) {
  const Config& cfg = cfg_;
  const std::int64_t h = cfg.hidden, qw = cfg.q_width(), kvw = cfg.kv_width(), in = cfg.intermediate;
  std::vector<float*> norms(static_cast<std::size_t>(cfg.layers));
  for (float*& n : norms) n = b.alloc<float>(std::size_t(2 * h));
  load_tail(sf, prefix, cfg, b, stream, norm_, inv_freq_);
  std::uint16_t* packed = b.alloc<std::uint16_t>(std::size_t(cfg.layers) * matrix_elems_);
  slot_ = b.alloc<float>(matrix_elems_);
  packed_ = packed;

  const std::size_t off_o = std::size_t(cfg.qkv_width()) * h;
  const std::size_t off_gate_up = off_o + std::size_t(h) * qw;
  const std::size_t off_down = off_gate_up + std::size_t(2 * in) * h;
  std::vector<float> staged(matrix_elems_);
  std::vector<float> norm_pair(static_cast<std::size_t>(2 * h));
  std::vector<std::uint16_t> narrowed(matrix_elems_);
  const std::vector<std::vector<std::int64_t>> shapes = {{qw, h}, {kvw, h}, {kvw, h}, {h, qw},
                                                         {in, h}, {in, h}, {h, in}};
  const char* const leaves[] = {"q", "k", "v", "o", "gate", "up", "down"};
  layers_.resize(std::size_t(cfg.layers));
  for (int i = 0; i < cfg.layers; ++i) {
    const std::string p = prefix + "layers." + std::to_string(i) + ".";
    tensor(sf, p + "attn_norm", {h});
    tensor(sf, p + "mlp_norm", {h});
    read_into(sf, p + "attn_norm", norm_pair.data(), std::size_t(h));
    read_into(sf, p + "mlp_norm", norm_pair.data() + h, std::size_t(h));
    float* dst = staged.data();
    for (std::size_t t = 0; t < shapes.size(); ++t) {
      const std::string name = p + leaves[t];
      const TensorView& v = tensor(sf, name, shapes[t]);
      read_into(sf, name, dst, elems(v));
      dst += elems(v);
    }
    if (std::size_t(dst - staged.data()) != matrix_elems_) fail(p + ": matrix layout mismatch");
    songgen::storage::narrow(staged.data(), matrix_elems_, storage_, narrowed.data(), p + "*");
    std::uint16_t* layer16 = packed + std::size_t(i) * matrix_elems_;
    float* layer_norms = norms[std::size_t(i)];
    CUDA_CHECK(cudaMemcpyAsync(layer16, narrowed.data(), matrix_elems_ * sizeof(std::uint16_t), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(layer_norms, norm_pair.data(), norm_pair.size() * sizeof(float), cudaMemcpyHostToDevice,
                               stream));
    gpu::sync_setup(stream);  // narrowed and norm_pair are reused by the next layer
    Layer& l = layers_[std::size_t(i)];
    l.attn_norm = layer_norms;
    l.mlp_norm = layer_norms + h;
    l.qkv = slot_;
    l.o = slot_ + off_o;
    l.gate_up = slot_ + off_gate_up;
    l.down = slot_ + off_down;
    l.qkv16 = layer16;
    l.o16 = layer16 + off_o;
    l.gate_up16 = layer16 + off_gate_up;
    l.down16 = layer16 + off_down;
  }
}

void Stack::stage(int layer, cudaStream_t stream) const {
  if (!narrow()) return;
  if (layer < 0 || layer >= cfg_.layers) fail("stage: layer out of range");
  ops::widen(packed_ + std::size_t(layer) * matrix_elems_, matrix_elems_, storage_ == Storage::f16, slot_, stream);
}

void Stack::release() {
  layers_.clear();
  arena_.release();
  norm_ = nullptr;
  inv_freq_ = nullptr;
  packed_ = nullptr;
  slot_ = nullptr;
  matrix_elems_ = 0;
}

void Cache::plan(const Config& cfg, int capacity, cudaStream_t stream) {
  if (capacity <= 0 || capacity > ops::k_max_context) fail("cache capacity outside (0, ops::k_max_context]");
  release();
  kv_width_ = cfg.kv_width();
  Bump plan = Bump::measure();
  for (int i = 0; i < 2 * cfg.layers; ++i) plan.alloc<float>(std::size_t(capacity) * kv_width_);
  plan.alloc<float>(std::size_t(capacity));
  arena_.resize(plan.offset);
  Bump b = Bump::over(arena_.at(0), arena_.capacity());
  for (int i = 0; i < cfg.layers; ++i) {
    keys_.push_back(b.alloc<float>(std::size_t(capacity) * kv_width_));
    values_.push_back(b.alloc<float>(std::size_t(capacity) * kv_width_));
  }
  key_bias_ = b.alloc<float>(std::size_t(capacity));
  capacity_ = capacity;
  reset(stream);
}

void Cache::reset(cudaStream_t stream) {
  length_ = 0;
  if (key_bias_) CUDA_CHECK(cudaMemsetAsync(key_bias_, 0, std::size_t(capacity_) * sizeof(float), stream));
}

void Cache::release() {
  keys_.clear();
  values_.clear();
  arena_.release();
  key_bias_ = nullptr;
  capacity_ = length_ = 0;
}

void Cache::mask(const unsigned char* valid_host, int rows, cudaStream_t stream) {
  if (rows <= 0 || length_ + rows > capacity_) fail("mask rows past the cache capacity");
  std::vector<float> bias(static_cast<std::size_t>(rows));
  for (int r = 0; r < rows; ++r) bias[std::size_t(r)] = valid_host[r] ? 0.0f : -std::numeric_limits<float>::infinity();
  CUDA_CHECK(cudaMemcpyAsync(key_bias_ + length_, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice,
                             stream));
  gpu::sync_setup(stream);  // bias is a stack temporary
}

void Cache::advance(int rows) {
  if (rows <= 0 || length_ + rows > capacity_) fail("advance past the cache capacity");
  length_ += rows;
}

void Workspace::plan(const Config& cfg, int rows, cudaStream_t s) {
  if (rows <= 0) fail("workspace rows must be positive");
  if (arena.capacity() > 0 && rows <= max_rows) {
    stream = s;
    return;
  }
  release();
  Bump b = Bump::measure();
  const auto lay = [&](Bump& m) {
    normed = m.alloc<float>(std::size_t(rows) * cfg.hidden);
    qkv = m.alloc<float>(std::size_t(rows) * cfg.qkv_width());
    attn = m.alloc<float>(std::size_t(rows) * cfg.q_width());
    gate_up = m.alloc<float>(std::size_t(rows) * 2 * cfg.intermediate);
    act = m.alloc<float>(std::size_t(rows) * cfg.intermediate);
    blas = m.alloc<std::byte>(k_blas_bytes);
  };
  lay(b);
  arena.resize(b.offset);
  Bump real = Bump::over(arena.at(0), arena.capacity());
  lay(real);
  blas_bytes = k_blas_bytes;
  max_rows = rows;
  stream = s;
}

void Workspace::release() {
  arena.release();
  normed = qkv = attn = gate_up = act = nullptr;
  blas = nullptr;
  blas_bytes = 0;
  max_rows = 0;
}

void gemm(void* blas, std::size_t blas_bytes, cudaStream_t stream, int rows, int out, int in, const float* x,
          const float* w, float* y, float beta) {
  const std::uint32_t align = std::min({alignment_of(x), alignment_of(w), alignment_of(y)});
  linear::dense_gemm(linear::DenseGemm{.w = w,
                                       .x = x,
                                       .y = y,
                                       .m = rows,
                                       .n = out,
                                       .k = in,
                                       .ldx = in,
                                       .ldy = out,
                                       .alpha = 1.0f,
                                       .beta = beta,
                                       .min_align = align,
                                       .workspace = blas,
                                       .workspace_bytes = blas_bytes,
                                       .ldw = in,
                                       .trans_w = true},
                     stream);
}

void project(const Workspace& ws, int rows, int out, int in, const float* x, const float* w, float* y, float beta) {
  gemm(ws.blas, ws.blas_bytes, ws.stream, rows, out, in, x, w, y, beta);
}

void forward(const Stack& stack, Workspace& ws, float* hidden, int rows, Cache& cache) {
  const perf::Range range("songgen_llama");
  const Config& c = stack.config();
  if (rows <= 0 || rows > ws.max_rows) fail("forward rows outside (0, workspace rows]");
  if (cache.length() + rows > cache.capacity()) fail("K/V cache capacity exceeded");
  cudaStream_t s = ws.stream;
  const int pos0 = cache.length(), qkvw = c.qkv_width(), kvw = c.kv_width();
  const std::size_t row_bytes = std::size_t(kvw) * sizeof(float), pitch = std::size_t(qkvw) * sizeof(float);
  const bool direct = stack.narrow() && rows <= ops::k_gemv16_rows;  // read the 16-bit weights in place
  const bool half = stack.storage() == Storage::f16;
  const auto matmul = [&](int out, int in, const float* x, const float* w, const std::uint16_t* w16, float* y,
                          float beta) {
    if (direct) ops::gemv16(w16, half, x, rows, out, in, y, beta, s);
    else project(ws, rows, out, in, x, w, y, beta);
  };
  for (int i = 0; i < c.layers; ++i) {
    const Layer& l = stack.layers()[std::size_t(i)];
    if (!direct) stack.stage(i, s);
    ops::rms_norm(hidden, l.attn_norm, rows, c.hidden, c.eps, ws.normed, s);
    matmul(qkvw, c.hidden, ws.normed, l.qkv, l.qkv16, ws.qkv, 0.0f);
    ops::rope(ws.qkv, qkvw, rows, c.heads, c.head_dim, pos0, stack.inv_freq(), s);
    ops::rope(ws.qkv + c.q_width(), qkvw, rows, c.kv_heads, c.head_dim, pos0, stack.inv_freq(), s);
    CUDA_CHECK(cudaMemcpy2DAsync(cache.keys(i) + std::size_t(pos0) * kvw, row_bytes, ws.qkv + c.q_width(), pitch,
                                 row_bytes, rows, cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpy2DAsync(cache.values(i) + std::size_t(pos0) * kvw, row_bytes, ws.qkv + c.q_width() + kvw,
                                 pitch, row_bytes, rows, cudaMemcpyDeviceToDevice, s));
    ops::attend({.q = ws.qkv,
                 .ld_q = qkvw,
                 .keys = cache.keys(i),
                 .values = cache.values(i),
                 .key_bias = cache.key_bias(),
                 .rows = rows,
                 .context = pos0 + rows,
                 .heads = c.heads,
                 .kv_heads = c.kv_heads,
                 .head_dim = c.head_dim,
                 .pos0 = pos0,
                 .causal = true,
                 .out = ws.attn},
                s);
    matmul(c.hidden, c.q_width(), ws.attn, l.o, l.o16, hidden, 1.0f);
    ops::rms_norm(hidden, l.mlp_norm, rows, c.hidden, c.eps, ws.normed, s);
    matmul(2 * c.intermediate, c.hidden, ws.normed, l.gate_up, l.gate_up16, ws.gate_up, 0.0f);
    ops::silu_mul(ws.gate_up, rows, c.intermediate, ws.act, s);
    matmul(c.hidden, c.intermediate, ws.act, l.down, l.down16, hidden, 1.0f);
  }
  cache.advance(rows);
}

}  // namespace h3::songgen::llama
