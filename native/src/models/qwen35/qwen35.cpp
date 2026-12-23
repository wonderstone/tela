#include "models/qwen35/qwen35.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "kernels/linear/blas.h"
#include "models/qwen35/ops.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>

namespace h3::qwen35 {

namespace {

constexpr float k_l2_eps = 1e-6f;
constexpr std::size_t k_blas_bytes = 32ull << 20;
constexpr std::size_t k_inject_blas_bytes = 4ull << 20;
constexpr double k_default_rope_theta = 10000000.0;
constexpr double k_default_partial_rotary = 0.25;
constexpr int k_default_full_interval = 4;

using Shape = std::vector<std::int64_t>;

struct Part {
  std::string name;
  std::vector<Shape> shapes;  // accepted shapes, the first one canonical
};

struct Upload {
  std::vector<Part> parts;
  const float** target = nullptr;
  std::size_t count = 0;
};

std::size_t elems_of(const Shape& shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t(1),
                         [](std::size_t a, std::int64_t d) { return a * std::size_t(d); });
}

std::string shape_text(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

void fail(const std::string& what) { throw std::runtime_error("qwen35: " + what); }

void want(std::vector<Upload>& uploads, const Safetensors& sf, std::vector<Part> parts, const float*& target) {
  Upload up{std::move(parts), &target, 0};
  for (const Part& p : up.parts) {
    if (!sf.has(p.name)) fail("missing tensor " + p.name);
    const Shape& shape = sf.at(p.name).shape;
    if (std::find(p.shapes.begin(), p.shapes.end(), shape) == p.shapes.end())
      fail(p.name + " has shape " + shape_text(shape) + ", expected " + shape_text(p.shapes.front()));
    up.count += elems_of(shape);
  }
  uploads.push_back(std::move(up));
}

void want(std::vector<Upload>& uploads, const Safetensors& sf, const std::string& name, Shape shape,
          const float*& target) {
  want(uploads, sf, {Part{name, {std::move(shape)}}}, target);
}

void describe_linear(std::vector<Upload>& u, const Safetensors& sf, const Config& c, const std::string& p, Layer& l) {
  const std::int64_t h = c.hidden, cw = c.conv_width(), vw = c.value_width(), hv = c.v_heads;
  want(u, sf,
       {Part{p + "linear_attn.in_proj_qkv.weight", {{cw, h}}}, Part{p + "linear_attn.in_proj_z.weight", {{vw, h}}},
        Part{p + "linear_attn.in_proj_b.weight", {{hv, h}}}, Part{p + "linear_attn.in_proj_a.weight", {{hv, h}}}},
       l.in_proj);
  want(u, sf, {Part{p + "linear_attn.conv1d.weight", {{cw, 1, c.conv_kernel}, {cw, c.conv_kernel}}}}, l.conv);
  want(u, sf, p + "linear_attn.A_log", {hv}, l.a_log);
  want(u, sf, p + "linear_attn.dt_bias", {hv}, l.dt_bias);
  want(u, sf, p + "linear_attn.norm.weight", {c.v_dim}, l.gate_norm);
  want(u, sf, p + "linear_attn.out_proj.weight", {h, vw}, l.out_proj);
}

void describe_full(std::vector<Upload>& u, const Safetensors& sf, const Config& c, const std::string& p, Layer& l) {
  const std::int64_t h = c.hidden, qw = c.query_width(), kvw = c.kv_width();
  want(u, sf,
       {Part{p + "self_attn.q_proj.weight", {{2 * qw, h}}}, Part{p + "self_attn.k_proj.weight", {{kvw, h}}},
        Part{p + "self_attn.v_proj.weight", {{kvw, h}}}},
       l.in_proj);
  want(u, sf, p + "self_attn.q_norm.weight", {c.head_dim}, l.q_norm);
  want(u, sf, p + "self_attn.k_norm.weight", {c.head_dim}, l.k_norm);
  want(u, sf, p + "self_attn.o_proj.weight", {h, qw}, l.out_proj);
}

void describe_layer(std::vector<Upload>& u, const Safetensors& sf, const Config& c, const std::string& p, Layer& l) {
  const std::int64_t h = c.hidden, i = c.intermediate;
  want(u, sf, p + "input_layernorm.weight", {h}, l.input_norm);
  want(u, sf, p + "post_attention_layernorm.weight", {h}, l.post_norm);
  if (l.mixer == Mixer::linear) describe_linear(u, sf, c, p, l);
  else describe_full(u, sf, c, p, l);
  want(u, sf, {Part{p + "mlp.gate_proj.weight", {{i, h}}}, Part{p + "mlp.up_proj.weight", {{i, h}}}}, l.gate_up);
  want(u, sf, p + "mlp.down_proj.weight", {h, i}, l.down);
}

// Any other tensor under the layer prefix (biases, refiner buffers) changes the layer's math: refuse it, unless the
// caller names it as foreign and loads it itself.
void reject_extras(const Safetensors& sf, const std::string& prefix, const std::vector<Upload>& uploads,
                   std::size_t first, const std::vector<std::string>& foreign) {
  std::set<std::string> known;
  for (std::size_t i = first; i < uploads.size(); ++i)
    for (const Part& p : uploads[i].parts) known.insert(p.name);
  for (const std::string& name : foreign) known.insert(prefix + name);
  for (const std::string& name : sf.names())
    if (name.starts_with(prefix) && !known.contains(name)) fail("unsupported tensor " + name);
}

void* upload(Arena& arena, const Safetensors& sf, const std::vector<Upload>& uploads, std::size_t extra_bytes,
             cudaStream_t stream) {
  Bump m = Bump::measure();
  for (const Upload& up : uploads) m.alloc<float>(up.count);
  m.alloc<std::byte>(extra_bytes);
  arena.resize(m.bytes());
  Bump b = Bump::over(arena.at(0), arena.capacity());
  std::vector<float> staged;
  for (const Upload& up : uploads) {
    float* dst = b.alloc<float>(up.count);
    *up.target = dst;
    for (const Part& p : up.parts) {
      const std::size_t count = elems_of(sf.at(p.name).shape);
      staged.resize(count);
      read_into(sf, p.name, staged.data(), count);
      CUDA_CHECK(cudaMemcpyAsync(dst, staged.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
      dst += count;
    }
  }
  return extra_bytes ? b.alloc<std::byte>(extra_bytes) : nullptr;
}

constexpr std::size_t k_stage_align_elems = 128;

struct Blocks {
  const std::uint16_t* packed = nullptr;
  float* slot = nullptr;
  std::vector<std::size_t> begin, elems;
};

// Uploads [bounds[l], bounds[l + 1]) become BF16 block l, each tensor at the element offset it widens to in the slot;
// the uploads past bounds.back() (the final norm) stay FP32.
Blocks pack(Arena& arena, const Safetensors& sf, const std::vector<Upload>& uploads,
            std::span<const std::size_t> bounds, cudaStream_t stream) {
  Blocks out;
  std::vector<std::size_t> offset(uploads.size());
  std::size_t total = 0, slot = 0;
  for (std::size_t l = 0; l + 1 < bounds.size(); ++l) {
    std::size_t at = 0;
    for (std::size_t u = bounds[l]; u < bounds[l + 1]; ++u) {
      offset[u] = at;
      at += round_up(uploads[u].count, k_stage_align_elems);
    }
    out.begin.push_back(total);
    out.elems.push_back(at);
    total += at;
    slot = std::max(slot, at);
  }
  Bump m = Bump::measure();
  m.alloc<std::uint16_t>(total);
  m.alloc<float>(slot);
  for (std::size_t u = bounds.back(); u < uploads.size(); ++u) m.alloc<float>(uploads[u].count);
  arena.resize(m.bytes());
  CUDA_CHECK(cudaMemsetAsync(arena.at(0), 0, arena.capacity(), stream));

  Bump b = Bump::over(arena.at(0), arena.capacity());
  std::uint16_t* packed = b.alloc<std::uint16_t>(total);
  out.packed = packed;
  out.slot = b.alloc<float>(slot);
  for (std::size_t l = 0; l + 1 < bounds.size(); ++l) {
    for (std::size_t u = bounds[l]; u < bounds[l + 1]; ++u) {
      std::uint16_t* dst = packed + out.begin[l] + offset[u];
      *uploads[u].target = out.slot + offset[u];
      for (const Part& p : uploads[u].parts) {
        const TensorView& view = sf.at(p.name);
        if (view.dtype != Dtype::bf16)
          fail(p.name + " is " + dtype_name(view.dtype) + ", BF16 storage needs BF16 tensors");
        const std::size_t count = elems_of(view.shape);
        CUDA_CHECK(cudaMemcpyAsync(dst, view.data, count * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
        dst += count;
      }
    }
  }
  std::vector<float> staged;
  for (std::size_t u = bounds.back(); u < uploads.size(); ++u) {
    float* dst = b.alloc<float>(uploads[u].count);
    *uploads[u].target = dst;
    for (const Part& p : uploads[u].parts) {
      const std::size_t count = elems_of(sf.at(p.name).shape);
      staged.resize(count);
      read_into(sf, p.name, staged.data(), count);
      CUDA_CHECK(cudaMemcpyAsync(dst, staged.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
      dst += count;
    }
  }
  return out;
}

std::uint32_t alignment_of(const void* p) {
  const auto bits = reinterpret_cast<std::uintptr_t>(p);
  const std::uintptr_t low = bits & (~bits + 1);
  return std::uint32_t(std::min<std::uintptr_t>(low ? low : 256, 256));
}

// Row-major C[m, n] = alpha * A[m, k] * op(B) + beta * C, op(B) = B^T for B [n, k] (a Linear weight) when trans_b.
void gemm(void* ws, std::size_t ws_bytes, cudaStream_t stream, bool trans_b, int m, int n, int k, float alpha,
          const float* a, int lda, const float* b, int ldb, float beta, float* c, int ldc) {
  const std::uint32_t align = std::min({alignment_of(a), alignment_of(b), alignment_of(c)});
  linear::dense_gemm(linear::DenseGemm{.w = b,
                                       .x = a,
                                       .y = c,
                                       .m = m,
                                       .n = n,
                                       .k = k,
                                       .ldx = lda,
                                       .ldy = ldc,
                                       .alpha = alpha,
                                       .beta = beta,
                                       .min_align = align,
                                       .workspace = ws,
                                       .workspace_bytes = ws_bytes,
                                       .ldw = ldb,
                                       .trans_w = trans_b},
                     stream);
}

void gemm(const Workspace& ws, bool trans_b, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
          int ldb, float beta, float* c, int ldc) {
  gemm(ws.blas, ws.blas_bytes, ws.stream, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void project(const Workspace& ws, int rows, int out, int in, const float* x, const float* w, float* y, float beta) {
  gemm(ws, true, rows, out, in, 1.0f, x, in, w, in, beta, y, out);
}

void check_pass(const Config& cfg, const Layer& layer, const Workspace& ws, const Pass& pass) {
  if (pass.rows <= 0 || pass.rows > ws.max_rows)
    fail("pass rows " + std::to_string(pass.rows) + " outside (0, " + std::to_string(ws.max_rows) + "]");
  if (pass.pos0 < 0) fail("negative pos0");
  if (const State* st = pass.state) {
    if (st->mixer != layer.mixer) fail("state mixer differs from the layer's");
    if (pass.pos0 != st->length)
      fail("pos0 " + std::to_string(pass.pos0) + " != state length " + std::to_string(st->length));
    if (pass.reverse) fail("a reverse scan cannot continue a cached sequence");
    if (layer.mixer == Mixer::full && st->length + pass.rows > st->capacity) fail("KV cache capacity exceeded");
  }
  if (!ws.proj || !layer.in_proj || cfg.hidden <= 0) fail("mix before load/plan");
}

void mix_linear(const Config& c, const Layer& l, Workspace& ws, const float* x, const Pass& pass, float* y,
                float beta) {
  const perf::Range range("qwen35_linear");
  const int rows = pass.rows, width = c.linear_proj_width(), cw = c.conv_width(), vw = c.value_width();
  State* st = pass.state;
  cudaStream_t s = ws.stream;
  project(ws, rows, width, c.hidden, x, l.in_proj, ws.proj, 0.0f);
  ops::conv_silu(ws.proj, width, rows, cw, l.conv, c.conv_kernel, st ? st->conv : nullptr, pass.reverse, ws.mixed, cw,
                 s);
  if (st) ops::conv_push(ws.proj, width, rows, cw, c.conv_kernel, st->conv, s);
  ops::l2_norm({ws.mixed, c.k_heads, cw, c.k_dim}, rows * c.k_heads, c.k_dim, k_l2_eps,
               float(1.0 / std::sqrt(double(c.k_dim))), s);
  ops::l2_norm({ws.mixed + c.key_width(), c.k_heads, cw, c.k_dim}, rows * c.k_heads, c.k_dim, k_l2_eps, 1.0f, s);
  ops::gates(ws.proj, width, cw + vw + c.v_heads, cw + vw, rows, c.v_heads, l.a_log, l.dt_bias, ws.g, ws.beta, s);
  ops::delta_scan({.qkv = ws.mixed,
                   .ld = cw,
                   .g = ws.g,
                   .beta = ws.beta,
                   .rows = rows,
                   .k_heads = c.k_heads,
                   .v_heads = c.v_heads,
                   .k_dim = c.k_dim,
                   .v_dim = c.v_dim,
                   .state = st ? st->recurrent : nullptr,
                   .reverse = pass.reverse,
                   .out = ws.core},
                  s);
  ops::gated_norm({ws.core, 1, c.v_dim, 0}, {ws.proj + cw, c.v_heads, width, c.v_dim}, l.gate_norm,
                  rows * c.v_heads, c.v_dim, c.eps, s);
  project(ws, rows, c.hidden, vw, ws.core, l.out_proj, y, beta);
  if (st) st->length += rows;
}

void mix_full(const Config& c, const Layer& l, Workspace& ws, const float* x, const Pass& pass, float* y, float beta) {
  const perf::Range range("qwen35_full");
  const int rows = pass.rows, width = c.full_proj_width(), qw = c.query_width(), kvw = c.kv_width();
  const int hd = c.head_dim;
  State* st = pass.state;
  cudaStream_t s = ws.stream;
  project(ws, rows, width, c.hidden, x, l.in_proj, ws.proj, 0.0f);
  const ops::Rows q{ws.proj, c.heads, width, 2 * hd}, k{ws.proj + 2 * qw, c.kv_heads, width, hd};
  ops::rms_norm(q, q, l.q_norm, true, rows * c.heads, hd, c.eps, s);
  ops::rms_norm(k, k, l.k_norm, true, rows * c.kv_heads, hd, c.eps, s);
  ops::rope(q, rows * c.heads, c.rotary_dim, pass.pos0, ws.inv_freq, s);
  ops::rope(k, rows * c.kv_heads, c.rotary_dim, pass.pos0, ws.inv_freq, s);

  const float* keys = ws.proj + 2 * qw;
  const float* values = keys + kvw;
  int ld_kv = width, context = rows, mask_pos0 = 0;
  if (st) {
    const std::size_t pitch = std::size_t(width) * sizeof(float), row_bytes = std::size_t(kvw) * sizeof(float);
    CUDA_CHECK(cudaMemcpy2DAsync(st->keys + std::size_t(st->length) * kvw, row_bytes, keys, pitch, row_bytes, rows,
                                 cudaMemcpyDeviceToDevice, s));
    CUDA_CHECK(cudaMemcpy2DAsync(st->values + std::size_t(st->length) * kvw, row_bytes, values, pitch, row_bytes, rows,
                                 cudaMemcpyDeviceToDevice, s));
    keys = st->keys;
    values = st->values;
    ld_kv = kvw;
    context = st->length + rows;
    mask_pos0 = st->length;
  }
  if (context > ws.max_context) fail("attention context exceeds the workspace's max_context");
  const float scale = float(1.0 / std::sqrt(double(hd)));
  const int group = c.heads / c.kv_heads;
  for (int h = 0; h < c.heads; ++h) {
    const int kv = h / group;
    gemm(ws, true, rows, context, hd, scale, ws.proj + std::size_t(h) * 2 * hd, width, keys + std::size_t(kv) * hd,
         ld_kv, 0.0f, ws.scores, context);
    ops::softmax(ws.scores, context, rows, context, pass.causal, mask_pos0, s);
    gemm(ws, false, rows, hd, context, 1.0f, ws.scores, context, values + std::size_t(kv) * hd, ld_kv, 0.0f,
         ws.core + std::size_t(h) * hd, qw);
  }
  ops::sigmoid_gate(ws.core, rows, c.heads, hd, ws.proj, width, s);
  project(ws, rows, c.hidden, qw, ws.core, l.out_proj, y, beta);
  if (st) st->length += rows;
}

int read_int(const nlohmann::json& j, const char* key) {
  if (!j.contains(key)) fail(std::string("config lacks ") + key);
  return j.at(key).get<int>();
}

}  // namespace

Config load_config(const std::filesystem::path& config_json, std::string_view section) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) fail("cannot open " + config_json.string());
  const nlohmann::json root = nlohmann::json::parse(in);
  const std::string key(section);
  if (!key.empty() && !root.contains(key)) fail(config_json.string() + " has no \"" + key + "\" section");
  const nlohmann::json& j = key.empty() ? root : root.at(key);

  Config c;
  c.hidden = read_int(j, "hidden_size");
  c.intermediate = read_int(j, "intermediate_size");
  c.heads = read_int(j, "num_attention_heads");
  c.kv_heads = read_int(j, "num_key_value_heads");
  c.head_dim = j.contains("head_dim") ? j.at("head_dim").get<int>() : c.hidden / std::max(c.heads, 1);
  c.k_heads = read_int(j, "linear_num_key_heads");
  c.v_heads = read_int(j, "linear_num_value_heads");
  c.k_dim = read_int(j, "linear_key_head_dim");
  c.v_dim = read_int(j, "linear_value_head_dim");
  c.conv_kernel = read_int(j, "linear_conv_kernel_dim");
  c.eps = j.value("rms_norm_eps", 1e-6f);

  const nlohmann::json rope = j.contains("rope_parameters") ? j.at("rope_parameters")
                              : j.contains("rope_scaling") && j.at("rope_scaling").is_object() ? j.at("rope_scaling")
                                                                                               : nlohmann::json::object();
  if (rope.contains("rope_type") && rope.at("rope_type").get<std::string>() != "default")
    fail("only the default rope type is supported, got " + rope.at("rope_type").get<std::string>());
  c.rope_theta = rope.value("rope_theta", j.value("rope_theta", k_default_rope_theta));
  const double partial = rope.value("partial_rotary_factor", j.value("partial_rotary_factor", k_default_partial_rotary));
  c.rotary_dim = int(c.head_dim * partial);

  if (j.contains("layer_types")) {
    for (const auto& t : j.at("layer_types")) {
      const std::string type = t.get<std::string>();
      if (type == "linear_attention") c.layers.push_back(Mixer::linear);
      else if (type == "full_attention") c.layers.push_back(Mixer::full);
      else fail("unknown layer type " + type);
    }
  } else {
    const int count = read_int(j, "num_hidden_layers");
    const int interval = j.value("full_attention_interval", k_default_full_interval);
    for (int i = 0; i < count; ++i) c.layers.push_back((i + 1) % interval == 0 ? Mixer::full : Mixer::linear);
  }
  validate(c);
  return c;
}

void validate(const Config& c) {
  if (c.hidden <= 0 || c.intermediate <= 0 || c.heads <= 0 || c.kv_heads <= 0 || c.head_dim <= 0)
    fail("non-positive attention dims");
  if (c.heads % c.kv_heads != 0) fail("num_attention_heads must be a multiple of num_key_value_heads");
  if (c.k_heads <= 0 || c.v_heads <= 0 || c.v_heads % c.k_heads != 0)
    fail("linear_num_value_heads must be a positive multiple of linear_num_key_heads");
  if (c.k_dim != 64 && c.k_dim != 128 && c.k_dim != 256) fail("linear_key_head_dim must be 64, 128 or 256");
  if (c.v_dim <= 0 || c.conv_kernel < 1) fail("non-positive linear value dim or conv kernel");
  if (c.rotary_dim <= 0 || c.rotary_dim % 2 != 0 || c.rotary_dim > c.head_dim)
    fail("rotary dim must be even and within head_dim");
  if (!(c.rope_theta > 0.0) || !(c.eps > 0.0f)) fail("rope_theta and rms_norm_eps must be positive");
  if (c.layers.empty()) fail("no layers");
}

void Weights::load(const Safetensors& sf, const Config& cfg, const std::string& prefix, std::span<const int> indices,
                   const std::string& final_norm, cudaStream_t stream, const LoadOptions& options) {
  release();
  validate(cfg);
  layers_.resize(indices.size());
  std::vector<Upload> uploads;
  std::vector<std::size_t> bounds{0};
  for (std::size_t i = 0; i < indices.size(); ++i) {
    const int index = indices[i];
    if (index < 0 || index >= int(cfg.layers.size())) fail("layer index " + std::to_string(index) + " out of range");
    const std::string p = prefix + std::to_string(index) + ".";
    layers_[i].mixer = cfg.layers[std::size_t(index)];
    const std::size_t first = uploads.size();
    describe_layer(uploads, sf, cfg, p, layers_[i]);
    reject_extras(sf, p, uploads, first, options.foreign);
    bounds.push_back(uploads.size());
  }
  if (!final_norm.empty()) want(uploads, sf, final_norm, {cfg.hidden}, final_norm_);
  if (options.storage == Storage::f32) {
    upload(arena_, sf, uploads, 0, stream);
  } else {
    Blocks blocks = pack(arena_, sf, uploads, bounds, stream);
    packed_ = blocks.packed;
    slot_ = blocks.slot;
    block_begin_ = std::move(blocks.begin);
    block_elems_ = std::move(blocks.elems);
  }
  storage_ = options.storage;
  gpu::sync_setup(stream);
}

void Weights::release() {
  arena_.release();
  layers_.clear();
  final_norm_ = nullptr;
  storage_ = Storage::f32;
  packed_ = nullptr;
  slot_ = nullptr;
  block_begin_.clear();
  block_elems_.clear();
}

const Layer& Weights::stage(std::size_t index, cudaStream_t stream) const {
  const Layer& layer = layers_.at(index);
  if (storage_ == Storage::bf16) ops::widen(packed_ + block_begin_[index], block_elems_[index], slot_, stream);
  return layer;
}

void Cache::plan(const Config& cfg, std::span<const Mixer> visits, int capacity, cudaStream_t stream) {
  release();
  if (capacity <= 0) fail("cache capacity must be positive");
  states_.resize(visits.size());
  auto layout = [&](Bump& b) {
    for (std::size_t i = 0; i < visits.size(); ++i) {
      State& st = states_[i];
      st = State{visits[i], nullptr, nullptr, nullptr, nullptr, capacity, 0};
      if (st.mixer == Mixer::linear) {
        st.conv = b.alloc<float>(std::size_t(cfg.conv_width()) * std::max(cfg.conv_kernel - 1, 1));
        st.recurrent = b.alloc<float>(std::size_t(cfg.v_heads) * cfg.k_dim * cfg.v_dim);
      } else {
        st.keys = b.alloc<float>(std::size_t(capacity) * cfg.kv_width());
        st.values = b.alloc<float>(std::size_t(capacity) * cfg.kv_width());
      }
    }
  };
  Bump m = Bump::measure();
  layout(m);
  arena_.resize(m.bytes());
  Bump b = Bump::over(arena_.at(0), arena_.capacity());
  layout(b);
  reset(stream);
}

void Cache::reset(cudaStream_t stream) {
  if (arena_.capacity()) CUDA_CHECK(cudaMemsetAsync(arena_.at(0), 0, arena_.capacity(), stream));
  for (State& st : states_) st.length = 0;
}

void Cache::release() {
  arena_.release();
  states_.clear();
}

void Workspace::plan(const Config& cfg, int rows, int context, cudaStream_t s) {
  release();
  validate(cfg);
  if (rows <= 0 || context < 0) fail("workspace rows must be positive");
  stream = s;
  max_rows = rows;
  max_context = std::max(context, rows);
  const std::size_t r = std::size_t(rows);
  const int proj_cols = std::max({cfg.linear_proj_width(), cfg.full_proj_width(), 2 * cfg.intermediate});
  const int core_cols = std::max({cfg.value_width(), cfg.query_width(), cfg.intermediate});
  auto layout = [&](Bump& b) {
    normed = b.alloc<float>(r * cfg.hidden);
    proj = b.alloc<float>(r * proj_cols);
    mixed = b.alloc<float>(r * cfg.conv_width());
    g = b.alloc<float>(r * cfg.v_heads);
    beta = b.alloc<float>(r * cfg.v_heads);
    core = b.alloc<float>(r * core_cols);
    scores = b.alloc<float>(r * std::size_t(max_context));
    inv_freq = b.alloc<float>(std::size_t(cfg.rotary_dim / 2));
    blas = b.alloc<std::byte>(k_blas_bytes);
  };
  Bump m = Bump::measure();
  layout(m);
  arena.resize(m.bytes());
  Bump b = Bump::over(arena.at(0), arena.capacity());
  layout(b);
  blas_bytes = k_blas_bytes;

  std::vector<float> freq(std::size_t(cfg.rotary_dim / 2));
  for (int i = 0; i < cfg.rotary_dim / 2; ++i)
    freq[std::size_t(i)] = 1.0f / std::pow(float(cfg.rope_theta), float(2 * i) / float(cfg.rotary_dim));
  CUDA_CHECK(cudaMemcpyAsync(inv_freq, freq.data(), freq.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
}

void Workspace::release() {
  arena.release();
  stream = nullptr;
  max_rows = max_context = 0;
  normed = proj = mixed = g = beta = core = scores = inv_freq = nullptr;
  blas = nullptr;
  blas_bytes = 0;
}

void mix(const Config& cfg, const Layer& layer, Workspace& ws, const float* x, const Pass& pass, float* y,
         float beta) {
  check_pass(cfg, layer, ws, pass);
  if (x == y) fail("mix output may not alias its input");
  if (layer.mixer == Mixer::linear) mix_linear(cfg, layer, ws, x, pass, y, beta);
  else mix_full(cfg, layer, ws, x, pass, y, beta);
}

void forward(const Config& cfg, const Layer& layer, Workspace& ws, float* hidden, const Pass& pass) {
  check_pass(cfg, layer, ws, pass);
  norm(cfg, layer.input_norm, hidden, pass.rows, ws.normed, ws.stream);
  mix(cfg, layer, ws, ws.normed, pass, hidden, 1.0f);
  mlp(cfg, layer, ws, hidden, pass.rows);
}

void mlp(const Config& cfg, const Layer& layer, Workspace& ws, float* hidden, int rows) {
  if (rows <= 0 || rows > ws.max_rows) fail("mlp rows outside (0, workspace rows]");
  if (!ws.proj || !layer.gate_up || !layer.down) fail("mlp before load/plan");
  const int inter = cfg.intermediate;
  norm(cfg, layer.post_norm, hidden, rows, ws.normed, ws.stream);
  project(ws, rows, 2 * inter, cfg.hidden, ws.normed, layer.gate_up, ws.proj, 0.0f);
  ops::silu_mul(ws.proj, rows, inter, ws.core, ws.stream);
  project(ws, rows, cfg.hidden, inter, ws.core, layer.down, hidden, 1.0f);
}

void norm(const Config& cfg, const float* w, const float* x, int rows, float* y, cudaStream_t stream) {
  ops::rms_norm({const_cast<float*>(x), 1, cfg.hidden, 0}, {y, 1, cfg.hidden, 0}, w, true, rows, cfg.hidden, cfg.eps,
                stream);
}

void Injection::load(const std::filesystem::path& weights, int width, std::optional<float> ortho_eps,
                     cudaStream_t stream) {
  release();
  if (width <= 0) fail("injection width must be positive");
  const Safetensors sf(weights);
  const std::set<std::string> names(sf.names().begin(), sf.names().end());
  if (names != std::set<std::string>{"projection.weight", "log_a", "dt_bias"})
    fail("unexpected Flash injection parameter names in " + weights.string());
  std::vector<Upload> uploads;
  want(uploads, sf, "projection.weight", {width, width}, projection_);
  const std::vector<float> projection = read_as<float>(sf, "projection.weight");
  const std::vector<float> log_a = read_as<float>(sf, "log_a"), dt_bias = read_as<float>(sf, "dt_bias");
  if (log_a.size() != std::size_t(width) || dt_bias.size() != std::size_t(width))
    fail("the Flash injection dimensions differ from the decoder");
  for (const std::vector<float>* v : {&projection, &log_a, &dt_bias})
    if (!std::all_of(v->begin(), v->end(), [](float x) { return std::isfinite(x); }))
      fail("the saved Flash injection contains nonfinite weights");

  std::vector<float> scale(static_cast<std::size_t>(width));
  std::vector<float> decay(static_cast<std::size_t>(width));
  for (std::size_t i = 0; i < scale.size(); ++i) {
    const float step = dt_bias[i] > 20.0f ? dt_bias[i] : std::log1p(std::exp(dt_bias[i]));
    scale[i] = step;
    decay[i] = std::exp(-step * std::exp(log_a[i]));
  }
  const std::size_t vec_bytes = round_up(scale.size() * sizeof(float), std::size_t(256));
  std::byte* extra = static_cast<std::byte*>(upload(arena_, sf, uploads, 2 * vec_bytes + k_inject_blas_bytes, stream));
  float* scale_dev = reinterpret_cast<float*>(extra);
  float* decay_dev = reinterpret_cast<float*>(extra + vec_bytes);
  CUDA_CHECK(cudaMemcpyAsync(scale_dev, scale.data(), scale.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(decay_dev, decay.data(), decay.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  scale_ = scale_dev;
  decay_ = decay_dev;
  blas_ = extra + 2 * vec_bytes;
  blas_bytes_ = k_inject_blas_bytes;
  width_ = width;
  ortho_eps_ = ortho_eps;
  gpu::sync_setup(stream);
}

void Injection::release() {
  arena_.release();
  width_ = 0;
  projection_ = scale_ = decay_ = nullptr;
  blas_ = nullptr;
  blas_bytes_ = 0;
}

void Injection::write(const float* hidden, int rows, float* out, cudaStream_t stream) const {
  if (!projection_) fail("injection write before load");
  gemm(blas_, blas_bytes_, stream, true, rows, width_, width_, 1.0f, hidden, width_, projection_, width_, 0.0f, out,
       width_);
  ops::scale_cols(out, rows, width_, scale_, stream);
}

void Injection::apply(const float* state, const float* write, int rows, float* out, cudaStream_t stream) const {
  if (!decay_) fail("injection apply before load");
  ops::inject(state, decay_, write, rows, width_, ortho_eps_.has_value(), ortho_eps_.value_or(0.0f), out, stream);
}

}  // namespace h3::qwen35
