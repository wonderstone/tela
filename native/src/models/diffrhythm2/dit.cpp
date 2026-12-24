#include "h3/diffrhythm2_dit.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/diffrhythm2/ops.h"
#include "models/qwen35/ops.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::diffrhythm2 {

namespace {

namespace fs = std::filesystem;
namespace qops = qwen35::ops;
using Shape = std::vector<std::int64_t>;

constexpr std::size_t k_blas_bytes = 32ull << 20;
constexpr float k_text_time = -1.0f;
constexpr float k_cache_time = 1.0f;
constexpr float k_cfg_off = 1e-5f;
constexpr float k_end_mse = 0.05f;
constexpr int k_max_text_rows = 8192;
constexpr int k_max_frames = 1 << 14;
constexpr std::size_t k_layer_uploads = 8;        // describe() wants this many uploads per transformer block
constexpr std::size_t k_stage_align_elems = 128;  // 512-byte offsets in the FP32 slot keep cuBLAS on aligned paths
constexpr float k_f16_max = 65504.0f;
const std::string k_upstream_prefix = "transformer.";
const std::string k_probe = "time_embed.time_mlp.0.weight";

void fail(const std::string& what) { throw std::runtime_error("diffrhythm2 dit: " + what); }

std::size_t elems_of(const Shape& shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t(1),
                         [](std::size_t a, std::int64_t d) { return a * std::size_t(d); });
}

std::string shape_text(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

struct Part {
  std::string name;
  Shape shape;
};

// Parts are packed row-wise into one device tensor.
struct Upload {
  std::vector<Part> parts;
  const float** target = nullptr;
  std::size_t count = 0;
};

struct Layer {
  const float* input_norm = nullptr;
  const float* post_norm = nullptr;
  const float* qkv = nullptr;  // [q_proj; k_proj; v_proj]
  const float* out = nullptr;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  const float* gate_up = nullptr;  // [gate_proj; up_proj]
  const float* down = nullptr;
};

struct Linear {
  const float* weight = nullptr;
  const float* bias = nullptr;
};

struct Top {
  Linear time1, time2;    // time_embed.time_mlp.0 / .2
  Linear input1, input2;  // input_embed.proj / proj_2
  Linear latent1, latent2;
  Linear modulation;  // norm_out.linear
  Linear head;        // proj_out
  const float* text_table = nullptr;
};

enum class Pass : std::uint8_t { text, block, commit };

// Branch of the i-th row group in a pass of `count` groups: a lone group runs `first`, a pair is cond then uncond.
Branch branch_at(Branch first, int i) { return i == 0 ? first : Branch::uncond; }

// FP32 -> BF16 bits, round to nearest even (NaN stays a quiet NaN).
std::uint16_t to_bf16(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  bits += 0x7fffu + ((bits >> 16) & 1u);
  return std::uint16_t(bits >> 16);
}

// FP32 -> IEEE half bits, round to nearest even, subnormals kept; |v| above the half range is the caller's to reject.
std::uint16_t to_f16(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::uint32_t abs = bits & 0x7fffffffu;
  if (abs >= 0x47800000u) return std::uint16_t(sign | (abs > 0x7f800000u ? 0x7e00u : 0x7c00u));  // >= 65536: inf/NaN
  if (abs < 0x38800000u) {  // below 2^-14: half subnormal (or zero)
    if (abs < 0x33000000u) return std::uint16_t(sign);  // under half the smallest subnormal
    const std::uint32_t mant = (abs & 0x7fffffu) | 0x800000u;
    const int shift = 126 - int(abs >> 23);  // value / 2^-24 = mant * 2^(exp - 127 - 23 + 24), shift in [14, 24]
    const std::uint32_t q = mant >> shift;
    const std::uint32_t rem = mant & ((1u << shift) - 1u), halfway = 1u << (shift - 1);
    std::uint32_t out = q;
    if (rem > halfway || (rem == halfway && (q & 1u))) ++out;
    return std::uint16_t(sign | out);
  }
  std::uint32_t out = ((abs >> 13) - (112u << 10));  // rebias 127 -> 15
  const std::uint32_t rem = abs & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (out & 1u))) ++out;  // a carry into the exponent is still correct
  return std::uint16_t(sign | out);
}

void validate(const DitConfig& c) {
  if (c.dim <= 0 || c.depth <= 0 || c.heads <= 0 || c.ff_mult <= 0 || c.mel_dim <= 0 || c.block_size <= 0)
    fail("config dims must be positive");
  if (c.dim % c.heads != 0 || c.head_dim() % 2 != 0) fail("dim must split into even-width heads");
  if (c.text_num_embeds <= 0 || c.cond_dim <= 0 || c.freq_dim <= 2 || c.freq_dim % 2 != 0)
    fail("text_num_embeds, cond_dim and an even freq_dim > 2 are required");
}

}  // namespace

DitConfig load_dit_config(const fs::path& config_json) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) fail("cannot open " + config_json.string());
  const auto j = nlohmann::json::parse(in);
  DitConfig c;
  c.dim = j.value("dim", c.dim);
  c.depth = j.value("depth", c.depth);
  c.heads = j.value("heads", c.heads);
  c.ff_mult = j.value("ff_mult", c.ff_mult);
  c.mel_dim = j.value("mel_dim", c.mel_dim);
  c.text_num_embeds = j.value("text_num_embeds", c.text_num_embeds);
  c.block_size = j.value("block_size", c.block_size);
  if (j.value("long_skip_connection", false)) fail("long_skip_connection is not supported");
  if (j.value("conv_layers", 0) != 0) fail("text conv_layers are not supported");
  validate(c);
  return c;
}

struct Dit::Impl {
  DitConfig cfg;
  bool loaded = false;
  cudaStream_t stream = nullptr;
  std::string prefix;

  Arena weights;
  Arena work;
  Arena cache;
  Top top;
  std::vector<Layer> layers;
  const float* freqs = nullptr;
  const float* inv_freq = nullptr;

  Storage storage = Storage::f32;
  std::size_t first_layer_upload = 0;  // uploads before it are the FP32 top
  const std::uint16_t* packed = nullptr;  // 16-bit storage: layer l at packed + l * layer_elems
  float* slot = nullptr;                  // every layer's pointers alias this one FP32 slot
  std::size_t layer_elems = 0;

  bool prepared = false;
  int text_rows = 0, capacity = 0, committed = 0, max_rows = 0, max_context = 0;
  std::vector<float*> keys, values;  // [layer * 2 + branch] -> [max_context, dim]

  float* emb = nullptr;
  float* tmp = nullptr;
  float* tmp2 = nullptr;
  float* hidden = nullptr;
  float* normed = nullptr;
  float* proj = nullptr;
  float* core = nullptr;
  float* scores = nullptr;
  float* tsin = nullptr;
  float* thid = nullptr;
  float* tvec = nullptr;
  float* tsilu = nullptr;
  float* mod = nullptr;
  float* x = nullptr;
  float* pred = nullptr;
  float* null_pred = nullptr;
  float* style = nullptr;
  float* zeros = nullptr;
  std::int32_t* ids = nullptr;
  void* blas = nullptr;

  int block_elems() const { return cfg.block_size * cfg.mel_dim; }
  std::string name(const std::string& tail) const { return prefix + tail; }

  void want(std::vector<Upload>& u, const Safetensors& sf, std::vector<Part> parts, const float*& target) const;
  void want_linear(std::vector<Upload>& u, const Safetensors& sf, const std::string& base, int out, int in,
                   Linear& l) const;
  std::vector<Upload> describe(const Safetensors& sf);
  void upload(const Safetensors& sf, const std::vector<Upload>& uploads);
  void pack_layers(const Safetensors& sf, const std::vector<Upload>& uploads, Bump& b);
  void plan(int rows, int context);

  void project(int rows, int out, int in, const float* x_in, const float* w, float* y, float beta = 0.0f) const;
  void affine(int rows, int out, int in, const float* x_in, const Linear& l, float* y) const;
  void time_embed(float t) const;
  void latent_embed() const;
  const Layer& stage(int layer) const;
  void attend(int layer, int rows, Branch first, int count, int pos0, int at, int context) const;
  void forward(int rows, float t, Branch first, int count, Pass pass, float* out) const;
  void cache_block(bool batched);
};

void Dit::Impl::want(std::vector<Upload>& u, const Safetensors& sf, std::vector<Part> parts,
                     const float*& target) const {
  Upload up;
  up.target = &target;
  for (Part& p : parts) {
    p.name = name(p.name);
    if (!sf.has(p.name)) fail("missing tensor " + p.name);
    const Shape& shape = sf.at(p.name).shape;
    if (shape != p.shape) fail(p.name + " has shape " + shape_text(shape) + ", expected " + shape_text(p.shape));
    up.count += elems_of(shape);
  }
  up.parts = std::move(parts);
  u.push_back(std::move(up));
}

void Dit::Impl::want_linear(std::vector<Upload>& u, const Safetensors& sf, const std::string& base, int out, int in,
                            Linear& l) const {
  want(u, sf, {Part{base + ".weight", {out, in}}}, l.weight);
  want(u, sf, {Part{base + ".bias", {out}}}, l.bias);
}

std::vector<Upload> Dit::Impl::describe(const Safetensors& sf) {
  const std::int64_t d = cfg.dim, c = cfg.cond_dim, f = cfg.freq_dim, m = cfg.mel_dim, hd = cfg.head_dim(),
                     inter = cfg.intermediate();
  if (sf.has(name("long_skip_connection.weight"))) fail("checkpoint has a long skip connection");
  if (sf.has(name("transformer_blocks." + std::to_string(cfg.depth) + ".input_layernorm.weight")))
    fail("checkpoint has more transformer blocks than config depth " + std::to_string(cfg.depth));
  std::vector<Upload> u;
  top = Top{};
  want_linear(u, sf, "time_embed.time_mlp.0", int(c), int(f), top.time1);
  want_linear(u, sf, "time_embed.time_mlp.2", int(c), int(c), top.time2);
  want(u, sf, {Part{"text_embed.text_embed.weight", {cfg.text_num_embeds + 1, c}}}, top.text_table);
  want_linear(u, sf, "input_embed.proj", int(c), int(c), top.input1);
  want_linear(u, sf, "input_embed.proj_2", int(d), int(c), top.input2);
  want_linear(u, sf, "latent_embed.0", int(c), int(m), top.latent1);
  want_linear(u, sf, "latent_embed.1", int(c), int(c), top.latent2);
  want_linear(u, sf, "norm_out.linear", int(2 * d), int(c), top.modulation);
  want_linear(u, sf, "proj_out", int(m), int(d), top.head);
  first_layer_upload = u.size();
  layers.assign(std::size_t(cfg.depth), Layer{});
  for (int i = 0; i < cfg.depth; ++i) {
    const std::string p = "transformer_blocks." + std::to_string(i) + ".";
    Layer& l = layers[std::size_t(i)];
    want(u, sf, {Part{p + "input_layernorm.weight", {d}}}, l.input_norm);
    want(u, sf, {Part{p + "post_attention_layernorm.weight", {d}}}, l.post_norm);
    want(u, sf,
         {Part{p + "self_attn.q_proj.weight", {d, d}}, Part{p + "self_attn.k_proj.weight", {d, d}},
          Part{p + "self_attn.v_proj.weight", {d, d}}},
         l.qkv);
    want(u, sf, {Part{p + "self_attn.o_proj.weight", {d, d}}}, l.out);
    want(u, sf, {Part{p + "self_attn.q_norm.weight", {hd}}}, l.q_norm);
    want(u, sf, {Part{p + "self_attn.k_norm.weight", {hd}}}, l.k_norm);
    want(u, sf, {Part{p + "mlp.gate_proj.weight", {inter, d}}, Part{p + "mlp.up_proj.weight", {inter, d}}},
         l.gate_up);
    want(u, sf, {Part{p + "mlp.down_proj.weight", {d, inter}}}, l.down);
  }
  if (u.size() != first_layer_upload + std::size_t(cfg.depth) * k_layer_uploads) fail("unexpected upload layout");
  return u;
}

void Dit::Impl::upload(const Safetensors& sf, const std::vector<Upload>& uploads) {
  const int half = cfg.freq_dim / 2, rot = cfg.head_dim() / 2;
  const bool narrow = storage != Storage::f32;
  const std::size_t fp32_uploads = narrow ? first_layer_upload : uploads.size();
  layer_elems = 0;
  if (narrow)
    for (std::size_t k = 0; k < k_layer_uploads; ++k)
      layer_elems += round_up(uploads[first_layer_upload + k].count, k_stage_align_elems);
  Bump m = Bump::measure();
  for (std::size_t i = 0; i < fp32_uploads; ++i) m.alloc<float>(uploads[i].count);
  m.alloc<float>(std::size_t(half));
  m.alloc<float>(std::size_t(rot));
  if (narrow) {
    m.alloc<std::uint16_t>(std::size_t(cfg.depth) * layer_elems);
    m.alloc<float>(layer_elems);
  }
  weights.resize(m.bytes());

  Bump b = Bump::over(weights.at(0), weights.capacity());
  std::vector<float> staged;
  for (std::size_t i = 0; i < fp32_uploads; ++i) {
    const Upload& up = uploads[i];
    float* dst = b.alloc<float>(up.count);
    *up.target = dst;
    for (const Part& p : up.parts) {
      const TensorView& view = sf.at(p.name);
      const std::size_t count = elems_of(view.shape);
      const void* src = view.data;
      if (view.dtype != Dtype::f32) {
        staged.resize(count);
        read_into(sf, p.name, staged.data(), count);
        src = staged.data();
      }
      CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyHostToDevice, stream));
      dst += count;
    }
  }

  // SinusPositionEmbedding: exp(i * -(ln(1e4) / (half - 1))) in FP32; LlamaRotaryEmbedding: 1 / theta^(2i / hd).
  std::vector<float> freq(static_cast<std::size_t>(half));
  std::vector<float> rope(static_cast<std::size_t>(rot));
  const float step = float(-(std::log(10000.0) / double(half - 1)));
  for (int i = 0; i < half; ++i) freq[std::size_t(i)] = std::exp(float(i) * step);
  for (int i = 0; i < rot; ++i)
    rope[std::size_t(i)] = 1.0f / std::pow(float(cfg.rope_theta), float(2 * i) / float(cfg.head_dim()));
  float* freq_dev = b.alloc<float>(freq.size());
  float* rope_dev = b.alloc<float>(rope.size());
  CUDA_CHECK(cudaMemcpyAsync(freq_dev, freq.data(), freq.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(rope_dev, rope.data(), rope.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  freqs = freq_dev;
  inv_freq = rope_dev;
  if (narrow) pack_layers(sf, uploads, b);
  gpu::sync_setup(stream);
}

// Every transformer block has the same uploads in the same order, so one set of in-layer offsets serves all of them:
// block l's 16-bit copy sits at packed + l * layer_elems and stage(l) widens it onto the slot its pointers name.
void Dit::Impl::pack_layers(const Safetensors& sf, const std::vector<Upload>& uploads, Bump& b) {
  const bool half = storage == Storage::f16;
  std::uint16_t* packed_dev = b.alloc<std::uint16_t>(std::size_t(cfg.depth) * layer_elems);
  slot = b.alloc<float>(layer_elems);
  packed = packed_dev;
  std::vector<std::uint16_t> host(layer_elems);
  std::vector<float> staged;
  for (int l = 0; l < cfg.depth; ++l) {
    std::fill(host.begin(), host.end(), std::uint16_t(0));
    std::size_t offset = 0;
    for (std::size_t k = 0; k < k_layer_uploads; ++k) {
      const Upload& up = uploads[first_layer_upload + std::size_t(l) * k_layer_uploads + k];
      *up.target = slot + offset;
      std::size_t at = offset;
      for (const Part& p : up.parts) {
        const std::size_t count = elems_of(sf.at(p.name).shape);
        staged.resize(count);
        read_into(sf, p.name, staged.data(), count);
        for (std::size_t i = 0; i < count; ++i) {
          const float v = staged[i];
          if (!std::isfinite(v)) fail(p.name + " holds a non-finite weight");
          if (half && std::fabs(v) > k_f16_max) fail(p.name + " exceeds the f16 range; load it as bf16 or f32");
          host[at + i] = half ? to_f16(v) : to_bf16(v);
        }
        at += count;
      }
      offset += round_up(up.count, k_stage_align_elems);
    }
    CUDA_CHECK(cudaMemcpyAsync(packed_dev + std::size_t(l) * layer_elems, host.data(),
                               layer_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
  }
}

void Dit::Impl::plan(int rows, int context) {
  const std::size_t r = std::size_t(rows), d = std::size_t(cfg.dim), c = std::size_t(cfg.cond_dim);
  const std::size_t proj_cols = std::max<std::size_t>(3 * d, 2 * std::size_t(cfg.intermediate()));
  const std::size_t core_cols = std::max<std::size_t>(d, std::size_t(cfg.intermediate()));
  const std::size_t be = std::size_t(block_elems());
  auto layout = [&](Bump& w) {
    emb = w.alloc<float>(r * c);
    tmp = w.alloc<float>(r * c);
    tmp2 = w.alloc<float>(r * c);
    hidden = w.alloc<float>(r * d);
    normed = w.alloc<float>(r * d);
    proj = w.alloc<float>(r * proj_cols);
    core = w.alloc<float>(r * core_cols);
    scores = w.alloc<float>(r * std::size_t(context));
    tsin = w.alloc<float>(std::size_t(cfg.freq_dim));
    thid = w.alloc<float>(c);
    tvec = w.alloc<float>(c);
    tsilu = w.alloc<float>(c);
    mod = w.alloc<float>(2 * d);
    x = w.alloc<float>(be);
    pred = w.alloc<float>(2 * be);  // a batched CFG pass writes [cond; uncond] contiguously
    null_pred = pred + be;
    style = w.alloc<float>(c);
    zeros = w.alloc<float>(c);
    ids = w.alloc<std::int32_t>(std::max<std::size_t>(std::size_t(text_rows), 1));
    blas = w.alloc<std::byte>(k_blas_bytes);
  };
  Bump m = Bump::measure();
  layout(m);
  work.resize(m.bytes());
  Bump w = Bump::over(work.at(0), work.capacity());
  layout(w);

  const std::size_t plane = std::size_t(context) * d;
  cache.resize(round_up(plane * sizeof(float), 256) * 4 * std::size_t(cfg.depth));
  Bump kv = Bump::over(cache.at(0), cache.capacity());
  keys.assign(std::size_t(2 * cfg.depth), nullptr);
  values.assign(std::size_t(2 * cfg.depth), nullptr);
  for (std::size_t i = 0; i < keys.size(); ++i) {
    keys[i] = kv.alloc<float>(plane);
    values[i] = kv.alloc<float>(plane);
  }
  max_rows = rows;
  max_context = context;
}

void Dit::Impl::project(int rows, int out, int in, const float* x_in, const float* w, float* y, float beta) const {
  linear::sgemm_rm(false, true, rows, out, in, 1.0f, x_in, in, w, in, beta, y, out, false, blas, k_blas_bytes, stream);
}

void Dit::Impl::affine(int rows, int out, int in, const float* x_in, const Linear& l, float* y) const {
  project(rows, out, in, x_in, l.weight, y);
  ops::add_bias(y, out, rows, out, l.bias, stream);
}

void Dit::Impl::time_embed(float t) const {
  const int c = cfg.cond_dim;
  ops::timestep(t, freqs, cfg.freq_dim / 2, tsin, stream);
  affine(1, c, cfg.freq_dim, tsin, top.time1, thid);
  ops::silu(thid, thid, c, stream);
  affine(1, c, c, thid, top.time2, tvec);
}

void Dit::Impl::latent_embed() const {
  const int c = cfg.cond_dim;
  affine(cfg.block_size, c, cfg.mel_dim, x, top.latent1, tmp);
  affine(cfg.block_size, c, c, tmp, top.latent2, emb);
}

const Layer& Dit::Impl::stage(int layer) const {
  if (storage != Storage::f32)
    ops::widen(packed + std::size_t(layer) * layer_elems, layer_elems, storage == Storage::f16, slot, stream);
  return layers[std::size_t(layer)];
}

// hidden holds `count` groups of `rows` rows (see forward); group i writes its K/V rows at `at` of its branch's cache
// and attends over that cache's first `context` rows. Every row position starts at pos0 within its group.
void Dit::Impl::attend(int layer, int rows, Branch first, int count, int pos0, int at, int context) const {
  const Layer& w = stage(layer);
  const int d = cfg.dim, hd = cfg.head_dim(), heads = cfg.heads, width = 3 * d, total = rows * count;
  const qops::Rows hid{hidden, 1, d, 0}, nrm{normed, 1, d, 0};
  qops::rms_norm(hid, nrm, w.input_norm, false, total, d, cfg.eps, stream);
  project(total, width, d, normed, w.qkv, proj);
  const qops::Rows q{proj, heads, width, hd}, k{proj + d, heads, width, hd};
  qops::rms_norm(q, q, w.q_norm, false, total * heads, hd, cfg.eps, stream);
  qops::rms_norm(k, k, w.k_norm, false, total * heads, hd, cfg.eps, stream);

  const float scale = float(1.0 / std::sqrt(double(hd)));
  const std::size_t row_bytes = std::size_t(d) * sizeof(float), pitch = std::size_t(width) * sizeof(float);
  for (int g = 0; g < count; ++g) {
    float* group = proj + std::size_t(g) * rows * width;
    float* group_core = core + std::size_t(g) * rows * d;
    const qops::Rows gq{group, heads, width, hd}, gk{group + d, heads, width, hd};
    qops::rope(gq, rows * heads, hd, pos0, inv_freq, stream);
    qops::rope(gk, rows * heads, hd, pos0, inv_freq, stream);

    const std::size_t cache_at = std::size_t(layer) * 2 + std::size_t(branch_at(first, g));
    float* kc = keys[cache_at];
    float* vc = values[cache_at];
    CUDA_CHECK(cudaMemcpy2DAsync(kc + std::size_t(at) * d, row_bytes, group + d, pitch, row_bytes, rows,
                                 cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpy2DAsync(vc + std::size_t(at) * d, row_bytes, group + 2 * d, pitch, row_bytes, rows,
                                 cudaMemcpyDeviceToDevice, stream));
    for (int h = 0; h < heads; ++h) {
      const std::size_t off = std::size_t(h) * hd;
      linear::sgemm_rm(false, true, rows, context, hd, scale, group + off, width, kc + off, d, 0.0f, scores, context,
                       false, blas, k_blas_bytes, stream);
      qops::softmax(scores, context, rows, context, false, 0, stream);
      linear::sgemm_rm(false, false, rows, hd, context, 1.0f, scores, context, vc + off, d, 0.0f, group_core + off, d,
                       false, blas, k_blas_bytes, stream);
    }
  }
  project(total, d, d, core, w.out, hidden, 1.0f);

  const int inter = cfg.intermediate();
  qops::rms_norm(hid, nrm, w.post_norm, false, total, d, cfg.eps, stream);
  project(total, 2 * inter, d, normed, w.gate_up, proj);
  qops::silu_mul(proj, total, inter, core, stream);
  project(total, d, inter, core, w.down, hidden, 1.0f);
}

// emb holds the pass's [rows, cond_dim] input embedding (text_embed or latent_embed) and is left intact. count 1 runs
// branch `first`; count 2 (first = cond) stacks the cond rows over the uncond rows of the same input so every weight
// is read once for both CFG branches, and out receives [cond; uncond].
void Dit::Impl::forward(int rows, float t, Branch first, int count, Pass pass, float* out) const {
  const perf::Range range("diffrhythm2_dit");
  if (count != 1 && !(count == 2 && first == Branch::cond)) fail("a pass runs one branch or the cond/uncond pair");
  const int c = cfg.cond_dim, d = cfg.dim, total = rows * count;
  const std::size_t group = std::size_t(rows) * c;
  time_embed(t);
  for (int g = 0; g < count; ++g)
    ops::inputs(emb, branch_at(first, g) == Branch::cond ? style : zeros, tvec, rows, c, tmp + g * group, stream);
  affine(total, c, c, tmp, top.input1, tmp2);
  for (int g = 0; g < count; ++g) ops::add(tmp2 + g * group, emb, group, stream);
  affine(total, d, c, tmp2, top.input2, hidden);

  const bool text = pass == Pass::text;
  const int pos0 = text ? 0 : committed;
  const int at = text ? 0 : text_rows + committed;
  const int context = at + rows;
  if (total > max_rows || context > max_context) fail("pass exceeds the prepared workspace");
  for (int i = 0; i < cfg.depth; ++i) attend(i, rows, first, count, pos0, at, context);
  if (out == nullptr) return;

  ops::silu(tvec, tsilu, c, stream);
  affine(1, 2 * d, c, tsilu, top.modulation, mod);
  ops::modulate(hidden, mod, total, d, cfg.eps, normed, stream);
  affine(total, cfg.mel_dim, d, normed, top.head, out);
}

void Dit::Impl::cache_block(bool batched) {
  if (committed + cfg.block_size > capacity) fail("song capacity exhausted");
  latent_embed();
  if (batched) {
    forward(cfg.block_size, k_cache_time, Branch::cond, 2, Pass::commit, nullptr);
  } else {
    forward(cfg.block_size, k_cache_time, Branch::cond, 1, Pass::commit, nullptr);
    forward(cfg.block_size, k_cache_time, Branch::uncond, 1, Pass::commit, nullptr);
  }
  committed += cfg.block_size;
}

Dit::Dit() : impl_(std::make_unique<Impl>()) {}
Dit::~Dit() = default;
Dit::Dit(Dit&&) noexcept = default;
Dit& Dit::operator=(Dit&&) noexcept = default;

void Dit::load(const fs::path& path, const LoadOptions& options) {
  release();
  const bool is_dir = fs::is_directory(path);
  const fs::path file = is_dir ? path / "weights.safetensors" : path;
  const fs::path config_json = (is_dir ? path : path.parent_path()) / "config.json";
  if (!fs::exists(config_json)) fail("missing " + config_json.string());
  Impl& m = *impl_;
  m.storage = options.storage;
  m.cfg = load_dit_config(config_json);
  const Safetensors sf(file);
  m.prefix = sf.has(k_upstream_prefix + k_probe) ? k_upstream_prefix : "";
  if (!sf.has(m.prefix + k_probe)) fail(file.string() + " is not a DiffRhythm 2 DiT (no " + k_probe + ")");
  const std::vector<Upload> uploads = m.describe(sf);
  m.upload(sf, uploads);
  sf.advise_dontneed();
  m.loaded = true;
}

void Dit::release() {
  Impl& m = *impl_;
  m.loaded = m.prepared = false;
  m.text_rows = m.capacity = m.committed = m.max_rows = m.max_context = 0;
  m.keys.clear();
  m.values.clear();
  m.cache.release();
  m.work.release();
  m.weights.release();
  m.layers.clear();
  m.packed = nullptr;
  m.slot = nullptr;
  m.layer_elems = 0;
}

bool Dit::loaded() const noexcept { return impl_ && impl_->loaded; }
Storage Dit::storage() const noexcept { return impl_->storage; }
const DitConfig& Dit::config() const noexcept { return impl_->cfg; }
std::size_t Dit::weights_bytes() const noexcept { return impl_->weights.capacity(); }
std::size_t Dit::workspace_bytes() const noexcept { return impl_->work.capacity() + impl_->cache.capacity(); }
int Dit::frames() const noexcept { return impl_->committed; }
int Dit::capacity_frames() const noexcept { return impl_->capacity; }

void Dit::prepare(const Song& song) {
  if (!loaded()) fail("prepare before load");
  Impl& m = *impl_;
  const DitConfig& c = m.cfg;
  if (song.text.size() > std::size_t(k_max_text_rows)) fail("text longer than " + std::to_string(k_max_text_rows));
  for (const std::int32_t id : song.text)
    if (id < 0 || id > c.text_num_embeds) fail("text id " + std::to_string(id) + " outside the embedding table");
  if (song.style.size() != std::size_t(c.cond_dim)) fail("style must hold cond_dim floats");
  if (song.max_frames <= 0 || song.max_frames > k_max_frames)
    fail("max_frames outside (0, " + std::to_string(k_max_frames) + "]");

  m.prepared = false;
  m.text_rows = int(song.text.size());
  m.capacity = (song.max_frames + c.block_size - 1) / c.block_size * c.block_size;
  m.committed = 0;
  m.plan(std::max(m.text_rows, 2 * c.block_size), m.text_rows + m.capacity);
  CUDA_CHECK(cudaMemcpyAsync(m.style, song.style.data(), song.style.size() * sizeof(float), cudaMemcpyHostToDevice,
                             m.stream));
  CUDA_CHECK(cudaMemsetAsync(m.zeros, 0, std::size_t(c.cond_dim) * sizeof(float), m.stream));
  if (m.text_rows > 0) {
    CUDA_CHECK(cudaMemcpyAsync(m.ids, song.text.data(), song.text.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, m.stream));
    ops::embed(m.top.text_table, m.ids, m.text_rows, c.cond_dim, m.emb, m.stream);
    m.forward(m.text_rows, k_text_time, Branch::cond, 1, Pass::text, nullptr);
    ops::embed(m.top.text_table, nullptr, m.text_rows, c.cond_dim, m.emb, m.stream);
    m.forward(m.text_rows, k_text_time, Branch::uncond, 1, Pass::text, nullptr);
  }
  gpu::sync_setup(m.stream);
  m.prepared = true;
}

std::vector<float> Dit::velocity(std::span<const float> x, float t, Branch branch) {
  Impl& m = *impl_;
  if (!m.prepared) fail("velocity before prepare");
  if (x.size() != std::size_t(m.block_elems())) fail("velocity needs one [block_size, mel_dim] block");
  if (m.committed + m.cfg.block_size > m.capacity) fail("song capacity exhausted");
  CUDA_CHECK(cudaMemcpyAsync(m.x, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  m.latent_embed();
  m.forward(m.cfg.block_size, t, branch, 1, Pass::block, m.pred);
  std::vector<float> v(x.size());
  CUDA_CHECK(cudaMemcpyAsync(v.data(), m.pred, v.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return v;
}

void Dit::commit(std::span<const float> block) {
  Impl& m = *impl_;
  if (!m.prepared) fail("commit before prepare");
  if (block.size() != std::size_t(m.block_elems())) fail("commit needs one [block_size, mel_dim] block");
  CUDA_CHECK(cudaMemcpyAsync(m.x, block.data(), block.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  m.cache_block(false);
  gpu::sync_setup(m.stream);
}

std::vector<float> Dit::sample(const Sampling& sampling) {
  Impl& m = *impl_;
  if (!m.prepared || m.committed != 0) fail("sample needs a freshly prepared song");
  if (sampling.steps < 1) fail("sample needs steps >= 1");
  const int be = m.block_elems(), blocks = m.capacity / m.cfg.block_size;
  std::vector<float> drawn;
  std::span<const float> noise = sampling.noise;
  if (noise.empty()) {
    drawn = seeded_noise(blocks, m.cfg.block_size, m.cfg.mel_dim, sampling.seed);
    noise = drawn;
  }
  if (noise.size() % std::size_t(be) != 0) fail("noise is not a whole number of blocks");
  const int available = int(noise.size() / std::size_t(be));
  const std::vector<float> grid = time_grid(sampling.steps);
  const bool guided = sampling.cfg_strength >= k_cfg_off;
  const bool batched = guided && sampling.batched_cfg;

  std::vector<float> stream;
  stream.reserve(std::size_t(m.capacity) * m.cfg.mel_dim);
  for (int b = 0; b < blocks; ++b) {
    if (b >= available)
      fail("noise holds " + std::to_string(available) + " blocks but the song reached block " + std::to_string(b));
    CUDA_CHECK(cudaMemcpyAsync(m.x, noise.data() + std::size_t(b) * be, std::size_t(be) * sizeof(float),
                               cudaMemcpyHostToDevice, m.stream));
    for (int i = 0; i + 1 < sampling.steps; ++i) {
      const float t = grid[std::size_t(i)];
      m.latent_embed();
      if (batched) {
        m.forward(m.cfg.block_size, t, Branch::cond, 2, Pass::block, m.pred);  // fills pred and null_pred
      } else {
        m.forward(m.cfg.block_size, t, Branch::cond, 1, Pass::block, m.pred);
        if (guided) m.forward(m.cfg.block_size, t, Branch::uncond, 1, Pass::block, m.null_pred);
      }
      const float dt = grid[std::size_t(i) + 1] - grid[std::size_t(i)];
      ops::euler(m.x, m.pred, guided ? m.null_pred : nullptr, sampling.cfg_strength, dt, be, m.stream);
    }
    const std::size_t at = stream.size();
    stream.resize(at + std::size_t(be));
    CUDA_CHECK(cudaMemcpyAsync(stream.data() + at, m.x, std::size_t(be) * sizeof(float), cudaMemcpyDeviceToHost,
                               m.stream));
    m.cache_block(sampling.batched_cfg);
    gpu::sync_download(m.stream);
    const int end = end_frame(stream, m.cfg.mel_dim);
    if (end >= 0) {
      stream.resize(std::size_t(end) * m.cfg.mel_dim);
      break;
    }
  }
  return stream;
}

const char* storage_name(Storage storage) noexcept {
  switch (storage) {
    case Storage::bf16: return "bf16";
    case Storage::f16: return "f16";
    case Storage::f32: break;
  }
  return "f32";
}

Storage parse_storage(const std::string& text) {
  if (text == "f32" || text == "fp32") return Storage::f32;
  if (text == "bf16") return Storage::bf16;
  if (text == "f16" || text == "fp16") return Storage::f16;
  fail("dtype must be f32, bf16 or f16, got '" + text + "'");
  return Storage::f32;
}

std::vector<float> time_grid(int steps) {
  if (steps < 1) fail("time_grid needs steps >= 1");
  std::vector<float> out(std::size_t(steps), 0.0f);
  if (steps == 1) return out;
  const float start = 0.0f, end = 1.0f;
  const float step = (end - start) / float(steps - 1);
  const int halfway = steps / 2;
  for (int i = 0; i < steps; ++i)
    out[std::size_t(i)] = i < halfway ? start + step * float(i) : end - step * float(steps - i - 1);
  return out;
}

std::vector<float> seeded_noise(int blocks, int block_size, int mel_dim, std::uint64_t seed) {
  if (blocks <= 0 || block_size <= 0 || mel_dim <= 0) fail("seeded_noise needs positive sizes");
  std::mt19937_64 gen(seed);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::vector<float> out(std::size_t(blocks) * block_size * mel_dim);
  for (std::size_t i = 0; i < out.size(); i += 2) {
    const double u1 = 1.0 - uniform(gen), u2 = uniform(gen);
    const double radius = std::sqrt(-2.0 * std::log(u1)), angle = 2.0 * std::numbers::pi * u2;
    out[i] = float(radius * std::cos(angle));
    if (i + 1 < out.size()) out[i + 1] = float(radius * std::sin(angle));
  }
  return out;
}

int end_frame(std::span<const float> stream, int mel_dim) {
  if (mel_dim <= 0 || stream.size() % std::size_t(mel_dim) != 0) fail("end_frame needs whole frames");
  const int frames = int(stream.size() / std::size_t(mel_dim));
  if (frames == 0) return -1;
  auto mse = [&](int f) {
    double sum = 0.0;
    for (int c = 0; c < mel_dim; ++c) {
      const float e = stream[std::size_t(f) * mel_dim + c] - 1.0f;
      sum += double(e * e);
    }
    return float(sum / mel_dim);
  };
  int pos = -1;
  float last = mse(frames - 1);
  if (last > k_end_mse) return -1;
  while (last <= k_end_mse && -pos < frames) {
    --pos;
    last = mse(frames + pos);
  }
  return frames + pos;
}

}  // namespace h3::diffrhythm2
