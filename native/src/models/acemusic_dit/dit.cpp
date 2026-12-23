#include "h3/acemusic_dit.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/acemusic_dit/ops.h"
#include "models/acemusic_dit/schedule.h"
#include "models/qwen35/ops.h"
#include "models/qwen35/qwen35.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::acemusic {

namespace {

namespace fs = std::filesystem;
using Shape = std::vector<std::int64_t>;

constexpr int k_latent = 128;
constexpr int k_freq = 256;
constexpr int k_tower_layers = 24;
constexpr int k_refiner_first = 18;
constexpr int k_refiner_keys = 16;
constexpr int k_time_stride = 5;
constexpr int k_max_rows = 32768;
constexpr int k_max_text_rows = 8192;
constexpr std::size_t k_blas_bytes = 32ull << 20;

const std::string k_prompt_layers = "prompt_encoder.transformer.layers.";
const std::string k_lyric_layers = "lyrics_encoder.transformer.layers.";
const std::string k_tower_layers_prefix = "model.transformer.layers.";
const std::vector<std::string> k_refiner_fields = {"refiner_key", "refiner_value", "refiner_scale"};

void fail(const std::string& what) { throw std::runtime_error("acemusic dit: " + what); }

std::size_t elems_of(const Shape& shape) {
  return std::accumulate(shape.begin(), shape.end(), std::size_t(1),
                         [](std::size_t a, std::int64_t d) { return a * std::size_t(d); });
}

std::string shape_text(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

const TensorView& expect(const Safetensors& sf, const std::string& name, const Shape& shape) {
  if (!sf.has(name)) fail("missing tensor " + name);
  const TensorView& view = sf.at(name);
  if (view.shape != shape) fail(name + " has shape " + shape_text(view.shape) + ", expected " + shape_text(shape));
  return view;
}

const TensorView& table(const Safetensors& sf, const std::string& name, int min_rows) {
  if (!sf.has(name)) fail("missing tensor " + name);
  const TensorView& view = sf.at(name);
  if (view.shape.size() != 2 || view.shape[0] < min_rows || view.shape[1] <= 0)
    fail(name + " has shape " + shape_text(view.shape) + ", expected a [rows >= " + std::to_string(min_rows) +
         ", width] table");
  if (view.dtype != Dtype::bf16 && view.dtype != Dtype::f32) fail(name + " must be BF16 or F32");
  return view;
}

// name = prefix + index + "." + rest with 0 <= index < count.
bool in_layers(const std::string& name, const std::string& prefix, int count) {
  if (!name.starts_with(prefix)) return false;
  const std::size_t dot = name.find('.', prefix.size());
  if (dot == std::string::npos || dot == prefix.size() || dot - prefix.size() > 4) return false;
  int index = 0;
  for (std::size_t i = prefix.size(); i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9') return false;
    index = index * 10 + (name[i] - '0');
  }
  return index < count;
}

// Rows ids of a host [rows, width] BF16 or F32 table (the file mapping), widened to FP32.
void gather(const TensorView& t, std::span<const std::int32_t> ids, std::vector<float>& out) {
  const std::int64_t rows = t.shape[0];
  const std::size_t width = std::size_t(t.shape[1]);
  out.resize(ids.size() * width);
  for (std::size_t i = 0; i < ids.size(); ++i) {
    if (ids[i] < 0 || ids[i] >= rows)
      fail("id " + std::to_string(ids[i]) + " outside a table of " + std::to_string(rows) + " rows");
    float* dst = out.data() + i * width;
    const std::byte* src = t.data + std::size_t(ids[i]) * width * (t.dtype == Dtype::bf16 ? 2 : 4);
    if (t.dtype == Dtype::f32) {
      std::memcpy(dst, src, width * sizeof(float));
      continue;
    }
    for (std::size_t c = 0; c < width; ++c) {
      std::uint16_t half_bits = 0;
      std::memcpy(&half_bits, src + 2 * c, 2);
      const std::uint32_t bits = std::uint32_t(half_bits) << 16;
      std::memcpy(dst + c, &bits, 4);
    }
  }
}

std::uint32_t alignment_of(const void* p) {
  const auto bits = reinterpret_cast<std::uintptr_t>(p);
  const std::uintptr_t low = bits & (~bits + 1);
  return std::uint32_t(std::min<std::uintptr_t>(low ? low : 256, 256));
}

struct Linear {
  const float* w = nullptr;  // [out, in], or [in, out] for the transposed proj_out
  const float* b = nullptr;
  int out = 0, in = 0;
};

struct Refiner {
  const float* key = nullptr;
  const float* value = nullptr;
  float scale = 0.0f;
};

struct Upload {
  std::string name;
  std::size_t count = 0;
  const float** target = nullptr;
};

void want(std::vector<Upload>& uploads, const Safetensors& sf, const std::string& name, const Shape& shape,
          const float*& target) {
  expect(sf, name, shape);
  uploads.push_back({name, elems_of(shape), &target});
}

void want_linear(std::vector<Upload>& uploads, const Safetensors& sf, const std::string& prefix, Shape weight, int out,
                 int in, bool bias, Linear& l) {
  l = Linear{nullptr, nullptr, out, in};
  want(uploads, sf, prefix + ".weight", weight, l.w);
  if (bias) want(uploads, sf, prefix + ".bias", {out}, l.b);
}

SamplerConfig read_sampler(const nlohmann::json& root) {
  if (!root.contains("patch_size") || root.at("patch_size").get<int>() != 1)
    fail("Flash requires a Patch1 DiT checkpoint (config patch_size 1)");
  if (!root.contains("sampler") || !root.at("sampler").contains("shift")) fail("config lacks sampler.shift");
  const nlohmann::json& j = root.at("sampler");
  SamplerConfig s;
  s.num_steps = j.value("num_steps", s.num_steps);
  s.cfg_scale = j.value("cfg_scale", s.cfg_scale);
  s.shift = j.at("shift").get<float>();
  if (s.num_steps < 1 || !(s.shift > 0.0f)) fail("sampler needs num_steps >= 1 and shift > 0");
  return s;
}

}  // namespace

struct Dit::Impl {
  DitOptions options;
  SamplerConfig sampler;
  bool loaded = false;
  bool prepared = false;
  cudaStream_t stream = nullptr;

  std::unique_ptr<Safetensors> sf;
  qwen35::Config tower_cfg, text_cfg;
  qwen35::Weights tower, prompt_tower, lyric_tower;
  const TensorView* prompt_table = nullptr;
  const TensorView* lyric_table = nullptr;
  const TensorView* music_table = nullptr;
  const TensorView* mask_table = nullptr;
  const TensorView* time_table = nullptr;
  int latent = 0, hidden = 0, text_hidden = 0, mask_width = 0, time_width = 0, music_width = 0, wide = 0;
  std::vector<float> silence;
  int silence_rows = 0;

  Arena params;
  Linear target, src, proj_in, proj_out, prompt_proj, lyric_proj, flow_head, t_fc1, t_fc2, music_proj;
  const float* null_token = nullptr;
  const float* freqs = nullptr;
  std::array<Refiner, k_tower_layers - k_refiner_first> refiners{};
  void* blas = nullptr;

  qwen35::Workspace ws;
  Arena window;
  int planned_prefix = 0, planned_frames = 0;
  int frames = 0, model_frames = 0, prefix_rows = 0, total_rows = 0, locked = 0;
  float* hidden_rows = nullptr;
  float* mixed = nullptr;
  float* qraw = nullptr;
  float* query_rows = nullptr;
  float* prefix = nullptr;
  float* audio4d = nullptr;
  float* audio_base = nullptr;
  float* head = nullptr;
  float* depatched = nullptr;
  float* staging = nullptr;
  float* tfeat = nullptr;
  float* temb = nullptr;
  float* vel = nullptr;
  float* input = nullptr;
  float* source = nullptr;
  float* x0 = nullptr;
  float* eps = nullptr;
  float* x0_half = nullptr;
  float* eps_half = nullptr;
  float* noise = nullptr;
  float* reference = nullptr;
  float* increment = nullptr;
  std::array<float*, 3> history{};

  qwen35::Workspace text_ws;
  Arena text;
  float* text_rows = nullptr;
  int text_capacity = 0;

  void read_config(const fs::path& config);
  void check_names() const;
  void load_params();
  void load_refiners(std::vector<Upload>& uploads);
  void load_towers();
  void plan_window(int prefix_need, int frames_need);
  void plan_text(int rows);
  void bind_audio(std::span<const std::int32_t> tokens);
  void bind_prefix(std::span<const float> prompt, int prompt_rows, std::span<const float> lyric, int lyric_rows);

  void gemm(bool trans_w, int m, int n, int k, const float* x, int ldx, const float* w, int ldw, float beta, float* y,
            int ldy) const;
  void linear(const Linear& l, int rows, const float* x, int ldx, float* y, int ldy) const;
  dit::Query query(const qwen35::Layer& layer, const qwen35::Pass& pass) const;
  void refine_layer(std::size_t index, const qwen35::Layer& layer, const qwen35::Pass& pass);
  void run_tower();
  void forward(double t);
  void predict(const float* x0_in, const float* eps_in, double t);
  void euler(int forwards, double shift);
  void midpoint(int forwards, double shift);
  void ab3(int forwards, double shift);
};

void Dit::Impl::read_config(const fs::path& config) {
  std::ifstream in(config, std::ios::binary);
  if (!in) fail("cannot open " + config.string());
  sampler = read_sampler(nlohmann::json::parse(in));
  tower_cfg = qwen35::load_config(config, "tower");
  text_cfg = qwen35::load_config(config, "text_tower");
  const qwen35::Config& c = tower_cfg;
  if (int(c.layers.size()) != k_tower_layers) fail("the DiT tower must have 24 layers");
  if (c.key_width() != c.hidden || c.query_width() != c.hidden)
    fail("refiner reads need linear key width and attention query width equal to the tower width");
}

void Dit::Impl::check_names() const {
  const int text_layers = int(text_cfg.layers.size());
  const std::set<std::string> singles = {
      "prompt_encoder.embed_tokens.weight", "prompt_encoder.norm.weight",
      "lyrics_encoder.embed_tokens.weight", "lyrics_encoder.norm.weight",
      "prompt_null_emb", "lyrics_null_emb", "silence_latents",
      "model.final_norm.weight", "model.target_proj.weight", "model.target_proj.bias",
      "model.src_proj.weight", "model.src_proj.bias", "model.proj_in.weight", "model.proj_in.bias",
      "model.proj_out.weight", "model.proj_out.bias", "model.prompt_proj.weight", "model.prompt_proj.bias",
      "model.lyric_proj.weight", "model.lyric_proj.bias", "model.flow_head.weight", "model.flow_head.bias",
      "model.t_embed.mlp.0.weight", "model.t_embed.mlp.0.bias", "model.t_embed.mlp.2.weight",
      "model.t_embed.mlp.2.bias", "model.embeddings.mask_embed.weight", "model.embeddings.time_embed.weight",
      "model.embeddings.ace_music_token_embed.weight", "model.embeddings.ace_music_token_proj.weight",
      "model.vocal_ref_encoder.null_token"};
  for (const std::string& name : sf->names()) {
    if (in_layers(name, k_prompt_layers, text_layers) || in_layers(name, k_lyric_layers, text_layers) ||
        in_layers(name, k_tower_layers_prefix, k_tower_layers) || singles.contains(name))
      continue;
    fail("unsupported tensor " + name);
  }
  for (const std::string& name : singles)
    if (!sf->has(name)) fail("missing tensor " + name);
  for (int i = 0; i < k_tower_layers; ++i)
    for (const std::string& field : k_refiner_fields)
      if (sf->has(k_tower_layers_prefix + std::to_string(i) + "." + field) != (i >= k_refiner_first))
        fail("expected refiner buffers only on DiT layers 18 through 23 (layer " + std::to_string(i) + " " + field +
             ")");
}

void Dit::Impl::load_refiners(std::vector<Upload>& uploads) {
  const Safetensors& f = *sf;
  for (int i = k_refiner_first; i < k_tower_layers; ++i) {
    const std::string p = k_tower_layers_prefix + std::to_string(i) + ".";
    Refiner& r = refiners[std::size_t(i - k_refiner_first)];
    for (const char* field : {"refiner_key", "refiner_value"}) {
      const TensorView& view = expect(f, p + field, {k_refiner_keys, hidden});
      if (view.dtype != Dtype::bf16) fail(p + field + " must be BF16");
      for (const float v : read_as<float>(f, p + field))
        if (!std::isfinite(v)) fail(p + field + " is not finite");
    }
    want(uploads, f, p + "refiner_key", {k_refiner_keys, hidden}, r.key);
    want(uploads, f, p + "refiner_value", {k_refiner_keys, hidden}, r.value);
    const TensorView& scale = expect(f, p + "refiner_scale", {});
    if (scale.dtype != Dtype::f32) fail(p + "refiner_scale must be F32");
    r.scale = read_as<float>(f, p + "refiner_scale").at(0);
    if (!std::isfinite(r.scale)) fail(p + "refiner_scale is not finite");
  }
}

void Dit::Impl::load_params() {
  const Safetensors& f = *sf;
  hidden = tower_cfg.hidden;
  text_hidden = text_cfg.hidden;
  const TensorView& sil = f.at("silence_latents");
  if (sil.shape.size() != 3 || sil.shape[0] != 1 || sil.shape[1] <= 0 || sil.shape[2] != k_latent)
    fail("silence_latents has shape " + shape_text(sil.shape) + ", expected [1, rows, 128]");
  latent = k_latent;
  silence_rows = int(sil.shape[1]);
  silence = read_as<float>(f, "silence_latents");

  prompt_table = &table(f, "prompt_encoder.embed_tokens.weight", 1);
  lyric_table = &table(f, "lyrics_encoder.embed_tokens.weight", 1);
  mask_table = &table(f, "model.embeddings.mask_embed.weight", 2);
  time_table = &table(f, "model.embeddings.time_embed.weight", 1);
  music_table = &table(f, "model.embeddings.ace_music_token_embed.weight", 1);
  if (prompt_table->shape[1] != text_hidden || lyric_table->shape[1] != text_hidden)
    fail("text embedding width differs from text_tower.hidden_size");
  mask_width = int(mask_table->shape[1]);
  time_width = int(time_table->shape[1]);
  music_width = int(music_table->shape[1]);
  wide = 2 * hidden + mask_width + time_width;

  const int h = hidden, d = latent, t = text_hidden;
  std::vector<Upload> u;
  want_linear(u, f, "model.target_proj", {h, d}, h, d, true, target);
  want_linear(u, f, "model.src_proj", {h, d}, h, d, true, src);
  want_linear(u, f, "model.proj_in", {h, wide, 1}, h, wide, true, proj_in);
  want_linear(u, f, "model.proj_out", {h, h, 1}, h, h, true, proj_out);
  want_linear(u, f, "model.prompt_proj", {h, t}, h, t, true, prompt_proj);
  want_linear(u, f, "model.lyric_proj", {h, t}, h, t, true, lyric_proj);
  want_linear(u, f, "model.flow_head", {d, h}, d, h, true, flow_head);
  want_linear(u, f, "model.t_embed.mlp.0", {h, k_freq}, h, k_freq, true, t_fc1);
  want_linear(u, f, "model.t_embed.mlp.2", {h, h}, h, h, true, t_fc2);
  want_linear(u, f, "model.embeddings.ace_music_token_proj", {h, music_width}, h, music_width, false, music_proj);
  want(u, f, "model.vocal_ref_encoder.null_token", {1, 1, h}, null_token);
  load_refiners(u);

  Bump m = Bump::measure();
  for (const Upload& up : u) m.alloc<float>(up.count);
  m.alloc<float>(k_freq / 2);
  m.alloc<std::byte>(k_blas_bytes);
  params.resize(m.bytes());
  Bump b = Bump::over(params.at(0), params.capacity());
  std::vector<float> staged;
  for (const Upload& up : u) {
    float* dst = b.alloc<float>(up.count);
    staged.resize(up.count);
    read_into(f, up.name, staged.data(), up.count);
    CUDA_CHECK(cudaMemcpyAsync(dst, staged.data(), up.count * sizeof(float), cudaMemcpyHostToDevice, stream));
    *up.target = dst;
  }
  std::vector<float> freq(static_cast<std::size_t>(k_freq / 2));
  const float log_period = std::log(10000.0f);
  for (int i = 0; i < k_freq / 2; ++i) freq[std::size_t(i)] = std::exp(-log_period * float(i) / float(k_freq / 2));
  float* freq_dev = b.alloc<float>(freq.size());
  CUDA_CHECK(cudaMemcpyAsync(freq_dev, freq.data(), freq.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  freqs = freq_dev;
  blas = b.alloc<std::byte>(k_blas_bytes);
  gpu::sync_setup(stream);
}

void Dit::Impl::load_towers() {
  const qwen35::Storage storage = options.resident_f32 ? qwen35::Storage::f32 : qwen35::Storage::bf16;
  std::vector<int> text_layers(text_cfg.layers.size());
  std::iota(text_layers.begin(), text_layers.end(), 0);
  prompt_tower.load(*sf, text_cfg, k_prompt_layers, text_layers, "prompt_encoder.norm.weight", stream,
                    {.storage = storage});
  lyric_tower.load(*sf, text_cfg, k_lyric_layers, text_layers, "lyrics_encoder.norm.weight", stream,
                   {.storage = storage});
  std::vector<int> layers(tower_cfg.layers.size());
  std::iota(layers.begin(), layers.end(), 0);
  tower.load(*sf, tower_cfg, k_tower_layers_prefix, layers, "model.final_norm.weight", stream,
             {.storage = storage, .foreign = k_refiner_fields});
}

void Dit::Impl::plan_window(int prefix_need, int frames_need) {
  if (prefix_need + 1 + frames_need > k_max_rows)
    fail("window of " + std::to_string(prefix_need + 1 + frames_need) + " rows exceeds " + std::to_string(k_max_rows));
  if (prefix_need <= planned_prefix && frames_need <= planned_frames) return;
  const int p = std::max(prefix_need, planned_prefix), f = std::max(frames_need, planned_frames);
  const qwen35::Config& c = tower_cfg;
  const std::size_t rows = std::size_t(p) + 1 + f, h = hidden, lat = std::size_t(f) * latent;
  const std::size_t q_cols = std::size_t(std::max(c.key_width(), 2 * c.query_width()));
  const std::size_t stage = std::max(std::size_t(p) * text_hidden, std::size_t(f) * music_width);
  auto layout = [&](Bump& b) {
    hidden_rows = b.alloc<float>(rows * h);
    mixed = b.alloc<float>(rows * h);
    qraw = b.alloc<float>(rows * q_cols);
    query_rows = b.alloc<float>(rows * std::size_t(c.key_width()));
    prefix = b.alloc<float>(std::size_t(p) * h);
    audio4d = b.alloc<float>(std::size_t(f) * wide);
    audio_base = b.alloc<float>(std::size_t(f) * h);
    head = b.alloc<float>(std::size_t(f) * h);
    depatched = b.alloc<float>(std::size_t(f) * h);
    staging = b.alloc<float>(stage);
    tfeat = b.alloc<float>(k_freq);
    temb = b.alloc<float>(h);
    for (float** buf : {&vel, &input, &source, &x0, &eps, &x0_half, &eps_half, &noise, &reference, &increment,
                        &history[0], &history[1], &history[2]})
      *buf = b.alloc<float>(lat);
  };
  Bump m = Bump::measure();
  layout(m);
  window.resize(m.bytes());
  Bump b = Bump::over(window.at(0), window.capacity());
  layout(b);
  ws.plan(c, int(rows), int(rows), stream);
  planned_prefix = p;
  planned_frames = f;
}

void Dit::Impl::plan_text(int rows) {
  if (rows <= text_capacity) return;
  text_ws.plan(text_cfg, rows, rows, stream);
  text.resize(std::size_t(rows) * text_hidden * sizeof(float));
  text_rows = reinterpret_cast<float*>(text.at(0));
  text_capacity = rows;
}

void Dit::Impl::gemm(bool trans_w, int m, int n, int k, const float* x, int ldx, const float* w, int ldw, float beta,
                     float* y, int ldy) const {
  const std::uint32_t align = std::min({alignment_of(x), alignment_of(w), alignment_of(y)});
  h3::linear::dense_gemm(h3::linear::DenseGemm{.w = w,
                                       .x = x,
                                       .y = y,
                                       .m = m,
                                       .n = n,
                                       .k = k,
                                       .ldx = ldx,
                                       .ldy = ldy,
                                       .beta = beta,
                                       .min_align = align,
                                       .workspace = blas,
                                       .workspace_bytes = k_blas_bytes,
                                       .ldw = ldw,
                                       .trans_w = trans_w},
                     stream);
}

void Dit::Impl::linear(const Linear& l, int rows, const float* x, int ldx, float* y, int ldy) const {
  gemm(true, rows, l.out, l.in, x, ldx, l.w, l.in, 0.0f, y, ldy);
  if (l.b) dit::add_bias(y, ldy, rows, l.out, l.b, stream);
}

void Dit::Impl::bind_audio(std::span<const std::int32_t> tokens) {
  const int lp = model_frames, d = latent, h = hidden;
  std::vector<float> host(std::size_t(lp) * d);
  for (int r = 0; r < lp; ++r)
    std::copy_n(silence.begin() + std::ptrdiff_t(r % silence_rows) * d, d, host.begin() + std::ptrdiff_t(r) * d);
  CUDA_CHECK(cudaMemcpyAsync(source, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  linear(src, lp, source, d, audio4d + h, wide);

  std::vector<std::int32_t> ids(static_cast<std::size_t>(lp));
  std::vector<float> rows;
  for (int r = 0; r < lp; ++r) ids[std::size_t(r)] = r < frames ? 1 : 0;
  gather(*mask_table, ids, rows);
  CUDA_CHECK(cudaMemcpy2DAsync(audio4d + 2 * h, std::size_t(wide) * sizeof(float), rows.data(),
                               std::size_t(mask_width) * sizeof(float), std::size_t(mask_width) * sizeof(float),
                               std::size_t(lp), cudaMemcpyHostToDevice, stream));
  const int last_mark = int(time_table->shape[0]) - 1;
  for (int r = 0; r < lp; ++r) ids[std::size_t(r)] = r % k_time_stride == 0 ? std::min(r / k_time_stride + 1, last_mark) : 0;
  gather(*time_table, ids, rows);
  CUDA_CHECK(cudaMemcpy2DAsync(audio4d + 2 * h + mask_width, std::size_t(wide) * sizeof(float), rows.data(),
                               std::size_t(time_width) * sizeof(float), std::size_t(time_width) * sizeof(float),
                               std::size_t(lp), cudaMemcpyHostToDevice, stream));

  for (int r = 0; r < lp; ++r) ids[std::size_t(r)] = tokens[std::size_t(std::min(r, frames - 1))];
  gather(*music_table, ids, rows);
  CUDA_CHECK(cudaMemcpyAsync(staging, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  linear(music_proj, lp, staging, music_width, audio_base, h);
  dit::add_bias(audio_base, h, lp, h, proj_in.b, stream);
}

void Dit::Impl::bind_prefix(std::span<const float> prompt, int prompt_rows, std::span<const float> lyric,
                            int lyric_rows) {
  const int h = hidden, t = text_hidden;
  CUDA_CHECK(cudaMemcpyAsync(staging, prompt.data(), prompt.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  linear(prompt_proj, prompt_rows, staging, t, prefix, h);
  CUDA_CHECK(cudaMemcpyAsync(staging, lyric.data(), lyric.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  linear(lyric_proj, lyric_rows, staging, t, prefix + std::size_t(prompt_rows) * h, h);
  CUDA_CHECK(cudaMemcpyAsync(prefix + std::size_t(prompt_rows + lyric_rows) * h, null_token, std::size_t(h) * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
}

dit::Query Dit::Impl::query(const qwen35::Layer& layer, const qwen35::Pass& pass) const {
  const qwen35::Config& c = tower_cfg;
  const int rows = pass.rows;
  if (layer.mixer == qwen35::Mixer::linear) {
    const int kw = c.key_width();
    gemm(true, rows, kw, c.hidden, ws.normed, c.hidden, layer.in_proj, c.hidden, 0.0f, qraw, kw);
    qwen35::ops::conv_silu(qraw, kw, rows, kw, layer.conv, c.conv_kernel, nullptr, pass.reverse, query_rows, kw,
                           stream);
    return {query_rows, kw, c.k_dim, c.k_heads, c.k_dim};
  }
  const int width = 2 * c.query_width(), hd = c.head_dim;
  gemm(true, rows, width, c.hidden, ws.normed, c.hidden, layer.in_proj, c.hidden, 0.0f, qraw, width);
  const qwen35::ops::Rows q{qraw, c.heads, width, 2 * hd};
  qwen35::ops::rms_norm(q, q, layer.q_norm, true, rows * c.heads, hd, c.eps, stream);
  qwen35::ops::rope(q, rows * c.heads, c.rotary_dim, pass.pos0, ws.inv_freq, stream);
  return {qraw, width, 2 * hd, c.heads, hd};
}

// dit_tower._refiner_layer: the audio rows read the learned refiner rows after the mixer, before the first residual.
void Dit::Impl::refine_layer(std::size_t index, const qwen35::Layer& layer, const qwen35::Pass& pass) {
  const int rows = pass.rows, h = hidden, audio_start = prefix_rows + 1;
  qwen35::norm(tower_cfg, layer.input_norm, hidden_rows, rows, ws.normed, stream);
  qwen35::mix(tower_cfg, layer, ws, ws.normed, pass, mixed, 0.0f);
  dit::Query q = query(layer, pass);
  q.base += std::size_t(audio_start) * q.ld;
  const Refiner& r = refiners[index - std::size_t(k_refiner_first)];
  dit::refine(q, model_frames, r.key, r.value, k_refiner_keys, r.scale, mixed + std::size_t(audio_start) * h, h,
              stream);
  dit::add(hidden_rows, mixed, std::size_t(rows) * h, stream);
  qwen35::mlp(tower_cfg, layer, ws, hidden_rows, rows);
}

void Dit::Impl::run_tower() {
  for (std::size_t i = 0; i < tower.layers().size(); ++i) {
    const qwen35::Layer& layer = tower.stage(i, stream);
    const bool reverse = i % 2 == 1 && layer.mixer == qwen35::Mixer::linear;
    const qwen35::Pass pass{.rows = total_rows, .pos0 = 0, .causal = false, .reverse = reverse};
    if (int(i) >= k_refiner_first) refine_layer(i, layer, pass);
    else qwen35::forward(tower_cfg, layer, ws, hidden_rows, pass);
  }
}

// FlowText2Music.forward: [prompt, lyric, vocal null, time, audio] through the tower, then the audio rows' head.
void Dit::Impl::forward(double t) {
  const perf::Range range("acemusic_dit_forward");
  const int lp = model_frames, h = hidden, audio_start = prefix_rows + 1;
  float* audio = hidden_rows + std::size_t(audio_start) * h;
  linear(target, lp, input, latent, audio4d, wide);
  CUDA_CHECK(cudaMemcpyAsync(hidden_rows, prefix, std::size_t(prefix_rows) * h * sizeof(float),
                             cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(audio, audio_base, std::size_t(lp) * h * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  gemm(true, lp, h, wide, audio4d, wide, proj_in.w, wide, 1.0f, audio, h);
  dit::timestep(float(t), freqs, k_freq / 2, tfeat, stream);
  linear(t_fc1, 1, tfeat, k_freq, temb, h);
  dit::silu(temb, h, stream);
  linear(t_fc2, 1, temb, h, hidden_rows + std::size_t(prefix_rows) * h, h);
  run_tower();
  qwen35::norm(tower_cfg, tower.final_norm(), audio, lp, head, stream);
  gemm(false, lp, h, h, head, h, proj_out.w, h, 0.0f, depatched, h);
  dit::add_bias(depatched, h, lp, h, proj_out.b, stream);
  linear(flow_head, lp, depatched, h, vel, latent);
}

void Dit::Impl::predict(const float* x0_in, const float* eps_in, double t) {
  dit::select({x0_in, eps_in, reference, noise, source, locked, frames, model_frames, latent}, float(1.0 - t),
              float(t), input, stream);
  forward(t);
}

void Dit::Impl::euler(int forwards, double shift) {
  const std::vector<float> times = flow_times(forwards, shift);
  const std::size_t n = std::size_t(model_frames) * latent;
  for (int i = 0; i < forwards; ++i) {
    const double t = times[std::size_t(i)];
    predict(x0, eps, t);
    dit::advance(x0, eps, vel, float(1.0 - t), float(t), n, x0, eps, stream);
  }
}

void Dit::Impl::midpoint(int forwards, double shift) {
  const std::vector<float> times = flow_times(forwards / 2, shift);
  const std::size_t n = std::size_t(model_frames) * latent;
  for (std::size_t i = 0; i + 1 < times.size(); ++i) {
    const double start = times[i], end = times[i + 1];
    const float a = float(1.0 - start), b = float(start);
    predict(x0, eps, start);
    dit::advance(x0, eps, vel, a, b, n, x0_half, eps_half, stream);
    predict(x0_half, eps_half, (start + end) / 2);
    dit::advance(x0, eps, vel, a, b, n, x0, eps, stream);
  }
}

// dit_sampling.ab3_sample: an explicit-midpoint start, then AB2 and AB3 with variable-step weights.
void Dit::Impl::ab3(int forwards, double shift) {
  const std::vector<float> times = flow_times(forwards - 1, shift);
  const std::size_t n = std::size_t(model_frames) * latent;
  std::vector<std::pair<double, int>> past;
  for (std::size_t i = 0; i + 1 < times.size(); ++i) {
    const double t = times[i], step = t - double(times[i + 1]);
    const float a = float(1.0 - t), b = float(t);
    predict(x0, eps, t);
    const int slot = past.size() < history.size() ? int(past.size()) : past.back().second;
    CUDA_CHECK(cudaMemcpyAsync(history[std::size_t(slot)], vel, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    past.insert(past.begin(), {t, slot});
    if (past.size() > history.size()) past.pop_back();
    const float* step_velocity = increment;
    if (i == 0) {
      dit::advance(x0, eps, history[std::size_t(slot)], a, b, n, x0_half, eps_half, stream);
      predict(x0_half, eps_half, t - step / 2);
      step_velocity = vel;
    } else {
      std::vector<double> nodes;
      for (const auto& entry : past) nodes.push_back(entry.first);
      const std::vector<double> w = schedule::adams_weights(nodes, t, t - step);
      auto term = [&](std::size_t j) { return j < past.size() ? history[std::size_t(past[j].second)] : nullptr; };
      dit::combine(term(0), term(1), term(2), float(w[0]), w.size() > 1 ? float(w[1]) : 0.0f,
                   w.size() > 2 ? float(w[2]) : 0.0f, int(past.size()), n, increment, stream);
    }
    dit::advance(x0, eps, step_velocity, a, b, n, x0, eps, stream);
  }
}

Dit::Dit() : impl_(std::make_unique<Impl>()) {}
Dit::~Dit() = default;
Dit::Dit(Dit&&) noexcept = default;
Dit& Dit::operator=(Dit&&) noexcept = default;

void Dit::load(const std::filesystem::path& path, const DitOptions& options) {
  release();
  Impl& m = *impl_;
  const bool is_dir = fs::is_directory(path);
  const fs::path file = is_dir ? path / "weights.safetensors" : path;
  const fs::path config = (is_dir ? path : path.parent_path()) / "config.json";
  if (!fs::exists(config)) fail("missing " + config.string());
  m.options = options;
  m.read_config(config);
  m.sf = std::make_unique<Safetensors>(file);
  m.check_names();
  m.load_params();
  m.load_towers();
  m.sf->advise_dontneed();
  m.loaded = true;
}

void Dit::release() {
  Impl& m = *impl_;
  m.loaded = m.prepared = false;
  m.tower.release();
  m.prompt_tower.release();
  m.lyric_tower.release();
  m.params.release();
  m.ws.release();
  m.window.release();
  m.text_ws.release();
  m.text.release();
  m.planned_prefix = m.planned_frames = m.text_capacity = 0;
  m.prompt_table = m.lyric_table = m.music_table = m.mask_table = m.time_table = nullptr;
  m.silence.clear();
  m.sf.reset();
}

bool Dit::loaded() const noexcept { return impl_ && impl_->loaded; }
int Dit::latent_dim() const noexcept { return impl_->latent; }
int Dit::hidden() const noexcept { return impl_->hidden; }
int Dit::text_hidden() const noexcept { return impl_->text_hidden; }
int Dit::frames() const noexcept { return impl_->frames; }
int Dit::model_frames() const noexcept { return impl_->model_frames; }
const SamplerConfig& Dit::sampler() const noexcept { return impl_->sampler; }

std::size_t Dit::weights_bytes() const noexcept {
  const Impl& m = *impl_;
  return m.params.capacity() + m.tower.bytes() + m.prompt_tower.bytes() + m.lyric_tower.bytes();
}

std::size_t Dit::workspace_bytes() const noexcept {
  const Impl& m = *impl_;
  return m.window.capacity() + m.ws.arena.capacity() + m.text.capacity() + m.text_ws.arena.capacity();
}

std::vector<float> Dit::encode(Text text, std::span<const std::int32_t> ids) {
  if (!loaded()) fail("encode before load");
  Impl& m = *impl_;
  const int rows = int(ids.size());
  if (rows <= 0 || rows > k_max_text_rows)
    fail("text of " + std::to_string(rows) + " tokens outside (0, " + std::to_string(k_max_text_rows) + "]");
  const bool prompt = text == Text::prompt;
  const qwen35::Weights& tower = prompt ? m.prompt_tower : m.lyric_tower;
  m.plan_text(rows);
  std::vector<float> tokens;
  gather(*(prompt ? m.prompt_table : m.lyric_table), ids, tokens);
  CUDA_CHECK(cudaMemcpyAsync(m.text_rows, tokens.data(), tokens.size() * sizeof(float), cudaMemcpyHostToDevice,
                             m.stream));
  for (std::size_t i = 0; i < tower.layers().size(); ++i)
    qwen35::forward(m.text_cfg, tower.stage(i, m.stream), m.text_ws, m.text_rows,
                    {.rows = rows, .pos0 = 0, .causal = true});
  qwen35::norm(m.text_cfg, tower.final_norm(), m.text_rows, rows, m.text_rows, m.stream);
  std::vector<float> out(tokens.size());
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.text_rows, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

void Dit::prepare(const Window& window) {
  if (!loaded()) fail("prepare before load");
  Impl& m = *impl_;
  m.prepared = false;
  const std::size_t t = std::size_t(m.text_hidden);
  if (window.prompt.empty() || window.prompt.size() % t || window.lyric.empty() || window.lyric.size() % t)
    fail("prompt and lyric must be non-empty [rows, text_hidden] encodings");
  const int prompt_rows = int(window.prompt.size() / t), lyric_rows = int(window.lyric.size() / t);
  const int frames = int(window.music_tokens.size());
  if (frames <= 0) fail("a window needs at least one music token");
  const int lp = frames + (window.full_context ? frames % 2 : 0);
  m.plan_window(prompt_rows + lyric_rows + 1, lp);
  m.frames = frames;
  m.model_frames = lp;
  m.prefix_rows = prompt_rows + lyric_rows + 1;
  m.total_rows = m.prefix_rows + 1 + lp;
  m.locked = 0;
  m.bind_audio(window.music_tokens);
  m.bind_prefix(window.prompt, prompt_rows, window.lyric, lyric_rows);
  m.prepared = true;
}

std::vector<float> Dit::velocity(std::span<const float> value, double t) {
  Impl& m = *impl_;
  if (!m.prepared) fail("velocity before prepare");
  const std::size_t n = std::size_t(m.model_frames) * m.latent;
  if (value.size() != n) fail("value must be [model_frames, latent_dim]");
  CUDA_CHECK(cudaMemcpyAsync(m.input, value.data(), n * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  m.forward(t);
  std::vector<float> out(n);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.vel, n * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  return out;
}

std::vector<float> Dit::sample(std::span<const float> noise, const Sampling& sampling) {
  Impl& m = *impl_;
  if (!m.prepared) fail("sample before prepare");
  const int d = m.latent, frames = m.frames;
  const std::size_t rows_bytes = std::size_t(d) * sizeof(float);
  if (noise.size() != std::size_t(frames) * d) fail("noise must be [frames, latent_dim]");
  if (sampling.reference.size() % std::size_t(d)) fail("reference must be [rows, latent_dim]");
  const int ref_rows = int(sampling.reference.size() / std::size_t(d));
  if (sampling.redo < 0 || sampling.redo > ref_rows || ref_rows >= frames)
    fail("need 0 <= redo <= reference rows < frames");
  const int f = sampling.forwards;
  const bool odd = (f % 2) != 0;
  if (sampling.flow == Flow::euler ? f < 1 : sampling.flow == Flow::midpoint ? f < 2 || odd : f < 2)
    fail("forwards " + std::to_string(f) + " invalid for the sampler (euler >= 1, midpoint even >= 2, ab3 >= 2)");

  m.locked = ref_rows - sampling.redo;
  CUDA_CHECK(cudaMemcpyAsync(m.noise, noise.data(), noise.size() * sizeof(float), cudaMemcpyHostToDevice, m.stream));
  CUDA_CHECK(cudaMemcpyAsync(m.eps, m.noise, noise.size() * sizeof(float), cudaMemcpyDeviceToDevice, m.stream));
  CUDA_CHECK(cudaMemcpyAsync(m.eps + std::size_t(frames) * d, m.source + std::size_t(frames) * d,
                             std::size_t(m.model_frames - frames) * rows_bytes, cudaMemcpyDeviceToDevice, m.stream));
  CUDA_CHECK(cudaMemsetAsync(m.x0, 0, std::size_t(m.model_frames) * rows_bytes, m.stream));
  if (m.locked)
    CUDA_CHECK(cudaMemcpyAsync(m.reference, sampling.reference.data(), std::size_t(m.locked) * rows_bytes,
                               cudaMemcpyHostToDevice, m.stream));
  if (sampling.flow == Flow::euler) m.euler(f, sampling.shift);
  else if (sampling.flow == Flow::midpoint) m.midpoint(f, sampling.shift);
  else m.ab3(f, sampling.shift);

  std::vector<float> out(noise.size());
  CUDA_CHECK(cudaMemcpyAsync(out.data(), m.x0, out.size() * sizeof(float), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  std::copy_n(sampling.reference.begin(), std::size_t(m.locked) * d, out.begin());
  if (sampling.redo > 0) {
    const std::vector<float> blend = schedule::linspace(0.0f, 1.0f, sampling.redo);
    for (int r = 0; r < sampling.redo; ++r) {
      const float w = blend[std::size_t(r)];
      const std::size_t base = std::size_t(m.locked + r) * d;
      for (int c = 0; c < d; ++c) {
        const float start = sampling.reference[base + std::size_t(c)], end = out[base + std::size_t(c)];
        out[base + std::size_t(c)] = w < 0.5f ? start + w * (end - start) : end - (end - start) * (1.0f - w);
      }
    }
  }
  return out;
}

}  // namespace h3::acemusic
