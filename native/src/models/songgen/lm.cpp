#include "h3/songgen_lm.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/songgen/llama.h"
#include "models/songgen/ops.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::songgen::lm {

namespace {

namespace fs = std::filesystem;

constexpr const char* k_format = "tela.songgen.lm/1";
constexpr int k_prefix_reserve = 1024;

void fail(const std::string& what) { throw std::runtime_error("songgen lm: " + what); }

nlohmann::json read_json(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  return nlohmann::json::parse(in);
}

template <class T>
T need(const nlohmann::json& j, const char* key) {
  if (!j.contains(key)) fail(std::string("config.json lacks ") + key);
  return j.at(key).get<T>();
}

std::vector<float> read_f32(const Safetensors& sf, const std::string& name, std::vector<std::int64_t> shape) {
  if (!sf.has(name)) fail("missing " + name + " (re-run tools/convert_songgen_weights.py)");
  if (sf.at(name).shape != shape) fail(name + ": unexpected shape");
  return read_as<float>(sf, name);
}

}  // namespace

int Config::max_delay() const { return delays.empty() ? 0 : *std::max_element(delays.begin(), delays.end()); }

Config read_config(const fs::path& lm_dir) {
  const nlohmann::json j = read_json(lm_dir / "config.json");
  if (j.value("format", std::string()) != k_format)
    fail((lm_dir / "config.json").string() + ": format is not " + k_format);
  Config c;
  c.dim = need<int>(j, "dim");
  c.heads = need<int>(j, "num_heads");
  c.code_depth = need<int>(j, "code_depth");
  c.vocab_in = need<int>(j, "vocab_in");
  c.vocab_out = need<int>(j, "vocab_out");
  c.special_token = need<int>(j, "special_token");
  c.eos_token = need<int>(j, "eos_token");
  c.rope_theta = need<double>(j, "rope_theta");
  c.rope_theta_sub = need<double>(j, "rope_theta_sub");
  c.eps = float(need<double>(j, "rms_norm_eps"));
  c.delays = need<std::vector<int>>(j, "delays");
  c.track_codebooks = need<std::vector<int>>(j, "track_codebooks");
  c.cfg_coef = j.value("cfg_coef", c.cfg_coef);
  c.frame_rate = j.value("frame_rate", c.frame_rate);
  c.sample_rate = j.value("sample_rate", c.sample_rate);
  c.max_dur = j.value("max_dur", c.max_dur);
  if (j.contains("sampling")) {
    const auto& s = j.at("sampling");
    c.temperature = s.value("temperature", c.temperature);
    c.top_k = s.value("top_k", c.top_k);
    c.top_p = s.value("top_p", c.top_p);
    c.residual_top_k = s.value("residual_top_k", c.residual_top_k);
    c.record_window = s.value("record_window", c.record_window);
    c.repetition_penalty = s.value("repetition_penalty", c.repetition_penalty);
  }
  if (j.contains("bridge")) {
    const auto& b = j.at("bridge");
    const auto order = b.value("concat", std::vector<std::string>{"track", "hidden"});
    if (order != std::vector<std::string>{"track", "hidden"} && order != std::vector<std::string>{"hidden", "track"})
      fail("bridge.concat must be [track, hidden] or [hidden, track]");
    c.track_first = order.front() == "track";
    c.hidden_normed = b.value("hidden", std::string("normed")) == "normed";
    if (b.value("activation", std::string("gelu_erf")) != "gelu_erf") fail("bridge.activation must be gelu_erf");
  }
  if (j.value("secondary_prefix", std::string()) != "bridge_track_rows")
    fail("config.json secondary_prefix is not bridge_track_rows (written before R2: re-run "
         "tools/convert_songgen_weights.py)");
  if (c.code_depth < 2 || int(c.delays.size()) != c.code_depth) fail("delays must list code_depth (>= 2) entries");
  if (int(c.track_codebooks.size()) != c.code_depth - 1) fail("track_codebooks must list code_depth - 1 codebooks");
  for (int k : c.track_codebooks)
    if (k < 1 || k >= c.code_depth) fail("track_codebooks entries must be in [1, code_depth)");
  for (int d : c.delays)
    if (d < 0) fail("negative delay");
  if (c.special_token < 0 || c.special_token >= c.vocab_in) fail("special_token outside the input vocabulary");
  if (c.eos_token < 0 || c.eos_token >= c.vocab_out) fail("eos_token outside the output vocabulary");
  return c;
}

struct Model::Impl {
  Options options;
  Config cfg;
  bool loaded = false;
  bool planned = false;  // caches and workspace allocated (trim() drops them)
  cudaStream_t stream = nullptr;
  int chunk = 0, capacity = 0;

  llama::Stack primary, secondary;
  llama::Workspace ws_primary, ws_secondary;
  llama::Cache cache_primary[k_slots], cache_secondary[k_slots];

  Arena tables;
  const float* embed_mixed = nullptr;
  std::vector<const float*> embed_track, heads;  // heads[0] = primary head
  const float* fc1_w = nullptr;
  const float* fc1_b = nullptr;
  const float* fc2_w = nullptr;
  const float* fc2_b = nullptr;

  Arena work;
  float* hidden_p = nullptr;
  float* hidden_s = nullptr;
  float* track = nullptr;
  float* normed = nullptr;
  float* concat = nullptr;
  float* logits = nullptr;  // [code_depth, chunk, vocab_out]
  std::int32_t* ids = nullptr;  // [code_depth, chunk]
  int* bad = nullptr;

  Taps taps;

  void load_tables(const Safetensors& sf);
  void plan_work();
  void drop_work();
  void check_slot(int slot) const;
  void ready_slot(int slot);  // check_slot + plan the caches when trimmed
  void run_chunk(int slot, int rows);
  void score(int first_row, int keep_rows, float* host_out, int out_row0);
  void tap(std::vector<float>& dst, const float* src, int rows);
};

void Model::Impl::load_tables(const Safetensors& sf) {
  const std::int64_t d = cfg.dim, vin = cfg.vocab_in, vout = cfg.vocab_out;
  struct Item {
    std::string name;
    std::vector<std::int64_t> shape;
    const float** target;
  };
  std::vector<Item> items = {{"embed.mixed", {vin, d}, &embed_mixed},
                             {"bridge.fc1.weight", {d, 2 * d}, &fc1_w},
                             {"bridge.fc1.bias", {d}, &fc1_b},
                             {"bridge.fc2.weight", {d, d}, &fc2_w},
                             {"bridge.fc2.bias", {d}, &fc2_b}};
  embed_track.assign(cfg.track_codebooks.size(), nullptr);
  heads.assign(std::size_t(cfg.code_depth), nullptr);
  for (std::size_t i = 0; i < cfg.track_codebooks.size(); ++i)
    items.push_back({"embed.track." + std::to_string(cfg.track_codebooks[i]), {vin, d}, &embed_track[i]});
  items.push_back({"primary.head", {vout, d}, &heads[0]});
  for (int k = 1; k < cfg.code_depth; ++k) items.push_back({"heads." + std::to_string(k), {vout, d}, &heads[std::size_t(k)]});

  Bump plan = Bump::measure();
  for (const Item& it : items) {
    std::size_t n = 1;
    for (auto x : it.shape) n *= std::size_t(x);
    plan.alloc<float>(n);
  }
  tables.resize(plan.offset);
  Bump b = Bump::over(tables.at(0), tables.capacity());
  for (const Item& it : items) {
    const bool optional_bias = it.name.ends_with(".bias") && !sf.has(it.name);
    std::vector<float> host = optional_bias ? std::vector<float>(std::size_t(d), 0.0f) : read_f32(sf, it.name, it.shape);
    float* dev = b.alloc<float>(host.size());
    CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);  // host is freed at the end of this iteration
    *it.target = dev;
  }
}

void Model::Impl::plan_work() {
  const std::size_t d = std::size_t(cfg.dim), rows = std::size_t(chunk);
  const auto lay = [&](Bump& m) {
    hidden_p = m.alloc<float>(rows * d);
    hidden_s = m.alloc<float>(rows * d);
    track = m.alloc<float>(rows * d);
    normed = m.alloc<float>(rows * d);
    concat = m.alloc<float>(rows * 2 * d);
    logits = m.alloc<float>(std::size_t(cfg.code_depth) * rows * std::size_t(cfg.vocab_out));
    ids = m.alloc<std::int32_t>(std::size_t(cfg.code_depth) * rows);
    bad = m.alloc<int>(1);
  };
  Bump measure = Bump::measure();
  lay(measure);
  work.resize(measure.offset);
  Bump real = Bump::over(work.at(0), work.capacity());
  lay(real);
  ws_primary.plan(primary.config(), chunk, stream);
  ws_secondary.plan(secondary.config(), chunk, stream);
  for (int s = 0; s < k_slots; ++s) {
    cache_primary[s].plan(primary.config(), capacity, stream);
    cache_secondary[s].plan(secondary.config(), capacity, stream);
  }
  planned = true;
}

void Model::Impl::drop_work() {
  planned = false;
  for (int s = 0; s < k_slots; ++s) {
    cache_primary[s].release();
    cache_secondary[s].release();
  }
  ws_primary.release();
  ws_secondary.release();
  work.release();
}

void Model::Impl::check_slot(int slot) const {
  if (!loaded) fail("model not loaded");
  if (slot < 0 || slot >= k_slots) fail("slot outside [0, k_slots)");
}

void Model::Impl::ready_slot(int slot) {
  check_slot(slot);
  if (!planned) plan_work();
}

void Model::Impl::tap(std::vector<float>& dst, const float* src, int rows) {
  if (!taps.enabled) return;
  const std::size_t n = std::size_t(rows) * cfg.dim, at = dst.size();
  dst.resize(at + n);
  CUDA_CHECK(cudaMemcpyAsync(dst.data() + at, src, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_diagnostic(stream);
}

// hidden_p holds the primary input and track the bridge's track rows (LmModel.forward: transformer2 runs on
// mlp(cat([fused_input2, transformer(...).hidden_states])) over every row, condition rows included).
void Model::Impl::run_chunk(int slot, int rows) {
  const perf::Range range("songgen_lm_chunk");
  const int d = cfg.dim;
  tap(taps.primary_in, hidden_p, rows);
  tap(taps.track_in, track, rows);
  llama::forward(primary, ws_primary, hidden_p, rows, cache_primary[slot]);
  ops::rms_norm(hidden_p, primary.norm(), rows, d, cfg.eps, normed, stream);
  const float* hidden = cfg.hidden_normed ? normed : hidden_p;
  const std::size_t row = std::size_t(d) * sizeof(float), pitch = 2 * row;
  float* first = concat;
  float* second = concat + d;
  CUDA_CHECK(cudaMemcpy2DAsync(cfg.track_first ? first : second, pitch, track, row, row, rows,
                               cudaMemcpyDeviceToDevice, stream));
  CUDA_CHECK(cudaMemcpy2DAsync(cfg.track_first ? second : first, pitch, hidden, row, row, rows,
                               cudaMemcpyDeviceToDevice, stream));
  llama::project(ws_secondary, rows, d, 2 * d, concat, fc1_w, track, 0.0f);
  ops::bias_act(track, fc1_b, rows, d, true, stream);
  llama::project(ws_secondary, rows, d, d, track, fc2_w, hidden_s, 0.0f);
  ops::bias_act(hidden_s, fc2_b, rows, d, false, stream);
  tap(taps.secondary_in, hidden_s, rows);
  llama::forward(secondary, ws_secondary, hidden_s, rows, cache_secondary[slot]);
  ops::rms_norm(hidden_s, secondary.norm(), rows, d, cfg.eps, hidden_s, stream);
}

// Logits of chunk rows [first_row, first_row + keep_rows) into host_out rows [out_row0, ...) of [keep, K, V].
void Model::Impl::score(int first_row, int keep_rows, float* host_out, int out_row0) {
  const int d = cfg.dim, v = cfg.vocab_out, k_depth = cfg.code_depth;
  for (int k = 0; k < k_depth; ++k) {
    const float* x = (k == 0 ? normed : hidden_s) + std::size_t(first_row) * d;
    llama::project(k == 0 ? ws_primary : ws_secondary, keep_rows, v, d, x, heads[std::size_t(k)],
                   logits + std::size_t(k) * chunk * v, 0.0f);
  }
  for (int k = 0; k < k_depth; ++k)
    CUDA_CHECK(cudaMemcpy2DAsync(host_out + (std::size_t(out_row0) * k_depth + k) * v,
                                 std::size_t(k_depth) * v * sizeof(float), logits + std::size_t(k) * chunk * v,
                                 std::size_t(v) * sizeof(float), std::size_t(v) * sizeof(float), keep_rows,
                                 cudaMemcpyDeviceToHost, stream));
}

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() {
  if (impl_) release();
}
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

void Model::load(const fs::path& lm_dir, const Options& options) {
  release();
  Impl& m = *impl_;
  m.options = options;
  m.cfg = read_config(lm_dir);
  const Safetensors sf(lm_dir / "model.safetensors");
  const llama::Config pc = llama::infer(sf, "primary.", m.cfg.dim, m.cfg.heads, m.cfg.eps, m.cfg.rope_theta);
  const llama::Config sc = llama::infer(sf, "secondary.", m.cfg.dim, m.cfg.heads, m.cfg.eps, m.cfg.rope_theta_sub);
  m.primary.load(sf, "primary.", pc, m.stream, options.storage);
  m.secondary.load(sf, "secondary.", sc, m.stream, options.storage);
  m.load_tables(sf);
  m.chunk = options.chunk_rows;
  if (m.chunk <= 0 || m.chunk > 4096) fail("chunk_rows outside (0, 4096]");
  m.capacity = options.capacity > 0
                   ? options.capacity
                   : int(std::ceil(m.cfg.max_dur * m.cfg.frame_rate)) + m.cfg.max_delay() + 1 + k_prefix_reserve;
  m.capacity = std::min(m.capacity, ops::k_max_context);
  m.plan_work();
  m.loaded = true;
}

void Model::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.drop_work();
  m.tables.release();
  m.primary.release();
  m.secondary.release();
  m.embed_track.clear();
  m.heads.clear();
}

void Model::trim() {
  if (impl_->loaded) impl_->drop_work();
}

bool Model::loaded() const noexcept { return impl_->loaded; }
Storage Model::storage() const noexcept { return impl_->options.storage; }
const Config& Model::config() const { return impl_->cfg; }
int Model::capacity() const noexcept { return impl_->capacity; }
int Model::length(int slot) const {
  impl_->check_slot(slot);
  return impl_->cache_primary[slot].length();
}
std::size_t Model::weights_bytes() const noexcept {
  return impl_->primary.bytes() + impl_->secondary.bytes() + impl_->tables.capacity();
}
std::size_t Model::workspace_bytes() const noexcept {
  std::size_t n = impl_->work.capacity() + impl_->ws_primary.arena.capacity() + impl_->ws_secondary.arena.capacity();
  for (int s = 0; s < k_slots; ++s) n += impl_->cache_primary[s].bytes() + impl_->cache_secondary[s].bytes();
  return n;
}
Taps& Model::taps() { return impl_->taps; }

void Model::reset(int slot) {
  impl_->ready_slot(slot);
  impl_->cache_primary[slot].reset(impl_->stream);
  impl_->cache_secondary[slot].reset(impl_->stream);
}

std::vector<float> Model::append(int slot, std::span<const float> primary, std::span<const float> track, int keep) {
  Impl& m = *impl_;
  m.ready_slot(slot);
  const std::size_t d = std::size_t(m.cfg.dim);
  if (primary.empty() || primary.size() % d != 0) fail("append: primary rows must be [rows, dim]");
  const int rows = int(primary.size() / d);
  if (track.size() != primary.size()) fail("append: track rows must match the primary rows");
  if (keep < 0 || keep > rows || keep > m.chunk) fail("append: keep outside [0, min(rows, chunk_rows)]");
  if (m.cache_primary[slot].length() + rows > m.capacity) fail("append: sequence exceeds the cache capacity");
  m.taps.primary_in.clear();
  m.taps.track_in.clear();
  m.taps.secondary_in.clear();
  std::vector<float> out(std::size_t(keep) * m.cfg.code_depth * m.cfg.vocab_out);
  for (int r0 = 0; r0 < rows; r0 += m.chunk) {
    const int n = std::min(m.chunk, rows - r0);
    const std::size_t bytes = std::size_t(n) * d * sizeof(float);
    CUDA_CHECK(cudaMemcpyAsync(m.hidden_p, primary.data() + std::size_t(r0) * d, bytes, cudaMemcpyHostToDevice, m.stream));
    CUDA_CHECK(cudaMemcpyAsync(m.track, track.data() + std::size_t(r0) * d, bytes, cudaMemcpyHostToDevice, m.stream));
    m.run_chunk(slot, n);
    const int keep_from = rows - keep;
    const int lo = std::max(keep_from, r0), hi = r0 + n;
    if (keep > 0 && lo < hi) m.score(lo - r0, hi - lo, out.data(), lo - keep_from);
  }
  gpu::sync_download(m.stream);
  return out;
}

std::vector<float> Model::step(int slot, std::span<const std::int32_t> columns, int keep) {
  Impl& m = *impl_;
  m.ready_slot(slot);
  const int depth = m.cfg.code_depth, d = m.cfg.dim;
  if (columns.empty() || columns.size() % std::size_t(depth) != 0) fail("step: columns must be [steps, code_depth]");
  const int rows = int(columns.size() / std::size_t(depth));
  if (keep < 0 || keep > rows || keep > m.chunk) fail("step: keep outside [0, min(steps, chunk_rows)]");
  if (m.cache_primary[slot].length() + rows > m.capacity) fail("step: sequence exceeds the cache capacity");
  m.taps.primary_in.clear();
  m.taps.track_in.clear();
  m.taps.secondary_in.clear();
  std::vector<float> out(std::size_t(keep) * depth * m.cfg.vocab_out);
  std::vector<std::int32_t> planar(std::size_t(depth) * m.chunk);
  CUDA_CHECK(cudaMemsetAsync(m.bad, 0, sizeof(int), m.stream));
  for (int r0 = 0; r0 < rows; r0 += m.chunk) {
    const int n = std::min(m.chunk, rows - r0);
    for (int k = 0; k < depth; ++k)
      for (int r = 0; r < n; ++r)
        planar[std::size_t(k) * n + r] = columns[std::size_t(r0 + r) * depth + k];
    CUDA_CHECK(cudaMemcpyAsync(m.ids, planar.data(), std::size_t(depth) * n * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, m.stream));
    gpu::sync_setup(m.stream);  // planar is rewritten by the next chunk
    ops::embed(m.embed_mixed, m.cfg.vocab_in, d, m.ids, n, false, m.hidden_p, m.bad, m.stream);
    for (std::size_t i = 0; i < m.cfg.track_codebooks.size(); ++i)
      ops::embed(m.embed_track[i], m.cfg.vocab_in, d, m.ids + std::size_t(m.cfg.track_codebooks[i]) * n, n, i > 0,
                 m.track, m.bad, m.stream);
    m.run_chunk(slot, n);
    const int keep_from = rows - keep;
    const int lo = std::max(keep_from, r0), hi = r0 + n;
    if (keep > 0 && lo < hi) m.score(lo - r0, hi - lo, out.data(), lo - keep_from);
  }
  int bad_host = 0;
  CUDA_CHECK(cudaMemcpyAsync(&bad_host, m.bad, sizeof(int), cudaMemcpyDeviceToHost, m.stream));
  gpu::sync_download(m.stream);
  if (bad_host) fail("step: a code lies outside [0, vocab_in)");
  return out;
}

}  // namespace h3::songgen::lm
