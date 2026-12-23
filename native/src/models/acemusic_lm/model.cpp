#include "h3/acemusic_lm.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "models/acemusic_lm/ops.h"
#include "models/qwen35/qwen35.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::acemusic::lm {

namespace {

namespace fs = std::filesystem;

constexpr int k_physical_layers = 24;
constexpr int k_capacity_step = 256;
constexpr int k_max_depth = 3;

const std::string k_root = "model.language_model.";
const std::string k_layers = k_root + "layers.";
const std::string k_embed = k_root + "embed_tokens.weight";
const std::string k_norm = k_root + "norm.weight";
const std::string k_visual = "model.visual.";
const std::string k_initial = "initial_state";

void fail(const std::string& what) { throw std::runtime_error("acemusic lm: " + what); }

nlohmann::json read_json(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) fail("cannot open " + path.string());
  return nlohmann::json::parse(in);
}

struct LoopConfig {
  int prefix = 8, core = 8, suffix = 8, depth = 2;
  std::optional<float> ortho_eps;
};

// loop/config.json as loop_config.py reads it: orthogonal injection with a positive finite ortho_eps, else additive.
LoopConfig read_loop(const fs::path& path) {
  LoopConfig loop;
  if (!fs::exists(path)) fail("missing " + path.string());
  const nlohmann::json j = read_json(path);
  if (j.contains("layout")) {
    const std::vector<int> layout = j.at("layout").get<std::vector<int>>();
    if (layout.size() != 3) fail(path.string() + ": layout must be [prefix, core, suffix]");
    loop.prefix = layout[0];
    loop.core = layout[1];
    loop.suffix = layout[2];
  }
  if (loop.prefix < 0 || loop.core <= 0 || loop.suffix < 0 || loop.prefix + loop.core + loop.suffix != k_physical_layers)
    fail(path.string() + ": the layout must split the 24 Qwen3.5-2B layers");
  loop.depth = j.value("depth", 2);
  if (j.value("injection", std::string()) == "orthoinj") {
    const double eps = j.at("ortho_eps").get<double>();
    if (!std::isfinite(eps) || eps <= 0.0) fail("expected a positive finite ortho_eps in " + path.string());
    loop.ortho_eps = float(eps);
  }
  return loop;
}

bool layer_name(const std::string& name) {
  if (!name.starts_with(k_layers)) return false;
  const std::size_t dot = name.find('.', k_layers.size());
  if (dot == std::string::npos || dot == k_layers.size()) return false;
  int index = 0;
  for (std::size_t i = k_layers.size(); i < dot; ++i) {
    if (name[i] < '0' || name[i] > '9' || dot - k_layers.size() > 3) return false;
    index = index * 10 + (name[i] - '0');
  }
  return index < k_physical_layers;
}

}  // namespace

struct Model::Impl {
  Options options;
  bool loaded = false;
  cudaStream_t stream = nullptr;

  qwen35::Config cfg;
  qwen35::Weights layers;
  qwen35::Injection injection;
  LoopConfig loop;
  int depth = 0, vocab = 0, hidden = 0, chunk = 0;
  std::vector<int> layout;  // the physical layer behind each logical visit
  std::vector<qwen35::Mixer> mixers;

  Arena tables;  // embedding / output head (BF16) and the loop's position table (FP32)
  const std::uint16_t* embed = nullptr;
  const float* initial = nullptr;
  int initial_rows = 0;

  Arena work;
  float* hidden_rows = nullptr;
  float* spare_rows = nullptr;
  float* write = nullptr;
  float* normed = nullptr;
  float* logits = nullptr;
  std::int32_t* ids = nullptr;

  qwen35::Cache cache;
  qwen35::Workspace ws;
  int capacity = 0, length = 0;

  void load_tables(const Safetensors& sf, const fs::path& initial_path);
  void plan_work();
  void run_layers(int rows, int pos0);
  void score(int rows, const float* x, Rows head, float* out_rows);
};

void Model::Impl::load_tables(const Safetensors& sf, const fs::path& initial_path) {
  const TensorView& table = sf.at(k_embed);
  if (table.shape != std::vector<std::int64_t>{vocab, hidden})
    fail(k_embed + " must be [" + std::to_string(vocab) + ", " + std::to_string(hidden) + "]");
  if (table.dtype != Dtype::bf16) fail(k_embed + " must be BF16 (the head scores the BF16 table in FP32)");
  if (!fs::exists(initial_path))
    fail("missing " + initial_path.string() +
         ": the release carries no loop position table; export it once with scratch/470_m3b_make_lm_ref.py "
         "--export-initial-state (torch.randn(24576, 2048, generator=torch.Generator().manual_seed(42)) / sqrt(2048), "
         "as lm_transformers.LoopInjection builds it)");
  const Safetensors init(initial_path);
  if (!init.has(k_initial)) fail(initial_path.string() + " lacks " + k_initial);
  const TensorView& view = init.at(k_initial);
  if (view.shape.size() != 2 || view.shape[1] != hidden || view.shape[0] <= 0)
    fail(initial_path.string() + ": initial_state must be [rows, " + std::to_string(hidden) + "]");
  initial_rows = int(view.shape[0]);
  const std::vector<float> rows = read_as<float>(init, k_initial);
  for (const float v : rows)
    if (!std::isfinite(v)) fail(initial_path.string() + " holds nonfinite values");

  const std::size_t table_elems = std::size_t(vocab) * hidden;
  Bump m = Bump::measure();
  m.alloc<std::uint16_t>(table_elems);
  m.alloc<float>(rows.size());
  tables.resize(m.bytes());
  Bump b = Bump::over(tables.at(0), tables.capacity());
  std::uint16_t* embed_dev = b.alloc<std::uint16_t>(table_elems);
  float* initial_dev = b.alloc<float>(rows.size());
  CUDA_CHECK(cudaMemcpyAsync(embed_dev, table.data, table_elems * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(initial_dev, rows.data(), rows.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
  gpu::sync_setup(stream);
  embed = embed_dev;
  initial = initial_dev;
}

void Model::Impl::plan_work() {
  const std::size_t rows = std::size_t(chunk), h = std::size_t(hidden);
  auto layout_work = [&](Bump& b) {
    hidden_rows = b.alloc<float>(rows * h);
    spare_rows = b.alloc<float>(rows * h);
    write = b.alloc<float>(rows * h);
    normed = b.alloc<float>(std::size_t(ops::k_head_rows) * h);
    logits = b.alloc<float>(std::size_t(ops::k_head_rows) * vocab);
    ids = b.alloc<std::int32_t>(rows);
  };
  Bump m = Bump::measure();
  layout_work(m);
  work.resize(m.bytes());
  Bump b = Bump::over(work.at(0), work.capacity());
  layout_work(b);
}

// The Flash loop as lm_transformers.Boundary runs it: the first core visit writes P(h) * scale and starts from the
// position table's rows, every later visit decays the hidden state it was given; both inject the same write.
void Model::Impl::run_layers(int rows, int pos0) {
  const perf::Range range("acemusic_lm_layers");
  const int core_begin = loop.prefix;
  for (int v = 0; v < int(layout.size()); ++v) {
    const int physical = layout[std::size_t(v)];
    if (physical == core_begin) {
      if (v == loop.prefix) {
        injection.write(hidden_rows, rows, write, stream);
        injection.apply(initial + std::size_t(pos0) * hidden, write, rows, spare_rows, stream);
      } else {
        injection.apply(hidden_rows, write, rows, spare_rows, stream);
      }
      std::swap(hidden_rows, spare_rows);
    }
    qwen35::forward(cfg, layers.stage(std::size_t(physical), stream), ws, hidden_rows,
                    {.rows = rows, .pos0 = pos0, .causal = true, .state = &cache.at(v)});
  }
}

// rows (<= k_head_rows) final-normed hidden rows -> logits [rows, vocab] at out_rows, -inf outside head.
void Model::Impl::score(int rows, const float* x, Rows head, float* out_rows) {
  const int cols = head.end - head.begin;
  qwen35::norm(cfg, layers.final_norm(), x, rows, normed, stream);
  ops::head(embed, hidden, normed, rows, head.begin, cols, logits, stream);
  const std::size_t row_bytes = std::size_t(vocab) * sizeof(float), col_bytes = std::size_t(cols) * sizeof(float);
  CUDA_CHECK(cudaMemcpy2DAsync(out_rows + head.begin, row_bytes, logits, col_bytes, col_bytes, std::size_t(rows),
                               cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
}

Model::Model() : impl_(std::make_unique<Impl>()) {}
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

void Model::load(const std::filesystem::path& lm_dir, const Options& options) {
  release();
  Impl& m = *impl_;
  if (options.prefill_rows <= 0) fail("prefill_rows must be positive");
  m.options = options;
  const fs::path config = lm_dir / "config.json";
  const fs::path weights = lm_dir / "model.safetensors";
  if (!fs::exists(config)) fail("missing " + config.string());
  if (!fs::exists(weights)) fail("missing " + weights.string() + " (sharded checkpoints are not supported)");

  const nlohmann::json root = read_json(config);
  const bool sectioned = root.contains("text_config");
  const nlohmann::json& text = sectioned ? root.at("text_config") : root;
  if (!text.value("tie_word_embeddings", root.value("tie_word_embeddings", false)))
    fail("the Flash checkpoint ties the output head to the embedding; tie_word_embeddings is false in " +
         config.string());
  m.cfg = qwen35::load_config(config, sectioned ? "text_config" : "");
  if (int(m.cfg.layers.size()) != k_physical_layers)
    fail("the Flash loop needs the original 24-layer Qwen3.5-2B, not " + std::to_string(m.cfg.layers.size()));
  m.vocab = text.at("vocab_size").get<int>();
  m.hidden = m.cfg.hidden;
  if (m.vocab <= 0) fail("vocab_size must be positive");

  m.loop = read_loop(lm_dir / "loop" / "config.json");
  m.depth = options.depth > 0 ? options.depth : m.loop.depth;
  if (m.depth < 1 || m.depth > k_max_depth) fail("loop depth must be 1, 2 or 3");
  for (int i = 0; i < m.loop.prefix; ++i) m.layout.push_back(i);
  for (int d = 0; d < m.depth; ++d)
    for (int i = 0; i < m.loop.core; ++i) m.layout.push_back(m.loop.prefix + i);
  for (int i = 0; i < m.loop.suffix; ++i) m.layout.push_back(m.loop.prefix + m.loop.core + i);
  for (const int physical : m.layout) m.mixers.push_back(m.cfg.layers[std::size_t(physical)]);

  const Safetensors sf(weights);
  for (const std::string& name : sf.names()) {
    if (name.starts_with(k_visual) || name == k_embed || name == k_norm || layer_name(name)) continue;
    fail("the checkpoint holds a tensor this runtime does not use: " + name);
  }
  if (!sf.has(k_embed)) fail("missing tensor " + k_embed);
  std::vector<int> indices(k_physical_layers);
  for (int i = 0; i < k_physical_layers; ++i) indices[std::size_t(i)] = i;
  m.layers.load(sf, m.cfg, k_layers, indices, k_norm, m.stream,
                {.storage = options.resident_f32 ? qwen35::Storage::f32 : qwen35::Storage::bf16});
  m.injection.load(lm_dir / "loop" / "weights.safetensors", m.hidden, m.loop.ortho_eps, m.stream);
  m.load_tables(sf, lm_dir / "loop" / "initial_state.safetensors");
  m.chunk = options.prefill_rows;
  m.plan_work();
  m.loaded = true;
}

void Model::release() {
  Impl& m = *impl_;
  m.loaded = false;
  m.layers.release();
  m.injection.release();
  m.tables.release();
  m.work.release();
  m.cache.release();
  m.ws.release();
  m.layout.clear();
  m.mixers.clear();
  m.embed = nullptr;
  m.initial = nullptr;
  m.hidden_rows = m.spare_rows = m.write = m.normed = m.logits = nullptr;
  m.ids = nullptr;
  m.initial_rows = m.capacity = m.length = m.depth = m.vocab = m.hidden = m.chunk = 0;
}

bool Model::loaded() const noexcept { return impl_ && impl_->loaded; }
int Model::vocab() const noexcept { return impl_->vocab; }
int Model::hidden() const noexcept { return impl_->hidden; }
int Model::depth() const noexcept { return impl_->depth; }
int Model::visits() const noexcept { return int(impl_->layout.size()); }
int Model::capacity() const noexcept { return impl_->capacity; }
int Model::max_capacity() const noexcept { return impl_->initial_rows; }
int Model::length() const noexcept { return impl_->length; }

std::size_t Model::weights_bytes() const noexcept { return impl_->layers.bytes() + impl_->tables.capacity(); }

std::size_t Model::workspace_bytes() const noexcept {
  const Impl& m = *impl_;
  return m.work.capacity() + m.cache.bytes() + m.ws.arena.capacity();
}

void Model::reserve(int tokens) {
  if (!loaded()) fail("reserve before load");
  Impl& m = *impl_;
  if (tokens <= 0) fail("reserve needs a positive token count");
  if (tokens > m.initial_rows)
    fail(std::to_string(tokens) + " tokens exceed the loop position table's " + std::to_string(m.initial_rows) +
         " rows");
  if (tokens <= m.capacity) return;
  const int capacity = std::min(m.initial_rows, (tokens + k_capacity_step - 1) / k_capacity_step * k_capacity_step);
  m.cache.plan(m.cfg, m.mixers, capacity, m.stream);
  m.ws.plan(m.cfg, m.chunk, capacity, m.stream);
  m.capacity = capacity;
  m.length = 0;
}

void Model::reset() {
  if (!loaded()) fail("reset before load");
  Impl& m = *impl_;
  if (m.capacity) m.cache.reset(m.stream);
  m.length = 0;
}

std::vector<float> Model::forward(std::span<const std::int32_t> ids, int keep, Rows head) {
  if (!loaded()) fail("forward before load");
  Impl& m = *impl_;
  const int n = int(ids.size());
  if (n <= 0) fail("forward needs at least one token");
  if (keep < 1 || keep > n) fail("keep must be in [1, " + std::to_string(n) + "]");
  if (m.length + n > m.capacity)
    fail("sequence of " + std::to_string(m.length + n) + " tokens exceeds the reserved " +
         std::to_string(m.capacity) + " (call reserve)");
  for (const std::int32_t id : ids)
    if (id < 0 || id >= m.vocab) fail("token id " + std::to_string(id) + " outside the vocabulary");
  if (head.end < 0) head.end = m.vocab;
  if (head.begin < 0 || head.begin >= head.end || head.end > m.vocab) fail("head rows outside the vocabulary");

  std::vector<float> out(std::size_t(keep) * m.vocab, -std::numeric_limits<float>::infinity());
  const int first_kept = n - keep;
  for (int s = 0; s < n; s += m.chunk) {
    const int rows = std::min(m.chunk, n - s);
    const int pos0 = m.length;
    CUDA_CHECK(cudaMemcpyAsync(m.ids, ids.data() + s, std::size_t(rows) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, m.stream));
    ops::embed(m.embed, m.hidden, m.ids, rows, m.hidden_rows, m.stream);
    m.run_layers(rows, pos0);
    m.length += rows;
    for (int r = std::max(s, first_kept); r < s + rows; r += ops::k_head_rows) {
      const int tile = std::min(ops::k_head_rows, s + rows - r);
      m.score(tile, m.hidden_rows + std::size_t(r - s) * m.hidden, head,
              out.data() + std::size_t(r - first_kept) * m.vocab);
    }
  }
  return out;
}

}  // namespace h3::acemusic::lm
