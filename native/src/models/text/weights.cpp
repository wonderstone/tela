#include "models/text/weights.h"

#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace h3::text_encoder {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t align = 256;
constexpr int copy_threads = 8;
constexpr int pack_threads = 12;
constexpr char k_w4_magic[8] = {'H', '3', 'T', 'E', 'W', '4', 'G', '3'};
constexpr std::uint64_t k_w4_version = 4;

static_assert(q_heads * head_dim * hidden % align == 0 && kv_heads * head_dim * hidden % align == 0 &&
              std::size_t(ffn) * hidden % align == 0 && q_heads * head_dim * 4 % align == 0 &&
              kv_heads * head_dim * 4 % align == 0 && ffn * 4 % align == 0);
static_assert((q_heads * head_dim * hidden / 2) % align == 0 && (kv_heads * head_dim * hidden / 2) % align == 0 &&
              (std::size_t(ffn) * hidden / 2) % align == 0);
static_assert((q_heads * head_dim * (hidden / w4_group) * 2) % align == 0 &&
              (kv_heads * head_dim * (hidden / w4_group) * 2) % align == 0 &&
              (std::size_t(ffn) * (hidden / w4_group) * 2) % align == 0);

struct Job {
  std::byte* to;
  const std::byte* from;
  std::size_t bytes;
};

struct W4Job {
  const std::int8_t* src;
  std::uint8_t* codes;
  std::uint16_t* params;
  int rows, cols;
};

bool should_pin_host(std::size_t bytes) {
  if (const std::string env = os::env_var("H3_HOST_PIN_LIMIT_MB"); !env.empty()) {
    const long long mb = std::strtoll(env.c_str(), nullptr, 10);
    return mb > 0 && bytes <= (std::size_t(mb) << 20);
  }
  const std::size_t total = os::host_mem_total_bytes();
  const std::size_t available = os::host_mem_available_bytes();
  if (total == 0) return true;
  constexpr std::size_t k_reserve = std::size_t(40) << 30;
  return total > bytes + k_reserve && (available == 0 || available > bytes + (std::size_t(8) << 30));
}

class Placer {
 public:
  Placer(std::vector<std::byte*> bases, const Safetensors* checkpoint = nullptr)
      : bases_(std::move(bases)), ends_(bases_.size(), 0), checkpoint_(checkpoint), copies_(bases_.size()) {}

  std::byte* operator()(int slot, const std::string& name, std::size_t bytes, Dtype dtype) {
    const std::size_t at = round_up(ends_[slot], align);
    ends_[slot] = at + bytes;
    std::byte* to = bases_[slot] ? bases_[slot] + at : nullptr;
    if (checkpoint_) {
      const TensorView& tensor = checkpoint_->at(name);
      if (tensor.dtype != dtype || tensor.bytes != bytes)
        throw std::runtime_error(name + ": got " + dtype_name(tensor.dtype) + " (" + std::to_string(tensor.bytes) +
                                 " bytes), expected " + dtype_name(dtype) + " (" + std::to_string(bytes) + " bytes)");
      if (to) {
        jobs_.push_back({to, tensor.data, bytes});
      } else {
        auto& list = copies_[slot];
        if (!list.empty() && list.back().host + list.back().bytes == tensor.data &&
            list.back().offset + list.back().bytes == at)
          list.back().bytes += bytes;
        else
          list.push_back({tensor.data, at, bytes});
      }
    }
    return to;
  }
  std::byte* reserve(int slot, std::size_t bytes) {
    const std::size_t at = round_up(ends_[slot], align);
    ends_[slot] = at + bytes;
    return bases_[slot] ? bases_[slot] + at : nullptr;
  }
  const Safetensors* checkpoint() const { return checkpoint_; }
  std::size_t end(int slot) const { return ends_[slot]; }
  const std::vector<Job>& jobs() const { return jobs_; }
  std::vector<std::vector<Copy>> take_copies() { return std::move(copies_); }

 private:
  std::vector<std::byte*> bases_;
  std::vector<std::size_t> ends_;
  const Safetensors* checkpoint_;
  std::vector<Job> jobs_;
  std::vector<std::vector<Copy>> copies_;
};

const __nv_bfloat16* bf16s(Placer& at, int slot, const std::string& name, std::size_t count) {
  return reinterpret_cast<const __nv_bfloat16*>(at(slot, name, count * sizeof(__nv_bfloat16), Dtype::bf16));
}

linear::Weight bf16_linear(Placer& at, int slot, const std::string& name, int rows, int cols) {
  linear::Weight w{.rows = rows, .cols = cols};
  w.codes = at(slot, name + ".weight", std::size_t(rows) * cols * sizeof(__nv_bfloat16), Dtype::bf16);
  w.bias = bf16s(at, slot, name + ".bias", rows);
  return w;
}

template <class LayerT>
void walk_layer_tail(Placer& at, int slot, const std::string& p, LayerT& l, const Config& cfg) {
  const int q = cfg.q_heads * cfg.head_dim, kv = cfg.kv_heads * cfg.head_dim;
  const std::string a = p + "self_attn.", m = p + "mlp.";
  const auto scales = [&](const std::string& name, int rows) {
    return reinterpret_cast<float*>(at(slot, name + ".weight_scale", std::size_t(rows) * sizeof(float), Dtype::f32));
  };
  l.qkv.scale = scales(a + "q_proj", q);
  scales(a + "k_proj", kv);
  scales(a + "v_proj", kv);
  l.gate_up.scale = scales(m + "gate_proj", cfg.ffn);
  scales(m + "up_proj", cfg.ffn);
  l.o.scale = scales(a + "o_proj", cfg.hidden);
  l.down.scale = scales(m + "down_proj", cfg.hidden);
  l.ln1 = bf16s(at, slot, p + "input_layernorm.weight", cfg.hidden);
  l.ln2 = bf16s(at, slot, p + "post_attention_layernorm.weight", cfg.hidden);
  l.q_norm = bf16s(at, slot, a + "q_norm.weight", cfg.head_dim);
  l.k_norm = bf16s(at, slot, a + "k_norm.weight", cfg.head_dim);
}

Layer walk_layer(Placer& at, int slot, const std::string& p, const Config& cfg) {
  const int q = cfg.q_heads * cfg.head_dim, kv = cfg.kv_heads * cfg.head_dim;
  const std::string a = p + "self_attn.", m = p + "mlp.";
  const auto codes = [&](const std::string& name, int rows, int cols) { return at(slot, name + ".weight", std::size_t(rows) * cols, Dtype::i8); };
  Layer l;
  l.qkv = {.rows = cfg.qkv_rows(), .cols = cfg.hidden};
  l.gate_up = {.rows = 2 * cfg.ffn, .cols = cfg.hidden};
  l.o = {.rows = cfg.hidden, .cols = q};
  l.down = {.rows = cfg.hidden, .cols = cfg.ffn};
  l.qkv.codes = codes(a + "q_proj", q, cfg.hidden);
  codes(a + "k_proj", kv, cfg.hidden);
  codes(a + "v_proj", kv, cfg.hidden);
  l.gate_up.codes = codes(m + "gate_proj", cfg.ffn, cfg.hidden);
  codes(m + "up_proj", cfg.ffn, cfg.hidden);
  l.o.codes = codes(a + "o_proj", cfg.hidden, q);
  l.down.codes = codes(m + "down_proj", cfg.hidden, cfg.ffn);
  walk_layer_tail(at, slot, p, l, cfg);
  return l;
}

LayerW4 walk_layer_w4(Placer& at, int slot, const std::string& p, const Config& cfg, std::vector<W4Job>* w4_jobs = nullptr) {
  const int q = cfg.q_heads * cfg.head_dim, kv = cfg.kv_heads * cfg.head_dim;
  const std::string a = p + "self_attn.", m = p + "mlp.";
  auto reserve_codes = [&](int rows, int cols) {
    return reinterpret_cast<std::uint8_t*>(at.reserve(slot, std::size_t(rows) * cols / 2));
  };
  auto reserve_params = [&](int rows, int cols) {
    return reinterpret_cast<std::uint16_t*>(at.reserve(slot, std::size_t(rows) * (cols / w4_group) * sizeof(std::uint16_t)));
  };

  LayerW4 l;
  l.qkv = {.rows = cfg.qkv_rows(), .cols = cfg.hidden};
  l.gate_up = {.rows = 2 * cfg.ffn, .cols = cfg.hidden};
  l.o = {.rows = cfg.hidden, .cols = q};
  l.down = {.rows = cfg.hidden, .cols = cfg.ffn};

  auto* q_c = reserve_codes(q, cfg.hidden);
  auto* k_c = reserve_codes(kv, cfg.hidden);
  auto* v_c = reserve_codes(kv, cfg.hidden);
  auto* g_c = reserve_codes(cfg.ffn, cfg.hidden);
  auto* u_c = reserve_codes(cfg.ffn, cfg.hidden);
  auto* o_c = reserve_codes(cfg.hidden, q);
  auto* d_c = reserve_codes(cfg.hidden, cfg.ffn);

  auto* q_p = reserve_params(q, cfg.hidden);
  auto* k_p = reserve_params(kv, cfg.hidden);
  auto* v_p = reserve_params(kv, cfg.hidden);
  auto* g_p = reserve_params(cfg.ffn, cfg.hidden);
  auto* u_p = reserve_params(cfg.ffn, cfg.hidden);
  auto* o_p = reserve_params(cfg.hidden, q);
  auto* d_p = reserve_params(cfg.hidden, cfg.ffn);

  l.qkv.codes = q_c, l.gate_up.codes = g_c, l.o.codes = o_c, l.down.codes = d_c;
  l.qkv.params = q_p, l.gate_up.params = g_p, l.o.params = o_p, l.down.params = d_p;

  if (w4_jobs && at.checkpoint() && q_c) {
    auto add = [&](const std::string& name, std::uint8_t* c, std::uint16_t* pr, int rows, int cols) {
      const TensorView& tv = at.checkpoint()->at(name + ".weight");
      const std::size_t expect = std::size_t(rows) * cols;
      if (tv.dtype != Dtype::i8 || tv.bytes != expect)
        throw std::runtime_error(name + ".weight: got " + dtype_name(tv.dtype) + " (" + std::to_string(tv.bytes) +
                                 " bytes), expected I8 (" + std::to_string(expect) + " bytes)");
      w4_jobs->push_back({reinterpret_cast<const std::int8_t*>(tv.data), c, pr, rows, cols});
    };
    add(a + "q_proj", q_c, q_p, q, cfg.hidden);
    add(a + "k_proj", k_c, k_p, kv, cfg.hidden);
    add(a + "v_proj", v_c, v_p, kv, cfg.hidden);
    add(m + "gate_proj", g_c, g_p, cfg.ffn, cfg.hidden);
    add(m + "up_proj", u_c, u_p, cfg.ffn, cfg.hidden);
    add(a + "o_proj", o_c, o_p, cfg.hidden, q);
    add(m + "down_proj", d_c, d_p, cfg.hidden, cfg.ffn);
  }

  walk_layer_tail(at, slot, p, l, cfg);
  return l;
}

Merger walk_merger(Placer& at, int slot, const std::string& p, int norm_width, int out_hidden) {
  return {bf16_linear(at, slot, p + "linear_fc1", merged_cols, merged_cols),
          bf16_linear(at, slot, p + "linear_fc2", out_hidden, merged_cols),
          bf16s(at, slot, p + "norm.weight", norm_width),
          bf16s(at, slot, p + "norm.bias", norm_width)};
}

int vision_piece_for_block(int block, int v_pieces) {
  if (v_pieces == vision_pieces_w4) {
    if (block <= 7) return 0;
    if (block <= 12) return 1;
    if (block <= 17) return 2;
    if (block <= 24) return 3;
    return 4;
  }
  return block <= deepstack_blocks[0] ? 0 : block <= deepstack_blocks[1] ? 1 : 2;
}

int vision_piece_for_deepstack(int tap, int v_pieces) {
  if (v_pieces == vision_pieces_w4) {
    if (tap == 0) return 1;
    if (tap == 1) return 2;
    return 4;
  }
  return tap;
}

Vision walk_vision(Placer& at, int v_pieces, const Config& cfg) {
  const std::string vp =
      (at.checkpoint() && at.checkpoint()->has("model.visual.patch_embed.proj.weight")) ? "model.visual." : "visual.";
  Vision v;
  v.patch = bf16_linear(at, 0, vp + "patch_embed.proj", vision_hidden, patch_cols);
  v.pos = bf16s(at, 0, vp + "pos_embed.weight", std::size_t(pos_grid) * pos_grid * vision_hidden);
  int tap = 0;
  for (int b = 0; b < vision_blocks; ++b) {
    const int slot = vision_piece_for_block(b, v_pieces);
    const std::string p = vp + "blocks." + std::to_string(b) + ".";
    VisionBlock& block = v.blocks[b];
    block.qkv = bf16_linear(at, slot, p + "attn.qkv", 3 * vision_hidden, vision_hidden);
    block.proj = bf16_linear(at, slot, p + "attn.proj", vision_hidden, vision_hidden);
    block.fc1 = bf16_linear(at, slot, p + "mlp.linear_fc1", vision_ffn, vision_hidden);
    block.fc2 = bf16_linear(at, slot, p + "mlp.linear_fc2", vision_hidden, vision_ffn);
    block.norm1_w = bf16s(at, slot, p + "norm1.weight", vision_hidden);
    block.norm1_b = bf16s(at, slot, p + "norm1.bias", vision_hidden);
    block.norm2_w = bf16s(at, slot, p + "norm2.weight", vision_hidden);
    block.norm2_b = bf16s(at, slot, p + "norm2.bias", vision_hidden);
    if (tap < 3 && b == deepstack_blocks[tap]) {
      const int ds_slot = vision_piece_for_deepstack(tap, v_pieces);
      v.deepstack[tap] = walk_merger(at, ds_slot, vp + "deepstack_merger_list." + std::to_string(tap) + ".", merged_cols, cfg.hidden);
      ++tap;
    }
  }
  v.merger = walk_merger(at, v_pieces - 1, vp + "merger.", vision_hidden, cfg.hidden);
  return v;
}

void pack_w4_rows(const W4Job& job, int row_begin, int row_end) {
  const int groups_per_row = job.cols / w4_group;
  constexpr float ratios[2] = {1.0f, 0.92f};
  for (int r = row_begin; r < row_end; ++r) {
    const std::int8_t* src_row = job.src + std::size_t(r) * job.cols;
    std::uint8_t* dst_codes = job.codes + std::size_t(r) * (job.cols / 2);
    std::uint16_t* dst_params = job.params + std::size_t(r) * groups_per_row;
    for (int g = 0; g < groups_per_row; ++g) {
      const std::int8_t* v = src_row + g * w4_group;
      int vmin = v[0], vmax = v[0];
      for (int i = 1; i < w4_group; ++i) {
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
      }
      int best_lo = vmin, best_span = vmax - vmin;
      if (best_span > 15) {
        const float mid = 0.5f * float(vmin + vmax), half = 0.5f * float(vmax - vmin);
        std::int64_t best_err = (1LL << 60);
        for (float ratio : ratios) {
          const int lo = std::clamp(int(std::lrintf(mid - half * ratio)), -127, 127);
          const int hi = std::clamp(int(std::lrintf(mid + half * ratio)), lo, 127);
          const int span = hi - lo;
          if (span <= 0) continue;
          const float inv_step = 15.0f / float(span), step = float(span) * (1.0f / 15.0f);
          std::int64_t err = 0;
          for (int i = 0; i < w4_group; ++i) {
            const int q = std::clamp(int(std::lrintf(float(v[i] - lo) * inv_step)), 0, 15);
            const int hat = std::clamp(int(std::lrintf(float(lo) + float(q) * step)), -127, 127);
            const int d = int(v[i]) - hat;
            err += std::int64_t(d) * d;
          }
          if (err < best_err) best_err = err, best_lo = lo, best_span = span;
        }
      }
      dst_params[g] = static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(best_lo))) |
                      static_cast<std::uint16_t>(static_cast<std::uint16_t>(best_span) << 8);
      std::uint8_t* out = dst_codes + g * (w4_group / 2);
      if (best_span == 0) {
        std::memset(out, 0, w4_group / 2);
      } else {
        const float inv_step = 15.0f / float(best_span);
        for (int i = 0; i < w4_group; i += 2) {
          const int q0 = std::clamp(int(std::lrintf(float(v[i] - best_lo) * inv_step)), 0, 15);
          const int q1 = std::clamp(int(std::lrintf(float(v[i + 1] - best_lo) * inv_step)), 0, 15);
          out[i >> 1] = static_cast<std::uint8_t>(q0 | (q1 << 4));
        }
      }
    }
  }
}

struct W4CacheHeader {
  char magic[8];
  std::uint64_t version, total_bytes, ckpt_bytes, ckpt_mtime, pad[3];
};
static_assert(sizeof(W4CacheHeader) == 64);

fs::path w4_cache_path(const fs::path& ckpt_path, std::uint64_t& ckpt_bytes, std::uint64_t& ckpt_mtime) {
  ckpt_bytes = ckpt_mtime = 0;
  std::error_code ec;
  if (ckpt_path.empty() || !fs::is_regular_file(ckpt_path, ec)) return {};
  ckpt_bytes = fs::file_size(ckpt_path, ec);
  if (ec) return {};
  const auto mt = fs::last_write_time(ckpt_path, ec);
  if (ec) return {};
  ckpt_mtime = static_cast<std::uint64_t>(mt.time_since_epoch().count());

  const fs::path root = parse::default_cache_dir();
  if (root.empty()) return {};
  return root / "text-w4a16" / (ckpt_path.stem().string() + "_w4g32_v4_" + std::to_string(ckpt_bytes) + ".bin");
}

bool try_load_w4_cache(const fs::path& path, std::byte* dst, std::size_t total, std::uint64_t ckpt_bytes,
                       std::uint64_t ckpt_mtime) {
  std::error_code ec;
  if (path.empty() || !fs::is_regular_file(path, ec)) return false;
  os::MappedFile mapped;
  try {
    mapped = os::MappedFile(path);
  } catch (...) {
    return false;
  }
  if (mapped.size() != sizeof(W4CacheHeader) + total) return false;
  W4CacheHeader hdr{};
  std::memcpy(&hdr, mapped.data(), sizeof(hdr));
  if (std::memcmp(hdr.magic, k_w4_magic, 8) != 0 || hdr.version != k_w4_version ||
      hdr.total_bytes != total || hdr.ckpt_bytes != ckpt_bytes || hdr.ckpt_mtime != ckpt_mtime)
    return false;

  mapped.advise_sequential();
  const std::byte* payload = mapped.data() + sizeof(hdr);
  constexpr std::size_t chunk = std::size_t(32) << 20;
  const std::size_t num_chunks = (total + chunk - 1) / chunk;
  std::atomic<std::size_t> next = 0;
  {
    std::vector<std::jthread> threads;
    threads.reserve(copy_threads);
    for (int t = 0; t < copy_threads; ++t) {
      threads.emplace_back([&] {
        for (std::size_t c; (c = next++) < num_chunks;) {
          const std::size_t off = c * chunk;
          const std::size_t len = std::min(chunk, total - off);
          std::memcpy(dst + off, payload + off, len);

          mapped.advise_dontneed(sizeof(hdr) + off, len);
        }
      });
    }
  }
  mapped.advise_dontneed();
  return true;
}

void try_save_w4_cache(const fs::path& path, const std::byte* src, std::size_t total, std::uint64_t ckpt_bytes,
                       std::uint64_t ckpt_mtime) {
  if (path.empty()) return;
  std::error_code ec;
  fs::create_directories(path.parent_path(), ec);
  if (ec) return;
  const auto sp = fs::space(path.parent_path(), ec);
  if (ec || sp.available < total + (std::size_t(6) << 30)) return;
  const fs::path tmp = path.string() + ".tmp." + std::to_string(os::process_id());
  bool ok = false;
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return;
    W4CacheHeader hdr{};
    std::memcpy(hdr.magic, k_w4_magic, 8);
    hdr.version = k_w4_version, hdr.total_bytes = total, hdr.ckpt_bytes = ckpt_bytes, hdr.ckpt_mtime = ckpt_mtime;
    auto write_all = [&](const void* buf, std::size_t len) {
      const auto* ptr = static_cast<const char*>(buf);
      while (len > 0) {
        const std::size_t chunk = std::min<std::size_t>(len, std::size_t(64) << 20);
        out.write(ptr, static_cast<std::streamsize>(chunk));
        if (!out) return false;
        ptr += chunk, len -= chunk;
      }
      return true;
    };
    ok = write_all(&hdr, sizeof(hdr)) && write_all(src, total);
    out.close();
    ok = ok && static_cast<bool>(out);
  }
  if (!ok) { fs::remove(tmp, ec); return; }
  fs::rename(tmp, path, ec);
  if (ec) fs::remove(tmp, ec);
}

struct AllocatedHost {
  Host host;
  std::vector<std::byte*> bases;
  std::size_t total = 0;
};

template <class WalkLayer>
AllocatedHost allocate_host(WeightPrecision precision, int v_pieces, const Config& cfg, WalkLayer&& walk_layer_fn, bool allow_pageable = true) {
  const int total_pieces = v_pieces + cfg.layers;
  Placer sizing(std::vector<std::byte*>(total_pieces, nullptr));
  walk_vision(sizing, v_pieces, cfg);
  for (int layer = 0; layer < cfg.layers; ++layer) walk_layer_fn(sizing, v_pieces + layer);

  AllocatedHost out;
  out.host.precision = precision;
  out.host.vision_piece_count = v_pieces;
  out.host.config = cfg;
  std::vector<std::size_t> starts(total_pieces);
  for (int p = 0; p < total_pieces; ++p) {
    starts[p] = out.total;
    out.total += round_up(sizing.end(p), align);
    out.host.pieces.slot_bytes = std::max(out.host.pieces.slot_bytes, sizing.end(p));
  }

  if (should_pin_host(out.total)) {
    try {
      out.host.region = try_pin(out.total);
    } catch (const std::exception& ex) {
      perf::state().note("text_weights_unpinned", allow_pageable ? "pinned_alloc_failed_pageable" : "pinned_alloc_failed_mmap");
      log("[tela:perf]", std::format("event=text_weights_pin_fallback reason=pinned_alloc_failed impact={} err={}",
                                     allow_pageable ? "pageable_bounce" : "mmap_stream", ex.what()));
    }
  } else {
    perf::state().note("text_weights_unpinned", allow_pageable ? "host_ram_budget_pageable" : "host_ram_budget_mmap");
    log("[tela:perf]", std::format("event=text_weights_pin_fallback reason=host_ram_budget impact={}",
                                   allow_pageable ? "pageable_bounce" : "mmap_stream"));
  }
  if (!out.host.region && allow_pageable) {
    out.host.pageable = std::make_unique<Pageable>(out.total);
    log("text_weights", std::format("host=pageable gb={:.2f} slot_mb={:.1f} (using pinned bounce staging)",
                                    double(out.total) / 1e9, double(out.host.pieces.slot_bytes) / 1048576.0));
  }

  std::byte* const base = out.host.data();
  if (!base) return out;
  out.bases.resize(total_pieces);
  out.host.pieces.copies.resize(total_pieces);
  for (int p = 0; p < total_pieces; ++p) {
    out.bases[p] = base + starts[p];
    out.host.pieces.copies[p] = {{out.bases[p], 0, sizing.end(p)}};
  }
  return out;
}

}

Pageable::Pageable(std::size_t bytes) : size_(bytes) {
  if (bytes == 0) throw std::invalid_argument("Pageable: zero size");
  data_ = static_cast<std::byte*>(os::alloc_hugepage(size_));
}

Pageable::~Pageable() {
  if (data_) os::free_hugepage(data_, size_);
}

bool is_convrot256_descriptor(const TensorView& descriptor) {
  if (descriptor.dtype != Dtype::u8 || descriptor.bytes == 0) return false;
  try {
    const auto j = nlohmann::json::parse(reinterpret_cast<const char*>(descriptor.data),
                                         reinterpret_cast<const char*>(descriptor.data) + descriptor.bytes);
    if (!j.is_object() || j.value("format", "") != "int8_tensorwise") return false;
    if (!j.contains("convrot") || j.at("convrot") != true) return false;
    if (!j.contains("convrot_groupsize")) return true;  // default 256 per spec
    const auto& g = j.at("convrot_groupsize");
    return g.is_number_integer() && g.get<int>() == 256;
  } catch (...) {
    return false;
  }
}

Config detect_config(const Safetensors& checkpoint) {
  const TensorView& emb = checkpoint.at("model.embed_tokens.weight");
  if (emb.shape.size() != 2 || emb.shape[1] <= 0)
    throw std::runtime_error("text encoder: invalid model.embed_tokens.weight shape");
  const TensorView& q_proj = checkpoint.at("model.layers.0.self_attn.q_proj.weight");
  const TensorView& k_proj = checkpoint.at("model.layers.0.self_attn.k_proj.weight");
  const TensorView& q_norm = checkpoint.at("model.layers.0.self_attn.q_norm.weight");
  const TensorView& gate = checkpoint.at("model.layers.0.mlp.gate_proj.weight");
  if (q_proj.shape.size() != 2 || k_proj.shape.size() != 2 || q_norm.shape.size() != 1 || gate.shape.size() != 2)
    throw std::runtime_error("text encoder: unexpected layer 0 tensor rank");
  Config cfg;
  cfg.hidden = int(emb.shape[1]);
  cfg.head_dim = int(q_norm.shape[0]);
  if (cfg.head_dim <= 0 || q_proj.shape[0] % cfg.head_dim != 0 || k_proj.shape[0] % cfg.head_dim != 0)
    throw std::runtime_error("text encoder: invalid head dimensions");
  cfg.q_heads = int(q_proj.shape[0]) / cfg.head_dim;
  cfg.kv_heads = int(k_proj.shape[0]) / cfg.head_dim;
  cfg.ffn = int(gate.shape[0]);
  int n_layers = 0;
  while (checkpoint.has("model.layers." + std::to_string(n_layers) + ".input_layernorm.weight")) ++n_layers;
  if (n_layers <= 0) throw std::runtime_error("text encoder: no model.layers found");
  cfg.layers = n_layers;
  const std::size_t q = std::size_t(cfg.q_heads) * cfg.head_dim;
  const std::size_t kv = std::size_t(cfg.kv_heads) * cfg.head_dim;
  if (cfg.hidden % 256 != 0 || cfg.ffn % 256 != 0 || (q * cfg.hidden) % align != 0 || (kv * cfg.hidden) % align != 0 ||
      (std::size_t(cfg.ffn) * cfg.hidden) % align != 0 || (q * 4) % align != 0 || (kv * 4) % align != 0 ||
      (std::size_t(cfg.ffn) * 4) % align != 0)
    throw std::runtime_error("text encoder: unsupported unaligned model dimensions");
  return cfg;
}

Layer layer_at(const std::byte* slot, const Config& cfg) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer(view, 0, "", cfg);
}

LayerW4 layer_w4_at(const std::byte* slot, const Config& cfg) {
  Placer view({const_cast<std::byte*>(slot)});
  return walk_layer_w4(view, 0, "", cfg);
}

Vision vision_at(std::span<const std::byte* const> slot_ptrs, const Config& cfg) {
  const int n = int(slot_ptrs.size());
  if (n != vision_pieces && n != vision_pieces_w4)
    throw std::invalid_argument("vision_at: expected 3 or 5 vision pieces, got " + std::to_string(n));
  std::vector<std::byte*> bases(n);
  for (int i = 0; i < n; ++i) bases[i] = const_cast<std::byte*>(slot_ptrs[i]);
  Placer view(std::move(bases));
  return walk_vision(view, n, cfg);
}

Vision vision_at(const std::byte* v0, const std::byte* v1, const std::byte* v2, const Config& cfg) {
  const std::byte* const ptrs[3] = {v0, v1, v2};
  return vision_at(ptrs, cfg);
}

Host load(const Safetensors& checkpoint) {
  const Config cfg = detect_config(checkpoint);
  AllocatedHost alloc = allocate_host(
      WeightPrecision::int8, vision_pieces, cfg, [&](Placer& p, int slot) { walk_layer(p, slot, "", cfg); },
       false);
  if (!alloc.host.is_pinned()) {

    Placer view(std::vector<std::byte*>(vision_pieces + cfg.layers, nullptr), &checkpoint);
    walk_vision(view, vision_pieces, cfg);
    for (int layer = 0; layer < cfg.layers; ++layer)
      walk_layer(view, vision_pieces + layer, "model.layers." + std::to_string(layer) + ".", cfg);
    alloc.host.pieces.copies = view.take_copies();
    log("text_weights", std::format("host=mmap gb={:.2f} slot_mb={:.1f} pieces={} layers={} hidden={}",
                                    double(alloc.total) / 1e9, double(alloc.host.pieces.slot_bytes) / 1048576.0,
                                    alloc.host.pieces.copies.size(), cfg.layers, cfg.hidden));
    return std::move(alloc.host);
  }

  Placer loading(alloc.bases, &checkpoint);
  walk_vision(loading, vision_pieces, cfg);
  for (int layer = 0; layer < cfg.layers; ++layer)
    walk_layer(loading, vision_pieces + layer, "model.layers." + std::to_string(layer) + ".", cfg);

  std::atomic<std::size_t> next = 0;
  const std::vector<Job>& jobs = loading.jobs();
  {
    std::vector<std::jthread> threads;
    threads.reserve(copy_threads);
    for (int t = 0; t < copy_threads; ++t)
      threads.emplace_back([&] {
        for (std::size_t i; (i = next++) < jobs.size();) {
          std::memcpy(jobs[i].to, jobs[i].from, jobs[i].bytes);

          checkpoint.advise_dontneed(jobs[i].from, jobs[i].bytes);
        }
      });
  }
  checkpoint.advise_dontneed();
  return std::move(alloc.host);
}

Host load_w4(const Safetensors& checkpoint, const fs::path& checkpoint_path) {
  const auto t0 = std::chrono::steady_clock::now();
  const Config cfg = detect_config(checkpoint);
  AllocatedHost alloc =
      allocate_host(WeightPrecision::int4, vision_pieces_w4, cfg, [&](Placer& p, int slot) { walk_layer_w4(p, slot, "", cfg); });

  std::uint64_t ckpt_bytes = 0, ckpt_mtime = 0;
  const fs::path cache = w4_cache_path(checkpoint_path, ckpt_bytes, ckpt_mtime);
  const bool hit = try_load_w4_cache(cache, alloc.host.data(), alloc.total, ckpt_bytes, ckpt_mtime);
  if (!hit) {
    Placer loading(alloc.bases, &checkpoint);
    std::vector<W4Job> w4_jobs;
    w4_jobs.reserve(std::size_t(cfg.layers) * 7);
    walk_vision(loading, vision_pieces_w4, cfg);
    for (int layer = 0; layer < cfg.layers; ++layer)
      walk_layer_w4(loading, vision_pieces_w4 + layer, "model.layers." + std::to_string(layer) + ".", cfg, &w4_jobs);

    struct Slice { const W4Job* job; int row_begin, row_end; };
    std::vector<Slice> slices;
    for (const W4Job& j : w4_jobs)
      for (int r = 0; r < j.rows; r += 1024) slices.push_back({&j, r, std::min(j.rows, r + 1024)});

    const std::vector<Job>& copy_jobs = loading.jobs();
    {
      std::atomic<std::size_t> next_copy = 0, next_slice = 0;
      std::vector<std::jthread> threads;
      threads.reserve(pack_threads);
      for (int t = 0; t < pack_threads; ++t) {
        threads.emplace_back([&] {
          for (std::size_t i; (i = next_copy++) < copy_jobs.size();)
            std::memcpy(copy_jobs[i].to, copy_jobs[i].from, copy_jobs[i].bytes);
          for (std::size_t i; (i = next_slice++) < slices.size();)
            pack_w4_rows(*slices[i].job, slices[i].row_begin, slices[i].row_end);
        });
      }
    }
    checkpoint.advise_dontneed();
    try_save_w4_cache(cache, alloc.host.data(), alloc.total, ckpt_bytes, ckpt_mtime);
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("text_w4", std::format("mode={} fmt=w4g32 host={} gb={:.2f} slot_mb={:.1f} load_s={:.2f} cache={}",
                             hit ? "cache_hit" : "packed", alloc.host.is_pinned() ? "pinned" : "pageable",
                             double(alloc.total) / 1e9, double(alloc.host.pieces.slot_bytes) / 1048576.0, sec,
                             cache.empty() ? "off" : cache.filename().string()));
  return std::move(alloc.host);
}

}
