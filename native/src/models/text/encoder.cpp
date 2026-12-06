#include "models/text/encoder.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "models/text/config.h"
#include "models/text/embeddings.h"
#include "models/text/layer.h"
#include "models/text/tokenizer.h"
#include "models/text/tokens.h"
#include "models/text/vision.h"
#include "models/text/weights.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace h3::text_encoder {

std::size_t vision_bytes_budgeted(std::span<const Span> spans, int max_chunk_patches);
void run_vision_pieces(Ring& ring, int v_pieces, std::span<const Span> spans, void* scratch, const VisionOut& out,
                       int max_chunk_patches, cudaStream_t stream, const Config& cfg);
void run_layer_budgeted(int index, const Layer& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                        const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot, cudaStream_t stream);
void run_layer_w4_budgeted(int index, const LayerW4& w, const Rows& r, const Scratch& attn_s, const Scratch& gate_s,
                           const Scratch& down_s, int attn_chunk, int mlp_chunk_rows, bool is_single_kv_slot, cudaStream_t stream);

struct Encoder {
  Safetensors file;
  Tokenizer tokenizer;
  Host host;
  std::size_t vram_budget = 0;
  Arena arena;
  mutable std::unique_ptr<Pinned> d2h_stage;
  mutable std::unique_ptr<Pinned> bounce_stage;
  mutable bool logged_d2h_fallback = false;
  Encoder(const std::filesystem::path& checkpoint, const std::filesystem::path& dir, WeightPrecision precision)
      : file(checkpoint),
        tokenizer(dir),
        host(precision == WeightPrecision::int4 ? load_w4(file, checkpoint) : load(file)) {}
};

namespace {

constexpr std::size_t row_bytes = std::size_t(hidden) * sizeof(__nv_bfloat16);
constexpr std::size_t k_tight_vram_bytes = std::size_t(12) << 30;
constexpr std::size_t k_auto_tight_total_vram = std::size_t(13) << 30;
constexpr std::size_t k_w4_layer_slot_bytes = 274600000ULL;
constexpr std::size_t k_i8_layer_slot_bytes = 487920000ULL;

std::size_t effective_budget_bytes(std::size_t explicit_budget_bytes) {
  return explicit_budget_bytes > 0 ? explicit_budget_bytes : parse::default_vram_budget_bytes();
}

struct PassPlan {
  int ring_slots = slots;
  int attn_chunk = mlp_chunk;
  int mlp_chunk_rows = mlp_chunk;
  int max_vision_patches = 0;
  bool is_single_kv_slot = false;
  bool offload_ds12 = false;
};

PassPlan make_pass_plan(WeightPrecision precision, int rows, int vision_rows, int total_patches, int prefix_rows,
                        bool need_kv, std::size_t budget_bytes, std::size_t total_vram, const Config& cfg = qwen3_vl_32b()) {
  PassPlan p;
  const bool is_tight =
      (budget_bytes > 0 && budget_bytes <= k_tight_vram_bytes) || (budget_bytes == 0 && total_vram <= k_auto_tight_total_vram);

  if (precision == WeightPrecision::int4) p.ring_slots = 2;
  else p.ring_slots = is_tight ? 2 : slots;

  if (const std::string env = os::env_var("H3_TEXT_RING_SLOTS"); !env.empty()) {
    const int forced = std::atoi(env.c_str());
    if (forced >= 2 && forced <= slots) p.ring_slots = forced;
  }

  p.is_single_kv_slot = (prefix_rows > 0 && !need_kv);

  const int clamped_rows = std::max(rows, 1);
  if (is_tight && clamped_rows > 2500) {
    p.attn_chunk = 1024;
    p.mlp_chunk_rows = 1024;
  } else if (clamped_rows > mlp_chunk) {
    p.attn_chunk = 2048;
    p.mlp_chunk_rows = 2048;
  } else {
    p.attn_chunk = std::min(clamped_rows, mlp_chunk);
    p.mlp_chunk_rows = std::min(clamped_rows, mlp_chunk);
  }

  if (total_patches > 8192) {
    if (is_tight) p.max_vision_patches = 4096;
    else if (total_patches > 16384) p.max_vision_patches = 8192;
  }

  const std::size_t ds_one_bytes = std::size_t(vision_rows) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16);
  p.offload_ds12 = (ds_one_bytes > (std::size_t(64) << 20)) && (is_tight || ds_one_bytes > (std::size_t(100) << 20));
  return p;
}

struct Stack {
  int prefix_rows = 0, rows = 0;
  std::vector<Span> spans;
  std::vector<std::int32_t> segments;
  std::vector<std::int32_t> text, vision;
  std::vector<__nv_bfloat16> embeds;
  std::vector<float2> rope;
  bool capture_saliency = false;
  int capture_prompt_begin = 0, capture_clip_rows = 0;
};

template <class OnVision, class OnText>
void walk_tokens(const Tokens& t, std::span<const std::uint8_t> vision_keep, bool default_is_video,
                 bool keep_video_only, OnVision&& on_vision, OnText&& on_text) {
  std::size_t g = 0, rem = 0, k = 0;
  auto advance_span = [&] {
    while (g < t.grids.size() && rem == 0) {
      rem = std::size_t(t.grids[g].h / merge) * std::size_t(t.grids[g].w / merge);
      if (rem == 0) ++g;
    }
  };
  for (std::size_t r = 0, v = 0; r < t.ids.size(); ++r) {
    if (v < t.vision.size() && t.vision[v] == int(r)) {
      advance_span();
      if (g >= t.grids.size()) throw std::runtime_error("text encoder: vision tokens exceed grid spans");
      const bool span_vid = t.span_is_video.empty() ? default_is_video : (t.span_is_video[g] != 0);
      const bool use_mask = !vision_keep.empty() && (!keep_video_only || span_vid);
      bool keep = true;
      if (use_mask) {
        if (k >= vision_keep.size())
          throw std::runtime_error("text encoder: vision_keep size " + std::to_string(vision_keep.size()) +
                                   " smaller than video vision tokens");
        keep = (vision_keep[k++] != 0);
      }
      on_vision(r, keep, span_vid);
      ++v;
      if (--rem == 0) ++g;
    } else {
      on_text(r);
    }
  }
  if (!vision_keep.empty() && k != vision_keep.size())
    throw std::runtime_error("text encoder: vision_keep size " + std::to_string(vision_keep.size()) +
                             " != vision tokens " + std::to_string(k));
}

void append_rows(Stack& s, const Tokens& t, std::span<const Picture> static_pics, std::span<const Picture> video_pics,
                 bool default_is_video, bool keep_video_only, const Embeddings& embeddings,
                 std::span<const std::uint8_t> vision_keep, const Config& cfg) {
  const int base = s.rows;
  const auto table = rope(t, cfg);
  const std::size_t pairs = std::size_t(cfg.head_dim / 2);
  int kept = 0;
  walk_tokens(
      t, vision_keep, default_is_video, keep_video_only,
      [&](std::size_t r, bool keep, bool) {
        if (!keep) { s.vision.push_back(-1); return; }
        s.vision.push_back(base + kept++);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      },
      [&](std::size_t r) {
        s.text.push_back(base + kept++);
        embeddings.append(t.ids[r], s.embeds);
        s.rope.insert(s.rope.end(), table.begin() + r * pairs, table.begin() + (r + 1) * pairs);
      });
  std::size_t stat_idx = 0, vid_idx = 0;
  for (std::size_t g = 0; g < t.grids.size(); ++g) {
    const bool span_vid = t.span_is_video.empty() ? default_is_video : (t.span_is_video[g] != 0);
    if (!span_vid) {
      if (stat_idx >= static_pics.size()) throw std::runtime_error("text encoder: missing static picture for vision span");
      s.spans.push_back({static_pics[stat_idx], static_pics[stat_idx], t.grids[g]});
      ++stat_idx;
    } else {
      if (video_pics.empty()) throw std::runtime_error("text encoder: missing guide frames for video vision span");
      s.spans.push_back({video_pics[std::min(2 * vid_idx, video_pics.size() - 1)],
                         video_pics[std::min(2 * vid_idx + 1, video_pics.size() - 1)], t.grids[g]});
      ++vid_idx;
    }
  }
  s.rows += kept;
}

std::vector<std::uint8_t> filter_tags(const Tokens& t, std::span<const std::uint8_t> vision_keep,
                                      bool default_is_video, bool keep_video_only) {
  if (vision_keep.empty()) return t.tags;
  std::vector<std::uint8_t> out;
  out.reserve(t.tags.size());
  walk_tokens(
      t, vision_keep, default_is_video, keep_video_only,
      [&](std::size_t r, bool keep, bool) { if (keep) out.push_back(t.tags[r]); },
      [&](std::size_t r) { out.push_back(t.tags[r]); });
  return out;
}

void kept_vision_meta(const Tokens& t, std::span<const std::uint8_t> vision_keep, bool default_is_video,
                      bool keep_video_only, int offset, std::vector<std::int32_t>& vision_rows_out,
                      int* after_last_vision_end = nullptr, int* non_video_kept = nullptr) {
  int kept = 0, last_ve = -1, non_vid = 0;
  walk_tokens(
      t, vision_keep, default_is_video, keep_video_only,
      [&](std::size_t, bool keep, bool span_vid) {
        if (keep) {
          vision_rows_out.push_back(offset + kept++);
          if (!span_vid) ++non_vid;
        }
      },
      [&](std::size_t r) { if (t.ids[r] == vision_end) last_ve = kept; ++kept; });
  if (after_last_vision_end) *after_last_vision_end = last_ve + 1;
  if (non_video_kept) *non_video_kept = non_vid;
}

std::vector<std::uint8_t> build_prefix_vkeep(std::span<const Picture> sheets, const Tokens& head) {
  if (std::none_of(sheets.begin(), sheets.end(), [](const Picture& p) { return !p.vision_keep.empty(); })) return {};
  std::vector<std::uint8_t> out;
  out.reserve(head.vision.size());
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    const std::size_t count = std::size_t(head.grids[i].h / merge) * (head.grids[i].w / merge);
    if (sheets[i].vision_keep.empty()) {
      out.insert(out.end(), count, 1);
    } else {
      if (sheets[i].vision_keep.size() != count) throw std::runtime_error("text encoder: sheet vision_keep size mismatch");
      out.insert(out.end(), sheets[i].vision_keep.begin(), sheets[i].vision_keep.end());
    }
  }
  return out;
}

template <class T>
T* upload(const std::vector<T>& v, void* at, cudaStream_t stream) {
  if (!v.empty()) CUDA_CHECK(cudaMemcpyAsync(at, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return static_cast<T*>(at);
}

std::size_t index_bytes(const Stack& s) {
  Bump b = Bump::measure();
  b.alloc<std::int32_t>(s.segments.size());
  b.alloc<std::int32_t>(s.text.size());
  b.alloc<std::int32_t>(s.vision.size());
  return b.bytes();
}

std::size_t measure_lm_work(WeightPrecision precision, int rows, int attn_chunk, int mlp_chunk_rows,
                            const Config& cfg = qwen3_vl_32b()) {
  const bool w4 = precision == WeightPrecision::int4;
  const int qkv_stride = cfg.qkv_rows();
  const int q_dim = cfg.q_heads * cfg.head_dim;
  Bump ba = Bump::measure();
  ba.alloc<__nv_bfloat16>(std::size_t(rows) * qkv_stride);
  ba.alloc<__nv_bfloat16>(std::size_t(rows) * q_dim);
  ba.alloc<__nv_bfloat16>(std::size_t(attn_chunk) * cfg.hidden);
  ba.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::plain, attn_chunk, q_dim));
  if (w4) ba.alloc<std::int8_t>(std::size_t(qkv_stride) * cfg.hidden);

  Bump bg = Bump::measure();
  bg.alloc<__nv_bfloat16>(std::size_t(mlp_chunk_rows) * cfg.ffn);
  if (w4) bg.alloc<std::int8_t>(std::size_t(2) * cfg.ffn * cfg.hidden);
  bg.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::plain, mlp_chunk_rows, cfg.hidden));

  Bump bd = Bump::measure();
  bd.alloc<__nv_bfloat16>(std::size_t(mlp_chunk_rows) * cfg.ffn);
  if (w4) bd.alloc<std::int8_t>(std::size_t(cfg.hidden) * cfg.ffn);
  bd.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::swiglu, mlp_chunk_rows, cfg.ffn));

  const std::size_t out_bf16 = std::size_t(rows) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16);
  return std::max({ba.bytes(), bg.bytes(), bd.bytes(), out_bf16});
}

struct Layout {
  enum Id {
    ring, prefix_kv, vision_scratch, merged, ds0, ds1, ds2, embeds, h, lm_work, attn_l24, attn_l40, rope, indices, count
  };
  std::vector<Slot> slots = std::vector<Slot>(count);
  Placement placed;
};

Layout lay_out(const Host& host, const Stack& s, int cached_rows, const PassPlan& plan) {
  const Config& cfg = host.config;
  const std::size_t rbytes = std::size_t(cfg.hidden) * sizeof(__nv_bfloat16);
  Layout l;
  const int vrows = int(s.vision.size());
  const auto all = [](std::size_t b) { return Slot{b, 0, 2}; };
  const auto lm = [](std::size_t b) { return Slot{b, 2, 2}; };
  const int kv_layers = plan.is_single_kv_slot ? 1 : cfg.layers;

  l.slots[Layout::ring] = all(std::size_t(plan.ring_slots) * host.pieces.slot_bytes);
  l.slots[Layout::prefix_kv] = all(std::size_t(kv_layers) * 2 * cfg.kv_heads * cached_rows * cfg.head_dim * 2);
  l.slots[Layout::vision_scratch] = Slot{vision_bytes_budgeted(s.spans, plan.max_vision_patches), 0, 0};
  l.slots[Layout::merged] = Slot{std::size_t(vrows) * rbytes, 0, 1};
  l.slots[Layout::ds0] = all(std::size_t(vrows) * rbytes);
  l.slots[Layout::ds1] = Slot{std::size_t(vrows) * rbytes, 0, plan.offload_ds12 ? 0 : 2};
  l.slots[Layout::ds2] = Slot{std::size_t(vrows) * rbytes, 0, plan.offload_ds12 ? 0 : 2};
  l.slots[Layout::embeds] = Slot{s.embeds.size() * sizeof(__nv_bfloat16), 1, 1};
  l.slots[Layout::h] = Slot{std::size_t(s.rows) * cfg.hidden * sizeof(float), 1, 2};
  l.slots[Layout::lm_work] = lm(measure_lm_work(host.precision, s.rows, plan.attn_chunk, plan.mlp_chunk_rows, cfg));
  const std::size_t attn_bytes = s.capture_saliency ? std::size_t(cached_rows + s.capture_clip_rows) * sizeof(float) : 0;
  l.slots[Layout::attn_l24] = lm(attn_bytes);
  l.slots[Layout::attn_l40] = lm(attn_bytes);
  l.slots[Layout::rope] = lm(s.rope.size() * sizeof(float2));
  l.slots[Layout::indices] = all(index_bytes(s));
  l.placed = arena::pack_slots(l.slots);
  return l;
}

struct PassOut {
  std::vector<__nv_bfloat16> states;
  std::vector<float> attn_l24, attn_l40;
};

template <class RunLayerFn>
void stream_layers_pageable(const Encoder& e, std::byte* ring_device, cudaStream_t compute, RunLayerFn&& run_layer_fn) {
  const std::size_t slot_bytes = e.host.pieces.slot_bytes;
  if (!e.bounce_stage || e.bounce_stage->size() < 2 * slot_bytes) e.bounce_stage = try_pin(2 * slot_bytes);
  std::byte* bounce[2] = {e.bounce_stage->data(), e.bounce_stage->data() + slot_bytes};
  std::byte* dev[2] = {ring_device, ring_device + slot_bytes};

  int cuda_dev = 0;
  CUDA_CHECK(cudaGetDevice(&cuda_dev));
  struct CudaState {
    cudaStream_t copy = nullptr;
    cudaEvent_t start = nullptr, copied[2]{}, freed[2]{};
    ~CudaState() {
      gpu::drain_teardown(copy);
      if (start) cudaEventDestroy(start);
      for (int i = 0; i < 2; ++i) {
        if (copied[i]) cudaEventDestroy(copied[i]);
        if (freed[i]) cudaEventDestroy(freed[i]);
      }
      if (copy) cudaStreamDestroy(copy);
    }
  } cu;
  CUDA_CHECK(cudaStreamCreateWithFlags(&cu.copy, cudaStreamNonBlocking));
  CUDA_CHECK(cudaEventCreateWithFlags(&cu.start, cudaEventDisableTiming));
  for (int i = 0; i < 2; ++i) {
    CUDA_CHECK(cudaEventCreateWithFlags(&cu.copied[i], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&cu.freed[i], cudaEventDisableTiming));
  }
  CUDA_CHECK(cudaEventRecord(cu.start, compute));
  CUDA_CHECK(cudaStreamWaitEvent(cu.copy, cu.start));

  std::mutex mu;
  std::condition_variable cv;
  int enqueued = 0, released = 0;
  bool stop = false;
  std::exception_ptr err;

  std::jthread uploader([&] {
    try {
      CUDA_CHECK(cudaSetDevice(cuda_dev));
      for (int layer = 0; layer < e.host.config.layers; ++layer) {
        const int s = layer & 1;
        if (layer >= 2) {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return released > layer - 2 || stop; });
          if (stop) return;
          lk.unlock();
          CUDA_CHECK(cudaEventSynchronize(cu.copied[s]));
          CUDA_CHECK(cudaStreamWaitEvent(cu.copy, cu.freed[s]));
        }
        std::size_t piece_end = 0;
        struct Chunk { std::byte* dst; const std::byte* src; std::size_t len; };
        std::vector<Chunk> chunks;
        constexpr std::size_t k_slice = std::size_t(16) << 20;
        for (const Copy& c : e.host.pieces.copies[e.host.vision_piece_count + layer]) {
          piece_end = std::max(piece_end, c.offset + c.bytes);
          for (std::size_t off = 0; off < c.bytes; off += k_slice)
            chunks.push_back({bounce[s] + c.offset + off, c.host + off, std::min(k_slice, c.bytes - off)});
        }
        std::atomic<std::size_t> next_c{0};
        auto copy_loop = [&] {
          for (std::size_t idx; (idx = next_c.fetch_add(1, std::memory_order_relaxed)) < chunks.size();)
            std::memcpy(chunks[idx].dst, chunks[idx].src, chunks[idx].len);
        };
        if (chunks.size() >= 4) {
          std::jthread h1(copy_loop), h2(copy_loop), h3(copy_loop);
          copy_loop();
        } else {
          copy_loop();
        }
        if (piece_end > 0) CUDA_CHECK(cudaMemcpyAsync(dev[s], bounce[s], piece_end, cudaMemcpyHostToDevice, cu.copy));
        CUDA_CHECK(cudaEventRecord(cu.copied[s], cu.copy));
        { std::lock_guard<std::mutex> lk(mu); enqueued = layer + 1; }
        cv.notify_all();
      }
    } catch (...) {
      { std::lock_guard<std::mutex> lk(mu); err = std::current_exception(); stop = true; }
      cv.notify_all();
    }
  });

  struct StopGuard {
    std::mutex& mu; std::condition_variable& cv; bool& stop;
    ~StopGuard() { { std::lock_guard<std::mutex> lk(mu); stop = true; } cv.notify_all(); }
  } guard{mu, cv, stop};

  for (int layer = 0; layer < e.host.config.layers; ++layer) {
    const int s = layer & 1;
    {
      std::unique_lock<std::mutex> lk(mu);
      cv.wait(lk, [&] { return enqueued > layer || err != nullptr; });
      if (err) std::rethrow_exception(err);
    }
    CUDA_CHECK(cudaStreamWaitEvent(compute, cu.copied[s]));
    run_layer_fn(layer, dev[s]);
    CUDA_CHECK(cudaEventRecord(cu.freed[s], compute));
    { std::lock_guard<std::mutex> lk(mu); released = layer + 1; }
    cv.notify_all();
  }
  uploader.join();
  if (err) std::rethrow_exception(err);
}

std::uint64_t sheet_pixel_digest(std::span<const Picture> sheets) {
  std::uint64_t h = 14695981039346656037ull;
  auto mix_bytes = [&](const void* ptr, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(ptr);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  };
  const std::size_t count = sheets.size();
  mix_bytes(&count, sizeof(count));
  for (const Picture& pic : sheets) {
    const int dims[2] = {pic.h, pic.w};
    mix_bytes(dims, sizeof(dims));
    if (pic.rgb && pic.h > 0 && pic.w > 0) mix_bytes(pic.rgb, std::size_t(pic.h) * pic.w * 3);
  }
  return h;
}

std::vector<std::pair<int, int>> extract_grids(const Tokens& t) {
  std::vector<std::pair<int, int>> out;
  out.reserve(t.grids.size());
  for (const Grid& g : t.grids) out.emplace_back(g.h, g.w);
  return out;
}

void run_lm_layers(const Encoder& e, Arena& arena, const Layout& l, const Stack& s, int cached_rows,
                   const PassPlan& plan, const VisionOut& vout, const std::int32_t* segments,
                   const std::int32_t* vision, const AttnCapture* cap,
                   const std::vector<__nv_bfloat16>& ds1_host, const std::vector<__nv_bfloat16>& ds2_host,
                   std::unique_ptr<Ring>& pinned_ring, int lm_piece_offset, cudaStream_t stream) {
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  const auto bf = [&](int id) { return reinterpret_cast<__nv_bfloat16*>(at(id)); };
  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  auto* const kv_ptr = bf(Layout::prefix_kv);
  const bool w4 = e.host.precision == WeightPrecision::int4;
  const std::size_t lm_bytes = l.slots[Layout::lm_work].bytes;
  std::byte* const lm_base = at(Layout::lm_work);

  const Config& cfg = e.host.config;
  const int qkv_stride = cfg.qkv_rows();
  const int q_dim = cfg.q_heads * cfg.head_dim;
  Bump ba = Bump::over(lm_base, lm_bytes);
  Scratch attn_s{};
  attn_s.h = h_ptr;
  attn_s.prefix_kv = kv_ptr;
  attn_s.capture = cap;
  attn_s.qkv = ba.alloc<__nv_bfloat16>(std::size_t(s.rows) * qkv_stride);
  attn_s.attn = ba.alloc<__nv_bfloat16>(std::size_t(s.rows) * q_dim);
  attn_s.normed = ba.alloc<__nv_bfloat16>(std::size_t(plan.attn_chunk) * cfg.hidden);
  attn_s.out = attn_s.normed;
  attn_s.coded = ba.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::plain, plan.attn_chunk, q_dim));
  attn_s.w_unpack = w4 ? ba.alloc<std::int8_t>(std::size_t(qkv_stride) * cfg.hidden) : nullptr;

  Bump bg = Bump::over(lm_base, lm_bytes);
  Scratch gate_s{};
  gate_s.h = h_ptr;
  gate_s.gate_up = bg.alloc<__nv_bfloat16>(std::size_t(plan.mlp_chunk_rows) * cfg.ffn);
  gate_s.normed = gate_s.gate_up;
  gate_s.w_unpack = w4 ? bg.alloc<std::int8_t>(std::size_t(2) * cfg.ffn * cfg.hidden) : nullptr;
  gate_s.coded = bg.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::plain, plan.mlp_chunk_rows, cfg.hidden));

  Bump bd = Bump::over(lm_base, lm_bytes);
  Scratch down_s{};
  down_s.h = h_ptr;
  down_s.gate_up = bd.alloc<__nv_bfloat16>(std::size_t(plan.mlp_chunk_rows) * cfg.ffn);
  down_s.out = down_s.gate_up;
  down_s.w_unpack = w4 ? bd.alloc<std::int8_t>(std::size_t(cfg.hidden) * cfg.ffn) : nullptr;
  down_s.coded = bd.alloc<std::byte>(linear::coded_bytes(linear::Format::int8, linear::Input::swiglu, plan.mlp_chunk_rows, cfg.ffn));

  const Rows rows{.rows = s.rows, .prefix_rows = s.prefix_rows, .cached_rows = cached_rows, .segments = segments,
                  .clips = int(s.segments.size()) - 1, .rope = upload(s.rope, at(Layout::rope), stream), .config = cfg};

  const auto exec_layer = [&](int layer, const std::byte* slot) {
    if (w4)
      run_layer_w4_budgeted(layer, layer_w4_at(slot, cfg), rows, attn_s, gate_s, down_s, plan.attn_chunk, plan.mlp_chunk_rows,
                            plan.is_single_kv_slot, stream);
    else
      run_layer_budgeted(layer, layer_at(slot, cfg), rows, attn_s, gate_s, down_s, plan.attn_chunk, plan.mlp_chunk_rows,
                         plan.is_single_kv_slot, stream);
    if (layer < 3 && !s.vision.empty()) {
      __nv_bfloat16* ds_ptr = vout.deepstack[layer];
      if (plan.offload_ds12 && layer > 0) {
        const auto& src = (layer == 1) ? ds1_host : ds2_host;
        CUDA_CHECK(cudaMemcpyAsync(vout.deepstack[0], src.data(), src.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        ds_ptr = vout.deepstack[0];
      }
      scatter(Scatter::add, h_ptr, ds_ptr, vision, int(s.vision.size()), stream, cfg.hidden);
    }
  };

  if (pinned_ring) {
    for (int layer = 0; layer < cfg.layers; ++layer) {
      const std::byte* slot = pinned_ring->acquire(lm_piece_offset + layer);
      exec_layer(layer, slot);
      pinned_ring->release(lm_piece_offset + layer);
    }
    pinned_ring.reset();
  } else {
    stream_layers_pageable(e, at(Layout::ring), stream, exec_layer);
  }
}

PassOut readback_pass_outputs(const Encoder& e, Arena& arena, const Layout& l, const Stack& s, int cached_rows,
                              const AttnCapture& cap, std::vector<__nv_bfloat16>& prefix_kv, bool need_kv,
                              cudaStream_t stream) {
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  auto* const kv_ptr = reinterpret_cast<__nv_bfloat16*>(at(Layout::prefix_kv));
  auto* const final_out = reinterpret_cast<__nv_bfloat16*>(at(Layout::lm_work));
  const Config& cfg = e.host.config;
  to_bf16(h_ptr, final_out, std::size_t(s.rows) * cfg.hidden, stream);

  const std::size_t states_bytes = std::size_t(s.rows) * cfg.hidden * sizeof(__nv_bfloat16);
  const std::size_t kv_bytes = (s.prefix_rows > 0 && need_kv) ? l.slots[Layout::prefix_kv].bytes : 0;
  const std::size_t need_d2h = states_bytes + kv_bytes;
  if (!e.d2h_stage || e.d2h_stage->size() < need_d2h) {
    constexpr std::size_t k_pin_headroom_bytes = std::size_t(512) << 20;
    const std::size_t avail_bytes = os::host_mem_available_bytes();
    const char* fallback_reason = nullptr;
    if (avail_bytes > 0 && need_d2h + k_pin_headroom_bytes > avail_bytes) {
      e.d2h_stage.reset();
      fallback_reason = "low_host_ram";
    } else {
      try {
        e.d2h_stage = std::make_unique<Pinned>(need_d2h);
      } catch (const std::exception&) {
        e.d2h_stage.reset();
        fallback_reason = "pinned_alloc_failed";
      }
    }
    if (fallback_reason && !e.logged_d2h_fallback) {
      e.logged_d2h_fallback = true;
      perf::state().note("text_d2h_pageable", fallback_reason);
      log("[tela:perf]", std::string("event=text_d2h_fallback reason=") + fallback_reason + " impact=pageable_d2h");
    }
  }

  PassOut out;
  out.states.resize(std::size_t(s.rows) * cfg.hidden);
  if (kv_bytes > 0) prefix_kv.resize(kv_bytes / sizeof(__nv_bfloat16));
  if (s.capture_saliency) {
    const std::size_t n = std::size_t(cached_rows) + s.capture_clip_rows;
    out.attn_l24.resize(n);
    out.attn_l40.resize(n);
    CUDA_CHECK(cudaMemcpyAsync(out.attn_l24.data(), cap.l24, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out.attn_l40.data(), cap.l40, n * sizeof(float), cudaMemcpyDeviceToHost, stream));
  }

  if (e.d2h_stage && e.d2h_stage->size() >= need_d2h) {
    std::byte *d2h_states = e.d2h_stage->data(), *d2h_kv = d2h_states + states_bytes;
    CUDA_CHECK(cudaMemcpyAsync(d2h_states, final_out, states_bytes, cudaMemcpyDeviceToHost, stream));
    if (kv_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(d2h_kv, kv_ptr, kv_bytes, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    std::memcpy(out.states.data(), d2h_states, states_bytes);
    if (kv_bytes > 0) std::memcpy(prefix_kv.data(), d2h_kv, kv_bytes);
  } else {
    CUDA_CHECK(cudaMemcpyAsync(out.states.data(), final_out, states_bytes, cudaMemcpyDeviceToHost, stream));
    if (kv_bytes > 0) CUDA_CHECK(cudaMemcpyAsync(prefix_kv.data(), kv_ptr, kv_bytes, cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
  }
  return out;
}

PassOut run_pass(const Encoder& e, Arena& arena, const Stack& s, int cached_rows,
                 std::vector<__nv_bfloat16>& prefix_kv, bool need_kv, cudaStream_t stream) {
  int total_patches = 0;
  for (const Span& sp : s.spans) total_patches += sp.grid.h * sp.grid.w;
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const PassPlan plan = make_pass_plan(e.host.precision, s.rows, int(s.vision.size()), total_patches, s.prefix_rows,
                                       need_kv, effective_budget_bytes(e.vram_budget), total_vram);

  const Layout l = lay_out(e.host, s, cached_rows, plan);
  if (arena.capacity() < l.placed.peak) arena.resize(l.placed.peak);
  const auto at = [&](int id) { return arena.at(l.placed.offsets[id]); };
  const auto bf = [&](int id) { return reinterpret_cast<__nv_bfloat16*>(at(id)); };

  Bump idx = Bump::over(at(Layout::indices), l.slots[Layout::indices].bytes);
  const auto* segments = upload(s.segments, idx.alloc<std::int32_t>(s.segments.size()), stream);
  const auto* text = upload(s.text, idx.alloc<std::int32_t>(s.text.size()), stream);
  const auto* vision = upload(s.vision, idx.alloc<std::int32_t>(s.vision.size()), stream);
  if (s.prefix_rows == 0 && cached_rows > 0) upload(prefix_kv, at(Layout::prefix_kv), stream);

  const VisionOut vout{bf(Layout::merged), {bf(Layout::ds0), bf(Layout::ds1), bf(Layout::ds2)}};
  std::unique_ptr<Ring> pinned_ring;
  std::unique_ptr<Pieces> lm_only_pieces;
  int lm_piece_offset = e.host.vision_piece_count;
  if (s.spans.empty()) {
    if (e.host.is_pinned()) {
      lm_only_pieces = std::make_unique<Pieces>(
          Pieces{{e.host.pieces.copies.begin() + e.host.vision_piece_count, e.host.pieces.copies.end()},
                 e.host.pieces.slot_bytes});
      pinned_ring = std::make_unique<Ring>(*lm_only_pieces, plan.ring_slots, at(Layout::ring), stream);
      pinned_ring->prefetch();
      lm_piece_offset = 0;
    }
  } else if (e.host.is_pinned()) {
    pinned_ring = std::make_unique<Ring>(e.host.pieces, plan.ring_slots, at(Layout::ring), stream);
    pinned_ring->prefetch();
    run_vision_pieces(*pinned_ring, e.host.vision_piece_count, s.spans, at(Layout::vision_scratch), vout,
                      plan.max_vision_patches, stream, e.host.config);
  } else {
    Pieces v_only{{e.host.pieces.copies.begin(), e.host.pieces.copies.begin() + e.host.vision_piece_count},
                  e.host.pieces.slot_bytes};
    Ring v_ring(v_only, plan.ring_slots, at(Layout::ring), stream);
    v_ring.prefetch();
    run_vision_pieces(v_ring, e.host.vision_piece_count, s.spans, at(Layout::vision_scratch), vout,
                      plan.max_vision_patches, stream, e.host.config);
  }

  std::vector<__nv_bfloat16> ds1_host, ds2_host;
  if (plan.offload_ds12 && !s.vision.empty()) {
    const std::size_t elems = std::size_t(s.vision.size()) * e.host.config.hidden;
    ds1_host.resize(elems);
    ds2_host.resize(elems);
    CUDA_CHECK(cudaMemcpyAsync(ds1_host.data(), vout.deepstack[1], elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(ds2_host.data(), vout.deepstack[2], elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
  }

  AttnCapture cap;
  if (s.capture_saliency) {
    const std::size_t attn_bytes = l.slots[Layout::attn_l24].bytes;
    cap = {s.capture_prompt_begin, s.capture_clip_rows, reinterpret_cast<float*>(at(Layout::attn_l24)),
           reinterpret_cast<float*>(at(Layout::attn_l40))};
    CUDA_CHECK(cudaMemsetAsync(cap.l24, 0, attn_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(cap.l40, 0, attn_bytes, stream));
  }

  auto* const h_ptr = reinterpret_cast<float*>(at(Layout::h));
  scatter(Scatter::copy, h_ptr, upload(s.embeds, at(Layout::embeds), stream), text, int(s.text.size()), stream, e.host.config.hidden);
  if (!s.vision.empty()) scatter(Scatter::copy, h_ptr, vout.merged, vision, int(s.vision.size()), stream, e.host.config.hidden);

  run_lm_layers(e, arena, l, s, cached_rows, plan, vout, segments, vision, s.capture_saliency ? &cap : nullptr,
                ds1_host, ds2_host, pinned_ring, lm_piece_offset, stream);
  return readback_pass_outputs(e, arena, l, s, cached_rows, cap, prefix_kv, need_kv, stream);
}

std::size_t clips_per_pass(const Encoder& e, int prefix_rows, int clip_rows, std::size_t clips, bool save_prefix) {
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const std::size_t budget = effective_budget_bytes(e.vram_budget);
  const std::size_t avail = budget > 0 ? std::min(free_vram, budget) : free_vram;
  const Config& cfg = e.host.config;
  const std::size_t rbytes = std::size_t(cfg.hidden) * sizeof(__nv_bfloat16);
  const PassPlan p =
      make_pass_plan(e.host.precision, prefix_rows + clip_rows, prefix_rows + clip_rows, 0, prefix_rows,
                     save_prefix || clips > 1, budget, total_vram, cfg);
  const std::size_t kv_layers = p.is_single_kv_slot ? 1 : cfg.layers;
  const std::size_t unpack = e.host.precision == WeightPrecision::int4 ? std::size_t(2) * cfg.ffn * cfg.hidden : 0;
  const std::size_t fixed = std::size_t(p.ring_slots) * e.host.pieces.slot_bytes +
                            kv_layers * 2 * cfg.kv_heads * prefix_rows * cfg.head_dim * 2 +
                            std::size_t(p.mlp_chunk_rows) * (cfg.ffn * 2 + cfg.hidden * 2 + cfg.hidden) + unpack + (std::size_t(256) << 20);
  const std::size_t per_row =
      std::size_t(cfg.hidden) * sizeof(float) + std::size_t(cfg.qkv_rows() + cfg.q_heads * cfg.head_dim) * 2 + 3 * rbytes;
  if (avail <= fixed) return 1;
  return std::clamp<std::size_t>((avail - fixed) / per_row / std::max(clip_rows, 1), 1, clips);
}

}

WeightPrecision default_precision() {
  const std::string env = parse::ascii_lower(parse::env_var_any("TELA_TEXT_QUANT", "H3_TEXT_QUANT"));
  if (env == "int4" || env == "w4" || env == "w4a16") return WeightPrecision::int4;
  return WeightPrecision::int8;
}

void Close::operator()(Encoder* encoder) const { delete encoder; }

std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer,
                                     WeightPrecision precision) {
  return std::unique_ptr<Encoder, Close>(new Encoder(checkpoint, tokenizer, precision));
}

std::unique_ptr<Encoder, Close> open(const std::filesystem::path& checkpoint, const std::filesystem::path& tokenizer) {
  return open(checkpoint, tokenizer, default_precision());
}

const Config& model_config(const Encoder& encoder) { return encoder.host.config; }
void set_vram_budget(Encoder& encoder, std::size_t bytes) { encoder.vram_budget = bytes; }
void release_scratch(Encoder& encoder) { encoder.arena.release(); }

std::size_t estimate_vram_bytes(WeightPrecision precision, int rows, int vision_rows, int cached_rows,
                                std::size_t vram_budget, bool save_prefix) {
  std::size_t free_vram = 0, total_vram = 0;
  if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) total_vram = std::size_t(24) << 30;
  const int patches = std::max(vision_rows, 0) * (merge * merge);
  const PassPlan p =
      make_pass_plan(precision, rows, vision_rows, patches, cached_rows, save_prefix, effective_budget_bytes(vram_budget), total_vram);
  const std::size_t slot_bytes = precision == WeightPrecision::int4 ? k_w4_layer_slot_bytes : k_i8_layer_slot_bytes;
  const std::size_t ring_bytes = std::size_t(p.ring_slots) * slot_bytes;
  const std::size_t kv_bytes = std::size_t(p.is_single_kv_slot ? 1 : layers) * 2 * kv_heads * cached_rows * head_dim * 2;
  const std::size_t ds_one = std::size_t(std::max(vision_rows, 0)) * row_bytes;
  const int work_patches = (p.max_vision_patches > 0) ? std::min(patches, p.max_vision_patches) : patches;
  const std::size_t vision_scratch =
      std::size_t(patches) * vision_hidden * sizeof(float) +
      std::size_t(work_patches) * (std::size_t(vision_ffn + 1280) * 4 + std::size_t(4 * vision_hidden) * 2 + 288) +
      (std::size_t(100) << 20);
  const std::size_t phase0 = ring_bytes + kv_bytes + 4 * ds_one + vision_scratch;
  const std::size_t lm_ds = p.offload_ds12 ? ds_one : 3 * ds_one;
  const std::size_t h_bytes = std::size_t(std::max(rows, 1)) * hidden * sizeof(float);
  const std::size_t lm_work = measure_lm_work(precision, std::max(rows, 1), p.attn_chunk, p.mlp_chunk_rows);
  const std::size_t phase2 = ring_bytes + kv_bytes + lm_ds + h_bytes + lm_work + std::size_t(rows) * 512;
  return std::max(phase0, phase2);
}

Batch encode(Encoder& e, std::span<const Picture> sheets, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  if (clips.empty()) throw std::invalid_argument("text_encoder::encode: clips must not be empty");

  const Tokens head = sheets.empty() ? Tokens{} : present(e.tokenizer, sheets, picture_label);
  const std::vector<std::uint8_t> prefix_vkeep = sheets.empty() ? std::vector<std::uint8_t>{} : build_prefix_vkeep(sheets, head);
  const std::vector<std::uint8_t> prefix_tags = filter_tags(head, prefix_vkeep, false, false);
  std::vector<std::int32_t> prefix_vrows;
  kept_vision_meta(head, prefix_vkeep, false, false, 0, prefix_vrows);

  const std::vector<std::pair<int, int>> head_grids = extract_grids(head);
  const std::uint64_t head_digest = sheets.empty() ? 0ull : sheet_pixel_digest(sheets);

  Batch out;
  const bool is_cached = sheets.empty() ||
                         (cached && !cached->kv.empty() && cached->ids == head.ids &&
                          cached->vision_keep == prefix_vkeep && cached->grids == head_grids &&
                          cached->pixel_digest == head_digest);
  if (!sheets.empty() && is_cached) out.prefix = std::move(*cached);
  out.prefix.rows = int(prefix_tags.size());
  out.prefix.ids = head.ids;
  out.prefix.tags = prefix_tags;
  out.prefix.position = head.next;
  out.prefix.vision_keep = prefix_vkeep;
  out.prefix.grids = head_grids;
  out.prefix.pixel_digest = head_digest;

  std::vector<Tokens> tokens;
  std::vector<std::vector<std::uint8_t>> clip_tags;
  tokens.reserve(clips.size());
  clip_tags.reserve(clips.size());
  int widest = 0;
  bool any_capture = false;
  const int kf_start_index = int(sheets.size()) + 1;
  for (const Clip& c : clips) {
    tokens.push_back(present(e.tokenizer, c, int(head.ids.size()), head.next, kf_start_index, picture_label));
    clip_tags.push_back(filter_tags(tokens.back(), c.vision_keep, true, true));
    widest = std::max(widest, int(clip_tags.back().size()));
    any_capture = any_capture || c.capture_saliency;
  }
  const Config& cfg = e.host.config;
  const TensorView& embed_view = e.file.at("model.embed_tokens.weight");
  constexpr std::string_view scale_key = "model.embed_tokens.weight_scale";
  constexpr std::string_view quant_key = "model.embed_tokens.comfy_quant";
  const bool embed_convrot = e.file.has(quant_key) && is_convrot256_descriptor(e.file.at(quant_key));
  const Embeddings table(embed_view,
                         embed_view.dtype == Dtype::i8 && e.file.has(scale_key) ? &e.file.at(scale_key) : nullptr,
                         cfg.hidden, embed_convrot);
  const std::size_t step = any_capture ? 1 : clips_per_pass(e, out.prefix.rows, widest, clips.size(), save_prefix);

  for (std::size_t first = 0; first < clips.size(); first += step) {
    const bool computes_prefix = first == 0 && !is_cached;
    Stack s;
    if (computes_prefix) {
      append_rows(s, head, sheets, {}, false, false, table, prefix_vkeep, cfg);
      s.prefix_rows = s.rows;
    }
    s.segments.push_back(0);
    for (std::size_t c = first; c < std::min(first + step, clips.size()); ++c) {
      append_rows(s, tokens[c], clips[c].keyframes, clips[c].guide, true, true, table, clips[c].vision_keep, cfg);
      s.segments.push_back(s.rows - s.prefix_rows);
    }
    std::vector<std::int32_t> clip_vrows;
    int kf_vkept = 0;
    if (clips[first].capture_saliency) {
      int prompt_begin = 0;
      kept_vision_meta(tokens[first], clips[first].vision_keep, true, true, out.prefix.rows, clip_vrows, &prompt_begin, &kf_vkept);
      s.capture_saliency = true;
      s.capture_prompt_begin = prompt_begin;
      s.capture_clip_rows = int(clip_tags[first].size());
    }
    const bool need_kv = save_prefix || (first + step < clips.size());
    const PassOut pass = run_pass(e, e.arena, s, out.prefix.rows, out.prefix.kv, need_kv, stream);
    if (computes_prefix) out.prefix.states.assign(pass.states.begin(), pass.states.begin() + std::size_t(s.prefix_rows) * cfg.hidden);
    for (std::size_t c = first, k = 0; c < std::min(first + step, clips.size()); ++c, ++k) {
      Prompt p; p.states = out.prefix.states; p.tags = out.prefix.tags;
      const auto begin = pass.states.begin() + std::size_t(s.prefix_rows + s.segments[k]) * cfg.hidden;
      const std::size_t kept_n = clip_tags[c].size();
      p.states.insert(p.states.end(), begin, begin + kept_n * cfg.hidden);
      p.tags.insert(p.tags.end(), clip_tags[c].begin(), clip_tags[c].end());
      if (clips[c].capture_saliency && k == 0) {
        p.attn_l24 = pass.attn_l24;
        p.attn_l40 = pass.attn_l40;
        p.vision_rows = prefix_vrows;
        p.sheet_vision_count = int(prefix_vrows.size()) + kf_vkept;
        p.vision_rows.insert(p.vision_rows.end(), clip_vrows.begin(), clip_vrows.end());
      }
      out.prompts.push_back(std::move(p));
    }
  }
  if (!save_prefix) out.prefix.kv.clear();
  return out;
}

Batch encode(Encoder& e, const Picture& sheet, std::span<const Clip> clips, std::optional<Prefix> cached,
             cudaStream_t stream, bool save_prefix, std::string_view picture_label) {
  return encode(e, std::span(&sheet, 1), clips, std::move(cached), stream, save_prefix, picture_label);
}

Qwen21Encoded encode_qwen21(Encoder& e, std::string_view prompt, std::span<const Picture> refs,
                            cudaStream_t stream, bool keep_vision) {
  const Config& cfg = e.host.config;
  const Qwen21Tokens qt = present_qwen21(e.tokenizer, prompt, refs);

  const TensorView& embed_view = e.file.at("model.embed_tokens.weight");
  constexpr std::string_view scale_key = "model.embed_tokens.weight_scale";
  constexpr std::string_view quant_key = "model.embed_tokens.comfy_quant";
  const bool embed_convrot = e.file.has(quant_key) && is_convrot256_descriptor(e.file.at(quant_key));
  const Embeddings table(embed_view,
                         embed_view.dtype == Dtype::i8 && e.file.has(scale_key) ? &e.file.at(scale_key) : nullptr,
                         cfg.hidden, embed_convrot);

  Stack s;
  s.segments.push_back(0);
  append_rows(s, qt.tokens, refs, {}, false, false, table, {}, cfg);
  s.segments.push_back(s.rows);

  std::vector<__nv_bfloat16> dummy_kv;
  const PassOut pass = run_pass(e, e.arena, s, 0, dummy_kv, false, stream);

  const int total_rows = s.rows;
  std::vector<std::uint8_t> keep(std::size_t(total_rows), 1);
  for (int r = 0; r < qt.system_prefix_len && r < total_rows; ++r) keep[r] = 0;

  std::vector<std::int32_t> full_types(std::size_t(total_rows), 0);
  for (std::size_t i = 0; i < qt.vision_spans.size(); ++i) {
    const auto [start, count] = qt.vision_spans[i];
    for (int r = start; r < start + count && r < total_rows; ++r) {
      full_types[r] = std::int32_t(i + 1);
      if (!keep_vision) keep[r] = 0;
    }
  }

  Qwen21Encoded out;
  out.hidden = cfg.hidden;
  out.token_ids = qt.tokens.ids;
  out.image_slots = qt.image_slots;
  out.system_prefix_len = qt.system_prefix_len;

  int kept_rows = 0;
  for (int r = 0; r < total_rows; ++r)
    if (keep[r]) ++kept_rows;
  out.rows = kept_rows;
  out.states.reserve(std::size_t(kept_rows) * cfg.hidden);
  out.token_types.reserve(std::size_t(kept_rows));
  for (int r = 0; r < total_rows; ++r) {
    if (!keep[r]) continue;
    const auto begin = pass.states.begin() + std::size_t(r) * cfg.hidden;
    out.states.insert(out.states.end(), begin, begin + cfg.hidden);
    out.token_types.push_back(full_types[r]);
  }
  return out;
}

}
