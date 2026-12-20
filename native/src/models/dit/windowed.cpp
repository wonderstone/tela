#include "models/dit/sampler_internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/chunked.h"
#include "kernels/embed/embed.h"
#include "plan/cache.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace h3::model {
namespace {

void copy_video(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count, int hw) {
  if (count <= 0) return;
  const std::size_t f = std::size_t(hw), bytes = std::size_t(count) * f * sizeof(float);
  for (int c = 0; c < latent_channels; ++c)
    std::memcpy(dst + (std::size_t(c) * dst_t + dst_off) * f, src + (std::size_t(c) * src_t + src_off) * f, bytes);
}

void copy_audio(const float* src, int src_t, int src_off, float* dst, int dst_t, int dst_off, int count) {
  if (count <= 0) return;
  for (int lane = 0; lane < audio_in * audio_streams; ++lane)
    std::memcpy(dst + std::size_t(lane) * dst_t + dst_off, src + std::size_t(lane) * src_t + src_off,
                std::size_t(count) * sizeof(float));
}

void accum_video(const float* win, int win_t, int hw, int begin_t, std::span<const float> weights, float* acc, int total_t) {
  const std::size_t f = std::size_t(hw);
  for (int c = 0; c < latent_channels; ++c) {
    const float* sc = win + std::size_t(c) * win_t * f;
    float* dc = acc + std::size_t(c) * total_t * f;
    for (int j = 0; j < win_t; ++j) {
      const float wt = weights[j], *sf = sc + std::size_t(j) * f;
      float* df = dc + std::size_t(begin_t + j) * f;
      for (std::size_t i = 0; i < f; ++i) df[i] += wt * sf[i];
    }
  }
}

void accum_audio(const float* win, int win_t, int begin_t, std::span<const float> weights, float* acc, int total_t) {
  if (win_t <= 0) return;
  for (int lane = 0; lane < audio_in * audio_streams; ++lane) {
    const float* s = win + std::size_t(lane) * win_t;
    float* d = acc + std::size_t(lane) * total_t + begin_t;
    for (int j = 0; j < win_t; ++j) d[j] += weights[j] * s[j];
  }
}

double overlap_rel_l1(const float* a, int a_beg, int a_len, const float* b, int b_beg, int b_len, int hw) {
  const int lo = std::max(a_beg, b_beg), hi = std::min(a_beg + a_len, b_beg + b_len);
  if (hi <= lo) return 0.0;
  const std::size_t f = std::size_t(hw), n = std::size_t(hi - lo) * f;
  double diff = 0.0, mag = 0.0;
  for (int c = 0; c < latent_channels; ++c) {
    const float *ac = a + (std::size_t(c) * a_len + (lo - a_beg)) * f, *bc = b + (std::size_t(c) * b_len + (lo - b_beg)) * f;
    for (std::size_t i = 0; i < n; ++i) {
      diff += std::abs(double(ac[i]) - double(bc[i]));
      mag += 0.5 * (std::abs(double(ac[i])) + std::abs(double(bc[i])));
    }
  }
  return mag > 1e-12 ? diff / mag : 0.0;
}

float blend_f32(float a, float p, float b, float q) {
  const volatile float t0 = a * p, t1 = b * q;
  return float(t0) + float(t1);
}

bool same_layout_plan(const layout::Layout& a, const layout::Layout& b) {
  if (a.rows != b.rows || a.reusable_begin != b.reusable_begin || a.segments.size() != b.segments.size()) return false;
  for (std::size_t i = 0; i < a.segments.size(); ++i) {
    const auto &sa = a.segments[i], &sb = b.segments[i];
    if (sa.begin != sb.begin || sa.end != sb.end || sa.kind != sb.kind ||
        sa.t != sb.t || sa.h != sb.h || sa.w != sb.w || sa.is_sparse != sb.is_sparse) return false;
  }
  return true;
}

std::size_t shared_prefix_len(const std::vector<float>& ref, std::span<const ContextWindow> windows,
                              const std::vector<float>& (*pick)(const ContextWindow&)) {
  std::size_t shared = ref.size();
  for (std::size_t wi = 1; wi < windows.size(); ++wi) {
    const auto& cur = pick(windows[wi]);
    std::size_t k = 0;
    while (k < shared && cur[k] == ref[k]) ++k;
    shared = k;
  }
  return shared;
}

struct StepEvents {
  cudaEvent_t begin = nullptr, end = nullptr;
  StepEvents() { CUDA_CHECK(cudaEventCreate(&begin)); CUDA_CHECK(cudaEventCreate(&end)); }
  ~StepEvents() { if (end) cudaEventDestroy(end); if (begin) cudaEventDestroy(begin); }
  StepEvents(const StepEvents&) = delete;
  StepEvents& operator=(const StepEvents&) = delete;
};

struct RestoreReblock {
  std::unique_ptr<plan::ReblockCache>& slot;
  std::unique_ptr<plan::ReblockCache> saved;
  std::vector<std::unique_ptr<plan::ReblockCache>> per_win;
  cudaStream_t stream = nullptr;
  ~RestoreReblock() {
    gpu::drain_teardown(stream);
    if (slot) slot->sync();
    for (auto& c : per_win) if (c) c->sync();
    per_win.clear();
    slot = std::move(saved);
  }
};

struct WinSlot {
  float *x_v = nullptr, *x_a = nullptr, *clean_a = nullptr, *cond_v = nullptr, *cond_a = nullptr, *den_v = nullptr, *den_a = nullptr;
  cudaEvent_t h2d_ev = nullptr, d2h_ev = nullptr;
  bool h2d_busy = false;
};

struct WinSlots {
  Pinned pinned;
  std::array<WinSlot, 2> s{};
  WinSlots(std::size_t v_f, std::size_t a_f, std::size_t clean_a_f, std::size_t tail_v, std::size_t tail_a, std::size_t den_a_f)
      : pinned(2 * round_up(v_f + a_f + clean_a_f + tail_v + tail_a + v_f + den_a_f, std::size_t(64)) * sizeof(float)) {
    const std::size_t stride = pinned.size() / (2 * sizeof(float));
    for (int i = 0; i < 2; ++i) {
      CUDA_CHECK(cudaEventCreateWithFlags(&s[i].h2d_ev, cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&s[i].d2h_ev, cudaEventDisableTiming));
      float* p = reinterpret_cast<float*>(pinned.data()) + std::size_t(i) * stride;
      s[i].x_v = p; p += v_f; s[i].x_a = p; p += a_f; s[i].clean_a = p; p += clean_a_f;
      s[i].cond_v = p; p += tail_v; s[i].cond_a = p; p += tail_a; s[i].den_v = p; p += v_f; s[i].den_a = p;
    }
  }
  ~WinSlots() {
    for (auto& sl : s) {
      if (sl.h2d_ev) cudaEventDestroy(sl.h2d_ev);
      if (sl.d2h_ev) cudaEventDestroy(sl.d2h_ev);
    }
  }
};

}

Request make_window_request(const Request& base, const ContextWindow& win) {
  Request r;
  r.layout = win.layout; r.text = win.text.empty() ? base.text : win.text;
  r.cond_video = win.cond_video; r.cond_audio = win.cond_audio;
  r.visual_aug = base.visual_aug; r.audio_aug = base.audio_aug;
  r.video_t = win.video_len; r.video_h = base.video_h; r.video_w = base.video_w;
  r.audio_t = win.audio_len; r.audio_scale = base.audio_scale;
  const std::size_t vf = std::size_t(latent_channels) * r.video_t * r.video_h * r.video_w;
  const std::size_t af = std::size_t(audio_in) * audio_streams * r.audio_t;
  r.video.assign(vf, 0.f); r.audio.assign(af, 0.f);
  r.noise_video.assign(vf, 0.f); r.noise_audio.assign(af, 0.f);
  r.clean_video.assign(vf, 0.f); r.clean_audio.assign(af, 0.f);
  const bool audio_forced = !base.mask_audio.empty() && detail::is_all(base.mask_audio, 0.f);
  if (audio_forced) {
    r.mask_audio.assign(af, 0.f);
  } else if (win.pin_audio_t > 0 && win.pin_audio_t < r.audio_t) {
    r.mask_audio.assign(af, 1.f);
    for (int lane = 0; lane < audio_in * audio_streams; ++lane)
      std::fill_n(r.mask_audio.data() + std::size_t(lane) * r.audio_t, win.pin_audio_t, 0.f);
  } else if (!base.mask_audio.empty()) {
    r.mask_audio.assign(af, 1.f);
  }
  if (win.pin_video_t > 0 && win.pin_video_t < r.video_t) {
    const std::size_t hw = std::size_t(r.video_h) * r.video_w;
    r.mask_video.assign(vf, 1.f);
    for (int c = 0; c < latent_channels; ++c)
      std::fill_n(r.mask_video.data() + std::size_t(c) * r.video_t * hw, std::size_t(win.pin_video_t) * hw, 0.f);
  } else if (!base.mask_video.empty()) {
    r.mask_video.assign(vf, 1.f);
  }
  r.sigmas = base.sigmas; r.sampler = base.sampler;
  r.shift_video = base.shift_video; r.shift_audio = base.shift_audio;
  return r;
}

Request make_window_request(const Request& base, std::span<const ContextWindow> windows) {
  if (windows.empty()) throw std::runtime_error("sampler: make_window_request requires at least one window");
  std::size_t best = 0;
  int max_pin_v = 0, max_pin_a = 0;
  for (std::size_t i = 0; i < windows.size(); ++i) {
    if (windows[i].layout.rows > windows[best].layout.rows) best = i;
    max_pin_v = std::max(max_pin_v, windows[i].pin_video_t);
    max_pin_a = std::max(max_pin_a, windows[i].pin_audio_t);
  }
  ContextWindow tmpl = windows[best];
  if (max_pin_v > 0 && tmpl.pin_video_t == 0) tmpl.pin_video_t = std::min(max_pin_v, std::max(0, tmpl.video_len - 1));
  if (max_pin_a > 0 && tmpl.pin_audio_t == 0) tmpl.pin_audio_t = std::min(max_pin_a, std::max(0, tmpl.audio_len - 1));
  return make_window_request(base, tmpl);
}

namespace {

struct WindowContext {
  int steps = 0, win_t = 0, win_audio_t = 0, hw = 0;
  std::size_t win_v_floats = 0, win_a_floats = 0, win_floats = 0;
  std::size_t total_v_floats = 0, total_a_floats = 0;
  std::size_t shared_cond_v = 0, shared_cond_a = 0, tail_cond_v = 0, tail_cond_a = 0;
  bool audio_forced = false, has_per_win_text = false, has_chain = false, need_per_win_tables = false;
  plan::Settings win_attn;
  std::vector<Request> win_reqs;
  std::vector<std::vector<float>> win_curve_t;
  std::vector<std::vector<norm::Range>> win_ranges;
  std::vector<std::vector<__nv_bfloat16>> win_refined_text;
  int active_win_idx = 0;
  double refiner_ms = 0.0;
};

void activate_window(Model& model, std::span<const ContextWindow> windows, WindowContext& ctx, std::size_t wi,
                     cudaStream_t stream) {
  if (!ctx.need_per_win_tables || int(wi) == ctx.active_win_idx) return;
  using detail::upload;
  const Buffers& b = model.buffers;
  const ContextWindow& win = windows[wi];
  if (ctx.has_per_win_text) upload(b.text, ctx.win_refined_text[wi], stream);
  upload(b.positions, win.layout.positions, stream);
  embed::build_rope(b.positions, win.layout.rows, model.weights.inv_freq, b.rope, stream);
  upload(b.curve_t, ctx.win_curve_t[wi], stream);
  embed::sample_curve(model.weights.curve_table, b.curve_t, int(ctx.win_curve_t[wi].size()), b.curve, stream);
  upload(b.ranges, ctx.win_ranges[wi], stream);
  if (!same_layout_plan(win.layout, windows[ctx.active_win_idx].layout))
    plan::begin(ctx.win_attn, win.layout, heads, model.plan, b.plan_state, stream);
  ctx.active_win_idx = int(wi);
}

WindowContext prepare_window_tables(Model& model, const Request& base, std::span<const ContextWindow> windows,
                                    const plan::Settings& attention, RestoreReblock& restore_reblock,
                                    cudaStream_t stream) {
  using detail::upload;
  WindowContext ctx;
  ctx.steps = int(base.sigmas.size()) - 1;
  const ContextWindow& w0 = windows[0];
  ctx.win_t = w0.video_len;
  ctx.win_audio_t = w0.audio_len;
  ctx.hw = base.video_h * base.video_w;
  ctx.win_v_floats = std::size_t(latent_channels) * ctx.win_t * ctx.hw;
  ctx.win_a_floats = std::size_t(audio_in) * audio_streams * ctx.win_audio_t;
  ctx.win_floats = ctx.win_v_floats + ctx.win_a_floats;
  ctx.total_v_floats = base.video.size();
  ctx.total_a_floats = base.audio.size();

  const Buffers& b = model.buffers;
  model.buffers.qkv_stats_valid.fill(false);
  model.buffers.qkv_cfg_branch = 0;
  if (b.latents.video_floats != ctx.win_v_floats || b.latents.floats != ctx.win_floats)
    throw std::runtime_error("sampler: arena was not prepared for this window shape");

  bool is_shared_rope = true;
  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    const ContextWindow& w = windows[wi];
    if (w.video_len != ctx.win_t || w.audio_len != ctx.win_audio_t ||
        w.cond_video.size() != w0.cond_video.size() || w.cond_audio.size() != w0.cond_audio.size())
      throw std::runtime_error("sampler: all context windows must have identical video/audio/cond dimensions");
    if (int(w.video_weights.size()) != ctx.win_t || int(w.audio_weights.size()) != ctx.win_audio_t)
      throw std::runtime_error("sampler: context window weight length mismatch");
    if (!w.text.empty()) ctx.has_per_win_text = true;
    if (w.pin_video_t > 0 || w.pin_audio_t > 0) ctx.has_chain = true;
    if (wi > 0 && (!same_layout_plan(w.layout, w0.layout) || w.layout.positions != w0.layout.positions)) is_shared_rope = false;
  }

  ctx.audio_forced = !base.mask_audio.empty() && detail::is_all(base.mask_audio, 0.f);
  if (ctx.audio_forced && ctx.win_a_floats > 0 && base.clean_audio.size() < ctx.total_a_floats)
    throw std::runtime_error("sampler: render_windowed audio_forced requires populated clean_audio");
  if (ctx.has_chain && base.noise_video.size() < ctx.total_v_floats) {
    log("window_blend", "warning: --window-blend pin requires populated noise_video; falling back to average");
    ctx.has_chain = false;
  }

  ctx.win_attn = attention;
  ctx.win_attn.reuse_blocks = 0;
  ctx.win_attn.reuse_adaptive = false;
  if (ctx.win_attn.step_cache == plan::StepCache::reuse) ctx.win_attn.step_cache = plan::StepCache::off;

  ctx.win_reqs.reserve(windows.size());
  for (const ContextWindow& w : windows) {
    ContextWindow eff = w;
    if (!ctx.has_chain) { eff.pin_video_t = 0; eff.pin_audio_t = 0; }
    ctx.win_reqs.push_back(make_window_request(base, eff));
  }

  ctx.need_per_win_tables = ctx.has_per_win_text || ctx.has_chain || !is_shared_rope;
  if (ctx.need_per_win_tables) {
    ctx.win_curve_t.resize(windows.size());
    ctx.win_ranges.resize(windows.size());
    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      ctx.win_curve_t[wi].assign(std::size_t(ctx.steps) * b.timesteps, 0.f);
      ctx.win_ranges[wi].resize(std::size_t(ctx.steps) * b.range_count);
      for (int step = 0; step < ctx.steps; ++step) {
        const Modulation mod = assign_modulation(ctx.win_reqs[wi], base.sigmas[step]);
        std::copy(mod.timesteps.begin(), mod.timesteps.end(), ctx.win_curve_t[wi].begin() + std::size_t(step) * b.timesteps);
        std::copy(mod.ranges.begin(), mod.ranges.end(), ctx.win_ranges[wi].begin() + std::size_t(step) * b.range_count);
      }
    }
  }

  if (b.latents.mask != nullptr) {
    upload(b.latents.mask, std::vector<float>(ctx.win_v_floats, 1.f), stream);
    upload(b.latents.mask + ctx.win_v_floats, std::vector<float>(ctx.win_a_floats, ctx.audio_forced ? 0.f : 1.f), stream);
    CUDA_CHECK(cudaMemsetAsync(b.latents.clean, 0, ctx.win_floats * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(b.latents.noise, 0, ctx.win_floats * sizeof(float), stream));
  }
  detail::init_render_tables(model, ctx.win_reqs[0], ctx.win_attn, stream);

  std::unique_ptr<plan::ReblockCache> begin_reblock = std::move(model.plan.reblock_cache);
  if (ctx.win_attn.variant == plan::Variant::spark && ctx.steps >= 4) {
    const int sparse = plan::spark_sparse_rows(w0.layout);
    const std::size_t per_win_bytes =
        std::size_t(block_count) * round_up(std::size_t(heads) * sparse * sizeof(std::int32_t), std::size_t(256));
    if (per_win_bytes > 0 && windows.size() * per_win_bytes <= (std::size_t(4) << 30)) {
      restore_reblock.per_win.resize(windows.size());
      restore_reblock.per_win[0] = std::move(begin_reblock);
      for (std::size_t wi = 1; wi < windows.size(); ++wi) {
        restore_reblock.per_win[wi] = std::make_unique<plan::ReblockCache>();
        restore_reblock.per_win[wi]->prepare(block_count, sparse, heads, false);
      }
    }
  }

  ctx.shared_cond_v =
      shared_prefix_len(w0.cond_video, windows, [](const ContextWindow& w) -> const std::vector<float>& { return w.cond_video; });
  ctx.shared_cond_a =
      shared_prefix_len(w0.cond_audio, windows, [](const ContextWindow& w) -> const std::vector<float>& { return w.cond_audio; });
  if (ctx.shared_cond_v > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.cond_video, w0.cond_video.data(), ctx.shared_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
  if (ctx.shared_cond_a > 0)
    CUDA_CHECK(cudaMemcpyAsync(b.cond_audio, w0.cond_audio.data(), ctx.shared_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));
  ctx.tail_cond_v = w0.cond_video.size() - ctx.shared_cond_v;
  ctx.tail_cond_a = w0.cond_audio.size() - ctx.shared_cond_a;

  const auto t0 = std::chrono::steady_clock::now();
  if (!ctx.has_per_win_text) {
    upload(b.text_states, base.text, stream);
    run_refiner(model, b.text_states, detail::text_rows(base), b.text, stream);
  } else {
    ctx.win_refined_text.resize(windows.size());
    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      const int t_rows = detail::text_rows(ctx.win_reqs[wi]);
      upload(b.text_states, ctx.win_reqs[wi].text, stream);
      detail::init_text_tables(model, t_rows, stream);
      run_refiner(model, b.text_states, t_rows, b.text, stream);
      ctx.win_refined_text[wi].resize(std::size_t(t_rows) * hidden);
      CUDA_CHECK(cudaMemcpyAsync(ctx.win_refined_text[wi].data(), b.text,
                                 ctx.win_refined_text[wi].size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
    }
    upload(b.positions, w0.layout.positions, stream);
    embed::build_rope(b.positions, w0.layout.rows, model.weights.inv_freq, b.rope, stream);
    upload(b.text, ctx.win_refined_text[0], stream);
  }
  gpu::sync_download(stream);
  ctx.refiner_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return ctx;
}

Result render_sequential_windows(Model& model, const Request& base, std::span<const ContextWindow> windows,
                                 WindowContext& ctx, RestoreReblock& restore_reblock, cudaStream_t stream) {
  using detail::upload;
  const Buffers& b = model.buffers;
  std::vector<float> win_x_v(ctx.win_v_floats), win_x_a(ctx.win_a_floats);
  std::vector<float> out_v(ctx.total_v_floats, 0.f), out_a(ctx.total_a_floats, 0.f);
  std::vector<float> clean_v(ctx.win_v_floats, 0.f), noise_v(ctx.win_v_floats, 0.f);
  std::vector<float> clean_a(ctx.win_a_floats, 0.f), noise_a(ctx.win_a_floats, 0.f);
  const StepKind win_kind = detail::step_kind_of(base.sampler);
  const int needed_noises = noise_count_for(win_kind, ctx.steps);
  std::vector<float> step_nv(win_kind == StepKind::lcm ? ctx.win_v_floats : 0);
  std::vector<float> step_na(win_kind == StepKind::lcm ? ctx.win_a_floats : 0);
  StepEvents step_ev;
  Result result;
  result.refiner_ms = ctx.refiner_ms;

  for (std::size_t wi = 0; wi < windows.size(); ++wi) {
    model.buffers.qkv_stats_valid.fill(false);
    const ContextWindow& win = windows[wi];
    if (ctx.tail_cond_v > 0)
      CUDA_CHECK(cudaMemcpyAsync(b.cond_video + ctx.shared_cond_v, win.cond_video.data() + ctx.shared_cond_v,
                                 ctx.tail_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
    if (ctx.tail_cond_a > 0)
      CUDA_CHECK(cudaMemcpyAsync(b.cond_audio + ctx.shared_cond_a, win.cond_audio.data() + ctx.shared_cond_a,
                                 ctx.tail_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));
    activate_window(model, windows, ctx, wi, stream);

    if (b.latents.mask != nullptr) {
      upload(b.latents.mask,
             ctx.win_reqs[wi].mask_video.empty() ? std::vector<float>(ctx.win_v_floats, 1.f) : ctx.win_reqs[wi].mask_video,
             stream);
      if (ctx.win_a_floats > 0)
        upload(b.latents.mask + ctx.win_v_floats,
               ctx.win_reqs[wi].mask_audio.empty() ? std::vector<float>(ctx.win_a_floats, ctx.audio_forced ? 0.f : 1.f)
                                                   : ctx.win_reqs[wi].mask_audio,
               stream);
      std::fill(clean_v.begin(), clean_v.end(), 0.f);
      copy_video(out_v.data(), base.video_t, win.video_begin, clean_v.data(), ctx.win_t, 0, win.pin_video_t, ctx.hw);
      upload(b.latents.clean, clean_v, stream);
      copy_video(base.noise_video.data(), base.video_t, win.video_begin, noise_v.data(), ctx.win_t, 0, ctx.win_t, ctx.hw);
      upload(b.latents.noise, noise_v, stream);
      if (ctx.win_a_floats > 0) {
        std::fill(clean_a.begin(), clean_a.end(), 0.f);
        if (ctx.audio_forced) copy_audio(base.clean_audio.data(), base.audio_t, win.audio_begin, clean_a.data(), ctx.win_audio_t, 0, ctx.win_audio_t);
        else copy_audio(out_a.data(), base.audio_t, win.audio_begin, clean_a.data(), ctx.win_audio_t, 0, win.pin_audio_t);
        upload(b.latents.clean + ctx.win_v_floats, clean_a, stream);
        if (base.noise_audio.size() >= ctx.total_a_floats)
          copy_audio(base.noise_audio.data(), base.audio_t, win.audio_begin, noise_a.data(), ctx.win_audio_t, 0, ctx.win_audio_t);
        else
          std::fill(noise_a.begin(), noise_a.end(), 0.f);
        upload(b.latents.noise + ctx.win_v_floats, noise_a, stream);
      }
    }

    copy_video(base.video.data(), base.video_t, win.video_begin, win_x_v.data(), ctx.win_t, 0, ctx.win_t, ctx.hw);
    upload(b.x, win_x_v, stream);
    if (ctx.win_a_floats > 0) {
      copy_audio(base.audio.data(), base.audio_t, win.audio_begin, win_x_a.data(), ctx.win_audio_t, 0, ctx.win_audio_t);
      upload(b.x + ctx.win_v_floats, win_x_a, stream);
    }
    if (win_kind == StepKind::lcm) {
      for (int s = 0; s < needed_noises && std::size_t(s) < base.step_noise_video.size(); ++s) {
        copy_video(base.step_noise_video[s].data(), base.video_t, win.video_begin, step_nv.data(), ctx.win_t, 0, ctx.win_t, ctx.hw);
        upload(b.latents.step_noise + std::size_t(s) * ctx.win_floats, step_nv, stream);
        if (ctx.win_a_floats > 0 && std::size_t(s) < base.step_noise_audio.size()) {
          copy_audio(base.step_noise_audio[s].data(), base.audio_t, win.audio_begin, step_na.data(), ctx.win_audio_t, 0, ctx.win_audio_t);
          upload(b.latents.step_noise + std::size_t(s) * ctx.win_floats + ctx.win_v_floats, step_na, stream);
        }
      }
    }
    if (!restore_reblock.per_win.empty()) model.plan.reblock_cache = std::move(restore_reblock.per_win[wi]);

    for (int step = 0; step < ctx.steps; ++step) {
      perf::Range nvtx_step("dit_step");
      if (win_kind != StepKind::lcm && base.sigmas[step + 1] > 0.f && !(base.sigmas[step] > 0.f))
        throw std::runtime_error("sampler: render_windowed requires positive sigma_cur for Euler/piFlow step");
      CUDA_CHECK(cudaEventRecord(step_ev.begin, stream));
      mask_input(ctx.win_reqs[wi], b.latents, step, b.x, b.x_in, stream);
      evaluate(model, ctx.win_reqs[wi], step, ctx.win_attn, b.x_in, b.denoised, stream);
      if (win_kind == StepKind::lcm) step_lcm(base, b.latents, step, b.denoised, b.x, stream);
      else step_euler(base, b.latents, step, b.denoised, b.x, stream);
      CUDA_CHECK(cudaEventRecord(step_ev.end, stream));
      CUDA_CHECK(cudaEventSynchronize(step_ev.end));
      float ms_f = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms_f, step_ev.begin, step_ev.end));
      result.step_ms.push_back(double(ms_f));
      if (model.progress && model.progress->on_step_x0)
        model.progress->on_step_x0(model.progress->ctx, int(wi) * ctx.steps + step, int(windows.size()) * ctx.steps,
                                   b.denoised, true, ctx.win_t, base.video_h, base.video_w, double(ms_f), stream);
      log("window_step", std::format("window={}/{} step={}/{} ms={:.1f} mode=pin", wi + 1, windows.size(), step + 1, ctx.steps, double(ms_f)));
    }
    if (!restore_reblock.per_win.empty()) {
      if (model.plan.reblock_cache) model.plan.reblock_cache->wait_d2h(stream);
      restore_reblock.per_win[wi] = std::move(model.plan.reblock_cache);
    }

    CUDA_CHECK(cudaMemcpyAsync(win_x_v.data(), b.x, ctx.win_v_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (!ctx.audio_forced && ctx.win_a_floats > 0)
      CUDA_CHECK(cudaMemcpyAsync(win_x_a.data(), b.x + ctx.win_v_floats, ctx.win_a_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);

    const int vs = std::clamp(win.pin_video_t, 0, ctx.win_t);
    copy_video(win_x_v.data(), ctx.win_t, vs, out_v.data(), base.video_t, win.video_begin + vs, ctx.win_t - vs, ctx.hw);
    if (!ctx.audio_forced && ctx.win_a_floats > 0) {
      const int as = std::clamp(win.pin_audio_t, 0, ctx.win_audio_t);
      copy_audio(win_x_a.data(), ctx.win_audio_t, as, out_a.data(), base.audio_t, win.audio_begin + as, ctx.win_audio_t - as);
    }
  }

  plan::sync(model.plan);
  if (model.ref_lora) model.ref_lora->sync();
  gpu::sync_download(stream);
  result.video = std::move(out_v);
  result.audio = ctx.audio_forced ? base.clean_audio : std::move(out_a);
  return result;
}

void normalize_and_step_windowed(const Request& base, const WindowContext& ctx, int step,
                                 std::vector<float>& acc_video, std::vector<float>& acc_audio,
                                 const std::vector<float>& w_video, const std::vector<float>& w_audio,
                                 std::vector<float>& x_video, std::vector<float>& x_audio) {
  const std::size_t f = std::size_t(ctx.hw);
  for (int c = 0; c < latent_channels; ++c) {
    float* ch = acc_video.data() + std::size_t(c) * base.video_t * f;
    for (int t = 0; t < base.video_t; ++t) {
      const float inv = 1.f / w_video[t];
      float* row = ch + std::size_t(t) * f;
      for (std::size_t i = 0; i < f; ++i) row[i] *= inv;
    }
  }
  if (ctx.audio_forced) {
    acc_audio = base.clean_audio;
  } else if (ctx.total_a_floats > 0) {
    for (int lane = 0; lane < audio_in * audio_streams; ++lane) {
      float* row = acc_audio.data() + std::size_t(lane) * base.audio_t;
      for (int t = 0; t < base.audio_t; ++t) row[t] /= w_audio[t];
    }
  }

  const float sigma_cur = base.sigmas[step], sigma_next = base.sigmas[step + 1];
  const StepKind win_kind = detail::step_kind_of(base.sampler);
  if (sigma_next <= 0.f) {
    x_video = acc_video; x_audio = acc_audio;
  } else if (win_kind == StepKind::lcm) {
    const std::vector<float>& nv = base.step_noise_video[step];
    for (std::size_t i = 0; i < ctx.total_v_floats; ++i) x_video[i] = blend_f32(sigma_next, nv[i], 1.f - sigma_next, acc_video[i]);
    if (ctx.total_a_floats > 0) {
      const std::vector<float>& na = base.step_noise_audio[step];
      for (std::size_t i = 0; i < ctx.total_a_floats; ++i) x_audio[i] = blend_f32(sigma_next, na[i], 1.f - sigma_next, acc_audio[i]);
    }
  } else {
    if (!(sigma_cur > 0.f)) throw std::runtime_error("sampler: render_windowed requires positive sigma_cur for Euler/piFlow step");
    const float dt = sigma_next - sigma_cur;
    for (std::size_t i = 0; i < ctx.total_v_floats; ++i) x_video[i] += dt * ((x_video[i] - acc_video[i]) / sigma_cur);
    for (std::size_t i = 0; i < ctx.total_a_floats; ++i) x_audio[i] += dt * ((x_audio[i] - acc_audio[i]) / sigma_cur);
  }
}

Result render_blended_windows(Model& model, const Request& base, std::span<const ContextWindow> windows,
                              WindowContext& ctx, RestoreReblock& restore_reblock, cudaStream_t stream) {
  const Buffers& b = model.buffers;
  std::vector<float> x_video = base.video, x_audio = base.audio;
  std::vector<float> acc_video(ctx.total_v_floats, 0.f), acc_audio(ctx.total_a_floats, 0.f);
  std::vector<float> w_video(base.video_t, 0.f), w_audio(base.audio_t, 0.f), prev_den_v(ctx.win_v_floats);
  const std::size_t clean_a_slot = (ctx.audio_forced && b.latents.mask != nullptr) ? ctx.win_a_floats : 0;
  const std::size_t den_a_slot = (!ctx.audio_forced) ? ctx.win_a_floats : 0;
  WinSlots slots(ctx.win_v_floats, ctx.win_a_floats, clean_a_slot, ctx.tail_cond_v, ctx.tail_cond_a, den_a_slot);

  const bool save_qkv_stats = b.qkv_chunk > 0 && b.qkv_stats != nullptr && windows.size() > 1;
  const std::size_t qkv_stat_floats = save_qkv_stats ? std::size_t(block_count * 2) * attn::chunked::stats_floats_per_slot(heads) : 0;
  std::vector<std::vector<float>> win_qkv_stats(save_qkv_stats ? windows.size() : 0, std::vector<float>(qkv_stat_floats, 0.f));
  std::vector<std::array<bool, block_count * 2>> win_qkv_valid(save_qkv_stats ? windows.size() : 0);
  for (auto& v : win_qkv_valid) v.fill(false);

  Result result;
  result.refiner_ms = ctx.refiner_ms;
  for (int step = 0; step < ctx.steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const auto step_t0 = std::chrono::steady_clock::now();
    std::fill(acc_video.begin(), acc_video.end(), 0.f);
    std::fill(w_video.begin(), w_video.end(), 0.f);
    if (!ctx.audio_forced && ctx.total_a_floats > 0) {
      std::fill(acc_audio.begin(), acc_audio.end(), 0.f);
      std::fill(w_audio.begin(), w_audio.end(), 0.f);
    }

    double seam_sum = 0.0, seam_max = 0.0;
    int seam_pairs = 0;
    auto retire = [&](std::size_t r_wi, int r_slot) {
      const ContextWindow& rw = windows[r_wi];
      WinSlot& rsl = slots.s[r_slot];
      CUDA_CHECK(cudaEventSynchronize(rsl.d2h_ev));
      if (r_wi > 0) {
        const double l1 = overlap_rel_l1(prev_den_v.data(), windows[r_wi - 1].video_begin, ctx.win_t, rsl.den_v, rw.video_begin, ctx.win_t, ctx.hw);
        seam_sum += l1; seam_max = std::max(seam_max, l1); ++seam_pairs;
      }
      accum_video(rsl.den_v, ctx.win_t, ctx.hw, rw.video_begin, rw.video_weights, acc_video.data(), base.video_t);
      for (int j = 0; j < ctx.win_t; ++j) w_video[rw.video_begin + j] += rw.video_weights[j];
      if (!ctx.audio_forced && ctx.win_a_floats > 0) {
        accum_audio(rsl.den_a, ctx.win_audio_t, rw.audio_begin, rw.audio_weights, acc_audio.data(), base.audio_t);
        for (int j = 0; j < ctx.win_audio_t; ++j) w_audio[rw.audio_begin + j] += rw.audio_weights[j];
      }
      if (r_wi + 1 < windows.size()) std::memcpy(prev_den_v.data(), rsl.den_v, ctx.win_v_floats * sizeof(float));
    };

    bool has_pending = false;
    std::size_t pending_wi = 0;
    int pending_slot = 0;
    for (std::size_t wi = 0; wi < windows.size(); ++wi) {
      const ContextWindow& win = windows[wi];
      const int slot = int(wi & 1);
      WinSlot& sl = slots.s[slot];

      if (sl.h2d_busy) CUDA_CHECK(cudaEventSynchronize(sl.h2d_ev));
      copy_video(x_video.data(), base.video_t, win.video_begin, sl.x_v, ctx.win_t, 0, ctx.win_t, ctx.hw);
      copy_audio(x_audio.data(), base.audio_t, win.audio_begin, sl.x_a, ctx.win_audio_t, 0, ctx.win_audio_t);
      if (clean_a_slot > 0) copy_audio(base.clean_audio.data(), base.audio_t, win.audio_begin, sl.clean_a, ctx.win_audio_t, 0, ctx.win_audio_t);
      if (ctx.tail_cond_v > 0) std::memcpy(sl.cond_v, win.cond_video.data() + ctx.shared_cond_v, ctx.tail_cond_v * sizeof(float));
      if (ctx.tail_cond_a > 0) std::memcpy(sl.cond_a, win.cond_audio.data() + ctx.shared_cond_a, ctx.tail_cond_a * sizeof(float));

      CUDA_CHECK(cudaMemcpyAsync(b.x, sl.x_v, ctx.win_v_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (ctx.win_a_floats > 0) CUDA_CHECK(cudaMemcpyAsync(b.x + ctx.win_v_floats, sl.x_a, ctx.win_a_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (clean_a_slot > 0) CUDA_CHECK(cudaMemcpyAsync(b.latents.clean + ctx.win_v_floats, sl.clean_a, clean_a_slot * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (ctx.tail_cond_v > 0) CUDA_CHECK(cudaMemcpyAsync(b.cond_video + ctx.shared_cond_v, sl.cond_v, ctx.tail_cond_v * sizeof(float), cudaMemcpyHostToDevice, stream));
      if (ctx.tail_cond_a > 0) CUDA_CHECK(cudaMemcpyAsync(b.cond_audio + ctx.shared_cond_a, sl.cond_a, ctx.tail_cond_a * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaEventRecord(sl.h2d_ev, stream));
      sl.h2d_busy = true;

      if (save_qkv_stats) {
        model.buffers.qkv_stats_valid = win_qkv_valid[wi];
        if (step > 0) CUDA_CHECK(cudaMemcpyAsync(b.qkv_stats, win_qkv_stats[wi].data(), qkv_stat_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
      }
      if (!restore_reblock.per_win.empty()) model.plan.reblock_cache = std::move(restore_reblock.per_win[wi]);
      activate_window(model, windows, ctx, wi, stream);

      mask_input(ctx.win_reqs[wi], b.latents, step, b.x, b.x_in, stream);
      evaluate(model, ctx.win_reqs[wi], step, ctx.win_attn, b.x_in, b.denoised, stream);
      if (save_qkv_stats) {
        win_qkv_valid[wi] = model.buffers.qkv_stats_valid;
        if (step + 1 < ctx.steps) CUDA_CHECK(cudaMemcpyAsync(win_qkv_stats[wi].data(), b.qkv_stats, qkv_stat_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
      }
      if (!restore_reblock.per_win.empty()) {
        if (model.plan.reblock_cache) model.plan.reblock_cache->wait_d2h(stream);
        restore_reblock.per_win[wi] = std::move(model.plan.reblock_cache);
      }

      CUDA_CHECK(cudaMemcpyAsync(sl.den_v, b.denoised, ctx.win_v_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
      if (den_a_slot > 0) CUDA_CHECK(cudaMemcpyAsync(sl.den_a, b.denoised + ctx.win_v_floats, den_a_slot * sizeof(float), cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaEventRecord(sl.d2h_ev, stream));

      if (has_pending) retire(pending_wi, pending_slot);
      has_pending = true; pending_wi = wi; pending_slot = slot;
    }
    if (has_pending) retire(pending_wi, pending_slot);

    normalize_and_step_windowed(base, ctx, step, acc_video, acc_audio, w_video, w_audio, x_video, x_audio);

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
    result.step_ms.push_back(ms);
    if (model.progress && model.progress->on_step_x0)
      model.progress->on_step_x0(model.progress->ctx, step, ctx.steps, acc_video.data(), false, base.video_t, base.video_h, base.video_w, ms, stream);
    log("window_step", std::format("step={}/{} windows={} ms={:.1f} seam_l1_mean={:.4f} seam_l1_max={:.4f}",
                                   step + 1, ctx.steps, windows.size(), ms, seam_pairs ? seam_sum / seam_pairs : 0.0, seam_max));
  }

  plan::sync(model.plan);
  if (model.ref_lora) model.ref_lora->sync();
  gpu::sync_download(stream);
  result.video = std::move(x_video);
  result.audio = std::move(x_audio);
  return result;
}

}

Result render_windowed(Model& model, const Request& base, std::span<const ContextWindow> windows,
                       const plan::Settings& attention, cudaStream_t stream) {
  if (windows.empty()) throw std::runtime_error("sampler: render_windowed requires at least one window");
  if (base.cfg_scale > 1.0f)
    throw std::runtime_error("sampler: render_windowed does not support CFG (--cfg > 1.0); use --cfg 1.0 or increase --window-frames");
  if (base.dwd_decode && !base.dwd_adapter.empty())
    throw std::runtime_error("sampler: render_windowed does not support DWD decoding; use --dwd-decode off or increase --window-frames");
  if (int(base.sigmas.size()) - 1 < 1) throw std::runtime_error("sampler: render_windowed needs at least 2 sigmas");

  RestoreReblock restore_reblock{model.plan.reblock_cache, std::move(model.plan.reblock_cache), {}, stream};
  WindowContext ctx = prepare_window_tables(model, base, windows, attention, restore_reblock, stream);
  if (ctx.has_chain) return render_sequential_windows(model, base, windows, ctx, restore_reblock, stream);
  return render_blended_windows(model, base, windows, ctx, restore_reblock, stream);
}

}
