#include "engine/engine_internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/banner.h"
#include "engine/pack.h"
#include "engine/request.h"
#include "engine/stages.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/dit/sampler.h"
#include "models/lms_upscaler/lms_upscaler.h"
#include "models/steppe/steppe_h3.h"
#include "models/vae/video/vae.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace h3::engine::detail {

namespace fs = std::filesystem;

namespace {

using Clock = std::chrono::steady_clock;

double since_ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

std::size_t effective_budget_bytes(const h3_engine& e) {
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const std::size_t hw = free_b + e.model.arena.capacity() + e.model.heap.mapped() + e.model.branch_heap.mapped();
  constexpr std::size_t ctx_overhead = std::size_t(450) << 20;
  if (e.options.vram_budget == 0) return hw;
  return std::min(hw, e.options.vram_budget > ctx_overhead ? e.options.vram_budget - ctx_overhead : 0);
}

void park_heaps(h3_engine& e, const char* reason = nullptr) {
  e.model.arena.release();
  bool parked = false;
  if (e.model.heap.used() > 0 && !e.model.heap.is_parked()) { e.model.heap.park(e.stream); parked = true; }
  if (e.model.branch_heap.used() > 0 && !e.model.branch_heap.is_parked()) { e.model.branch_heap.park(e.stream); parked = true; }
  if (parked && reason) perf::state().record_heap_park(reason);
}

void ensure_vram(h3_engine& e, std::size_t need_bytes, std::size_t headroom_bytes, const char* reason = "ensure_vram") {
  const std::size_t budget = effective_budget_bytes(e);
  const std::size_t mapped = e.model.heap.mapped() + e.model.branch_heap.mapped();
  if (mapped + need_bytes + headroom_bytes <= budget) {
    if (e.model.arena.capacity() > need_bytes) e.model.arena.release();
    return;
  }
  e.model.arena.release();
  const std::size_t keep_budget_bytes = budget > need_bytes + headroom_bytes ? budget - need_bytes - headroom_bytes : 0;
  bool evicted = false;
  if (e.model.branch_heap.mapped() > 0 && mapped > keep_budget_bytes && !e.model.branch_heap.is_parked()) {
    e.model.branch_heap.park(e.stream);
    evicted = true;
  }
  const std::size_t branch_mapped = e.model.branch_heap.mapped();
  const std::size_t heap_budget_bytes = keep_budget_bytes > branch_mapped ? keep_budget_bytes - branch_mapped : 0;
  if (e.model.heap.mapped() <= heap_budget_bytes) {
    if (evicted && reason) perf::state().record_heap_park(reason);
    return;
  }

  const auto& w = e.model.weights;
  std::size_t keep_bytes = 0;
  if (heap_budget_bytes > 0 && e.model.heap.used() > 0) {
    for (int r = model::block_count - 1; r >= 1; --r) {
      if (w.block_offset[r] > 0 && w.block_offset[r] <= heap_budget_bytes) { keep_bytes = w.block_offset[r]; break; }
    }
    if (keep_bytes == 0 && w.non_block_bytes > 0 && w.non_block_bytes <= heap_budget_bytes) keep_bytes = w.non_block_bytes;
  }
  e.model.heap.set_resident(keep_bytes, e.stream);
  if (reason) perf::state().record_heap_park(reason);
}

template <class Fn>
struct ScopeGuard {
  Fn fn;
  ~ScopeGuard() { fn(); }
};

void write_text(const std::string& text) {
  const std::string line = text + "\n";
  std::fwrite(line.data(), 1, line.size(), stderr);
}

fs::path resolve(const fs::path& file, const fs::path& models, const char* folder) {
  return file.is_relative() && !models.empty() ? models / folder / file : file;
}

std::string_view picture_label_of(const h3_engine& e) {
  return e.model.weights.has_audio ? "<Picture %d>: " : "Picture %d: ";
}

bool is_ref_lora_active(const CodecOpsdSettings& co) {
  return !co.lora.empty() && (co.is_enabled || co.lora.filename() != k_default_ref_lora);
}

Options resolved(Options options) {
  apply_env_defaults(options);
  if (options.checkpoint.empty()) options.checkpoint = find_default_checkpoint(options.models);
  if (options.checkpoint.empty()) throw std::runtime_error("the checkpoint is not set (--checkpoint, or a preset that names it)");
  options.checkpoint = resolve(options.checkpoint, options.models, "diffusion_models");
  options.text_encoder = resolve(options.text_encoder, options.models, "text_encoders");
  options.video_vae = resolve(options.video_vae, options.models, "vae");
  options.video_vae_decode = resolve(options.video_vae_decode, options.models, "vae");
  if (options.image_vae == "auto") options.image_vae = find_default_image_vae(options.models);
  else if (!options.image_vae.empty() && !fs::exists(options.image_vae))
    options.image_vae = resolve(options.image_vae, options.models, "vae");
  options.audio_vae = resolve(options.audio_vae, options.models, "vae");
  if (!options.tokenizer.empty()) options.tokenizer = resolve(options.tokenizer, options.models, "text_encoders");
  if (!options.w4a4_weights.empty() && !fs::exists(options.w4a4_weights))
    options.w4a4_weights = resolve(options.w4a4_weights, options.models, "diffusion_models");
  if (!options.dwd_adapter.empty() && !fs::exists(options.dwd_adapter)) {
    const fs::path dm = resolve(options.dwd_adapter, options.models, "diffusion_models");
    options.dwd_adapter = fs::exists(dm) ? dm : resolve(options.dwd_adapter, options.models, "loras");
  }
  for (lora::File& file : options.loras) file.path = resolve(file.path, options.models, "loras");
  if (!options.codec_opsd.lora.empty()) options.codec_opsd.lora = resolve(options.codec_opsd.lora, options.models, "loras");
  if ((options.stage2.width == 0) != (options.stage2.height == 0))
    throw std::runtime_error("stage2_width and stage2_height must both be set");
  if (options.steppe.upscale && options.stage2.steps > 0)
    throw std::runtime_error("steppe: cannot combine --steppe-upscale with --stage2-steps");
  if (options.steppe.upscale && !options.steppe.spatial && !options.steppe.temporal)
    throw std::runtime_error("steppe: at least one of --steppe-spatial or --steppe-temporal must be enabled");
  if (options.steppe.model.empty()) {
    if (options.steppe.upscale) {
      options.steppe.model = resolve("steppe_h3_video_259M_4step.safetensors", options.models, "latent_upscale_models");
      if (!fs::exists(options.steppe.model))
        throw std::runtime_error("steppe: model not found: " + options.steppe.model.string() +
                                 " (set --steppe-model or place steppe_h3_video_259M_4step.safetensors under models/latent_upscale_models/)");
    }
  } else {
    if (!fs::exists(options.steppe.model))
      options.steppe.model = resolve(options.steppe.model, options.models, "latent_upscale_models");
    if (options.steppe.upscale && !fs::exists(options.steppe.model))
      throw std::runtime_error("steppe: model not found: " + options.steppe.model.string());
  }
  if (!options.latent_upscaler.empty()) {
    if (!fs::is_regular_file(options.latent_upscaler))
      options.latent_upscaler = resolve(options.latent_upscaler, options.models, "latent_upscale_models");
    if (!fs::is_regular_file(options.latent_upscaler))
      throw std::runtime_error("latent-upscaler: model not found: " + options.latent_upscaler.string());
  }
  if (options.pack.knots.empty()) {
    options.pack.knots = build_sigmas(options.pack.sampler, options.pack.scheduler, options.steps,
                                      options.pack.shift_video, options.pack.denoise, options.pack.extend_sigmas);
  }
  if (options.stage2.steps > 0 && options.stage2.knots.empty()) {
    const float s2_sv = options.stage2.shift_video.value_or(options.pack.shift_video);
    options.stage2.knots = build_sigmas(options.stage2.sampler, options.stage2.scheduler, options.stage2.steps,
                                        s2_sv, options.stage2.denoise, options.stage2.extend_sigmas);
  }
  return options;
}

Options parse_options(const char* const* pairs, int count, const Options& base) {
  if (count < 0 || (count > 0 && !pairs)) throw std::runtime_error("options: a negative count or a missing list");
  std::vector<std::string_view> view;
  view.reserve(std::size_t(count));
  for (int i = 0; i < count; ++i) {
    if (!pairs[i]) throw std::runtime_error("options: null entry at " + std::to_string(i));
    view.emplace_back(pairs[i]);
  }
  return resolved(parse_options_with_default_preset(view, os::executable_dir(), base));
}

bool has_dit_adapter_tensors(const fs::path& path) {
  if (path.empty() || !fs::exists(path)) return false;
  try {
    const Safetensors st(path);
    for (const std::string& name : st.names()) {
      if (name.starts_with("blocks.") || name.starts_with("diffusion_model.blocks.") ||
          name.starts_with("model.diffusion_model.blocks.") || name.starts_with("final_layer.") ||
          name.starts_with("model.diffusion_model.final_layer.")) {
        return true;
      }
    }
  } catch (...) {}
  return false;
}

bool same_file_path(const fs::path& a, const fs::path& b) {
  if (a == b) return true;
  std::error_code ec;
  return fs::equivalent(a, b, ec) && !ec;
}

std::vector<lora::File> effective_loras(const Options& options, bool dwd_has_dit) {
  std::vector<lora::File> files = options.loras;
  if (dwd_has_dit && std::none_of(files.begin(), files.end(),
                                  [&](const lora::File& f) { return same_file_path(f.path, options.dwd_adapter); })) {
    files.push_back({.path = options.dwd_adapter, .strength = 1.f, .apply = lora::Apply::fold});
  }
  return files;
}

std::vector<lora::File> loras_with(std::span<const lora::File> all, lora::Apply apply) {
  std::vector<lora::File> files;
  for (const lora::File& f : all) if (f.apply == apply) files.push_back(f);
  return files;
}

bool same(const std::vector<lora::File>& a, const std::vector<lora::File>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].path != b[i].path || a[i].strength != b[i].strength) return false;
  return true;
}

bool same_codecs(const Options& a, const Options& b) {
  return a.text_encoder == b.text_encoder && a.video_vae == b.video_vae && a.video_vae_decode == b.video_vae_decode &&
         a.image_vae == b.image_vae && a.audio_vae == b.audio_vae && a.tokenizer == b.tokenizer &&
         a.is_vae_encode_int8 == b.is_vae_encode_int8 && a.is_vae_decode_int4 == b.is_vae_decode_int4 &&
         a.is_text_int4 == b.is_text_int4 && a.vram_budget == b.vram_budget;
}

plan::Settings effective_attention(const Options& options) {
  plan::Settings s = options.attention;
  if (options.codec_opsd.mode == RefTokensMode::pcrg && s.reuse_blocks == 0 && !s.reuse_explicit) {
    s.step_cache = plan::StepCache::reuse, s.reuse_blocks = model::block_count, s.reuse_anchor = 0, s.reuse_adaptive = false;
  }
  return s;
}

std::vector<float> p95_norm(std::span<const float> x) {
  std::vector<float> sorted(x.begin(), x.end());
  std::sort(sorted.begin(), sorted.end());
  const std::size_t n = sorted.size();
  const float lo = sorted[std::min(n - 1, (n * 5) / 100)], hi = sorted[std::min(n - 1, (n * 95) / 100)], span = hi - lo;
  std::vector<float> out(n, 0.f);
  if (span > 1e-12f) for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp((x[i] - lo) / span, 0.f, 1.f);
  return out;
}

void check_file(const fs::path& file, const char* what) {
  if (!fs::exists(file)) throw std::runtime_error(std::string(what) + " not found: " + file.string());
}

std::string identity_of(const Options& o) {
  std::string id = o.checkpoint.string() + "|" + o.models.string() + "|" + o.text_encoder.string() + "|" +
                   o.video_vae.string() + "|" + o.video_vae_decode.string() + "|" + o.image_vae.string() + "|" +
                   o.audio_vae.string() + "|" + o.tokenizer.string();
  if (o.is_vae_encode_int8) id += "|vae_enc_int8=1";
  if (o.is_vae_decode_int4) id += "|vae_dec_int4=1";
  if (o.is_text_int4) id += "|text_int4=1";
  if (o.window_frames != 0) id += "|wf=" + std::to_string(o.window_frames);
  if (o.window_overlap != 0) id += "|wo=" + std::to_string(o.window_overlap);
  if (!o.codec_opsd.ref_mask.empty()) id += "|ref_mask=" + o.codec_opsd.ref_mask.string();
  if (o.codec_opsd.mode == RefTokensMode::pcrg) id += "|pcrg=1";
  else if (o.codec_opsd.is_enabled) {
    id += "|codec_opsd=" + (o.codec_opsd.video_drop ? std::to_string(*o.codec_opsd.video_drop) : std::string("threshold"));
    id += o.codec_opsd.is_vlm_drop ? "|vlm=1" : "|vlm=0";
  }
  return id;
}

Codecs& ensure_codecs(h3_engine& e) {
  if (!e.codecs) {
    e.codecs = std::make_unique<Codecs>(CodecPaths{
        .text_encoder = e.options.text_encoder, .video_vae = e.options.video_vae,
        .video_vae_decode = e.options.video_vae_decode, .image_vae = e.options.image_vae,
        .audio_vae = e.options.audio_vae, .tokenizer = e.options.tokenizer, .models = e.options.models,
        .is_vae_encode_int8 = e.options.is_vae_encode_int8, .is_vae_decode_int4 = e.options.is_vae_decode_int4,
        .is_text_int4 = e.options.is_text_int4, .vram_budget = e.options.vram_budget,
        .is_preload_codecs = e.options.is_preload_codecs,
    });
  }
  return *e.codecs;
}

Cache make_cache(h3_engine& e) {
  Encoders encoders{
      .prepare = [&e](const h3_inputs& in, const Geometry& g, bool np, bool nsh, bool ng, bool ns, bool ncv, bool nca) {
        Codecs& codecs = ensure_codecs(e);
        const int pf = (e.active_prompt_frames > 0) ? std::min(g.guide_frames, e.active_prompt_frames) : g.guide_frames;
        const std::size_t need = codecs.encode_scratch_bytes(g, np, nsh, ng, ns, ncv, nca);
        const std::size_t floor = np ? ((std::size_t(2200) << 20) + std::size_t(pf / 24) * (std::size_t(40) << 20)) : 0;
        ensure_vram(e, std::max(need, floor), std::size_t(512) << 20);
        codecs.start_prep(in, g, ng, ns);
      },
      .prompt = [&e](const h3_inputs& in, const Geometry& g) {
        const bool cap = (e.active_prompt_frames == 0) && (e.options.codec_opsd.mode == RefTokensMode::pcrg);
        Geometry pg = g;
        if (e.active_prompt_frames > 0 && pg.guide_frames > e.active_prompt_frames) pg.guide_frames = e.active_prompt_frames;
        return ensure_codecs(e).encode_prompt(in, pg, e.model.arena, e.stream, e.options.is_cache, e.active_gazes, cap, picture_label_of(e));
      },
      .sheets = [&e](const h3_inputs& in, const Geometry& g) { return ensure_codecs(e).encode_sheets(in, g, e.model.arena, e.stream); },
      .guide = [&e](const h3_inputs& in, const Geometry& g) { return ensure_codecs(e).encode_guide(in, g, e.model.arena, e.stream); },
      .sound = [&e](const h3_inputs& in, const Geometry& g) { return ensure_codecs(e).encode_sound(in, g, e.model.arena, e.stream); },
      .cond_video = [&e](const h3_inputs& in, const Geometry& g) { return ensure_codecs(e).encode_cond_video(in, g, e.model.arena, e.stream); },
      .cond_audio = [&e](const h3_inputs& in, const Geometry& g) { return ensure_codecs(e).encode_cond_audio(in, g, e.model.arena, e.stream); },
  };
  return Cache(identity_of(e.options), std::move(encoders));
}

model::CalibrateProgress make_calibrate_cb(h3_progress_fn fn, void* ctx, int cc, std::string gpu_name,
                                           std::size_t vram_budget, cudaStream_t stream, std::string fallback_label) {
  if (!fn) return {};
  return [fn, ctx, cc, gpu_name = std::move(gpu_name), vram_budget, stream,
          fallback_label = std::move(fallback_label)](int done, int total, double elapsed_ms, std::string_view label) {
    const std::string lbl = label.empty() ? fallback_label : std::string(label);
    h3_progress_event ev{};
    ev.stage = H3_STAGE_CALIBRATE, ev.block = done, ev.blocks = ev.total_blocks = total, ev.cc = cc;
    ev.gpu_name = gpu_name.c_str(), ev.quant = "W4A4", ev.vram_budget = vram_budget, ev.stage_ms = elapsed_ms;
    ev.encode_ms = ev.dit_ms = ev.decode_ms = -1.0, ev.cuda_stream = stream;
    ev.label = lbl.empty() ? nullptr : lbl.c_str();
    fn(ctx, &ev);
  };
}

void load_ref_lora(h3_engine& e) {
  std::unique_ptr<lora::RefBranch> next_ref;
  if (is_ref_lora_active(e.options.codec_opsd)) {
    check_file(e.options.codec_opsd.lora, "Ref LoRA");
    next_ref = lora::RefBranch::open(e.options.codec_opsd.lora, e.options.codec_opsd.lora_strength);
    log("codec_opsd", std::format("ref_lora={} pinned_mib={:.1f}", e.options.codec_opsd.lora.filename().string(),
                                  double(next_ref->host_bytes()) / (1024.0 * 1024.0)));
  }
  e.model.ref_lora = std::move(next_ref);
}

void load_weights(h3_engine& e) {
  check_file(e.options.checkpoint, "checkpoint");
  for (const lora::File& f : e.options.loras) check_file(f.path, "LoRA");
  if (!e.options.dwd_adapter.empty()) check_file(e.options.dwd_adapter, "DWD adapter");
  e.is_ready = false;
  const bool dwd_has_dit = has_dit_adapter_tensors(e.options.dwd_adapter);
  const std::vector<lora::File> eff = effective_loras(e.options, dwd_has_dit);
  e.stack = lora::open(eff, model::lora_targets());
  e.model.vram_budget = e.options.vram_budget;
  const std::vector<lora::File> fold_loras = loras_with(eff, lora::Apply::fold);
  model::W4A4LoadOptions w4a4_opts{
      .w4a4_weights = e.options.w4a4_weights, .act_scales = {}, .fold_loras = fold_loras,
      .adapter_overlay = dwd_has_dit ? e.options.dwd_adapter : fs::path{}, .vram_budget = e.options.vram_budget, .on_calibrate = {},
  };
  if (dwd_has_dit) log("dwd_adapter", std::format("folding DiT adapter overlay + LoRA from {}", e.options.dwd_adapter.filename().string()));
  if (e.progress_fn && e.model.profile.precision.weights == linear::Format::int4 && e.options.w4a4_weights.empty()) {
    w4a4_opts.on_calibrate = make_calibrate_cb(e.progress_fn, e.progress_ctx, e.model.profile.facts.cc, e.gpu_name,
                                               e.options.vram_budget, e.stream, {});
  }
  model::load(e.model, e.options.checkpoint, e.stack, e.stream, w4a4_opts);
  apply_pdd_defaults(e.options, e.model.weights.pdd_steps, e.model.weights.pdd_sigmas, e.model.weights.has_audio);
  if (e.model.weights.pdd_steps > 1) {
    log("pdd", std::format("active config: steps={} sampler={} cfg={:.1f} mp={:.2f} audio={} image_vae={}",
                           e.options.pack.knots.size() > 1 ? int(e.options.pack.knots.size()) - 1 : 0,
                           e.options.sampler_name, e.options.cfg_scale, e.options.pack.megapixels,
                           e.options.pack.audio_mode == AudioMode::none ? "none" : "on",
                           e.options.image_vae.empty() ? "off" : e.options.image_vae.filename().string()));
    if (!e.model.weights.has_audio && e.options.image_vae.empty() && !e.options.has_explicit_image_vae) {
      write_text("tela: hint: no 2D Image VAE found in models/vae/ (falling back to 3D video VAE); "
                 "download minimax_h3_image_vae_fp16.safetensors from Comfy-Org/MiniMax-H3-Image "
                 "(vae/minimax_h3_image_vae_fp16.safetensors)");
    }
  }
  if (!loras_with(eff, lora::Apply::branch).empty()) model::attach_branches(e.model, e.stack, e.stream);
  else e.model.branch_heap.reset();
  load_ref_lora(e);
  e.cache = make_cache(e);
  e.is_ready = true;
}

std::string short_gpu_name(int device) {
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  return parse::clean_gpu_name(props.name);
}

void switch_device_and_plan(h3_engine& e, int from_device, int to_device, const plan::Settings& attn) {
  CUDA_CHECK(cudaSetDevice(from_device));
  e.codecs.reset();
  e.model.arena.release();
  plan::close(e.model.plan);
  if (e.stream) { CUDA_CHECK(cudaStreamDestroy(e.stream)); e.stream = nullptr; }
  CUDA_CHECK(cudaSetDevice(to_device));
  e.gpu_name = short_gpu_name(to_device);
  CUDA_CHECK(cudaStreamCreate(&e.stream));
  e.model.plan = plan::open(attn);
}

const char* quant_label(const gpu::Precision& p) {
  switch (p.weights) {
    case linear::Format::int4: return p.linear == linear::Path::w4a8 ? "W4A8" : "W4A4";
    case linear::Format::int8: return "W8A8";
    case linear::Format::bf16: return "BF16";
  }
  return "W4A4";
}

std::size_t streamed_bytes(const model::Model& m) {
  if (m.resident_blocks >= model::block_count) return 0;
  std::size_t total = 0;
  for (const auto& copies : m.stream_pieces.copies) for (const Copy& c : copies) total += c.bytes;
  return total;
}

void write_banner(const h3_engine& e, double ready_s) {
  const PackSettings& pack = e.options.pack;
  write_text(banner({.model = e.options.checkpoint.stem().string(), .ready_s = ready_s, .gpu = e.gpu_name,
                     .profile = e.model.profile, .power_limit_w = {}, .loras = e.options.loras, .attention = e.options.attention,
                     .dense_steps = pack.knots.empty() ? 0 : plan::warmup_steps(e.options.attention, int(pack.knots.size()) - 1),
                     .weights_bytes = e.model.heap.used(), .arena_bytes = e.model.arena.capacity(),
                     .peak_bytes = e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity(),
                     .vram_bytes = e.model.profile.facts.vram, .is_colour = has_colour(2),
                     .resident_blocks = e.model.resident_blocks, .total_blocks = model::block_count}));
}

model::Request pack_with_pcrg(const Encoded& encoded, const h3_inputs& eff, const Geometry& geometry, const Options& options) {
  Encoded pruned = encoded;
  const int ph = pruned.guide.h / 2, pw = pruned.guide.w / 2, cells = ph * pw;
  const std::vector<float> r_map = pcrg_redundancy_scores(pruned.guide.latent, pruned.guide.t, pruned.guide.h, pruned.guide.w);
  std::vector<float> g24(cells, 0.f), g40(cells, 0.f), g_map(cells, 0.f);
  const int blocks = std::max(1, pruned.prompt.guide_blocks), sv = pruned.prompt.sheet_vision_count;
  if (int(pruned.prompt.vision_rows.size()) >= sv + blocks * cells && !pruned.prompt.attn_l24.empty()) {
    for (int b = 0; b < blocks; ++b)
      for (int k = 0; k < cells; ++k) {
        const int row = pruned.prompt.vision_rows[sv + b * cells + k];
        g24[k] += pruned.prompt.attn_l24[row] / float(blocks);
        g40[k] += pruned.prompt.attn_l40[row] / float(blocks);
      }
  }
  const std::vector<float> n24 = p95_norm(g24), n40 = p95_norm(g40);
  for (int k = 0; k < cells; ++k) g_map[k] = 0.5f * (n24[k] + n40[k]);

  const float rho = options.codec_opsd.video_drop.value_or(0.70f), sigma = options.codec_opsd.pcrg_sigma;
  const PcrgAssignment asgn = pcrg_assign(r_map, g_map, ph, pw, rho, sigma);
  pruned.guide.keep.resize(std::size_t(pruned.guide.t) * cells);
  pruned.guide.cache.resize(std::size_t(pruned.guide.t) * cells);
  for (int tf = 0; tf < pruned.guide.t; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), pruned.guide.keep.begin() + std::size_t(tf) * cells);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), pruned.guide.cache.begin() + std::size_t(tf) * cells);
  }
  if (!options.codec_opsd.ref_mask.empty()) {
    const std::vector<std::uint8_t> rmask = load_ref_mask(options.codec_opsd.ref_mask, pruned.guide.t, ph, pw, geometry.guide_frames);
    for (std::size_t i = 0; i < rmask.size(); ++i) if (rmask[i] && !pruned.guide.keep[i]) pruned.guide.keep[i] = pruned.guide.cache[i] = 1;
  }
  model::Request req = pack(pruned, eff, options.pack);
  log("pcrg", std::format("grid={}x{} rho={:.2f} sigma={:.2f} keep={} ({:.1f}%) cache={} ({:.1f}%) prune={} ({:.1f}%) rows={} reusable_begin={}",
                          ph, pw, rho, sigma, asgn.keep_count, 100.0 * asgn.keep_count / cells,
                          asgn.cache_count, 100.0 * asgn.cache_count / cells,
                          asgn.prune_count, 100.0 * asgn.prune_count / cells, req.layout.rows, req.layout.reusable_begin));
  return req;
}

model::Request pack_with_codec_gaze(const Encoded& encoded, const GazeSet& gazes, double gaze_ms,
                                    const h3_inputs& eff, const Geometry& geometry, const Options& options) {
  Encoded pruned = encoded;
  if (pruned.sheets.empty()) {
    if (!gazes.sheets.empty()) pruned.sheet.keep = gazes.sheets[0].keep;
  } else {
    for (std::size_t i = 0; i < std::min(pruned.sheets.size(), gazes.sheets.size()); ++i)
      pruned.sheets[i].keep = gazes.sheets[i].keep;
  }
  pruned.guide.keep = gazes.guide.keep;
  if (!options.codec_opsd.ref_mask.empty()) {
    const auto rmask = load_ref_mask(options.codec_opsd.ref_mask, pruned.guide.t, pruned.guide.h / 2, pruned.guide.w / 2, geometry.guide_frames);
    for (std::size_t i = 0; i < std::min(rmask.size(), pruned.guide.keep.size()); ++i) if (rmask[i]) pruned.guide.keep[i] = 1;
  }
  model::Request req = pack(pruned, eff, options.pack);
  int sh_kept = 0, sh_tot = 0;
  for (const Gaze& gz : gazes.sheets) sh_kept += gz.kept_count(), sh_tot += gz.total_count();
  log("codec_opsd", std::format("gaze_ms={:.1f} sheet={}/{} guide={}/{} text={} total_rows={} ref=[{},{})",
                                gaze_ms, sh_kept, sh_tot, gazes.guide.kept_count(), gazes.guide.total_count(),
                                int(pruned.prompt.tags.size()), req.layout.rows, req.layout.ref_video_begin, req.layout.ref_video_end));
  return req;
}

void check_inputs(const h3_inputs& in) {
  if (in.request) return;
  if ((in.guide || in.guide_frames > 0) && (!in.guide || in.guide_frames <= 0 || in.guide_width <= 0 || in.guide_height <= 0))
    throw std::runtime_error("inputs: the guide is missing or empty");
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<h3_picture> sheets = input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i)
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
  }
  if ((in.first_frame || in.first_frame_width > 0 || in.first_frame_height > 0) &&
      (!in.first_frame || in.first_frame_width <= 0 || in.first_frame_height <= 0))
    throw std::runtime_error("inputs: first_frame is missing or empty");
  if ((in.last_frame || in.last_frame_width > 0 || in.last_frame_height > 0) &&
      (!in.last_frame || in.last_frame_width <= 0 || in.last_frame_height <= 0))
    throw std::runtime_error("inputs: last_frame is missing or empty");
  if ((in.cond_video || in.cond_frames > 0 || in.cond_width > 0 || in.cond_height > 0) &&
      (!in.cond_video || in.cond_frames <= 0 || in.cond_width <= 0 || in.cond_height <= 0))
    throw std::runtime_error("inputs: cond_video is missing or empty");
  if (in.cond_audio && (in.cond_audio_samples <= 0 || in.cond_audio_rate <= 0 || in.cond_audio_channels <= 0))
    throw std::runtime_error("inputs: cond_audio has no samples, rate or channels");
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  if (in.audio && (in.audio_samples <= 0 || in.audio_rate <= 0 || in.audio_channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
  if (!std::isfinite(in.cfg_scale) || in.cfg_scale < 0.f) throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

struct ProgressRelay {
  h3_progress_fn fn = nullptr;
  void* ctx = nullptr;
  h3_progress_event base{};
  void emit(h3_stage stage, double stage_ms = 0.0) {
    if (!fn) return;
    h3_progress_event ev = base;
    ev.stage = stage, ev.stage_ms = stage_ms;
    fn(ctx, &ev);
  }
};

struct ConditioningResult {
  const Encoded* cached_encoded = nullptr;
  std::optional<Encoded> cfg_encoded;
  std::optional<GazeSet> gazes;
  double gaze_ms = 0.0;
  bool has_guide = false;
  bool is_pcrg = false;

  const Encoded& source() const { return cfg_encoded ? *cfg_encoded : *cached_encoded; }
};

struct RenderState {
  h3_inputs eff{};
  PackSettings eff_pack;
  plan::Settings eff_attn;
  model::Request request;
  Geometry geometry;
  WindowPlan wplan;
  WindowPackContext wpacked;
  std::vector<model::ContextWindow> ctx_windows;
  ConditioningResult cond;
  ProgressRelay relay;
  std::string name = "render";
  double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0;
  std::size_t dit_peak_bytes = 0;
  std::size_t upscale_peak_bytes = 0;
  bool decode_video = true;
  bool decode_audio = true;
};

ConditioningResult encode_conditioning(h3_engine& e, RenderState& s, Codecs& codecs, h3_outputs& out) {
  ConditioningResult cond;
  cond.has_guide = s.geometry.guide_frames > 0;
  cond.is_pcrg = cond.has_guide && (e.options.codec_opsd.mode == RefTokensMode::pcrg);

  const auto mark = Clock::now();
  if (!s.wplan.is_windowed() && cond.has_guide && e.options.codec_opsd.is_enabled && !cond.is_pcrg) {
    const auto g0 = Clock::now();
    cond.gazes = codecs.gaze(s.eff, s.geometry, e.options.codec_opsd);
    cond.gaze_ms = since_ms(g0);
  }

  e.active_gazes = (cond.gazes && e.options.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr;
  e.active_prompt_frames = s.wplan.is_windowed() ? window_pixel_frames(s.wplan.window_t) : 0;
  const Cache::Result encoded = e.cache.refresh(s.eff, s.geometry, !e.options.is_cache);
  out.encode_ms = since_ms(mark), out.is_cache_hit = encoded.is_hit;
  if (s.relay.fn) { s.relay.base.encode_ms = out.encode_ms; s.relay.emit(H3_STAGE_ENCODE_DONE, out.encode_ms); }
  s.prompt_ms = encoded.prompt_ms, s.sheet_ms = encoded.sheet_ms, s.guide_ms = encoded.guide_ms, s.sound_ms = encoded.sound_ms;
  cond.cached_encoded = &encoded.encoded;

  if (s.eff.cfg_scale > 1.0f) {
    const auto neg_t0 = Clock::now();
    h3_inputs neg_in = s.eff;
    neg_in.prompt = s.eff.prompt_neg ? s.eff.prompt_neg : "";
    Geometry neg_geom = s.geometry;
    if (s.wplan.is_windowed()) neg_geom.guide_frames = std::min(neg_geom.guide_frames, window_pixel_frames(s.wplan.window_t));
    ensure_vram(e, codecs.encode_scratch_bytes(neg_geom, true, false, false, false), std::size_t(512) << 20);
    cond.cfg_encoded = encoded.encoded;
    cond.cfg_encoded->prompt_neg = codecs.encode_prompt(
        neg_in, neg_geom, e.model.arena, e.stream, e.options.is_cache,
        (cond.gazes && e.options.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr, false, picture_label_of(e));
    const double neg_ms = since_ms(neg_t0);
    s.prompt_ms += neg_ms, out.encode_ms += neg_ms;
  }
  return cond;
}

std::vector<Prompt> encode_window_prompts(h3_engine& e, RenderState& s, Codecs& codecs,
                                          const ConditioningResult& cond, h3_outputs& out) {
  std::vector<Prompt> win_prompts;
  if (cond.has_guide || !s.eff.prompt) return win_prompts;
  if (e.options.is_window_rope_global && std::string_view(s.eff.prompt).find(" || ") == std::string_view::npos) return win_prompts;
  const std::vector<std::string> split_texts = split_prompt_for_windows(s.eff.prompt, s.wplan);
  if (split_texts.size() != s.wplan.windows.size()) return win_prompts;

  const auto sp_t0 = Clock::now();
  win_prompts.reserve(split_texts.size());
  Geometry wp_geom = s.geometry;
  wp_geom.guide_frames = std::min(wp_geom.guide_frames, window_pixel_frames(s.wplan.window_t));
  ensure_vram(e, codecs.encode_scratch_bytes(wp_geom, true, false, false, false), std::size_t(512) << 20);
  for (const std::string& wp_str : split_texts) {
    h3_inputs wp_in = s.eff;
    wp_in.prompt = wp_str.c_str();
    win_prompts.push_back(codecs.encode_prompt(
        wp_in, wp_geom, e.model.arena, e.stream, e.options.is_cache,
        (cond.gazes && e.options.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr, false, picture_label_of(e)));
  }
  const double sp_ms = since_ms(sp_t0);
  s.prompt_ms += sp_ms, out.encode_ms += sp_ms;
  log("context_window_prompts", std::format("windows={} ms={:.1f}", win_prompts.size(), sp_ms));
  return win_prompts;
}

void pack_dit_request(h3_engine& e, RenderState& s, Codecs& codecs, const ConditioningResult& cond,
                      std::size_t eff_budget_bytes, h3_outputs& out) {
  const auto mark = Clock::now();
  if (!s.wplan.is_windowed()) {
    Options pack_opts = e.options;
    pack_opts.pack = s.eff_pack;
    s.request = cond.is_pcrg ? pack_with_pcrg(cond.source(), s.eff, s.geometry, pack_opts)
                             : (cond.gazes ? pack_with_codec_gaze(cond.source(), *cond.gazes, cond.gaze_ms, s.eff, s.geometry, pack_opts)
                                           : pack(cond.source(), s.eff, s.eff_pack));
    s.request.dwd_adapter = e.options.dwd_adapter;
    s.request.dwd_decode = e.options.dwd_decode && s.decode_video;
    out.pack_ms = since_ms(mark);
    return;
  }

  const bool use_pin = (e.options.window_blend == WindowBlend::pin) ||
                       (e.options.window_blend == WindowBlend::auto_ && !cond.has_guide);
  log("context_window",
      std::format("mode={} total_t={} ({}f) W={} ({}f) S={} O={} windows={} rope={} blend={}",
                  s.wplan.auto_windowed ? "auto" : "explicit", s.geometry.video_t, s.geometry.frames,
                  s.wplan.window_t, window_pixel_frames(s.wplan.window_t), s.wplan.stride_t, s.wplan.overlap_t,
                  s.wplan.windows.size(), e.options.is_window_rope_global ? "global" : "local",
                  use_pin ? "pin" : "average"));
  if (s.wplan.auto_windowed) {
    const double need_gb = double(s.wplan.est_single_pass_bytes) / double(std::size_t(1) << 30);
    const double bud_gb = double(eff_budget_bytes) / double(std::size_t(1) << 30);
    const bool is_int4 = e.model.profile.precision.weights == linear::Format::int4;
    std::fprintf(stderr,
                 "tela: context windowing enabled (single-pass needs ~%.1f GiB > %.1f GiB VRAM budget; %zu windows of %df, blend=%s).%s%s\n",
                 need_gb, bud_gb, s.wplan.windows.size(), window_pixel_frames(s.wplan.window_t),
                 use_pin ? "pin" : "average",
                 cond.has_guide ? "" : " Tip: separate per-window prompt beats with `||` (or `|`) so each window gets its own prompt.",
                 is_int4 ? " Lower --size/--frames or raise --vram-budget for single-pass."
                         : " Consider --quant dit=w4a8 with an INT4/W4A4 checkpoint (~11.8 GB) or lower --size/--frames for single-pass.");
  }

  const std::vector<Prompt> win_prompts = encode_window_prompts(e, s, codecs, cond, out);
  s.wpacked = pack_windows(cond.source(), s.eff, s.eff_pack, s.wplan, e.options.is_window_rope_global, win_prompts);
  s.wpacked.base_request.dwd_adapter = e.options.dwd_adapter;
  s.wpacked.base_request.dwd_decode = e.options.dwd_decode && s.decode_video;
  s.ctx_windows.reserve(s.wplan.windows.size());
  for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
    const auto& w = s.wplan.windows[wi];
    int pin_v = 0, pin_a = 0;
    if (use_pin && wi > 0) {
      const auto& prev = s.wplan.windows[wi - 1];
      pin_v = std::clamp(prev.video_begin + prev.video_len - w.video_begin, 0, w.video_len - 1);
      if (w.audio_len > 0)
        pin_a = std::clamp(prev.audio_begin + prev.audio_len - w.audio_begin, 0, w.audio_len - 1);
    }
    s.ctx_windows.push_back({std::move(s.wpacked.windows[wi].layout), std::move(s.wpacked.windows[wi].cond_video),
                             std::move(s.wpacked.windows[wi].cond_audio), w.video_begin, w.video_len,
                             w.audio_begin, w.audio_len, w.video_weights, w.audio_weights,
                             std::move(s.wpacked.windows[wi].text), pin_v, pin_a});
  }
  const auto& br = s.wpacked.base_request;
  s.request.video_t = br.video_t, s.request.video_h = br.video_h, s.request.video_w = br.video_w;
  s.request.audio_t = br.audio_t, s.request.audio_scale = br.audio_scale;
  out.pack_ms = since_ms(mark);
}

void encode_and_pack(h3_engine& e, RenderState& s, h3_outputs& out) {
  perf::Range nvtx_encode("encode");
  if (s.eff.request) {
    s.request = read_request(s.eff.request);
    s.name = fs::path(s.eff.request).parent_path().filename().string();
    return;
  }
  s.geometry = engine::geometry(s.eff, s.eff_pack);
  if (e.options.stage2.steps > 0 &&
      (s.geometry.frames <= 1 || e.model.weights.pdd_steps > 1 || !e.model.weights.has_audio))
    throw std::runtime_error("stage2: requires Ref2VA/video render with frames >= 5");
  if (s.geometry.frames == 1) {
    s.eff_pack.audio_mode = AudioMode::none;
    s.eff.audio = nullptr, s.eff.audio_samples = 0, s.eff.audio_rate = 0, s.eff.audio_channels = 0;
  }
  if (s.relay.fn) {
    s.relay.base.frames = s.geometry.frames, s.relay.base.width = s.geometry.width, s.relay.base.height = s.geometry.height;
    s.relay.base.video_t = s.geometry.video_t, s.relay.base.video_h = s.geometry.height / 16, s.relay.base.video_w = s.geometry.width / 16;
    s.relay.emit(H3_STAGE_ENCODE_START);
  }

  Codecs& codecs = ensure_codecs(e);
  const std::size_t eff_budget_bytes = effective_budget_bytes(e);
  s.wplan = plan_windows(s.geometry.video_t, s.geometry.audio_t, s.geometry.reference_t, e.options.window_frames,
                         e.options.window_overlap, eff_budget_bytes, s.geometry.height / 16, s.geometry.width / 16);
  if (s.wplan.is_windowed() && s.eff.cfg_scale > 1.0f)
    throw std::runtime_error("pack_windows: CFG (--cfg > 1.0) is not supported with windowed MultiDiffusion; use --cfg 1.0 or increase --window-frames");
  if (s.wplan.is_windowed() && e.options.dwd_decode && s.decode_video && !e.options.dwd_adapter.empty())
    throw std::runtime_error("sampler: render_windowed does not support DWD decode; use --dwd-decode off or increase --window-frames");
  const bool has_hard_cond =
      (s.eff.first_frame != nullptr && s.eff.first_frame_width > 0 && s.eff.first_frame_height > 0) ||
      (s.eff.last_frame != nullptr && s.eff.last_frame_width > 0 && s.eff.last_frame_height > 0) ||
      s.geometry.cond_video_frames > 0 || s.geometry.cond_audio_t > 0;
  if (s.wplan.is_windowed() && has_hard_cond)
    throw std::runtime_error("pack_windows: first_frame/last_frame/cond_video/cond_audio require single-pass mode; increase --window-frames or --vram-budget");

  ScopeGuard finish_codecs{[&] { e.active_gazes = nullptr; e.active_prompt_frames = 0; codecs.finish_encode(); }};
  s.cond = encode_conditioning(e, s, codecs, out);
  pack_dit_request(e, s, codecs, s.cond, eff_budget_bytes, out);
}

void run_dit(h3_engine& e, RenderState& s, const h3_inputs& in, h3_outputs& out) {
  auto mark = Clock::now();
  if (e.model.branch_heap.is_parked()) e.model.branch_heap.restore(e.stream);
  model::Progress dit_progress{};
  auto attach_progress = [&](int packed_rows, int steps) {
    if (!s.relay.fn) return;
    auto& b = s.relay.base;
    b.steps = steps, b.frames = vae::Decoder::output_frames(s.request.video_t);
    b.width = s.request.video_w * 16, b.height = s.request.video_h * 16;
    b.video_t = s.request.video_t, b.video_h = s.request.video_h, b.video_w = s.request.video_w;
    b.packed_rows = packed_rows, b.resident_blocks = e.model.resident_blocks, b.stream_bytes = streamed_bytes(e.model);
    s.relay.emit(H3_STAGE_SAMPLE_START);
    dit_progress.ctx = &s.relay;
    dit_progress.on_block = [](void* ctx, int step, int steps_, int block, int blocks, cudaStream_t st) {
      auto* r = static_cast<ProgressRelay*>(ctx);
      h3_progress_event ev = r->base;
      ev.stage = H3_STAGE_BLOCK, ev.step = step, ev.steps = steps_, ev.block = block, ev.blocks = blocks, ev.cuda_stream = st;
      r->fn(r->ctx, &ev);
    };
    dit_progress.on_step_x0 = [](void* ctx, int step, int steps_, const float* denoised, bool is_device,
                                 int vt, int vh, int vw, double step_ms, cudaStream_t st) {
      auto* r = static_cast<ProgressRelay*>(ctx);
      r->base.dit_ms = (r->base.dit_ms < 0.0 ? 0.0 : r->base.dit_ms) + step_ms;
      h3_progress_event ev = r->base;
      ev.stage = H3_STAGE_STEP_X0, ev.step = step, ev.steps = steps_, ev.video_t = vt, ev.video_h = vh, ev.video_w = vw;
      ev.stage_ms = step_ms, ev.denoised = denoised, ev.is_device = is_device ? 1 : 0, ev.cuda_stream = st;
      r->fn(r->ctx, &ev);
    };
    e.model.progress = &dit_progress;
  };
  ScopeGuard detach_progress{[&] { e.model.progress = nullptr; }};

  if (!s.wplan.is_windowed()) {
    const AudioMode dec_audio_mode = s.decode_audio ? s.eff_pack.audio_mode : AudioMode::none;
    const bool dec_partial_forced = is_partial_forced_cond_audio(in, s.geometry, dec_audio_mode);
    const std::size_t stage_bytes =
        (in.request || !s.decode_video || (s.request.dwd_decode && !s.request.dwd_adapter.empty()))
            ? 0
            : ensure_codecs(e).decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w,
                                                    s.request.audio_t, dec_audio_mode, dec_partial_forced);
    model::prepare(e.model, s.request, s.eff_attn, stage_bytes, e.stream);
    CUDA_CHECK(cudaStreamSynchronize(e.stream));
    out.restore_ms = since_ms(mark);
    attach_progress(s.request.layout.rows, std::max(1, int(s.request.sigmas.size()) - 1));
    mark = Clock::now();
    e.result = model::render(e.model, s.request, s.eff_attn, e.stream);
  } else {
    plan::Settings win_attn = s.eff_attn;
    win_attn.reuse_blocks = 0, win_attn.reuse_adaptive = false;
    if (win_attn.step_cache == plan::StepCache::reuse) win_attn.step_cache = plan::StepCache::off;
    model::prepare(e.model, model::make_window_request(s.wpacked.base_request, s.ctx_windows), win_attn, 0, e.stream);
    CUDA_CHECK(cudaStreamSynchronize(e.stream));
    out.restore_ms = since_ms(mark);
    attach_progress(s.ctx_windows[0].layout.rows, std::max(1, int(s.wpacked.base_request.sigmas.size()) - 1));
    mark = Clock::now();
    e.result = model::render_windowed(e.model, s.wpacked.base_request, s.ctx_windows, win_attn, e.stream);
  }
  out.sample_ms = since_ms(mark);
  s.dit_peak_bytes = e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity();
}

void run_steppe_upscale(h3_engine& e, RenderState& s) {
  const SteppeOptions& so = e.options.steppe;
  if (!e.result.dwd_frames.empty() || s.request.video_t <= 1)
    throw std::runtime_error("steppe: requires video latent output (not single-image / DWD mode)");
  const int t_in = s.request.video_t, h_in = s.request.video_h, w_in = s.request.video_w;
  const std::size_t expected = std::size_t(24) * t_in * h_in * w_in;
  if (e.result.video.size() != expected)
    throw std::runtime_error("steppe: source latent size mismatch before upscaling");
  const steppe::SteppeH3Info info = steppe::read_h3_video_info(so.model);
  const std::size_t need = steppe::estimate_vram_bytes(info.config, t_in, h_in, w_in, so.spatial, so.temporal,
                                                      so.temporal_window, so.temporal_context);
  e.model.arena.release();
  ensure_vram(e, need, std::size_t(512) << 20, "steppe_vram");

  steppe::SteppeH3Params sp;
  sp.spatial = so.spatial;
  sp.temporal = so.temporal;
  sp.hff = so.hff;
  sp.guidance = so.guidance;
  sp.negative_hff = so.negative_hff;
  sp.steps = so.steps;
  sp.shift = so.shift;
  sp.noise_scale = so.noise_scale;
  sp.seed = so.seed.value_or(s.eff.seed);
  sp.temporal_window = so.temporal_window;
  sp.temporal_context = so.temporal_context;

  const steppe::SteppeH3Output up = steppe::upscale_h3_video(so.model, e.result.video, t_in, h_in, w_in, sp, e.stream);
  s.upscale_peak_bytes = e.model.heap.mapped() + e.model.branch_heap.mapped() + up.peak_vram_bytes;
  e.result.video = std::move(up.video);
  s.request.video_t = up.t_out;
  s.request.video_h = up.h_out;
  s.request.video_w = up.w_out;
  if (s.relay.fn) {
    s.relay.base.frames = vae::Decoder::output_frames(up.t_out);
    s.relay.base.width = up.w_out * 16;
    s.relay.base.height = up.h_out * 16;
    s.relay.base.video_t = up.t_out;
    s.relay.base.video_h = up.h_out;
    s.relay.base.video_w = up.w_out;
  }
  log("steppe", std::format("{}x{}x{} -> {}x{}x{} mode={} steps={} hff={:.2f} elapsed_ms={:.1f} peak_vram_mb={:.1f} fps={:.1f}->{:.1f}",
                            t_in, h_in * 16, w_in * 16, up.t_out, up.h_out * 16, up.w_out * 16,
                            up.mode_index == 0 ? "spatiotemporal" : (up.mode_index == 1 ? "spatial" : "temporal"),
                            up.steps_run, double(so.hff), up.elapsed_ms,
                            double(up.peak_vram_bytes) / (1024.0 * 1024.0),
                            e.options.fps, e.options.fps * (so.temporal ? 2.0 : 1.0)));
}

std::vector<float> upscale_latent(h3_engine& e, RenderState& s, lms_upscaler::Target target) {
  perf::Range nvtx_lms("stage2_latent_relay");
  const lms_upscaler::Shape source{model::latent_channels, s.request.video_t, s.request.video_h, s.request.video_w};
  e.model.arena.release();
  const lms_upscaler::Model upscaler(e.options.latent_upscaler, e.options.latent_upscaler_precision);
  const bool chunking = e.options.latent_upscaler_chunking;
  const std::size_t bytes = upscaler.vram_bytes(source, target, chunking);
  if (bytes > 0) {
    constexpr std::size_t headroom_bytes = std::size_t(512) << 20;
    const std::size_t budget = effective_budget_bytes(e);
    if (bytes > budget || headroom_bytes > budget - bytes)
      throw std::runtime_error("latent-upscaler: insufficient VRAM for inference; reduce resolution or enable temporal chunking");
    ensure_vram(e, bytes, headroom_bytes, "lms_upscale_vram");
    s.upscale_peak_bytes = e.model.heap.mapped() + e.model.branch_heap.mapped() + bytes;
  }
  // h3_upscaler_lms_v0.1.safetensors declares latent_contract=h3_vae_normalized_then_mean_std_normalized_again
  // and LBH minimax_h3_latent_upscaler_3d.py:585,592 always applies (x - mean) / std and * std + mean around the net.
  return upscaler.upscale(e.result.video, source, target, chunking, e.stream, lms_upscaler::Domain::vae_raw);
}

void decode_outputs(h3_engine& e, RenderState& s, h3_outputs& out, double output_fps = 24.0) {
  Codecs& codecs = ensure_codecs(e);
  const AudioMode dec_audio_mode = s.decode_audio ? s.eff_pack.audio_mode : AudioMode::none;
  const bool dec_partial_forced = is_partial_forced_cond_audio(s.eff, s.geometry, dec_audio_mode);
  const std::size_t decode_scratch =
      s.decode_video && e.result.dwd_frames.empty()
          ? codecs.decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w, s.request.audio_t,
                                        dec_audio_mode, dec_partial_forced)
          : codecs.audio_decode_scratch_bytes(s.request.audio_t, dec_audio_mode, dec_partial_forced);
  if (decode_scratch > e.model.arena.capacity())
    ensure_vram(e, decode_scratch, std::size_t(256) << 20, "decode_vram");
  if (s.relay.fn) {
    s.relay.base.dit_ms = e.result.refiner_ms + std::accumulate(e.result.step_ms.begin(), e.result.step_ms.end(), 0.0);
    s.relay.emit(H3_STAGE_DECODE_START);
  }
  const auto mark = Clock::now();
  {
    perf::Range nvtx_vae(s.decode_video ? "vae_decode" : "audio_decode");
    e.decoded = codecs.decode(e.result, s.request, s.eff, s.geometry, e.model.arena, e.stream, dec_audio_mode,
                              output_fps, s.decode_video);
  }
  out.decode_ms = since_ms(mark);
  if (s.relay.fn) {
    s.relay.base.decode_ms = out.decode_ms;
    if (!e.decoded.frames.empty() && e.decoded.frame_count > 0 && e.decoded.width > 0 && e.decoded.height > 0) {
      const int idx = e.decoded.frame_count / 2;
      const std::size_t fbytes = std::size_t(e.decoded.width) * std::size_t(e.decoded.height) * 3;
      if (std::size_t(idx + 1) * fbytes <= e.decoded.frames.size()) {
        s.relay.base.decoded_rgb = e.decoded.frames.data() + std::size_t(idx) * fbytes;
        s.relay.base.decoded_w = e.decoded.width, s.relay.base.decoded_h = e.decoded.height;
      }
    }
    s.relay.emit(H3_STAGE_DECODE_DONE, out.decode_ms);
  }
  out.frames = e.decoded.frames.empty() ? nullptr : e.decoded.frames.data();
  out.frame_count = e.decoded.frame_count, out.width = e.decoded.width, out.height = e.decoded.height;
  out.audio = e.decoded.audio.empty() ? nullptr : e.decoded.audio.data();
  out.audio_samples = int(e.decoded.audio.size() / 2), out.audio_rate = e.decoded.audio_rate;
}

}

h3_engine* open(const char* const* pairs, int count, h3_progress_fn progress_fn, void* progress_ctx) {
  const auto start = Clock::now();
  auto e = std::make_unique<h3_engine>();
  e->options = parse_options(pairs, count, {});
  e->progress_fn = progress_fn, e->progress_ctx = progress_ctx;
  CUDA_CHECK(cudaSetDevice(e->options.device));
  e->gpu_name = short_gpu_name(e->options.device);
  e->model.profile = gpu::pick(gpu::read(e->options.device), e->options.overrides);
  CUDA_CHECK(cudaStreamCreate(&e->stream));
  e->model.plan = plan::open(effective_attention(e->options));
  load_weights(*e);
  if (e->options.is_preload_codecs) ensure_codecs(*e);
  if (e->options.preview != PreviewMode::on && !progress_fn) write_banner(*e, since_ms(start) / 1000);
  return e.release();
}

void set(h3_engine& e, const char* const* pairs, int count) {
  const Options next = parse_options(pairs, count, e.options);
  CUDA_CHECK(cudaSetDevice(next.device));
  const gpu::Profile profile = gpu::pick(gpu::read(next.device), next.overrides);

  const std::vector<lora::File> next_eff = effective_loras(next, has_dit_adapter_tensors(next.dwd_adapter));
  const std::vector<lora::File> cur_eff = effective_loras(e.options, has_dit_adapter_tensors(e.options.dwd_adapter));

  const bool device_changed = next.device != e.options.device;
  const bool is_reload = !e.is_ready || next.checkpoint != e.options.checkpoint || device_changed ||
                         next.w4a4_weights != e.options.w4a4_weights || next.dwd_adapter != e.options.dwd_adapter ||
                         next.vram_budget != e.options.vram_budget ||
                         profile.precision.weights != e.model.profile.precision.weights ||
                         !same(loras_with(next_eff, lora::Apply::fold), loras_with(cur_eff, lora::Apply::fold));
  const bool is_rebranch = !same(loras_with(next_eff, lora::Apply::branch), loras_with(cur_eff, lora::Apply::branch));
  const bool is_replan = !(effective_attention(next) == effective_attention(e.options));
  const bool is_recodecs = !same_codecs(next, e.options);
  const bool is_preload_changed = next.is_preload_codecs != e.options.is_preload_codecs;
  const bool is_ref_lora_changed = next.codec_opsd.is_enabled != e.options.codec_opsd.is_enabled ||
                                   next.codec_opsd.lora != e.options.codec_opsd.lora ||
                                   next.codec_opsd.lora_strength != e.options.codec_opsd.lora_strength;
  const bool is_recache = is_recodecs || identity_of(next) != identity_of(e.options);

  const Options before = e.options;
  const gpu::Profile prev_profile = e.model.profile;
  const std::string prev_gpu = e.gpu_name;
  bool switched_device = false, replaced_plan = false;

  try {
    e.model.profile = profile;
    if (device_changed) {
      switch_device_and_plan(e, before.device, next.device, effective_attention(next));
      switched_device = replaced_plan = true;
    } else {
      if (is_replan) { plan::close(e.model.plan); e.model.plan = plan::open(effective_attention(next)); replaced_plan = true; }
      if (is_recodecs) e.codecs.reset();
    }
    e.options = next, e.model.vram_budget = next.vram_budget;
    if (is_reload) {
      load_weights(e);
    } else {
      if (is_rebranch) { e.stack = lora::open(next_eff, model::lora_targets()); model::attach_branches(e.model, e.stack, e.stream); }
      if (is_ref_lora_changed) load_ref_lora(e);
      if (is_recache) e.cache = make_cache(e);
    }
    if (!is_recodecs && is_preload_changed) {
      if (e.codecs) e.codecs->configure(e.options.vram_budget, e.options.is_preload_codecs);
      else if (e.options.is_preload_codecs) ensure_codecs(e);
    } else if (is_recodecs && e.options.is_preload_codecs) {
      ensure_codecs(e);
    }
  } catch (...) {
    e.options = before, e.model.vram_budget = before.vram_budget, e.model.profile = prev_profile, e.gpu_name = prev_gpu;
    if (is_reload) e.is_ready = false;
    try {
      if (switched_device) switch_device_and_plan(e, next.device, before.device, effective_attention(before));
      else if (replaced_plan) { plan::close(e.model.plan); e.model.plan = plan::open(effective_attention(before)); }
    } catch (...) { e.is_ready = false; }
    throw;
  }
}

void run_stage2(h3_engine& e, RenderState& s1, const h3_inputs& in, h3_outputs& out) {
  const bool use_lms = !e.options.latent_upscaler.empty();
  if ((!use_lms && e.decoded.frames.empty()) || e.decoded.frame_count != s1.geometry.frames)
    throw std::runtime_error("stage2: unexpected Stage-1 decoded frame count");

  const Stage2Options& st2 = e.options.stage2;
  const int frame_count = e.decoded.frame_count;
  const int s1_steps = int(e.result.step_ms.size());
  const double s1_refiner_ms = e.result.refiner_ms;
  const double s1_dit_ms = s1_refiner_ms + std::accumulate(e.result.step_ms.begin(), e.result.step_ms.end(), 0.0);
  std::vector<double> s1_step_ms = std::move(e.result.step_ms);
  std::vector<float> s1_audio_latent = std::move(e.result.audio);
  if (!use_lms) e.result = {};

  double cooldown_ms = 0.0;
  if (st2.cooldown_s > 0.0) {
    CUDA_CHECK(cudaStreamSynchronize(e.stream));
    log("stage2_cooldown", std::format("sleeping {:.1f}s before Stage-2 encode/DiT", st2.cooldown_s));
    const auto cd_t0 = Clock::now();
    std::this_thread::sleep_for(std::chrono::duration<double>(st2.cooldown_s));
    cooldown_ms = since_ms(cd_t0);
  }

  std::vector<float> s1_audio = std::move(e.decoded.audio);
  const int s1_audio_rate = e.decoded.audio_rate;

  int w2 = st2.width, h2 = st2.height;
  const double mp2 = st2.megapixels > 0.0 ? st2.megapixels : 2.0;
  const auto up_t0 = Clock::now();
  std::vector<std::uint8_t> upscaled_rgb;
  std::vector<float> vid2_latent;
  if (use_lms) {
    const int h = s1.request.video_h, w = s1.request.video_w;
    const lms_upscaler::Target size =
        w2 > 0 && h2 > 0 ? lms_upscaler::target(h, w, w2, h2) : lms_upscaler::target_mp(h, w, mp2);
    if (size.width % 32 != 0 || size.height % 32 != 0)
      throw std::runtime_error("stage2: the aligned latent-upscaler target must be at least 32 pixels on each axis");
    w2 = size.width, h2 = size.height;
    vid2_latent = upscale_latent(e, s1, size);
  } else {
    if (w2 == 0 || h2 == 0)
      std::tie(w2, h2) = fit_megapixels(s1.geometry.width, s1.geometry.height, mp2, 32);
    upscaled_rgb = vae::resize_frames_lanczos(e.decoded.frames.data(), frame_count, e.decoded.width, e.decoded.height,
                                              w2, h2);
  }
  const double upscale_ms = since_ms(up_t0);
  e.result = {};
  e.decoded = {};

  Codecs& codecs = ensure_codecs(e);
  const AudioMode s2_audio_mode = (s1.geometry.audio_t <= 0) ? AudioMode::none : s1.eff_pack.audio_mode;
  const bool s2_partial_forced = is_partial_forced_cond_audio(in, s1.geometry, s2_audio_mode);
  const bool s2_gen_audio = (s2_audio_mode == AudioMode::generate || s2_partial_forced);
  const std::size_t expected_audio_floats =
      std::size_t(model::audio_in) * model::audio_streams * std::size_t(std::max(0, s1.geometry.audio_t));
  const bool reuse_s1_audio_latent =
      (s2_gen_audio && s1.geometry.audio_t > 0 && s1_audio_latent.size() == expected_audio_floats);
  if (reuse_s1_audio_latent && s1.request.audio_scale != 1.f && s1.request.audio_scale != 0.f) {
    const float inv = 1.f / s1.request.audio_scale;
    for (float& v : s1_audio_latent) v *= inv;
  }
  const bool need_audio_enc =
      (!reuse_s1_audio_latent && s2_gen_audio && s1.geometry.audio_t > 0 && !s1_audio.empty());

  const auto enc2_t0 = Clock::now();
  if (!use_lms) {
    ensure_vram(e, codecs.stage2_encode_scratch_bytes(frame_count, h2, w2, need_audio_enc ? s1.geometry.audio_t : 0),
                std::size_t(512) << 20, "stage2_encode_vram");
    vid2_latent = codecs.encode_video_frames(upscaled_rgb, frame_count, h2, w2, e.model.arena, e.stream).latent;
    std::vector<std::uint8_t>().swap(upscaled_rgb);
  } else if (need_audio_enc) {
    ensure_vram(e, codecs.encode_scratch_bytes(s1.geometry, false, false, false, true),
                std::size_t(512) << 20, "stage2_audio_encode_vram");
  }
  Sound snd2;
  if (need_audio_enc) snd2 = codecs.encode_pcm_audio(s1_audio, s1_audio_rate, s1.geometry.audio_t, e.model.arena, e.stream);
  const double s2_encode_ms = since_ms(enc2_t0);

  RenderState s2;
  s2.eff = s1.eff;
  s2.eff.width = w2, s2.eff.height = h2;
  s2.eff.seed = st2.seed.value_or(s1.eff.seed ^ 0x9E3779B97F4A7C15ULL);
  if (st2.cfg_scale) s2.eff.cfg_scale = *st2.cfg_scale;

  s2.eff_pack = s1.eff_pack;
  s2.eff_pack.sampler = st2.sampler;
  s2.eff_pack.scheduler = st2.scheduler;
  s2.eff_pack.denoise = st2.denoise;
  s2.eff_pack.extend_sigmas = st2.extend_sigmas;
  if (st2.shift_video) s2.eff_pack.shift_video = *st2.shift_video;
  if (st2.shift_audio) s2.eff_pack.shift_audio = *st2.shift_audio;
  s2.eff_pack.knots = st2.knots;
  s2.eff_attn = s1.eff_attn;
  if (st2.spark_warmup) s2.eff_attn.warmup = *st2.spark_warmup;
  s2.geometry = s1.geometry;
  s2.geometry.width = w2, s2.geometry.height = h2;
  s2.decode_audio = s1_audio.empty();
  s2.relay = s1.relay;

  const Encoded* s2_cond_ptr = &s1.cond.source();
  std::optional<Encoded> s2_cfg_owner;
  const bool has_cond_visual =
      (in.first_frame != nullptr && in.first_frame_width > 0 && in.first_frame_height > 0) ||
      (in.last_frame != nullptr && in.last_frame_width > 0 && in.last_frame_height > 0) ||
      (s1.geometry.cond_video_frames > 0 && in.cond_video != nullptr);
  if (has_cond_visual) {
    if (use_lms)
      ensure_vram(e, codecs.encode_scratch_bytes(s2.geometry, false, false, false, false, true),
                  std::size_t(512) << 20, "stage2_cond_video_vram");
    s2_cfg_owner = *s2_cond_ptr;
    CondVideoEncoded cv2 = codecs.encode_cond_video(s2.eff, s2.geometry, e.model.arena, e.stream);
    s2_cfg_owner->first_frame = std::move(cv2.first_frame);
    s2_cfg_owner->cond_video = std::move(cv2.cond_video);
    s2_cfg_owner->last_frame = std::move(cv2.last_frame);
    s2_cond_ptr = &*s2_cfg_owner;
  }
  if (s2.eff.cfg_scale > 1.0f && s2_cond_ptr->prompt_neg.states.empty()) {
    h3_inputs neg_in = s2.eff;
    neg_in.prompt = s2.eff.prompt_neg ? s2.eff.prompt_neg : "";
    ensure_vram(e, codecs.encode_scratch_bytes(s1.geometry, true, false, false, false), std::size_t(512) << 20);
    if (!s2_cfg_owner) s2_cfg_owner = *s2_cond_ptr;
    s2_cfg_owner->prompt_neg = codecs.encode_prompt(
        neg_in, s1.geometry, e.model.arena, e.stream, e.options.is_cache,
        (s1.cond.gazes && e.options.codec_opsd.is_vlm_drop) ? &*s1.cond.gazes : nullptr, false, picture_label_of(e));
    s2_cond_ptr = &*s2_cfg_owner;
  }

  const std::size_t eff_budget_bytes = effective_budget_bytes(e);
  const WindowPlan s2_wplan =
      plan_windows(s2.geometry.video_t, s2.geometry.audio_t, s1.cond.has_guide ? s2.geometry.reference_t : 0,
                   e.options.window_frames, e.options.window_overlap, eff_budget_bytes, h2 / 16, w2 / 16);
  if (s2_wplan.is_windowed())
    throw std::runtime_error("stage2: windowed MultiDiffusion is not supported for Stage-2 refinement; raise --vram-budget");

  const auto pk2_t0 = Clock::now();
  const std::span<const float> s2_clean_audio =
      reuse_s1_audio_latent ? std::span<const float>(s1_audio_latent) : std::span<const float>(snd2.target);
  s2.request = pack_with_geometry(*s2_cond_ptr, s2.geometry, s2.eff, s2.eff_pack,
                                  {.clean_video = vid2_latent, .clean_audio = s2_clean_audio});
  std::vector<float>().swap(vid2_latent);
  s2.request.dwd_adapter = e.options.dwd_adapter;
  s2.request.dwd_decode = e.options.dwd_decode;
  h3_outputs s2_out{};
  s2_out.pack_ms = since_ms(pk2_t0);

  if (s2.relay.fn) {
    s2.relay.base.frames = s2.geometry.frames, s2.relay.base.width = w2, s2.relay.base.height = h2;
    s2.relay.base.video_t = s2.geometry.video_t, s2.relay.base.video_h = h2 / 16, s2.relay.base.video_w = w2 / 16;
  }

  run_dit(e, s2, in, s2_out);
  decode_outputs(e, s2, s2_out, e.options.fps);

  if (!s1_audio.empty()) {
    e.decoded.audio = std::move(s1_audio);
    e.decoded.audio_rate = s1_audio_rate;
  }
  out.audio = e.decoded.audio.empty() ? nullptr : e.decoded.audio.data();
  out.audio_samples = int(e.decoded.audio.size() / 2);
  out.audio_rate = e.decoded.audio_rate;

  const int s2_steps = int(e.result.step_ms.size());
  const double s2_dit_ms = e.result.refiner_ms + std::accumulate(e.result.step_ms.begin(), e.result.step_ms.end(), 0.0);

  log("stage1", std::format("{}x{} steps={} video_decode={} encode_ms={:.1f} sample_ms={:.1f} decode_ms={:.1f} dit_ms={:.1f}",
                            s1.geometry.width, s1.geometry.height, s1_steps, s1.decode_video ? "on" : "off",
                            out.encode_ms, out.sample_ms, out.decode_ms, s1_dit_ms));
  log("stage2", std::format("{}x{} steps={} denoise={:.2f} spark_warmup={:.2f} audio_reuse={} cooldown_ms={:.1f} "
                            "upscale={} upscale_ms={:.1f} encode_ms={:.1f} pack_ms={:.1f} "
                            "restore_ms={:.1f} sample_ms={:.1f} decode_ms={:.1f} dit_ms={:.1f}",
                            w2, h2, s2_steps, s2.eff_pack.denoise, s2.eff_attn.warmup, reuse_s1_audio_latent ? 1 : 0,
                            cooldown_ms, use_lms ? "lms" : "lanczos", upscale_ms, s2_encode_ms, s2_out.pack_ms,
                            s2_out.restore_ms, s2_out.sample_ms, s2_out.decode_ms, s2_dit_ms));

  s1_step_ms.insert(s1_step_ms.end(), e.result.step_ms.begin(), e.result.step_ms.end());
  e.result.step_ms = std::move(s1_step_ms);
  e.result.refiner_ms += s1_refiner_ms;
  s1.request.video_t = s2.request.video_t, s1.request.video_h = s2.request.video_h, s1.request.video_w = s2.request.video_w;
  s1.dit_peak_bytes = std::max(s1.dit_peak_bytes, s2.dit_peak_bytes);
  out.encode_ms += upscale_ms + s2_encode_ms;
  out.pack_ms += s2_out.pack_ms;
  out.restore_ms += s2_out.restore_ms;
  out.sample_ms += s2_out.sample_ms;
  out.decode_ms += s2_out.decode_ms;
  out.frames = s2_out.frames;
  out.frame_count = s2_out.frame_count, out.width = s2_out.width, out.height = s2_out.height;
}

void render(h3_engine& e, const h3_inputs& in, h3_outputs& out) {
  if (!e.is_ready) throw std::runtime_error("the engine has no weights loaded: the last h3_set failed, set valid options again");
  check_inputs(in);
  if (e.options.stage2.steps > 0 && in.request) throw std::runtime_error("stage2: cannot be combined with --request replay");
  CUDA_CHECK(cudaSetDevice(e.options.device));
  const auto start = Clock::now();
  out = {};
  perf::state().reset();

  RenderState s;
  s.eff = in, s.eff_pack = e.options.pack, s.eff_attn = effective_attention(e.options);
  s.decode_video = e.options.latent_upscaler.empty();
  if (s.eff.frames == 0 && (e.model.weights.pdd_steps > 1 || !e.model.weights.has_audio)) s.eff.frames = 1;
  if (s.eff.cfg_scale <= 0.f && e.options.cfg_scale > 0.f) s.eff.cfg_scale = e.options.cfg_scale;
  if (!s.eff.prompt_neg && !e.options.prompt_neg.empty()) s.eff.prompt_neg = e.options.prompt_neg.c_str();
  if (s.eff_pack.audio_mode == AudioMode::forced && !s.eff.audio && !e.options.has_explicit_audio_mode)
    s.eff_pack.audio_mode = AudioMode::generate;
  if (s.eff_pack.audio_mode == AudioMode::none) s.eff.audio = nullptr, s.eff.audio_samples = s.eff.audio_rate = s.eff.audio_channels = 0;

  if (e.progress_fn) {
    s.relay.fn = e.progress_fn, s.relay.ctx = e.progress_ctx;
    auto& b = s.relay.base;
    b.steps = e.options.pack.knots.size() > 1 ? int(e.options.pack.knots.size()) - 1 : 6;
    b.blocks = b.total_blocks = model::block_count, b.resident_blocks = e.model.resident_blocks;
    b.is_spark = s.eff_attn.variant == plan::Variant::spark ? 1 : 0, b.spark_topk = s.eff_attn.topk;
    b.cc = e.model.profile.facts.cc, b.gpu_name = e.gpu_name.c_str(), b.quant = quant_label(e.model.profile.precision);
    b.vram_budget = e.options.vram_budget, b.encode_ms = b.dit_ms = b.decode_ms = -1.0, b.cuda_stream = e.stream;
  }

  encode_and_pack(e, s, out);
  run_dit(e, s, in, out);
  if (e.options.steppe.upscale) run_steppe_upscale(e, s);
  const double out_fps = e.options.fps * ((e.options.steppe.upscale && e.options.steppe.temporal) ? 2.0 : 1.0);
  e.decoded = {};
  e.decoded.fps = out_fps;
  if (!in.request) decode_outputs(e, s, out, out_fps);
  if (e.options.stage2.steps > 0) run_stage2(e, s, in, out);

  out.peak_bytes = std::max({s.dit_peak_bytes, s.upscale_peak_bytes,
                             e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity()});
  if (e.model.profile.residency == gpu::Residency::park) park_heaps(e);

  out.latent = e.result.video.empty() ? nullptr : e.result.video.data(), out.latent_floats = e.result.video.size();
  out.step_ms = e.result.step_ms.empty() ? nullptr : e.result.step_ms.data(), out.steps = int(e.result.step_ms.size());

  const double dit_ms = e.result.refiner_ms + std::accumulate(e.result.step_ms.begin(), e.result.step_ms.end(), 0.0);
  const double total_ms = since_ms(start);
  if (!in.request && !s.relay.fn) {
    log("stages", std::format("prompt_ms={:.1f} sheet_ms={:.1f} guide_ms={:.1f} sound_ms={:.1f} pack_ms={:.1f} "
                              "restore_ms={:.1f} sample_ms={:.1f} decode_ms={:.1f}",
                              s.prompt_ms, s.sheet_ms, s.guide_ms, s.sound_ms, out.pack_ms, out.restore_ms, out.sample_ms, out.decode_ms));
  }
  if (s.relay.fn) { s.relay.base.dit_ms = dit_ms; s.relay.emit(H3_STAGE_DONE, total_ms); }

  const int frames = vae::Decoder::output_frames(s.request.video_t);
  const double line_fps = e.decoded.fps > 0.0 ? e.decoded.fps : 24.0;
  RenderLine line{.name = s.name, .output_s = frames <= 1 ? 0.0 : frames / line_fps,
                  .megapixels = double(s.request.video_h) * 16 * s.request.video_w * 16 / (1024.0 * 1024.0),
                  .total_s = total_ms / 1000, .dit_s = dit_ms / 1000, .encode_s = {}, .decode_s = {}, .joules = {}, .frames = frames};
  if (!in.request) line.encode_s = out.encode_ms / 1000, line.decode_s = out.decode_ms / 1000, line.vae = e.decoded.vae_label;
  write_text(render_line(line));
  perf::state().emit(model::block_count - e.model.resident_blocks, model::block_count,
                     in.request ? 0.0 : out.encode_ms, dit_ms, in.request ? 0.0 : out.decode_ms, total_ms);
}

void free_vram(h3_engine& e) {
  CUDA_CHECK(cudaSetDevice(e.options.device));
  if (e.stream) CUDA_CHECK(cudaStreamSynchronize(e.stream));
  park_heaps(e);
  e.codecs.reset();
  if (e.stream) CUDA_CHECK(cudaStreamSynchronize(e.stream));
}

void quantize_checkpoint(const char* const* options, int count, const char* out_path, h3_progress_fn fn, void* ctx) {
  if (!out_path || !*out_path) throw std::runtime_error("h3_quantize_checkpoint: out_path must not be empty");
  const Options opts = parse_options(options, count, {});
  check_file(opts.checkpoint, "checkpoint");
  for (const lora::File& lf : opts.loras) check_file(lf.path, "LoRA");
  if (!opts.dwd_adapter.empty()) check_file(opts.dwd_adapter, "DWD adapter");
  CUDA_CHECK(cudaSetDevice(opts.device));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opts.device));
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  ScopeGuard destroy_stream{[&] { if (stream) cudaStreamDestroy(stream); }};
  const bool dwd_has_dit = has_dit_adapter_tensors(opts.dwd_adapter);
  const std::vector<lora::File> eff_loras = effective_loras(opts, dwd_has_dit);
  const lora::Stack stack = lora::open(eff_loras, model::lora_targets());
  model::W4A4LoadOptions w4a4_opts{
      .w4a4_weights = opts.w4a4_weights, .act_scales = {}, .fold_loras = loras_with(eff_loras, lora::Apply::fold),
      .adapter_overlay = dwd_has_dit ? opts.dwd_adapter : fs::path{}, .vram_budget = opts.vram_budget,
      .on_calibrate = make_calibrate_cb(fn, ctx, prop.major * 10 + prop.minor, parse::clean_gpu_name(prop.name),
                                        opts.vram_budget, stream, fs::path(out_path).filename().string()),
  };
  model::export_self_contained_w4a4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

}
