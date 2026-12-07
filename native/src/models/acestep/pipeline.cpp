#include "models/acestep/pipeline.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "models/acestep/ops.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::acestep {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::filesystem::path resolve_model_path(const std::filesystem::path& base, const std::filesystem::path& spec,
                                         const char* fallback_name, bool required) {
  std::error_code ec;
  if (!spec.empty()) {
    if (std::filesystem::exists(spec, ec)) return std::filesystem::weakly_canonical(spec, ec);
    if (!base.empty() && spec.is_relative() && std::filesystem::exists(base / spec, ec)) {
      return std::filesystem::weakly_canonical(base / spec, ec);
    }
    throw std::runtime_error("acestep: checkpoint path not found: " + spec.string());
  }
  if (!base.empty() && fallback_name && *fallback_name) {
    const auto cand = base / fallback_name;
    if (std::filesystem::exists(cand, ec)) return std::filesystem::weakly_canonical(cand, ec);
  }
  if (required) {
    throw std::runtime_error(std::string("acestep: required checkpoint missing (fallback=") +
                             (fallback_name ? fallback_name : "") + ")");
  }
  return {};
}

std::string format_instruction(std::string_view instr) {
  std::string s(instr);
  if (s.empty() || s.back() != ':') s.push_back(':');
  return s;
}

std::string build_meta_string(const GeneratedMetadata& meta, double duration_s) {
  const std::string bpm_s = meta.bpm.has_value() ? std::to_string(*meta.bpm) : "N/A";
  const std::string ts_s = meta.timesignature.empty() ? "N/A" : meta.timesignature;
  const std::string ks_s = meta.keyscale.empty() ? "N/A" : meta.keyscale;
  const int dur_i = std::max(1, static_cast<int>(std::lround(duration_s)));
  return "- bpm: " + bpm_s + "\n- timesignature: " + ts_s + "\n- keyscale: " + ks_s +
         "\n- duration: " + std::to_string(dur_i) + " seconds\n";
}

// Convert planar [C, T] f32 -> interleaved [T, C] bf16
std::vector<__nv_bfloat16> planar_f32_to_interleaved_bf16(const float* planar, int C, int T) {
  std::vector<__nv_bfloat16> out(std::size_t(T) * C);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < C; ++c) {
      out[std::size_t(t) * C + c] = __float2bfloat16_rn(planar[std::size_t(c) * T + t]);
    }
  }
  return out;
}

// Convert interleaved [T, C] bf16 -> planar [C, T] f32
std::vector<float> interleaved_bf16_to_planar_f32(const __nv_bfloat16* inter, int T, int C) {
  std::vector<float> out(std::size_t(C) * T);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < C; ++c) {
      out[std::size_t(c) * T + t] = __bfloat162float(inter[std::size_t(t) * C + c]);
    }
  }
  return out;
}

std::vector<float> prepare_ref_audio_30s(const h3::audio_codec::AudioBuffer& raw) {
  auto norm = h3::audio_codec::normalize_stereo_48k(raw);
  constexpr int k_target = 30 * 48000;
  constexpr int k_seg = 10 * 48000;
  std::vector<float> tiled = std::move(norm.planar);
  int frames = norm.frames;
  if (frames <= 0) return {};
  if (frames < k_target) {
    const int reps = (k_target + frames - 1) / frames;
    std::vector<float> rep(std::size_t(2) * frames * reps);
    for (int c = 0; c < 2; ++c) {
      for (int r = 0; r < reps; ++r) {
        std::copy_n(tiled.data() + std::size_t(c) * frames, frames,
                    rep.data() + std::size_t(c) * (frames * reps) + std::size_t(r) * frames);
      }
    }
    tiled = std::move(rep);
    frames *= reps;
  }
  // Extract 3 evenly spaced 10s segments matching handler.py (front, middle, back).
  const int seg_sz = frames / 3;
  const int s0 = std::max(0, (seg_sz - k_seg) / 2);
  const int s1 = seg_sz + std::max(0, (seg_sz - k_seg) / 2);
  const int s2 = 2 * seg_sz + std::max(0, (frames - 2 * seg_sz - k_seg) / 2);
  std::vector<float> out(std::size_t(2) * k_target);
  const int starts[3] = {s0, s1, s2};
  for (int c = 0; c < 2; ++c) {
    const float* ch = tiled.data() + std::size_t(c) * frames;
    float* dst = out.data() + std::size_t(c) * k_target;
    for (int p = 0; p < 3; ++p) {
      const int avail = std::max(0, std::min(k_seg, frames - starts[p]));
      if (avail > 0) std::copy_n(ch + starts[p], avail, dst + std::size_t(p) * k_seg);
    }
  }
  return out;
}

std::size_t estimate_model_bytes(const std::filesystem::path& dir, bool is_lm) {
  std::error_code ec;
  std::size_t total = 0;
  if (std::filesystem::exists(dir, ec)) {
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
      if (ent.path().extension() == ".safetensors") total += static_cast<std::size_t>(ent.file_size(ec));
    }
  }
  if (total == 0) return is_lm ? (4ull << 30) : (12ull << 30);
  // Estimate BF16 size; FP32 weights shrink by ~0.55x on GPU; add workspace headroom.
  const bool fp32_shards = (total > (14ull << 30));
  const std::size_t est_w = fp32_shards ? (total / 2) : total;
  return est_w + (is_lm ? (2ull << 30) : (1536ull << 20));
}

double used_vram_mb(int dev) {
  CUDA_CHECK(cudaSetDevice(dev));
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

}  // namespace

AceStepPipeline::~AceStepPipeline() {
  unload();
  if (stream_ != nullptr) {
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

void AceStepPipeline::ensure_stream() {
  CUDA_CHECK(cudaSetDevice(cfg_.device));
  if (stream_ == nullptr) CUDA_CHECK(cudaStreamCreate(&stream_));
}

namespace {
bool same_resolved_path(const std::filesystem::path& a, const std::filesystem::path& b) {
  if (a.empty() && b.empty()) return true;
  if (a.empty() != b.empty()) return false;
#ifdef _WIN32
  std::string sa = a.lexically_normal().string();
  std::string sb = b.lexically_normal().string();
  for (char& c : sa) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  for (char& c : sb) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return sa == sb;
#else
  return a.lexically_normal() == b.lexically_normal();
#endif
}
}  // namespace

void AceStepPipeline::configure(const PipelineLoadConfig& cfg) {
  PipelineLoadConfig next = cfg;
  next.dit_dir = resolve_model_path(cfg.checkpoints_dir, cfg.dit_dir, "acestep-v15-xl-turbo", true);
  next.lm_dir = resolve_model_path(cfg.checkpoints_dir, cfg.lm_dir, nullptr, false);
  next.text_encoder_dir = resolve_model_path(cfg.checkpoints_dir, cfg.text_encoder_dir, "Qwen3-Embedding-0.6B", true);
  next.vae_dir = resolve_model_path(cfg.checkpoints_dir, cfg.vae_dir, "vae", true);

  if (configured_ && cfg_.device == next.device) {
    if (!same_resolved_path(cfg_.dit_dir, next.dit_dir)) dit_.release();
    if (!same_resolved_path(cfg_.lm_dir, next.lm_dir) || cfg_.lm_max_seq != next.lm_max_seq) {
      lm_.release();
      lm_tok_.reset();
    }
    if (!same_resolved_path(cfg_.text_encoder_dir, next.text_encoder_dir)) {
      text_emb_.release();
      emb_tok_.reset();
    }
    if (!same_resolved_path(cfg_.vae_dir, next.vae_dir)) {
      vae_.release();
    }
  } else {
    unload();
  }
  cfg_ = std::move(next);
  configured_ = true;
}

void AceStepPipeline::preload() {
  if (!configured_) throw std::runtime_error("acestep: pipeline not configured");
  ensure_stream();
  ensure_text_emb();
  ensure_vae();
  if (cfg_.preload_dit) ensure_dit();
}

void AceStepPipeline::unload() {
  dit_.release();
  lm_.release();
  text_emb_.release();
  vae_.release();
  lm_tok_.reset();
  emb_tok_.reset();
}

void AceStepPipeline::ensure_free_vram(std::size_t needed_bytes, const char* for_component) {
  ensure_stream();
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  constexpr std::size_t k_headroom = 1024ull * 1024 * 1024;
  if (free_b >= needed_bytes + k_headroom) return;

  auto free_now = [&]() {
    std::size_t fb = 0, tb = 0;
    CUDA_CHECK(cudaMemGetInfo(&fb, &tb));
    return fb;
  };
  if (std::string_view(for_component) != "lm" && lm_.loaded()) {
    lm_.release();
    if (free_now() >= needed_bytes + k_headroom) return;
  }
  if (std::string_view(for_component) != "text_emb" && text_emb_.loaded()) {
    text_emb_.release();
    if (free_now() >= needed_bytes + k_headroom) return;
  }
  if (std::string_view(for_component) != "vae" && vae_.loaded()) {
    vae_.release();
    if (free_now() >= needed_bytes + k_headroom) return;
  }
  if (std::string_view(for_component) != "dit" && dit_.loaded()) {
    dit_.release();
  }
}

void AceStepPipeline::ensure_lm() {
  if (cfg_.lm_dir.empty()) throw std::runtime_error("acestep: no 5Hz LM directory configured");
  if (!lm_tok_) lm_tok_ = std::make_unique<h3::text_encoder::Tokenizer>(cfg_.lm_dir, false);
  if (!lm_.loaded()) {
    ensure_free_vram(estimate_model_bytes(cfg_.lm_dir, true), "lm");
    lm_.load(cfg_.lm_dir, cfg_.lm_max_seq, 2, true, stream_);
  }
}

void AceStepPipeline::ensure_text_emb() {
  if (!emb_tok_) emb_tok_ = std::make_unique<h3::text_encoder::Tokenizer>(cfg_.text_encoder_dir, false);
  if (!text_emb_.loaded()) {
    ensure_free_vram(2048ull << 20, "text_emb");
    text_emb_.load(cfg_.text_encoder_dir, 2048, 1, false, stream_);
  }
}

void AceStepPipeline::ensure_vae() {
  if (!vae_.loaded()) {
    ensure_free_vram(1800ull << 20, "vae");
    vae_.load(cfg_.vae_dir, stream_);
  }
}

void AceStepPipeline::ensure_dit() {
  if (!dit_.loaded()) {
    ensure_free_vram(estimate_model_bytes(cfg_.dit_dir, false), "dit");
    dit_.load(cfg_.dit_dir, stream_);
  }
}

std::vector<std::int32_t> AceStepPipeline::run_lm(const MusicRequest& req, GeneratedMetadata& out_meta,
                                                  const std::string& src_codes_hint, double* out_ms) {
  const auto t0 = Clock::now();
  ensure_lm();

  UserMetadata um;
  um.bpm = req.bpm;
  if (!req.caption.empty()) um.caption = req.caption;
  if (req.duration_seconds > 0.0) {
    um.duration = std::clamp(static_cast<int>(std::lround(req.duration_seconds)), k_duration_min, k_duration_max);
  }
  if (!req.keyscale.empty()) um.keyscale = req.keyscale;
  if (!req.vocal_language.empty()) um.language = req.vocal_language;
  if (!req.timesignature.empty()) um.timesignature = req.timesignature;

  out_meta = GeneratedMetadata{};
  if (um.bpm) out_meta.bpm = um.bpm;
  out_meta.caption = req.caption;
  out_meta.duration = um.duration;
  out_meta.keyscale = req.keyscale;
  out_meta.language = req.vocal_language;
  out_meta.timesignature = req.timesignature;

  MetadataConstrainedFsm fsm(*lm_tok_);
  std::mt19937_64 rng(req.lm_sample.seed);

  auto run_stage = [&](const std::string& cond_prompt, const std::string& uncond_prompt,
                       std::string_view phase, bool stop_cot, std::optional<double> target_dur,
                       int max_new_tokens, std::vector<std::int32_t>& gen_ids) {
    gen_ids.clear();
    const auto c_ids = lm_tok_->encode(cond_prompt);
    const auto u_ids = lm_tok_->encode(uncond_prompt);
    const bool use_cfg = (req.lm_sample.cfg_scale > 1.0f);

    fsm.configure(phase, stop_cot, /*skip_caption=*/false, /*skip_language=*/false, target_dur, um);
    fsm.notify_prompt_ids(c_ids);

    lm_.reset_kv(0);
    std::vector<float> lc, lu, mixed;
    lm_.prefill_logits(0, c_ids, lc, stream_);
    if (use_cfg) {
      lm_.reset_kv(1);
      lm_.prefill_logits(1, u_ids, lu, stream_);
    }

    const int eos = fsm.eos_token_id();
    for (int step = 0; step < max_new_tokens; ++step) {
      if (use_cfg) {
        mixed.resize(lc.size());
        const float gs = req.lm_sample.cfg_scale;
        for (std::size_t i = 0; i < lc.size(); ++i) mixed[i] = lu[i] + gs * (lc[i] - lu[i]);
      } else {
        mixed = lc;
      }

      fsm.mask_logits_mutable(mixed);
      const std::int32_t tok = sample_logits(mixed, gen_ids, req.lm_sample, rng);
      gen_ids.push_back(tok);
      fsm.update_state(tok);
      if (tok == eos || fsm.state() == FsmState::COMPLETED) break;

      if (use_cfg) {
        lm_.step_logits_cfg(0, 1, tok, lc, lu, stream_);
      } else {
        lm_.step_logits(0, tok, lc, stream_);
      }
    }
  };

  if (req.use_cot_metas && src_codes_hint.empty()) {
    const std::string p_c = build_lm_prompt(req.caption, req.lyrics, false, "cot");
    const std::string p_u = build_lm_prompt(req.caption, req.lyrics, true, "cot");
    std::vector<std::int32_t> cot_ids;
    run_stage(p_c, p_u, "cot", /*stop_cot=*/true, std::nullopt, 512, cot_ids);
    const std::string cot_txt = lm_tok_->decode(cot_ids, false);
    std::vector<int> unused_codes;
    GeneratedMetadata parsed;
    parse_lm_output(cot_txt, parsed, unused_codes);
    if (!parsed.caption.empty()) out_meta.caption = parsed.caption;
    if (parsed.bpm.has_value()) out_meta.bpm = parsed.bpm;
    if (parsed.duration.has_value() && !um.duration.has_value()) out_meta.duration = parsed.duration;
    if (!parsed.keyscale.empty()) out_meta.keyscale = parsed.keyscale;
    if (!parsed.language.empty()) out_meta.language = parsed.language;
    if (!parsed.timesignature.empty()) out_meta.timesignature = parsed.timesignature;
  }

  std::vector<std::int32_t> audio_codes;
  if (req.use_lm && req.audio_codes.empty() && req.task_type == "text2music" && src_codes_hint.empty()) {
    if (!out_meta.duration.has_value()) out_meta.duration = 30;
    const std::string cot_yaml = format_metadata_as_cot(out_meta);
    const std::string p_c = build_lm_prompt(req.caption, req.lyrics, false, "codes", cot_yaml);
    const std::string p_u = build_lm_prompt(req.caption, req.lyrics, true, "codes", cot_yaml);
    const double td = static_cast<double>(*out_meta.duration);
    const int max_codes = static_cast<int>(std::ceil(td * 5.0)) + 16;
    std::vector<std::int32_t> code_ids;
    run_stage(p_c, p_u, "codes", /*stop_cot=*/false, td, max_codes, code_ids);
    for (std::int32_t id : code_ids) {
      int code = -1;
      if (fsm.is_audio_code_token(id, &code)) audio_codes.push_back(code);
    }
  }

  if (out_ms) *out_ms = ms_since(t0);
  return audio_codes;
}

MusicResult AceStepPipeline::generate(const MusicRequest& req) {
  if (!configured_) throw std::runtime_error("acestep: pipeline not configured");
  ensure_stream();
  const auto t_total0 = Clock::now();
  MusicResult res;
  double peak_mb = used_vram_mb(cfg_.device);
  auto track_peak = [&]() { peak_mb = std::max(peak_mb, used_vram_mb(cfg_.device)); };

  GeneratedMetadata meta;
  meta.bpm = req.bpm;
  meta.caption = req.caption;
  if (req.duration_seconds > 0.0) meta.duration = static_cast<int>(std::lround(req.duration_seconds));
  meta.keyscale = req.keyscale;
  meta.language = req.vocal_language;
  meta.timesignature = req.timesignature;

  std::vector<std::int32_t> codes = req.audio_codes;

  // Phase A: 5Hz LM (CoT metas + 5Hz semantic codes when requested & text2music)
  if (!cfg_.lm_dir.empty() && codes.empty() && (req.use_lm || req.use_cot_metas) && req.task_type == "text2music") {
    codes = run_lm(req, meta, "", &res.lm_ms);
    track_peak();
  }
  res.metas = meta;
  res.audio_codes = codes;

  const double dur_s = (req.duration_seconds > 0.0)
                           ? req.duration_seconds
                           : (meta.duration.has_value() ? static_cast<double>(*meta.duration) : 30.0);

  // Phase B: Text embeddings + optional VAE encode of reference / src audio
  const auto t_txt0 = Clock::now();
  ensure_text_emb();
  track_peak();

  const std::string actual_cap = meta.caption.empty() ? req.caption : meta.caption;
  const std::string actual_lang = meta.language.empty() ? req.vocal_language : meta.language;
  const std::string meta_str = build_meta_string(meta, dur_s);
  const bool use_cover_flow = (req.task_type == "cover") || !codes.empty();
  const std::string instr_raw = req.instruction.empty()
                                    ? std::string(use_cover_flow ? k_default_lm_instruction : k_default_dit_instruction)
                                    : req.instruction;
  const std::string text_prompt = format_sft_prompt(format_instruction(instr_raw), actual_cap, meta_str);
  const std::string lyrics_prompt = format_lyrics_prompt(req.lyrics, actual_lang);

  auto text_ids = emb_tok_->encode(text_prompt);
  if (text_ids.size() > 256) text_ids.resize(256);
  auto lyric_ids = emb_tok_->encode(lyrics_prompt);
  if (lyric_ids.size() > 2048) lyric_ids.resize(2048);

  std::vector<std::int32_t> noncover_ids;
  if (req.audio_cover_strength < 1.0f) {
    const std::string nc_prompt =
        format_sft_prompt(format_instruction(k_default_dit_instruction), actual_cap, meta_str);
    noncover_ids = emb_tok_->encode(nc_prompt);
    if (noncover_ids.size() > 256) noncover_ids.resize(256);
  }

  const int L_text = static_cast<int>(text_ids.size());
  const int L_lyric = static_cast<int>(lyric_ids.size());
  const int L_noncover = static_cast<int>(noncover_ids.size());

  Arena te_out_arena;
  te_out_arena.resize((std::size_t(L_text) + L_lyric + L_noncover + 8) * 1024 * sizeof(__nv_bfloat16));
  auto* d_text_1024 = reinterpret_cast<__nv_bfloat16*>(te_out_arena.at(0));
  auto* d_lyric_1024 = d_text_1024 + std::size_t(L_text) * 1024;
  auto* d_noncover_1024 = d_lyric_1024 + std::size_t(L_lyric) * 1024;
  text_emb_.encode_last_hidden_bf16(text_ids, d_text_1024, stream_);
  text_emb_.lookup_embeddings_bf16(lyric_ids, d_lyric_1024, stream_);
  if (L_noncover > 0) text_emb_.encode_last_hidden_bf16(noncover_ids, d_noncover_1024, stream_);
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  res.text_encode_ms = ms_since(t_txt0);

  // Reference audio & Source audio VAE encoding
  const auto t_vae0 = Clock::now();
  std::vector<__nv_bfloat16> refer_bf16;
  int N_ref = 0;
  std::vector<__nv_bfloat16> src_bf16;
  int src_frames = 0;
  if (!req.reference_audio_paths.empty() || !req.src_audio_path.empty()) {
    ensure_vae();
    track_peak();
    for (const auto& rp : req.reference_audio_paths) {
      if (rp.empty()) continue;
      auto raw = h3::audio_codec::read_audio(rp);
      auto seg30 = prepare_ref_audio_30s(raw);
      if (seg30.empty()) continue;
      int out_f = 0;
      auto lat_ct = vae_.encode(seg30.data(), 2, 30 * 48000, false, 0, &out_f, stream_);
      auto inter = planar_f32_to_interleaved_bf16(lat_ct.data(), 64, out_f);
      const std::size_t base = refer_bf16.size();
      refer_bf16.resize(base + std::size_t(750) * 64, __float2bfloat16_rn(0.0f));
      const int cp = std::min(out_f, 750);
      std::copy_n(inter.data(), std::size_t(cp) * 64, refer_bf16.data() + base);
      ++N_ref;
    }
    if (!req.src_audio_path.empty()) {
      auto raw = h3::audio_codec::read_audio(req.src_audio_path);
      auto norm = h3::audio_codec::normalize_stereo_48k(raw);
      int out_f = 0;
      auto lat_ct = vae_.encode(norm.planar.data(), 2, norm.frames, false, 0, &out_f, stream_);
      src_bf16 = planar_f32_to_interleaved_bf16(lat_ct.data(), 64, out_f);
      src_frames = out_f;
    }
    res.vae_encode_ms = ms_since(t_vae0);
  }

  // Phase C: DiT Diffusion
  const auto t_dit0 = Clock::now();
  ensure_dit();
  track_peak();

  int T_frames = (req.duration_seconds > 0.0)
                     ? std::max(1, static_cast<int>(std::lround(dur_s * 25.0)))
                     : ((src_frames > 0) ? src_frames
                                         : (!codes.empty() ? static_cast<int>(codes.size() * 5)
                                                           : static_cast<int>(std::lround(dur_s * 25.0))));
  T_frames = std::min(std::max(1, T_frames), 15000);

  const int eff_nref = (N_ref > 0) ? N_ref : 1;
  const int L_enc_cond = L_lyric + eff_nref + L_text;
  const int L_enc_nc = L_lyric + eff_nref + L_noncover;

  Arena dit_io;
  Bump mb = Bump::measure();
  mb.alloc<__nv_bfloat16>(std::size_t(std::max(1, N_ref)) * 750 * 64);
  mb.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);  // src_latents
  mb.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);  // clean_src (for repaint)
  mb.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);  // chunk_masks bf16
  mb.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);  // lm_hints
  mb.alloc<__nv_bfloat16>(std::size_t(T_frames) * 128); // ctx_cond
  mb.alloc<__nv_bfloat16>(std::size_t(T_frames) * 128); // ctx_noncover
  mb.alloc<__nv_bfloat16>(std::size_t(L_enc_cond) * 2048);
  mb.alloc<__nv_bfloat16>(std::size_t(std::max(1, L_enc_nc)) * 2048);
  mb.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);  // out_latents
  mb.alloc<std::uint8_t>(T_frames);                     // repaint_mask
  dit_io.resize(mb.bytes());
  Bump bp = Bump::over(dit_io.at(0), dit_io.capacity());

  auto* d_ref = bp.alloc<__nv_bfloat16>(std::size_t(std::max(1, N_ref)) * 750 * 64);
  auto* d_src = bp.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);
  auto* d_clean_src = bp.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);
  auto* d_chunk_mask = bp.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);
  auto* d_hints = bp.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);
  auto* d_ctx_cond = bp.alloc<__nv_bfloat16>(std::size_t(T_frames) * 128);
  auto* d_ctx_nc = bp.alloc<__nv_bfloat16>(std::size_t(T_frames) * 128);
  auto* d_enc_cond = bp.alloc<__nv_bfloat16>(std::size_t(L_enc_cond) * 2048);
  auto* d_enc_nc = bp.alloc<__nv_bfloat16>(std::size_t(std::max(1, L_enc_nc)) * 2048);
  auto* d_out_lat = bp.alloc<__nv_bfloat16>(std::size_t(T_frames) * 64);
  auto* d_rmask = bp.alloc<std::uint8_t>(T_frames);

  if (N_ref > 0) {
    CUDA_CHECK(cudaMemcpyAsync(d_ref, refer_bf16.data(), refer_bf16.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream_));
  }

  // Silence base
  CUDA_CHECK(cudaMemcpyAsync(d_src, dit_.silence_latent(),
                             std::size_t(T_frames) * 64 * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
  std::vector<std::uint8_t> h_rmask(T_frames, 1);
  bool is_repaint = (req.task_type == "repaint" && !src_bf16.empty());
  if (!src_bf16.empty()) {
    const int cp = std::min(src_frames, T_frames);
    CUDA_CHECK(cudaMemcpyAsync(d_src, src_bf16.data(), std::size_t(cp) * 64 * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream_));
    CUDA_CHECK(cudaMemcpyAsync(d_clean_src, d_src, std::size_t(T_frames) * 64 * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream_));
    if (is_repaint) {
      const int s_f = std::clamp(static_cast<int>(std::floor(req.repaint_start * 48000.0)) / 1920, 0, T_frames - 1);
      const int e_f = req.repaint_end.has_value()
                          ? std::clamp(static_cast<int>(std::ceil(*req.repaint_end * 48000.0)) / 1920, s_f + 1, T_frames)
                          : T_frames;
      std::fill(h_rmask.begin(), h_rmask.end(), 0);
      std::fill(h_rmask.begin() + s_f, h_rmask.begin() + e_f, 1);
      CUDA_CHECK(cudaMemcpyAsync(d_src + std::size_t(s_f) * 64, dit_.silence_latent() + std::size_t(s_f) * 64,
                                 std::size_t(e_f - s_f) * 64 * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
    }
  }

  std::vector<__nv_bfloat16> h_cmask(std::size_t(T_frames) * 64);
  const __nv_bfloat16 bf_one = __float2bfloat16_rn(1.0f);
  const __nv_bfloat16 bf_zero = __float2bfloat16_rn(0.0f);
  for (int t = 0; t < T_frames; ++t) {
    std::fill_n(h_cmask.data() + std::size_t(t) * 64, 64, h_rmask[t] ? bf_one : bf_zero);
  }
  CUDA_CHECK(cudaMemcpyAsync(d_chunk_mask, h_cmask.data(), h_cmask.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyHostToDevice, stream_));
  CUDA_CHECK(cudaMemcpyAsync(d_rmask, h_rmask.data(), h_rmask.size(), cudaMemcpyHostToDevice, stream_));

  // LM hints / Cover tokenization
  bool use_cover_hints = use_cover_flow && !is_repaint;
  if (use_cover_hints) {
    if (!codes.empty()) {
      dit_.detokenize_codes(codes, T_frames, d_hints, stream_);
    } else if (!src_bf16.empty()) {
      std::vector<std::int32_t> src_codes;
      dit_.tokenize_audio(d_src, T_frames, &src_codes, nullptr, stream_);
      dit_.detokenize_codes(src_codes, T_frames, d_hints, stream_);
      res.audio_codes = std::move(src_codes);
    } else {
      use_cover_hints = false;
    }
  }

  ops::dit_concat_last_dim_64(use_cover_hints ? d_hints : d_src, d_chunk_mask, d_ctx_cond, 1, T_frames, stream_);

  int actual_l_enc = 0;
  dit_.encode_condition(d_text_1024, L_text, d_lyric_1024, L_lyric, (N_ref > 0 ? d_ref : nullptr), N_ref, 750,
                        d_enc_cond, &actual_l_enc, stream_);

  int actual_l_nc = 0;
  if (req.audio_cover_strength < 1.0f && L_noncover > 0) {
    ops::dit_concat_last_dim_64(dit_.silence_latent(), d_chunk_mask, d_ctx_nc, 1, T_frames, stream_);
    dit_.encode_condition(d_noncover_1024, L_noncover, d_lyric_1024, L_lyric, (N_ref > 0 ? d_ref : nullptr), N_ref,
                          750, d_enc_nc, &actual_l_nc, stream_);
  }

  DiTGenerateParams gp;
  gp.duration_frames = T_frames;
  gp.infer_steps = req.infer_steps;
  gp.shift = req.shift;
  gp.guidance_scale = req.guidance_scale;
  gp.cfg_interval_start = req.cfg_interval_start;
  gp.cfg_interval_end = req.cfg_interval_end;
  gp.audio_cover_strength = req.audio_cover_strength;
  gp.cover_noise_strength = req.cover_noise_strength;
  gp.repaint_injection_ratio = req.repaint_injection_ratio;
  gp.repaint_crossfade_frames = req.repaint_crossfade_frames;
  gp.sampler = req.sampler;
  gp.seed = req.seed;

  dit_.generate_latents(d_enc_cond, actual_l_enc, d_ctx_cond,
                        (actual_l_nc > 0 ? d_enc_nc : nullptr), actual_l_nc,
                        (actual_l_nc > 0 ? d_ctx_nc : nullptr),
                        (is_repaint ? d_clean_src : nullptr),
                        (is_repaint ? d_rmask : nullptr),
                        nullptr, gp, d_out_lat, stream_);

  std::vector<__nv_bfloat16> out_bf16(std::size_t(T_frames) * 64);
  CUDA_CHECK(cudaMemcpyAsync(out_bf16.data(), d_out_lat, out_bf16.size() * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToHost, stream_));
  CUDA_CHECK(cudaStreamSynchronize(stream_));
  res.dit_ms = ms_since(t_dit0);
  track_peak();

  // Phase D: AutoencoderOobleck decode -> 48kHz stereo float audio
  const auto t_dec0 = Clock::now();
  const auto lat_ct = interleaved_bf16_to_planar_f32(out_bf16.data(), T_frames, 64);
  ensure_vae();
  track_peak();
  int out_samples = 0;
  res.audio.planar = vae_.decode(lat_ct.data(), 64, T_frames, &out_samples, stream_, 512, 64);
  res.audio.channels = 2;
  res.audio.frames = out_samples;
  res.audio.sample_rate = 48000;
  res.duration_seconds = static_cast<double>(out_samples) / 48000.0;
  track_peak();
  res.vae_decode_ms = ms_since(t_dec0);
  res.total_ms = ms_since(t_total0);
  res.peak_vram_mb = peak_mb;
  return res;
}

}  // namespace h3::acestep
