#include "models/yue2/pipeline.h"

#include "core/check.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::yue2 {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::pair<double, double> query_vram_mb(int device) {
  CUDA_CHECK(cudaSetDevice(device));
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  constexpr double mb = 1024.0 * 1024.0;
  return {static_cast<double>(free_b) / mb, static_cast<double>(total_b) / mb};
}

std::string canon_key(const std::filesystem::path& p) {
  if (p.empty()) return {};
  std::error_code ec;
  const auto c = std::filesystem::weakly_canonical(p, ec);
  std::string s = ec ? p.lexically_normal().string() : c.lexically_normal().string();
#ifdef _WIN32
  for (char& ch : s) {
    if (ch >= 'A' && ch <= 'Z') ch = static_cast<char>(ch + 32);
  }
#endif
  return s;
}

// Compact FIPS 180-4 SHA-256 for deterministic instrumental replan seed derivation matching yue2_instrumental_worker.py
std::uint32_t derive_replan_seed(std::uint64_t seed, int attempt) {
  if (attempt == 0) return static_cast<std::uint32_t>(seed & 0x7fffffffu);
  const std::string msg = std::to_string(seed) + ":" + std::to_string(attempt);
  static constexpr std::uint32_t K[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
      0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
      0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
      0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
      0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
      0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
      0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
  std::uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  std::vector<std::uint8_t> pad(msg.begin(), msg.end());
  const std::uint64_t bits = static_cast<std::uint64_t>(pad.size()) * 8ull;
  pad.push_back(0x80);
  while ((pad.size() % 64) != 56) pad.push_back(0);
  for (int i = 7; i >= 0; --i) pad.push_back(static_cast<std::uint8_t>((bits >> (i * 8)) & 0xffu));

  auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
  for (std::size_t off = 0; off < pad.size(); off += 64) {
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (std::uint32_t(pad[off + i * 4]) << 24) | (std::uint32_t(pad[off + i * 4 + 1]) << 16) |
             (std::uint32_t(pad[off + i * 4 + 2]) << 8) | std::uint32_t(pad[off + i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ ((~e) & g);
      const std::uint32_t t1 = hh + S1 + ch + K[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  return h[0] & 0x7fffffffu;
}

std::vector<float> seeded_randn_f32(std::size_t count, std::uint64_t seed) {
  std::uint64_t s = seed ^ 0x9e3779b97f4a7c15ull;
  auto next01 = [&]() -> double {
    s += 0x9e3779b97f4a7c15ull;
    std::uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    z ^= z >> 31;
    const double u = (static_cast<double>((z >> 11)) + 0.5) / static_cast<double>(1ull << 53);
    return u;
  };
  std::vector<float> out(count);
  constexpr double two_pi = 6.28318530717958647692;
  for (std::size_t i = 0; i < count; i += 2) {
    const double u1 = next01();
    const double u2 = next01();
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double th = two_pi * u2;
    out[i] = static_cast<float>(r * std::cos(th));
    if (i + 1 < count) out[i + 1] = static_cast<float>(r * std::sin(th));
  }
  return out;
}

struct GeneratedSeq {
  std::vector<std::int32_t> tokens;
  bool truncated = false;
  double ms = 0.0;
};

GeneratedSeq run_ar_stage(YuE2MotModel& mot, std::span<const std::int32_t> pos_prefix,
                          std::span<const std::int32_t> neg_prefix, float cfg_scale, bool legacy_off,
                          const SamplingConfig& cfg, std::uint64_t seed, bool is_abc) {
  const auto t0 = Clock::now();
  const bool use_cfg = (!neg_prefix.empty() && std::abs(cfg_scale - 1.0f) > 1e-6f);
  if (static_cast<int>(pos_prefix.size()) + cfg.max_tokens > mot.max_seq()) {
    throw std::invalid_argument("yue2: positive prefix + max_tokens exceeds max_seq");
  }
  if (use_cfg && static_cast<int>(neg_prefix.size()) + cfg.max_tokens > mot.max_seq()) {
    throw std::invalid_argument("yue2: negative prefix + max_tokens exceeds max_seq");
  }

  mot.reset_kv(0);
  if (use_cfg) mot.reset_kv(1);

  std::vector<float> logits, cond_logits, uncond_logits;
  mot.prefill_ar_logits(0, pos_prefix, cond_logits);
  if (use_cfg) {
    mot.prefill_ar_logits(1, neg_prefix, uncond_logits);
    logits.resize(cond_logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
      if (legacy_off) {
        logits[i] = static_cast<float>(uncond_logits[i] + cfg_scale * (cond_logits[i] - uncond_logits[i]));
      } else {
        logits[i] = uncond_logits[i] + cfg_scale * (cond_logits[i] - uncond_logits[i]);
      }
    }
  } else {
    logits = std::move(cond_logits);
  }

  const std::int32_t end_id = is_abc ? kAbcEnd : kMusicEnd;
  std::uint64_t rng = seed ? seed : 0x517cc1b727220a95ull;
  std::vector<std::int32_t> history;
  history.reserve(cfg.max_tokens);
  bool eos = false;

  for (int step = 0; step < cfg.max_tokens; ++step) {
    const std::int32_t tok = YuE2MotModel::sample_token(logits, cfg, history, step, is_abc, legacy_off, rng);
    if (tok == end_id) {
      eos = true;
      break;
    }
    history.push_back(tok);
    if (step + 1 < cfg.max_tokens) {
      if (use_cfg) {
        mot.step_ar_logits_cfg(0, 1, tok, cfg_scale, legacy_off, logits);
      } else {
        mot.step_ar_logits(0, tok, logits);
      }
    }
  }

  GeneratedSeq res;
  res.tokens = std::move(history);
  res.truncated = !eos;
  res.ms = ms_since(t0);
  return res;
}

}  // namespace

void YuE2Pipeline::configure(const YuE2ModelPaths& paths) {
  if (paths.model_dir.empty() || paths.vae_dir.empty()) {
    throw std::invalid_argument("yue2: configure requires both model_dir and vae_dir");
  }
  const bool same_dev = (paths_.device == paths.device) && (paths_.max_seq == paths.max_seq);
  const bool same_model = same_dev && (canon_key(paths_.model_dir) == canon_key(paths.model_dir));
  const bool same_vae = same_dev && (canon_key(paths_.vae_dir) == canon_key(paths.vae_dir));

  if (!same_model) {
    mot_.release();
    tokenizer_ = YuE2Tokenizer{};
  }
  if (!same_vae) {
    vae_.release();
  }

  paths_ = paths;
  configured_ = true;
  CUDA_CHECK(cudaSetDevice(paths_.device));

  if (!tokenizer_.loaded()) {
    tokenizer_.load(paths_.model_dir / "qwen.tiktoken");
  }
  if (paths_.preload_all) {
    ensure_mot();
    ensure_vae();
  }
}

void YuE2Pipeline::unload() {
  configured_ = false;
  mot_.release();
  vae_.release();
  tokenizer_ = YuE2Tokenizer{};
}

void YuE2Pipeline::ensure_mot() {
  if (!mot_.loaded()) mot_.load(paths_.model_dir, paths_.max_seq);
}

void YuE2Pipeline::ensure_vae() {
  if (!vae_.loaded()) vae_.load(paths_.vae_dir);
}

RenderResult YuE2Pipeline::synthesize_and_decode(const SongRequest& req, std::span<const std::int32_t> prefix,
                                                 std::span<const std::int32_t> abc_ids, const std::string& abc_text,
                                                 bool abc_truncated, double plan_ms, double cfg_ms, int ode_steps,
                                                 const SamplingConfig& sem_cfg, double vram_start_free_mb) {
  ensure_mot();
  ensure_vae();

  auto sample_vram_min_free = [&](double cur_min_free) -> double {
    const auto [free_mb, _] = query_vram_mb(paths_.device);
    return std::min(cur_min_free, free_mb);
  };
  double min_free_mb = sample_vram_min_free(vram_start_free_mb);
  const double total_vram_mb = query_vram_mb(paths_.device).second;

  std::vector<std::int32_t> neg;
  const float guidance = req.guidance();
  const bool use_cfg = std::abs(guidance - 1.0f) > 1e-6f;
  if (use_cfg) {
    neg = tokenizer_.negative_prefix(req, abc_ids);
  }

  const GeneratedSeq sem = run_ar_stage(mot_, prefix, neg, guidance, req.cot == "off", sem_cfg, req.seed, false);
  min_free_mb = sample_vram_min_free(min_free_mb);
  if (sem.tokens.empty()) throw std::runtime_error("yue2: semantic stage emitted 0 codec tokens");

  // Validate codec offsets -> frame indices [0..32767]
  const int n_frames = static_cast<int>(sem.tokens.size());
  for (std::int32_t t : sem.tokens) {
    const int c = t - kCodecOffset;
    if (c < 0 || c >= kCodecSize) {
      throw std::runtime_error("yue2: invalid codec token ID generated");
    }
  }

  // NAR Flow Matching
  const auto t_nar0 = Clock::now();
  const auto ranges = chunk_ranges(n_frames, static_cast<int>(prefix.size()), mot_.max_seq());
  const std::vector<float> full_noise = seeded_randn_f32(std::size_t(n_frames) * 64, req.seed);
  std::vector<float> latents(std::size_t(n_frames) * 64);

  for (const auto& [a, b] : ranges) {
    const int chunk_frames = b - a;
    std::vector<std::int32_t> chunk_ar(prefix.begin(), prefix.end());
    chunk_ar.reserve(prefix.size() + chunk_frames + 1);
    for (int f = a; f < b; ++f) chunk_ar.push_back(sem.tokens[f]);
    chunk_ar.push_back(kMusicEnd);

    const std::span<const float> chunk_noise(full_noise.data() + std::size_t(a) * 64,
                                             std::size_t(chunk_frames) * 64);
    const std::vector<float> solved = mot_.nar_solve_chunk(chunk_ar, chunk_noise, ode_steps);
    std::copy(solved.begin(), solved.end(), latents.begin() + std::size_t(a) * 64);
  }
  const double nar_ms = ms_since(t_nar0);
  min_free_mb = sample_vram_min_free(min_free_mb);

  // Release temporary transformer prefill scratch if desired so VAE tiling has full headroom
  const auto t_vae0 = Clock::now();
  std::vector<float> wav_planar = vae_.decode_tiled_planar(latents, n_frames);
  for (float& s : wav_planar) s = std::clamp(s, -1.0f, 1.0f);
  const double vae_ms = ms_since(t_vae0);
  min_free_mb = sample_vram_min_free(min_free_mb);

  RenderResult res;
  res.sample_rate = vae_.config().sample_rate;
  res.channels = vae_.config().out_channels;
  res.num_samples = static_cast<int>(wav_planar.size() / res.channels);
  res.audio_planar = std::move(wav_planar);
  res.score_abc = abc_text;
  res.used_cot = req.cot;
  res.used_seed = req.seed;
  res.abc_truncated = abc_truncated;
  res.semantic_truncated = sem.truncated;
  res.abc_tokens = static_cast<int>(abc_ids.size());
  res.semantic_tokens = n_frames;
  res.latent_frames = n_frames;
  res.timings.configure_ms = cfg_ms;
  res.timings.plan_ms = plan_ms;
  res.timings.semantic_ms = sem.ms;
  res.timings.nar_ms = nar_ms;
  res.timings.vae_ms = vae_ms;
  res.timings.peak_vram_mb = std::max(0.0, total_vram_mb - min_free_mb);
  return res;
}

RenderResult YuE2Pipeline::render_song(const RenderSongParams& params) {
  if (!configured_) throw std::runtime_error("yue2: pipeline not configured");
  const auto t_all0 = Clock::now();
  const auto t_cfg0 = Clock::now();
  ensure_mot();
  ensure_vae();
  const double cfg_ms = ms_since(t_cfg0);
  const double start_free = query_vram_mb(paths_.device).first;

  SongRequest req;
  req.style = params.style;
  req.lyrics = params.lyrics;
  req.cot = params.cot;
  req.seed = params.seed;
  req.abc = params.abc;
  req.has_cfg_scale = params.has_cfg_scale;
  req.cfg_scale = params.cfg_scale;
  req.validate();
  params.abc_sampling.validate("abc");
  params.semantic_sampling.validate("semantic");
  if (params.ode_steps < 1) throw std::invalid_argument("yue2: ode_steps must be >= 1");

  std::vector<std::int32_t> abc_ids;
  std::string abc_text;
  bool abc_truncated = false;
  double plan_ms = 0.0;

  if (req.cot != "off") {
    if (!req.abc.empty()) {
      abc_ids = tokenizer_.encode(req.abc);
      abc_text = req.abc;
    } else {
      const std::vector<std::int32_t> plan_pref = tokenizer_.token_prefixes(req);
      const GeneratedSeq seq = run_ar_stage(mot_, plan_pref, {}, 1.0f, false, params.abc_sampling, req.seed, true);
      abc_ids = seq.tokens;
      abc_truncated = seq.truncated;
      plan_ms = seq.ms;
      abc_text = tokenizer_.decode(abc_ids);
    }
  }

  const std::vector<std::int32_t> full_prefix = tokenizer_.token_prefixes(req, abc_ids);
  RenderResult res = synthesize_and_decode(req, full_prefix, abc_ids, abc_text, abc_truncated,
                                           plan_ms, cfg_ms, params.ode_steps,
                                           params.semantic_sampling, start_free);
  res.timings.total_ms = ms_since(t_all0);
  if (!abc_text.empty()) {
    try {
      res.nominal_seconds = abc::nominal_duration_seconds(abc::parse_abc(abc_text));
    } catch (...) {
      res.nominal_seconds = 0.0;
    }
  }
  return res;
}

RenderResult YuE2Pipeline::render_instrumental(const RenderInstrumentalParams& params) {
  if (!configured_) throw std::runtime_error("yue2: pipeline not configured");
  const auto t_all0 = Clock::now();
  const auto t_cfg0 = Clock::now();
  ensure_mot();
  ensure_vae();
  const double cfg_ms = ms_since(t_cfg0);
  const double start_free = query_vram_mb(paths_.device).first;

  if (params.style.empty()) throw std::invalid_argument("yue2 instrumental: style must be nonempty");
  if (params.plan_mode != "full" && params.plan_mode != "melody") {
    throw std::invalid_argument("yue2 instrumental: plan_mode must be full or melody");
  }
  if (params.has_target_seconds && (params.target_seconds < 20.0 || params.target_seconds > 330.0)) {
    throw std::invalid_argument("yue2 instrumental: target_seconds must be in [20, 330]");
  }
  if (params.ode_steps < 1) throw std::invalid_argument("yue2 instrumental: ode_steps must be >= 1");

  const SamplingConfig abc_cfg = SamplingConfig::abc_defaults();
  const SamplingConfig sem_cfg = SamplingConfig::semantic_defaults();

  auto plan_one = [&](std::uint64_t plan_seed, const std::string& plan_lyrics, double& out_ms) -> std::pair<std::string, bool> {
    SongRequest plan_req;
    plan_req.style = params.style;
    plan_req.lyrics = plan_lyrics;
    plan_req.cot = params.plan_mode;
    plan_req.seed = plan_seed;
    plan_req.validate();
    const auto pref = tokenizer_.token_prefixes(plan_req);
    const GeneratedSeq seq = run_ar_stage(mot_, pref, {}, 1.0f, false, abc_cfg, plan_seed, true);
    out_ms += seq.ms;
    return {tokenizer_.decode(seq.tokens), seq.truncated};
  };

  auto prepare_converted = [&](const std::string& raw_abc) -> std::pair<std::string, abc::TransferSummary> {
    abc::TransferSummary sum;
    std::string conv = abc::convert_vocal_to_ins(raw_abc, params.overlap_vocal, params.keep_harmony, &sum);
    abc::validate_instrumental_score(conv);
    return {conv, sum};
  };

  std::string orig_abc = params.abc;
  std::string conv_abc;
  abc::TransferSummary summary;
  std::uint64_t chosen_seed = params.seed;
  bool abc_trunc = false;
  double plan_ms = 0.0;

  if (!orig_abc.empty()) {
    auto [c, s] = prepare_converted(orig_abc);
    conv_abc = std::move(c);
    summary = s;
  } else if (!params.has_target_seconds) {
    const int attempts = std::max(1, params.max_plan_attempts);
    std::string last_err;
    bool ok = false;
    for (int i = 0; i < attempts; ++i) {
      const std::uint64_t si = (i == 0) ? params.seed : derive_replan_seed(params.seed, i);
      auto [raw, tr] = plan_one(si, "[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n", plan_ms);
      if (tr) {
        last_err = "model ABC plan truncated";
        continue;
      }
      try {
        auto [c, s] = prepare_converted(raw);
        orig_abc = std::move(raw);
        conv_abc = std::move(c);
        summary = s;
        chosen_seed = si;
        ok = true;
        break;
      } catch (const std::exception& ex) {
        last_err = ex.what();
      }
    }
    if (!ok) throw std::runtime_error("yue2 instrumental: score planning failed (" + last_err + ")");
  } else {
    std::string plan_lyrics;
    if (params.target_seconds <= 100.0) plan_lyrics = "[Intro]\n\n[Verse]\n\n[Outro]\n";
    else if (params.target_seconds <= 200.0) plan_lyrics = "[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n";
    else plan_lyrics = "[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n";

    struct PlanCand {
      std::uint64_t seed = 0;
      std::string raw_abc;
      std::string conv_abc;
      abc::TransferSummary summary;
      double dev = 0.0;
    };
    std::vector<PlanCand> cands;
    bool found = false;
    const int max_att = std::max(1, params.max_plan_attempts);
    for (int i = 0; i < max_att; ++i) {
      const std::uint64_t si = (i == 0) ? params.seed : derive_replan_seed(params.seed, i);
      auto [raw, tr] = plan_one(si, plan_lyrics, plan_ms);
      if (tr || raw.empty()) continue;
      try {
        auto [c, s] = prepare_converted(raw);
        const double dev = std::abs(s.nominal_duration_seconds - params.target_seconds) / params.target_seconds;
        cands.push_back(PlanCand{si, std::move(raw), std::move(c), s, dev});
        if (dev <= 0.25) {
          chosen_seed = cands.back().seed;
          orig_abc = cands.back().raw_abc;
          conv_abc = cands.back().conv_abc;
          summary = cands.back().summary;
          found = true;
          break;
        }
      } catch (...) {
        continue;
      }
    }
    // Try section trimming on long plans (> target * 1.25)
    if (!found) {
      std::vector<PlanCand*> long_plans;
      for (auto& pc : cands) {
        if (pc.summary.nominal_duration_seconds > params.target_seconds * 1.25) long_plans.push_back(&pc);
      }
      std::sort(long_plans.begin(), long_plans.end(),
                [](const PlanCand* a, const PlanCand* b) {
                  return a->summary.nominal_duration_seconds < b->summary.nominal_duration_seconds;
                });
      std::vector<PlanCand> trimmed_cands;
      for (std::size_t li = 0; li < long_plans.size() && li < 2; ++li) {
        const auto trim = abc::trim_sections_to_target(long_plans[li]->raw_abc, params.target_seconds);
        if (!trim.ok) continue;
        const double dev = std::abs(trim.trimmed_seconds - params.target_seconds) / params.target_seconds;
        try {
          auto [c, s] = prepare_converted(trim.trimmed_abc);
          trimmed_cands.push_back(PlanCand{long_plans[li]->seed, trim.trimmed_abc, std::move(c), s, dev});
          if (dev <= 0.25) {
            chosen_seed = trimmed_cands.back().seed;
            orig_abc = trimmed_cands.back().raw_abc;
            conv_abc = trimmed_cands.back().conv_abc;
            summary = trimmed_cands.back().summary;
            found = true;
            break;
          }
        } catch (...) {
          continue;
        }
      }
      if (!found) {
        cands.insert(cands.end(), std::make_move_iterator(trimmed_cands.begin()),
                     std::make_move_iterator(trimmed_cands.end()));
      }
    }
    // Fallback: closest plan (original or trimmed) within 45%
    if (!found && !cands.empty()) {
      auto best_it = std::min_element(cands.begin(), cands.end(),
                                      [](const PlanCand& a, const PlanCand& b) { return a.dev < b.dev; });
      if (best_it->dev <= 0.45) {
        chosen_seed = best_it->seed;
        orig_abc = best_it->raw_abc;
        conv_abc = best_it->conv_abc;
        summary = best_it->summary;
        found = true;
      }
    }
    if (!found) {
      std::string info;
      for (std::size_t ci = 0; ci < cands.size(); ++ci) {
        if (ci > 0) info += ",";
        info += std::to_string(int(std::round(cands[ci].summary.nominal_duration_seconds))) + "s";
      }
      throw std::runtime_error("yue2 instrumental: length_target_missed (target=" +
                               std::to_string(int(std::round(params.target_seconds))) + "s cands=[" + info + "])");
    }
  }

  SongRequest render_req;
  render_req.style = params.style;
  render_req.lyrics = abc::lyric_tags_for_abc(conv_abc);
  render_req.cot = summary.has_chords ? "full" : "melody";
  render_req.seed = chosen_seed;
  render_req.abc = conv_abc;
  render_req.has_cfg_scale = params.has_cfg_scale;
  render_req.cfg_scale = params.cfg_scale;
  render_req.validate();

  const std::vector<std::int32_t> abc_ids = tokenizer_.encode(conv_abc);
  if (abc_ids.size() > 4096) {
    throw std::invalid_argument("yue2 instrumental: converted ABC exceeds 4096-token budget");
  }
  const std::vector<std::int32_t> prefix = tokenizer_.token_prefixes(render_req, abc_ids);

  RenderResult res = synthesize_and_decode(render_req, prefix, abc_ids, conv_abc, abc_trunc,
                                           plan_ms, cfg_ms, params.ode_steps, sem_cfg, start_free);
  res.original_abc = std::move(orig_abc);
  res.vocal_notes_moved = summary.vocal_notes_moved;
  res.ins_notes_after = summary.ins_notes_after;
  res.nominal_seconds = summary.nominal_duration_seconds;
  res.timings.total_ms = ms_since(t_all0);
  return res;
}

}  // namespace h3::yue2
