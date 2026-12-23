// ACE Music v1 Flash end to end on CUDA: lm tokenizer -> looped LM (plan, music tokens) -> DiT text towers + flow
// sampling -> audio decoder -> 48 kHz stereo WAV, with structured timings for release-vs-native comparisons.
//
// acemusic_generate --model-dir <models> --prompt "..." [--lyrics "..." | --lyrics-file f.txt] [--duration 30]
//   [--seed 42] [--steps 8] [--flow euler|ab3|midpoint] [--shift <dit config>] [--out out.wav]
//   [--metrics-json m.json] [--tokens-json t.json] [--release-between-stages] [--repeat N]
//   [--bpm X] [--keyscale X] [--timesignature X] [--language X] [--max-duration 600] [--sampling-json s.json]
//   [--lm-f32-resident] [--dit-f32-resident]
//
// <models> holds lm/ (config.json, model.safetensors, tokenizer.json, loop/), dit/ (config.json, weights.safetensors,
// tokenizer/tokenizer.json) and decoder/. Resident mode loads all three once (cold_load_ms) and runs --repeat songs hot;
// --release-between-stages loads and releases each model inside every run (its load time counts in that run).
#include "h3/acemusic_decoder.h"
#include "h3/acemusic_dit.h"
#include "h3/acemusic_lm.h"

#include <cuda_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace ace = h3::acemusic;
namespace lm = h3::acemusic::lm;
using Clock = std::chrono::steady_clock;

namespace {

constexpr int k_prompt_tokens = 512;   // dit.py _conditions: truncation max_length per text
constexpr int k_lyric_tokens = 2048;

struct Args {
  fs::path model_dir, out = "out.wav", metrics_json, tokens_json, sampling_json;
  std::string prompt, lyrics, flow = "euler";
  double duration = 30.0, max_duration = 600.0, shift = 0.0;
  std::uint64_t seed = 42;
  int steps = 8, repeat = 1;
  bool release_between_stages = false, lm_f32 = false, dit_f32 = false;
  std::string bpm, keyscale, timesignature, language;
};

[[noreturn]] void usage(const std::string& why) {
  throw std::runtime_error(why + "\nusage: acemusic_generate --model-dir <models> --prompt \"...\" [--lyrics \"...\" | "
                                 "--lyrics-file f] [--duration 30] [--seed 42] [--steps 8] [--out out.wav] "
                                 "[--metrics-json m.json] [--release-between-stages] [--repeat N] (see the source)");
}

std::string read_text(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("cannot open " + path.string());
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

Args parse(int argc, char** argv) {
  Args a;
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) usage(flag + " needs a value");
      return argv[++i];
    };
    if (flag == "--model-dir") a.model_dir = next();
    else if (flag == "--prompt" || flag == "--caption") a.prompt = next();
    else if (flag == "--lyrics") a.lyrics = next();
    else if (flag == "--lyrics-file") a.lyrics = read_text(next());
    else if (flag == "--duration") a.duration = std::stod(next());
    else if (flag == "--max-duration") a.max_duration = std::stod(next());
    else if (flag == "--seed") a.seed = std::stoull(next());
    else if (flag == "--steps") a.steps = std::stoi(next());
    else if (flag == "--flow") a.flow = next();
    else if (flag == "--shift") a.shift = std::stod(next());
    else if (flag == "--out") a.out = next();
    else if (flag == "--metrics-json") a.metrics_json = next();
    else if (flag == "--tokens-json") a.tokens_json = next();
    else if (flag == "--sampling-json") a.sampling_json = next();
    else if (flag == "--repeat") a.repeat = std::stoi(next());
    else if (flag == "--release-between-stages") a.release_between_stages = true;
    else if (flag == "--lm-f32-resident") a.lm_f32 = true;
    else if (flag == "--dit-f32-resident") a.dit_f32 = true;
    else if (flag == "--bpm") a.bpm = next();
    else if (flag == "--keyscale") a.keyscale = next();
    else if (flag == "--timesignature") a.timesignature = next();
    else if (flag == "--language") a.language = next();
    else usage("unknown flag " + flag);
  }
  if (a.model_dir.empty()) usage("--model-dir is required");
  if (a.prompt.empty()) usage("--prompt is required");
  if (a.steps <= 0 || a.repeat <= 0) usage("--steps and --repeat must be positive");
  if (a.flow != "euler" && a.flow != "ab3" && a.flow != "midpoint") usage("--flow must be euler, ab3 or midpoint");
  return a;
}

double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

struct Vram {
  std::size_t baseline = 0, peak = 0;
  void sample() {
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) peak = std::max(peak, total_bytes - free_bytes);
  }
  double peak_mib() const { return double(peak > baseline ? peak - baseline : 0) / (1024.0 * 1024.0); }
};

struct Models {
  lm::Engine engine;
  ace::Dit dit;
  ace::Decoder decoder;
  lm::Vocab dit_vocab;
  double lm_load_ms = 0.0, dit_load_ms = 0.0, decoder_load_ms = 0.0;
};

void load_lm(Models& m, const Args& a, Vram& vram) {
  const auto t0 = Clock::now();
  m.engine.load(a.model_dir / "lm", {.resident_f32 = a.lm_f32});
  m.lm_load_ms = ms_since(t0);
  vram.sample();
}

void load_dit(Models& m, const Args& a, Vram& vram) {
  const auto t0 = Clock::now();
  m.dit.load(a.model_dir / "dit", {.resident_f32 = a.dit_f32});
  if (!m.dit_vocab.loaded()) m.dit_vocab.load(a.model_dir / "dit" / "tokenizer" / "tokenizer.json");
  m.dit_load_ms = ms_since(t0);
  vram.sample();
}

void load_decoder(Models& m, const Args& a, Vram& vram) {
  const auto t0 = Clock::now();
  m.decoder.load(a.model_dir / "decoder");
  m.decoder_load_ms = ms_since(t0);
  vram.sample();
}

int forwards_of(const std::string& flow, int steps) {
  if (flow == "midpoint") return 2 * steps;
  if (flow == "ab3") return steps + 1;
  return steps;
}

ace::Flow flow_of(const std::string& flow) {
  return flow == "midpoint" ? ace::Flow::midpoint : flow == "ab3" ? ace::Flow::ab3 : ace::Flow::euler;
}

std::vector<std::int32_t> truncated(std::vector<std::int32_t> ids, int limit) {
  if (int(ids.size()) > limit) ids.resize(std::size_t(limit));
  return ids;
}

nlohmann::json recipe_json(const lm::Recipe& r) {
  return {{"temperature", r.temperature}, {"top_k", r.top_k}, {"top_p", r.top_p}, {"penalty", r.penalty},
          {"window", r.window}};
}

nlohmann::json stage_json(const lm::StageStats& s) {
  return {{"passes", s.passes},
          {"prompt_tokens", s.prompt_tokens},
          {"tokens", s.tokens},
          {"prefill_ms", s.prefill_ms},
          {"decode_ms", s.decode_ms},
          {"prefill_tok_s", s.prefill_ms > 0 ? s.prompt_tokens / (s.prefill_ms / 1000.0) : 0.0},
          {"decode_tok_s", s.decode_ms > 0 ? s.tokens / (s.decode_ms / 1000.0) : 0.0}};
}

struct Run {
  nlohmann::json metrics;
  std::vector<std::int32_t> music_tokens;
};

Run run_once(Models& m, const Args& a, const lm::Request& request, Vram& vram, int index) {
  Run run;
  nlohmann::json& j = run.metrics;
  double load_ms = 0.0;

  // ---- language model ----
  if (a.release_between_stages) {
    load_lm(m, a, vram);
    load_ms += m.lm_load_ms;
  }
  auto t0 = Clock::now();
  const lm::Result result = m.engine.run(request);
  const double lm_ms = ms_since(t0);
  vram.sample();
  if (a.release_between_stages) m.engine.release();
  run.music_tokens = result.music_tokens;
  const int frames = int(result.music_tokens.size());
  std::fprintf(stderr, "[acemusic] run %d: plan %d tok, %d music tokens (%s) in %.0f ms\n", index,
               result.plan_stats.tokens, frames, result.music_finish.c_str(), lm_ms);

  // ---- DiT ----
  if (a.release_between_stages) {
    load_dit(m, a, vram);
    load_ms += m.dit_load_ms;
  }
  t0 = Clock::now();
  const auto [prompt_text, lyric_text] = lm::format_condition(result.condition);
  const std::vector<std::int32_t> prompt_ids = truncated(m.dit_vocab.encode(prompt_text), k_prompt_tokens);
  const std::vector<std::int32_t> lyric_ids = truncated(m.dit_vocab.encode(lyric_text), k_lyric_tokens);
  const std::vector<float> prompt = m.dit.encode(ace::Text::prompt, prompt_ids);
  const std::vector<float> lyric = m.dit.encode(ace::Text::lyric, lyric_ids);
  const double encode_ms = ms_since(t0);
  m.dit.prepare({.prompt = prompt, .lyric = lyric, .music_tokens = result.music_tokens, .full_context = true});
  const std::vector<float> noise = ace::seeded_noise(frames, request.seed);
  const double shift = a.shift > 0.0 ? a.shift : double(m.dit.sampler().shift);
  const std::vector<float> latent =
      m.dit.sample(noise, {.flow = flow_of(a.flow), .forwards = forwards_of(a.flow, a.steps), .shift = float(shift)});
  const double dit_ms = ms_since(t0);
  vram.sample();
  if (a.release_between_stages) m.dit.release();

  // ---- decoder ----
  if (a.release_between_stages) {
    load_decoder(m, a, vram);
    load_ms += m.decoder_load_ms;
  }
  t0 = Clock::now();
  const std::vector<float> pcm = m.decoder.decode_pcm(latent.data(), frames);
  const double decode_ms = ms_since(t0);
  vram.sample();
  const int sample_rate = m.decoder.config().sample_rate;
  if (a.release_between_stages) m.decoder.release();
  ace::write_wav(a.out, pcm, sample_rate);

  const double audio_sec = double(pcm.size() / 2) / sample_rate;
  const double total_ms = load_ms + lm_ms + dit_ms + decode_ms;
  j = {{"run", index},
       {"load_ms", load_ms},
       {"lm_ms", lm_ms},
       {"dit_ms", dit_ms},
       {"dit_encode_ms", encode_ms},
       {"decode_ms", decode_ms},
       {"total_ms", total_ms},
       {"audio_sec", audio_sec},
       {"rtf", audio_sec > 0 ? total_ms / 1000.0 / audio_sec : 0.0},
       {"music_tokens_count", frames},
       {"music_finish", result.music_finish},
       {"plan_attempts", result.plan_attempts},
       {"plan_corrections", result.plan_corrections},
       {"repeat_recoveries", result.repeat_recoveries},
       {"plan_stage", stage_json(result.plan_stats)},
       {"music_stage", stage_json(result.music_stats)},
       {"dit_prompt_tokens", prompt_ids.size()},
       {"dit_lyric_tokens", lyric_ids.size()},
       {"dit_model_frames", m.dit.loaded() ? m.dit.model_frames() : frames + frames % 2},
       {"shift", shift},
       {"plan", result.plan},
       {"condition",
        {{"caption", result.condition.caption},
         {"duration_seconds", result.condition.duration_seconds},
         {"bpm", result.condition.bpm},
         {"timesignature", result.condition.timesignature},
         {"keyscale", result.condition.keyscale},
         {"vocal_language", result.condition.vocal_language},
         {"caption_source", result.condition.caption_source}}}};
  std::fprintf(stderr,
               "[acemusic] run %d: lm %.0f ms, dit %.0f ms, decode %.0f ms, total %.0f ms for %.2f s audio "
               "(rtf %.3f)\n",
               index, lm_ms, dit_ms, decode_ms, total_ms, audio_sec, audio_sec > 0 ? total_ms / 1000.0 / audio_sec : 0.0);
  return run;
}

int generate(const Args& a) {
  int devs = 0;
  if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw std::runtime_error("no CUDA GPU");
  lm::Request request{.caption = a.prompt,
                      .lyrics = a.lyrics,
                      .duration = a.duration,
                      .max_duration = a.max_duration,
                      .bpm = a.bpm,
                      .keyscale = a.keyscale,
                      .timesignature = a.timesignature,
                      .language = a.language,
                      .seed = a.seed};
  if (!a.sampling_json.empty()) request.sampling = lm::read_recipes(a.sampling_json, request.sampling);

  Vram vram;
  vram.sample();
  vram.baseline = vram.peak;
  Models m;
  double cold_load_ms = 0.0;
  if (!a.release_between_stages) {
    load_lm(m, a, vram);
    load_dit(m, a, vram);
    load_decoder(m, a, vram);
    cold_load_ms = m.lm_load_ms + m.dit_load_ms + m.decoder_load_ms;
  }

  std::vector<Run> runs;
  for (int i = 0; i < a.repeat; ++i) runs.push_back(run_once(m, a, request, vram, i));

  nlohmann::json metrics = runs.front().metrics;
  metrics["cold_load_ms"] = cold_load_ms;
  metrics["lm_load_ms"] = m.lm_load_ms;
  metrics["dit_load_ms"] = m.dit_load_ms;
  metrics["decoder_load_ms"] = m.decoder_load_ms;
  metrics["cold_total_ms"] = cold_load_ms + runs.front().metrics["total_ms"].get<double>();
  metrics["peak_vram_mib"] = vram.peak_mib();
  metrics["peak_vram_note"] = "device-wide used memory over the start, sampled after each load and stage";
  metrics["mode"] = a.release_between_stages ? "release_between_stages" : "resident";
  metrics["repeat"] = a.repeat;
  bool deterministic = true;
  nlohmann::json all = nlohmann::json::array();
  for (const Run& r : runs) {
    all.push_back(r.metrics);
    deterministic = deterministic && r.music_tokens == runs.front().music_tokens;
  }
  metrics["runs"] = all;
  metrics["music_tokens_deterministic"] = deterministic;
  if (runs.size() > 1) {
    nlohmann::json warm;
    for (const char* key : {"load_ms", "lm_ms", "dit_ms", "decode_ms", "total_ms", "rtf"}) {
      double sum = 0.0;
      for (std::size_t i = 1; i < runs.size(); ++i) sum += runs[i].metrics[key].get<double>();
      warm[key] = sum / double(runs.size() - 1);
    }
    metrics["warm_mean"] = warm;
  }
  metrics["config"] = {{"model_dir", a.model_dir.string()},
                       {"prompt", a.prompt},
                       {"lyrics", a.lyrics},
                       {"duration", a.duration},
                       {"seed", a.seed},
                       {"steps", a.steps},
                       {"flow", a.flow},
                       {"forwards", forwards_of(a.flow, a.steps)},
                       {"lm_storage", a.lm_f32 ? "f32" : "bf16+widen"},
                       {"dit_storage", a.dit_f32 ? "f32" : "bf16+widen"},
                       {"sampling",
                        {{"plan", recipe_json(request.sampling.plan)},
                         {"music", recipe_json(request.sampling.music)},
                         {"source", a.sampling_json.empty() ? "port defaults (unverified)" : a.sampling_json.string()}}},
                       {"rng", "mt19937_64 per stage pass (not torch's generator)"}};
  if (!a.metrics_json.empty()) {
    std::ofstream out(a.metrics_json, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + a.metrics_json.string());
    out << metrics.dump(2) << "\n";
  }
  if (!a.tokens_json.empty()) {
    std::ofstream out(a.tokens_json, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + a.tokens_json.string());
    out << nlohmann::json{{"music_tokens", runs.front().music_tokens}, {"plan", runs.front().metrics["plan"]}}.dump()
        << "\n";
  }
  std::printf("wrote %s (%.2f s, %d music tokens); peak_vram_mib=%.0f\n", a.out.string().c_str(),
              runs.front().metrics["audio_sec"].get<double>(), int(runs.front().music_tokens.size()), vram.peak_mib());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    return generate(parse(argc, argv));
  } catch (const std::exception& error) {
    std::fprintf(stderr, "acemusic_generate: %s\n", error.what());
    return 1;
  }
}
