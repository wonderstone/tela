#include "h3/songgen_e2e.h"

#include "core/safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace h3::songgen {

namespace {

namespace fs = std::filesystem;

void fail(const std::string& what) { throw std::runtime_error("songgen e2e: " + what); }

std::vector<float> read_rows(const Safetensors& sf, const std::string& name, int dim) {
  const TensorView& v = sf.at(name);
  std::vector<std::int64_t> shape = v.shape;
  while (shape.size() > 2 && shape.front() == 1) shape.erase(shape.begin());
  if (shape.size() != 2 || shape[1] != dim) fail(name + ": expected [rows, " + std::to_string(dim) + "]");
  return read_as<float>(sf, name);
}

std::vector<std::int32_t> read_ids(const Safetensors& sf, const std::string& name) {
  if (!sf.has(name)) return {};
  const TensorView& v = sf.at(name);
  std::size_t n = 1;
  for (auto d : v.shape) n *= std::size_t(d);
  std::vector<std::int32_t> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (v.dtype == Dtype::i32) {
      std::memcpy(&out[i], v.data + 4 * i, 4);
    } else if (v.dtype == Dtype::i64) {
      std::int64_t x = 0;
      std::memcpy(&x, v.data + 8 * i, 8);
      out[i] = std::int32_t(x);
    } else {
      fail(name + ": must be I32 or I64");
    }
  }
  return out;
}

// Row k of codes [depth, frames].
std::vector<std::int32_t> track_row(const lm::Result& r, int k) {
  if (k < 0 || k >= r.code_depth) fail("codebook outside the tokens");
  const auto first = r.codes.begin() + std::ptrdiff_t(std::size_t(k) * r.frames);
  return std::vector<std::int32_t>(first, first + r.frames);
}

}  // namespace

Output parse_output(std::string_view name) {
  if (name == "mixed") return Output::mixed;
  if (name == "separate") return Output::separate;
  if (name == "vocal") return Output::vocal;
  if (name == "bgm") return Output::bgm;
  fail("unknown output '" + std::string(name) + "' (mixed, separate, vocal, bgm)");
  return Output::mixed;
}

const char* output_name(Output output) {
  switch (output) {
    case Output::mixed: return "mixed";
    case Output::separate: return "separate";
    case Output::vocal: return "vocal";
    case Output::bgm: return "bgm";
  }
  return "mixed";
}

void read_conditions(const fs::path& file, int dim, lm::Request& request) {
  const Safetensors sf(file);
  for (const char* name : {"cond_prefix", "cond_track"})
    if (!sf.has(name)) fail(file.string() + " lacks " + name + " (write it with tools/dump_songgen_parity.py --conditions)");
  request.cond_prefix = read_rows(sf, "cond_prefix", dim);
  request.cond_track = read_rows(sf, "cond_track", dim);
  if (sf.has("uncond_prefix")) {
    if (!sf.has("uncond_track")) fail(file.string() + " has uncond_prefix without uncond_track");
    request.uncond_prefix = read_rows(sf, "uncond_prefix", dim);
    request.uncond_track = read_rows(sf, "uncond_track", dim);
  }
  if (request.cond_track.size() != request.cond_prefix.size() ||
      request.uncond_track.size() != request.uncond_prefix.size())
    fail(file.string() + ": track rows must match their prefix rows");
  request.banned_mixed = read_ids(sf, "banned_mixed");
}

void write_tokens(const fs::path& file, const lm::Result& result, int frame_rate) {
  if (result.frames <= 0) fail("no tokens to write");
  const std::vector<std::pair<std::string, TensorView>> tensors = {
      {"tokens", TensorView{Dtype::i32, {result.code_depth, result.frames},
                            reinterpret_cast<const std::byte*>(result.codes.data()),
                            result.codes.size() * sizeof(std::int32_t)}}};
  write_safetensors(file, tensors);
  std::fprintf(stderr, "[songgen] tokens %d x %d (%.2f s at %d Hz, finish=%s) -> %s\n", result.code_depth,
               result.frames, double(result.frames) / frame_rate, frame_rate, result.finish.c_str(),
               file.string().c_str());
}

void Pipeline::load(const fs::path& root, const PipelineOptions& options) {
  release();
  lm_.load(root / "lm", options.lm);
  if (options.load_conditioner) {
    const fs::path tok_dir = find_tokenizer_dir(root, options.tokenizer_dir);
    conditioner_.load(root / "lm", tok_dir);
  }
  if (options.load_vae) vae_.load(root / "vae");
  if (options.load_flow) {
    flow_.load(root / "flow_septoken", options.flow_storage);
    if (!flow_.config().has_estimator)
      fail((root / "flow_septoken").string() + " has no estimator config (re-run tools/convert_songgen_weights.py)");
  }
}

void Pipeline::release() {
  conditioner_.release();
  lm_.release();
  vae_.release();
  flow_.release();
}

flow_vae::DecodeResult Pipeline::decode(const lm::Result& tokens, Output output,
                                        const flow_vae::DecodeOptions& options) {
  if (tokens.code_depth < 3 || tokens.frames <= 0) fail("decode: tokens need the vocal and bgm codebooks");
  const std::vector<std::int32_t> vocal = track_row(tokens, 1), bgm = track_row(tokens, 2);
  return decode_tracks(vocal, bgm, output, options);
}

flow_vae::DecodeResult Pipeline::decode_tracks(std::span<const std::int32_t> vocal_codes,
                                               std::span<const std::int32_t> bgm_codes, Output output,
                                               const flow_vae::DecodeOptions& options) {
  if (output == Output::separate) fail("decode: pick mixed, vocal or bgm");
  if (vocal_codes.empty() || vocal_codes.size() != bgm_codes.size()) fail("decode: vocal / bgm codes must be [frames]");
  const flow_vae::FlowConfig& fc = flow_.config();
  std::vector<std::int32_t> vocal(vocal_codes.begin(), vocal_codes.end());
  std::vector<std::int32_t> bgm(bgm_codes.begin(), bgm_codes.end());
  // codeclm.py generate_audio: 'bgm' silences the vocal track with code 3142, 'vocal' the bgm track with 9670.
  if (output == Output::bgm) std::fill(vocal.begin(), vocal.end(), fc.fill_vocal);
  if (output == Output::vocal) std::fill(bgm.begin(), bgm.end(), fc.fill_bgm);
  const int frames = int(vocal.size());
  return flow_vae::decode_tracks(flow_, vae_, vocal, bgm, frames, options);
}

SongResult Pipeline::generate(const SongRequest& request) {
  if (!lm_.loaded()) fail("pipeline not loaded");
  const lm::Config& cfg = lm_.config();
  if (!(request.duration_seconds > 0.0) || request.duration_seconds > cfg.max_dur)
    fail("duration must be in (0, " + std::to_string(cfg.max_dur) + "] seconds");
  lm::Request lr;
  lr.frames = int(std::lround(request.duration_seconds * cfg.frame_rate));
  lr.seed = request.seed;
  lr.sampling = request.sampling.value_or(lm::default_sampling(cfg));
  if (request.text) {
    if (!request.conditions.empty()) fail("provide either conditions or text, not both");
    if (!conditioner_.loaded()) fail("text conditioning needs PipelineOptions::load_conditioner");
    TextPrompt prompt = *request.text;
    prompt.bgm_mode = prompt.bgm_mode || request.output == Output::bgm;
    ConditionRows rows = conditioner_.encode(prompt, lr.sampling.cfg_coef != 1.0);
    lr.cond_prefix = std::move(rows.cond_prefix);
    lr.cond_track = std::move(rows.cond_track);
    lr.uncond_prefix = std::move(rows.uncond_prefix);
    lr.uncond_track = std::move(rows.uncond_track);
    lr.banned_mixed = std::move(rows.banned_mixed);
  } else {
    read_conditions(request.conditions, cfg.dim, lr);
  }
  SongResult out;
  out.tokens = lm::generate(lm_, lr);
  out.stage_reached = "tokens";
  out.sample_rate = vae_.loaded() ? vae_.sample_rate() : cfg.sample_rate;
  if (!request.decode_audio) return out;
  if (!vae_.loaded() || !flow_.loaded()) fail("audio needs the VAE and flow_septoken (PipelineOptions)");
  const auto run = [&](Output o) {
    flow_vae::DecodeResult d = decode(out.tokens, o, request.decode);
    out.flow_ms += d.flow_ms;
    out.vae_ms += d.vae_ms;
    out.samples = d.samples;
    return std::move(d.audio);
  };
  if (request.output == Output::separate) {
    out.audio = run(Output::mixed);
    out.vocal_audio = run(Output::vocal);
    out.bgm_audio = run(Output::bgm);
  } else {
    out.audio = run(request.output);
  }
  out.stage_reached = "audio";
  return out;
}

}  // namespace h3::songgen
