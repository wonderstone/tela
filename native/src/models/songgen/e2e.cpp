#include "h3/songgen_e2e.h"

#include "core/safetensors.h"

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

std::vector<unsigned char> read_mask(const Safetensors& sf, const std::string& name, std::size_t rows) {
  if (!sf.has(name)) return {};
  const TensorView& v = sf.at(name);
  std::size_t n = 1;
  for (auto d : v.shape) n *= std::size_t(d);
  if (n != rows) fail(name + ": one entry per prefix row expected");
  std::vector<unsigned char> out(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (v.dtype == Dtype::u8 || v.dtype == Dtype::i8) {
      out[i] = v.data[i] != std::byte{0};
    } else if (v.dtype == Dtype::i32) {
      std::int32_t x = 0;
      std::memcpy(&x, v.data + 4 * i, 4);
      out[i] = x != 0;
    } else if (v.dtype == Dtype::i64) {
      std::int64_t x = 0;
      std::memcpy(&x, v.data + 8 * i, 8);
      out[i] = x != 0;
    } else {
      fail(name + ": mask must be U8, I32 or I64");
    }
  }
  return out;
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
  if (!sf.has("cond_prefix")) fail(file.string() + " lacks cond_prefix");
  request.cond_prefix = read_rows(sf, "cond_prefix", dim);
  request.uncond_prefix = sf.has("uncond_prefix") ? read_rows(sf, "uncond_prefix", dim) : std::vector<float>{};
  request.cond_valid = read_mask(sf, "cond_valid", request.cond_prefix.size() / std::size_t(dim));
  request.uncond_valid = read_mask(sf, "uncond_valid", request.uncond_prefix.size() / std::size_t(dim));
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
  if (options.load_vae) vae_.load(root / "vae");
  if (options.load_flows) {
    if (fs::exists(root / "flow_1rvq" / "config.json")) flow_mixed_.load(root / "flow_1rvq");
    if (fs::exists(root / "flow_septoken" / "config.json")) flow_tracks_.load(root / "flow_septoken");
  }
}

void Pipeline::release() {
  lm_.release();
  vae_.release();
  flow_mixed_.release();
  flow_tracks_.release();
}

SongResult Pipeline::generate(const SongRequest& request) {
  if (!lm_.loaded()) fail("pipeline not loaded");
  const lm::Config& cfg = lm_.config();
  if (!(request.duration_seconds > 0.0) || request.duration_seconds > cfg.max_dur)
    fail("duration must be in (0, " + std::to_string(cfg.max_dur) + "] seconds");
  lm::Request lr;
  read_conditions(request.conditions, cfg.dim, lr);
  lr.frames = int(std::lround(request.duration_seconds * cfg.frame_rate));
  lr.seed = request.seed;
  lr.sampling = request.sampling.value_or(lm::default_sampling(cfg));
  SongResult out;
  out.tokens = lm::generate(lm_, lr);
  out.stage_reached = "tokens";
  out.sample_rate = vae_.loaded() ? vae_.sample_rate() : cfg.sample_rate;
  out.note = std::string("output=") + output_name(request.output) +
             ": the Flow1dVAE estimator is not ported yet (M2), so the run stops at tokens";
  return out;
}

}  // namespace h3::songgen
