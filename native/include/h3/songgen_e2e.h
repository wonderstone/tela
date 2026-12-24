// SongGeneration (LeVo) end to end over a converted model root: conditions -> LeLM tokens (mixed + vocal + bgm
// codebooks) -> [flow decoder -> VAE] -> 48 kHz stereo. Stages that are not ported yet stop the run at the last
// finished stage (stage_reached) instead of faking audio.
#pragma once

#include "h3/songgen_flow_vae.h"
#include "h3/songgen_lm.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace h3::songgen {

enum class Output { mixed, separate, vocal, bgm };

Output parse_output(std::string_view name);  // "mixed" | "separate" | "vocal" | "bgm"
const char* output_name(Output output);

struct PipelineOptions {
  lm::Options lm;
  bool load_vae = true;
  bool load_flows = true;
};

struct SongRequest {
  std::filesystem::path conditions;  // safetensors: cond_prefix F32 [P, D], uncond_prefix F32 [Pu, D], optional U8 masks
  double duration_seconds = 30.0;
  std::uint64_t seed = 0;
  std::optional<lm::Sampling> sampling;  // nullopt = lm/config.json's defaults
  Output output = Output::mixed;
};

struct SongResult {
  lm::Result tokens;
  std::vector<float> audio;  // planar [2, samples] once the flow decoder lands
  int sample_rate = 0;
  std::string stage_reached;  // "tokens" or "audio"
  std::string note;
};

class Pipeline {
 public:
  // root/{lm, vae, flow_1rvq, flow_septoken} as tools/convert_songgen_weights.py writes them.
  void load(const std::filesystem::path& root, const PipelineOptions& options = {});
  void release();

  lm::Model& lm() { return lm_; }
  flow_vae::Vae& vae() { return vae_; }
  flow_vae::Flow& flow_mixed() { return flow_mixed_; }
  flow_vae::Flow& flow_tracks() { return flow_tracks_; }

  SongResult generate(const SongRequest& request);

 private:
  lm::Model lm_;
  flow_vae::Vae vae_;
  flow_vae::Flow flow_mixed_, flow_tracks_;
};

// Fills cond/uncond prefix rows (and masks) of a request from a conditions file.
void read_conditions(const std::filesystem::path& file, int dim, lm::Request& request);
// tokens I32 [code_depth, frames] (+ metadata finish / frame_rate) as safetensors.
void write_tokens(const std::filesystem::path& file, const lm::Result& result, int frame_rate);

}  // namespace h3::songgen
