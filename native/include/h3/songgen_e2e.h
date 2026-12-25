// SongGeneration (LeVo) end to end over a converted model root: conditions -> LeLM tokens (mixed + vocal + bgm
// codebooks) -> Flow1dVAESeparate (vocal + bgm tokens -> VAE latents) -> Stable Audio VAE -> 48 kHz stereo, as
// generate.py with the separate tokenizer does (the mixed codebook only steers the LM; decoding reads codebooks 1, 2).
#pragma once

#include "h3/songgen_conditioner.h"
#include "h3/songgen_flow_vae.h"
#include "h3/songgen_lm.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace h3::songgen {

enum class Output { mixed, separate, vocal, bgm };

Output parse_output(std::string_view name);  // "mixed" | "separate" | "vocal" | "bgm"
const char* output_name(Output output);

struct PipelineOptions {
  lm::Options lm;  // lm.storage: the Llama layers
  bool load_vae = true;
  bool load_flow = true;  // flow_septoken (the decoder); flow_1rvq only tokenizes prompts and is not loaded
  Storage flow_storage = Storage::f32;  // the estimator blocks; the VAE is FP32 in every mode
  bool load_conditioner = false;        // native Qwen2 text frontend (lm/model.safetensors cond.* + tokenizer)
  std::filesystem::path tokenizer_dir;  // optional explicit tokenizer dir; empty = find_tokenizer_dir(root)
};

struct SongRequest {
  // Either `conditions` (safetensors from tools/dump_songgen_parity.py --conditions) OR `text` (native frontend).
  std::filesystem::path conditions;
  std::optional<TextPrompt> text;
  double duration_seconds = 30.0;
  std::uint64_t seed = 0;
  std::optional<lm::Sampling> sampling;  // nullopt = lm/config.json's defaults
  Output output = Output::mixed;
  flow_vae::DecodeOptions decode;
  bool decode_audio = true;  // false stops at tokens
};

struct SongResult {
  lm::Result tokens;
  std::vector<float> audio;              // planar [2, samples]: mixed, or the vocal / bgm stem for those outputs
  std::vector<float> vocal_audio, bgm_audio;  // Output::separate only
  int samples = 0, sample_rate = 0;
  std::string stage_reached;  // "tokens" or "audio"
  double flow_ms = 0.0, vae_ms = 0.0;
};

class Pipeline {
 public:
  // root/{lm, vae, flow_septoken} as tools/convert_songgen_weights.py writes them.
  void load(const std::filesystem::path& root, const PipelineOptions& options = {});
  void release();

  lm::Model& lm() { return lm_; }
  flow_vae::Vae& vae() { return vae_; }
  flow_vae::Flow& flow() { return flow_; }
  TextConditioner& conditioner() { return conditioner_; }

  SongResult generate(const SongRequest& request);
  // codes [code_depth, frames] (lm::Result layout) -> audio for one output (not separate).
  flow_vae::DecodeResult decode(const lm::Result& tokens, Output output, const flow_vae::DecodeOptions& options);
  // vocal / bgm codes [frames] -> audio for one output (not separate): 'bgm' silences the vocal track (fill_vocal),
  // 'vocal' the bgm track (fill_bgm), as codeclm.py generate_audio does.
  flow_vae::DecodeResult decode_tracks(std::span<const std::int32_t> vocal, std::span<const std::int32_t> bgm,
                                       Output output, const flow_vae::DecodeOptions& options);

 private:
  lm::Model lm_;
  flow_vae::Vae vae_;
  flow_vae::Flow flow_;
  TextConditioner conditioner_;
};

// Fills the cond / uncond rows (and banned_mixed) of a request from a conditions file.
void read_conditions(const std::filesystem::path& file, int dim, lm::Request& request);
// tokens I32 [code_depth, frames] (+ metadata finish / frame_rate) as safetensors.
void write_tokens(const std::filesystem::path& file, const lm::Result& result, int frame_rate);

}  // namespace h3::songgen
