// SongGeneration (LeVo) token-to-audio side in exact FP32 on CUDA: the Stable Audio 1D VAE (Oobleck, 64-channel
// 25 Hz latents <-> 48 kHz stereo, run by audio_codec::AutoencoderOobleck), the Flow1dVAE decoders' RVQ front end
// (DAC from_codes) and the Flow1dVAESeparate flow-matching decoder (model_septoken.py PromptCondAudioDiffusion: a
// 16-layer GPT2 estimator with adaLN-single timestep modulation, CFG Euler ODE) windowed as Tango.code2sound does.
#pragma once

#include "h3/songgen_storage.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace h3::songgen::flow_vae {

class Vae {
 public:
  Vae();
  ~Vae();
  Vae(const Vae&) = delete;
  Vae& operator=(const Vae&) = delete;
  Vae(Vae&&) noexcept;
  Vae& operator=(Vae&&) noexcept;

  // vae/{config.json, diffusion_pytorch_model.safetensors} from tools/convert_songgen_weights.py.
  void load(const std::filesystem::path& vae_dir);
  void release();
  bool loaded() const noexcept;
  int sample_rate() const;
  int hop_length() const;
  int latent_channels() const;
  int audio_channels() const;
  std::size_t weights_bytes() const noexcept;

  // Planar [latent_channels, frames] -> planar [audio_channels, frames * hop_length].
  std::vector<float> decode(std::span<const float> latents, int frames, int* samples = nullptr);
  // stable_audio_tools decode_audio(chunked=True): chunk_size-frame chunks every chunk_size - overlap frames (the last
  // one flush with the end), each pasted without overlap / 2 frames at its inner edges. frames >= chunk_size.
  std::vector<float> decode_chunked(std::span<const float> latents, int frames, int chunk_size = 128,
                                    int overlap = 32, int* samples = nullptr);
  // Planar [audio_channels, samples] -> planar [latent_channels, frames] (posterior mean).
  std::vector<float> encode(std::span<const float> audio, int samples, int* frames = nullptr);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct RvqGroup {
  std::string prefix;  // e.g. "rvq_bestrq_emb" (tensors <prefix>.quantizers.<q>.{codebook.weight,out_proj.*})
  int n_q = 0, codebook_size = 0, codebook_dim = 0, out_dim = 0;
};

// <flow_dir>/config.json (format tela.songgen.flow/1). The estimator fields are present for flow_septoken.
struct FlowConfig {
  std::string kind;  // flow_1rvq (mixed track) or flow_septoken (vocal + bgm tracks)
  std::vector<RvqGroup> rvq;
  bool has_estimator = false;
  int heads = 20, latent_dim = 64, timestep_channels = 512;
  float layer_norm_eps = 1e-5f;
  double rope_theta = 10000.0, timestep_scale = 1000.0;
  std::string vocal_prefix = "rvq_bestrq_emb", bgm_prefix = "rvq_bestrq_bgm_emb";
  int fill_vocal = 3142, fill_bgm = 9670;  // codeclm.py generate_audio: the silenced track of 'bgm' / 'vocal'
  int window = 1000, hop = 750, steps = 10;
  double guidance = 1.5, sigma_min = 1e-4;
  double normfeat_counts = 0.0;
};

FlowConfig read_flow_config(const std::filesystem::path& flow_dir);

// Host copies of the first estimator call of the last window(), recorded only while enabled (parity diagnosis).
struct FlowTaps {
  bool enabled = false;
  std::vector<float> input;     // [batches * frames, width] estimator inputs_embeds (uncond rows first under CFG)
  std::vector<float> velocity;  // [batches * frames, latent_dim] last latent_dim channels of last_hidden_state
};

class Flow {
 public:
  Flow();
  ~Flow();
  Flow(const Flow&) = delete;
  Flow& operator=(const Flow&) = delete;
  Flow(Flow&&) noexcept;
  Flow& operator=(Flow&&) noexcept;

  // storage applies to the estimator blocks' four matrices (h3/songgen_storage.h); RVQ tables, norms, biases and the
  // timestep / output layers stay FP32.
  void load(const std::filesystem::path& flow_dir, Storage storage = Storage::f32);
  void release();
  bool loaded() const noexcept;
  Storage storage() const noexcept;
  const FlowConfig& config() const;
  int group(const std::string& prefix) const;  // index into config().rvq; throws when absent
  std::size_t weights_bytes() const noexcept;
  FlowTaps& taps();

  // codes [n_q, frames] of RVQ group `group` -> features [frames, out_dim] = sum_q out_proj_q(codebook_q[codes_q]).
  std::vector<float> features(int group, std::span<const std::int32_t> codes, int frames);

  // One estimator call (GPT2Model.forward(inputs_embeds, time_step=t)[..., -latent_dim:]) over `batches` sequences
  // of `frames` rows each: input [batches * frames, width] -> [batches * frames, latent_dim].
  std::vector<float> velocity(std::span<const float> input, int batches, int frames, float t);

  // PromptCondAudioDiffusion.inference_codes (scenario other_seg, latent_length = frames): vocal / bgm codes
  // [frames], the first incontext_frames frames pinned to `incontext` (VAE latents [latent_dim, incontext_frames],
  // channel-major, may be empty when incontext_frames == 0), initial noise [frames, latent_dim] -> VAE latents
  // [latent_dim, frames]. steps / guidance <= 0 take the config's.
  std::vector<float> window(std::span<const std::int32_t> vocal, std::span<const std::int32_t> bgm, int frames,
                            std::span<const float> incontext, int incontext_frames, std::span<const float> noise,
                            int steps = 0, double guidance = 0.0);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct DecodeOptions {
  int steps = 0;          // 0 = config (10, generate_audio's num_steps)
  double guidance = 0.0;  // 0 = config (1.5)
  std::uint64_t seed = 0;
  // Initial noise per window, [window][frames * latent_dim] frame-major; empty = Gaussian draws from seed.
  std::vector<std::vector<float>> noise;
  int vae_chunk = 128, vae_overlap = 32;  // decode_audio(chunked=True) defaults
};

struct DecodeResult {
  std::vector<float> audio;  // planar [audio_channels, samples]
  int samples = 0, windows = 0;
  double flow_ms = 0.0, vae_ms = 0.0;
};

// Gaussian noise [frames * channels] for window `index` (mt19937_64 seeded with seed ^ index, Box-Muller).
std::vector<float> window_noise(std::uint64_t seed, int index, int frames, int channels);

// Tango.code2sound without a prompt: tracks shorter than a window are tiled to one window, longer ones tiled up to a
// whole number of hops; windows of config().window frames every hop frames, each pinned to the previous window's last
// window - hop latents; every window VAE-decoded (chunked) and cross-faded linearly over the overlap; cut to
// frames / 100 * 4 * sample_rate samples.
DecodeResult decode_tracks(Flow& flow, Vae& vae, std::span<const std::int32_t> vocal,
                           std::span<const std::int32_t> bgm, int frames, const DecodeOptions& options);

}  // namespace h3::songgen::flow_vae
