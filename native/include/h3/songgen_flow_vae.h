// SongGeneration (LeVo) token-to-audio side: the Stable Audio 1D VAE (Oobleck, 64-channel 25 Hz latents <-> 48 kHz
// stereo, run by audio_codec::AutoencoderOobleck) and the Flow1dVAE decoders' token front end (RVQ dequantization,
// DAC from_codes). The flow-matching estimator (features -> latents) is not ported yet: latents() fails closed.
#pragma once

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

// <flow_dir>/config.json (format tela.songgen.flow/1).
struct FlowConfig {
  std::string kind;  // flow_1rvq (mixed track) or flow_septoken (vocal + bgm tracks)
  std::vector<RvqGroup> rvq;
};

FlowConfig read_flow_config(const std::filesystem::path& flow_dir);

class Flow {
 public:
  Flow();
  ~Flow();
  Flow(const Flow&) = delete;
  Flow& operator=(const Flow&) = delete;
  Flow(Flow&&) noexcept;
  Flow& operator=(Flow&&) noexcept;

  void load(const std::filesystem::path& flow_dir);
  void release();
  bool loaded() const noexcept;
  const FlowConfig& config() const;

  // codes [n_q, frames] of RVQ group `group` -> features [frames, out_dim] = sum_q out_proj_q(codebook_q[codes_q]).
  std::vector<float> features(int group, std::span<const std::int32_t> codes, int frames);
  // codes -> VAE latents [64, frames]: the flow-matching estimator, not ported yet (throws, naming the milestone).
  std::vector<float> latents(std::span<const std::int32_t> codes, int frames, std::uint64_t seed);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::songgen::flow_vae
