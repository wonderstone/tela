#pragma once

#include "models/audio_codec/audio_io.h"
#include "models/music3/ar_lm.h"
#include "models/music3/config.h"
#include "models/music3/dav.h"
#include "models/music3/dit.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <string>

namespace h3::music3 {

struct Music3Request {
  std::string caption;
  std::string lyrics = "[Instrumental]";
  double max_duration = 15.0;
  std::uint64_t seed = 42;
  int steps = kDefaultSteps;
  float cfg_scale = kDefaultDitCfgScale;
  float ar_cfg_scale = kDefaultArCfgScale;
  int ar_top_k = kDefaultArTopK;
};

struct Music3Result {
  h3::audio_codec::AudioBuffer audio;  // 44.1 kHz stereo
  int ar_frames = 0;
  int dit_chunks = 0;
  double duration_seconds = 0.0;
  double tokenize_ms = 0.0;
  double prefill_ms = 0.0;
  double ar_decode_ms = 0.0;
  double cond_ms = 0.0;
  double dit_ms = 0.0;
  double vocoder_ms = 0.0;
  double total_ms = 0.0;
  double peak_vram_mb = 0.0;
};

class Music3Pipeline {
 public:
  Music3Pipeline() = default;
  ~Music3Pipeline();
  Music3Pipeline(const Music3Pipeline&) = delete;
  Music3Pipeline& operator=(const Music3Pipeline&) = delete;

  void configure(const ModelPaths& paths);
  void preload();
  void unload();

  bool configured() const noexcept { return configured_; }
  bool ar_loaded() const noexcept { return ar_.loaded(); }
  bool dit_loaded() const noexcept { return dit_.loaded(); }
  bool dav_loaded() const noexcept { return dav_.loaded(); }
  const ModelPaths& config() const noexcept { return cfg_; }

  Music3Result generate(const Music3Request& req);

 private:
  void ensure_stream();
  void ensure_ar();
  void ensure_dit();
  void ensure_dav();

  ModelPaths cfg_;
  bool configured_ = false;
  cudaStream_t stream_ = nullptr;

  Music3ArModel ar_;
  Music3DitModel dit_;
  Music3DavModel dav_;
};

}  // namespace h3::music3
