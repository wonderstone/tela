#pragma once

#include "models/vae/video/crisp_geometry.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace h3 {
class Safetensors;
}

namespace h3::vae::crisp {

// MiniMax-H3 CrispVAE (crispvae.py::H3PerceiverFastDecoder): normalised latent [24, T, h, w] -> RGB u8 [F, 16h, 16w, 3].
class Decoder {
 public:
  explicit Decoder(const Safetensors& file);
  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  const Config& config() const;
  void set_vram_budget(std::size_t bytes);
  std::size_t scratch_bytes(int t, int h, int w, bool with_f32 = false) const;

  std::vector<std::uint8_t> decode(const float* latent, int t, int h, int w, void* scratch, std::size_t scratch_bytes,
                                   cudaStream_t stream, std::vector<float>* frames_f32 = nullptr) const;

  struct Impl;

 private:
  std::unique_ptr<Impl> impl_;
};

}
