#pragma once

#include "models/lms_upscaler/geometry.h"

#include <cuda_runtime_api.h>

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace h3::lms_upscaler {

class Model {
 public:
  Model(const std::filesystem::path& path, Precision precision);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  std::size_t vram_bytes(Shape input, Target target, bool chunking) const;
  std::vector<float> upscale(std::span<const float> latent, Shape input, Target target, bool chunking,
                             cudaStream_t stream, Domain domain = Domain::vae_raw) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
