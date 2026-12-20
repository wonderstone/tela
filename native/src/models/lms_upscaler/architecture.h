#pragma once

#include "models/lms_upscaler/geometry.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace h3::lms_upscaler {

struct Tensor {
  std::string key;
  std::vector<std::int64_t> dims;
  Precision dtype;
};

struct Layer {
  int weight, bias;
};

struct Block {
  int in, out, tk = 0;
  Layer norm_in, conv_in, film, norm_out, conv_out;
  Layer skip{-1, -1};
};

struct Architecture {
  Layer conv_in, embed_in, embed_out, norm_out, conv_out;
  std::vector<Block> in, out;
  int channels, mid_channels, out_channels, max_channels, overlap;
  int max_conv_cols;
};

Architecture detect(std::span<const Tensor> tensors);

}
