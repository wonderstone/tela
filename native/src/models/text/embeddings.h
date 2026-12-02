#pragma once

#include "core/safetensors.h"
#include "models/text/config.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace h3::text_encoder {

// Gather directly from the mapped checkpoint, dequantizing only tokens present in this prompt.
class Embeddings {
 public:
  Embeddings(const TensorView& weight, const TensorView* scale) : weight_(weight) {
    if (weight.shape.size() != 2 || weight.shape[0] <= 0 || weight.shape[1] != hidden)
      throw std::runtime_error("text encoder: invalid model.embed_tokens.weight shape");
    if (weight.dtype == Dtype::bf16) return;
    if (weight.dtype != Dtype::i8)
      throw std::runtime_error("text encoder: model.embed_tokens.weight requires BF16 or I8");
    if (!scale || scale->dtype != Dtype::f32 || !scale->shape.empty() || scale->bytes != sizeof(float))
      throw std::runtime_error("text encoder: I8 embeddings require scalar F32 model.embed_tokens.weight_scale");
    std::memcpy(&scale_, scale->data, sizeof(scale_));
    if (!std::isfinite(scale_))
      throw std::runtime_error("text encoder: non-finite model.embed_tokens.weight_scale");
  }

  void append(int token, std::vector<__nv_bfloat16>& out) const {
    if (token < 0 || token >= weight_.shape[0]) throw std::out_of_range("text encoder: token outside embedding table");
    const std::size_t offset = std::size_t(token) * hidden;
    const auto first = out.size();
    out.resize(first + hidden);
    if (weight_.dtype == Dtype::bf16) {
      std::memcpy(out.data() + first, weight_.data + offset * sizeof(__nv_bfloat16), hidden * sizeof(__nv_bfloat16));
    } else {
      const auto* row = reinterpret_cast<const std::int8_t*>(weight_.data) + offset;
      for (int i = 0; i < hidden; ++i) out[first + i] = __float2bfloat16_rn(float(row[i]) * scale_);
    }
  }

 private:
  const TensorView& weight_;
  float scale_ = 1.f;
};

}
