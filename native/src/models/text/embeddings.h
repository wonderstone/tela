#pragma once

#include "core/hadamard.h"
#include "core/safetensors.h"
#include "models/text/config.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace h3::text_encoder {

// Gather directly from the mapped checkpoint, dequantizing only tokens present in this prompt.
// Supports BF16, scalar-scale I8, per-row [vocab] / [vocab, 1] F32 scale I8, and ConvRot-256 I8 tables.
class Embeddings {
 public:
  Embeddings(const TensorView& weight, const TensorView* scale, int expected_hidden = hidden,
             bool convrot_h256 = false)
      : weight_(weight), hidden_(expected_hidden), convrot_h256_(convrot_h256) {
    if (hidden_ <= 0) throw std::invalid_argument("text encoder: expected_hidden must be positive");
    if (weight.shape.size() != 2 || weight.shape[0] <= 0 || weight.shape[1] != hidden_)
      throw std::runtime_error("text encoder: invalid model.embed_tokens.weight shape");
    if (weight.dtype == Dtype::bf16) return;
    if (weight.dtype != Dtype::i8)
      throw std::runtime_error("text encoder: model.embed_tokens.weight requires BF16 or I8");
    if (convrot_h256_ && (hidden_ % 256 != 0))
      throw std::runtime_error("text encoder: ConvRot-256 embeddings require hidden % 256 == 0");
    if (!scale || scale->dtype != Dtype::f32)
      throw std::runtime_error("text encoder: I8 embeddings require F32 model.embed_tokens.weight_scale");

    const std::int64_t vocab = weight.shape[0];
    if (scale->shape.empty() && scale->bytes == sizeof(float)) {
      std::memcpy(&scalar_scale_, scale->data, sizeof(scalar_scale_));
      if (!std::isfinite(scalar_scale_))
        throw std::runtime_error("text encoder: non-finite model.embed_tokens.weight_scale");
    } else if (((scale->shape.size() == 1 && scale->shape[0] == vocab) ||
                (scale->shape.size() == 2 && scale->shape[0] == vocab && scale->shape[1] == 1)) &&
               scale->bytes == std::size_t(vocab) * sizeof(float)) {
      row_scales_ = reinterpret_cast<const float*>(scale->data);
      for (std::int64_t i = 0; i < vocab; ++i) {
        if (!std::isfinite(row_scales_[i]))
          throw std::runtime_error("text encoder: non-finite per-row model.embed_tokens.weight_scale");
      }
    } else {
      throw std::runtime_error(
          "text encoder: I8 embeddings require scalar or per-row [vocab, 1] F32 model.embed_tokens.weight_scale");
    }
  }

  int hidden_size() const { return hidden_; }
  bool is_per_row_scale() const { return row_scales_ != nullptr; }
  bool is_convrot_h256() const { return convrot_h256_; }

  void append(int token, std::vector<__nv_bfloat16>& out) const {
    if (token < 0 || token >= weight_.shape[0]) throw std::out_of_range("text encoder: token outside embedding table");
    const std::size_t offset = std::size_t(token) * std::size_t(hidden_);
    const auto first = out.size();
    out.resize(first + std::size_t(hidden_));
    if (weight_.dtype == Dtype::bf16) {
      std::memcpy(out.data() + first, weight_.data + offset * sizeof(__nv_bfloat16),
                  std::size_t(hidden_) * sizeof(__nv_bfloat16));
      return;
    }
    const auto* row = reinterpret_cast<const std::int8_t*>(weight_.data) + offset;
    const float s = row_scales_ ? row_scales_[token] : scalar_scale_;
    if (!convrot_h256_) {
      for (int i = 0; i < hidden_; ++i) out[first + i] = __float2bfloat16_rn(float(row[i]) * s);
      return;
    }
    std::vector<float> buf(static_cast<std::size_t>(hidden_));
    for (int i = 0; i < hidden_; ++i) buf[i] = float(row[i]) * s;
    h3::convrot_h256(buf.data(), buf.size());
    for (int i = 0; i < hidden_; ++i) out[first + i] = __float2bfloat16_rn(buf[i]);
  }

 private:
  const TensorView& weight_;
  int hidden_ = hidden;
  bool convrot_h256_ = false;
  float scalar_scale_ = 1.f;
  const float* row_scales_ = nullptr;
};

}
