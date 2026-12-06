#pragma once

#include "models/text/encoder.h"
#include "models/text/tokenizer.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace h3::text_encoder {

struct Grid {
  int h = 0, w = 0;
};

struct Tokens {
  std::vector<std::int32_t> ids;
  std::vector<Grid> grids;
  std::vector<std::int32_t> vision;
  std::vector<std::uint8_t> tags;
  std::vector<float> positions;
  std::vector<std::uint8_t> span_is_video;
  float next = 0;
};

Tokens present(const Tokenizer& tokenizer, std::span<const Picture> sheets,
               std::string_view picture_label = "<Picture %d>: ");
Tokens present(const Tokenizer& tokenizer, const Picture& sheet,
               std::string_view picture_label = "<Picture %d>: ");
Tokens present(const Tokenizer& tokenizer, const Clip& clip, int prefix_rows, float prefix_position,
               int first_picture_index = 1, std::string_view picture_label = "<Picture %d>: ");

inline constexpr std::string_view qwen21_default_system_prompt =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

struct VisionSpan {
  int start = 0;  // index in full token sequence of first <|image_pad|>
  int count = 0;  // number of merged vision tokens
};

struct Qwen21Tokens {
  Tokens tokens;
  int system_prefix_len = 0;            // tokens before second <|im_start|> (dropped post-LM)
  std::vector<VisionSpan> vision_spans; // per-reference <|image_pad|> spans in full sequence
  std::vector<int> image_slots;         // insertion indices after dropping system prefix & vision spans
};

Qwen21Tokens present_qwen21(const Tokenizer& tokenizer, std::string_view prompt,
                            std::span<const Picture> refs = {},
                            std::string_view system_prompt = qwen21_default_system_prompt);

std::vector<float2> rope(const Tokens& tokens, const Config& cfg = qwen3_vl_32b());

}
