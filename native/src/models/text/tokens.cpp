#include "models/text/tokens.h"

#include "models/text/config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::text_encoder {

namespace {

std::pair<int, int> smart_resize(int height, int width, double max_pixels = 12845056.0) {
  if (height <= 0 || width <= 0) throw std::runtime_error("tokens: picture dimensions must be positive");
  constexpr int factor = patch * merge;
  constexpr double min_pixels = 3136.0;
  int h_bar = int(std::nearbyint(double(height) / factor)) * factor;
  int w_bar = int(std::nearbyint(double(width) / factor)) * factor;
  if (double(h_bar) * w_bar > max_pixels) {
    const double beta = std::sqrt((double(height) * width) / max_pixels);
    h_bar = std::max(factor, int(std::floor(height / beta / factor)) * factor);
    w_bar = std::max(factor, int(std::floor(width / beta / factor)) * factor);
  } else if (double(h_bar) * w_bar < min_pixels) {
    const double beta = std::sqrt(min_pixels / (double(height) * width));
    h_bar = int(std::ceil(height * beta / factor)) * factor;
    w_bar = int(std::ceil(width * beta / factor)) * factor;
  }
  return {h_bar, w_bar};
}

std::string unescape_parens(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (std::size_t i = 0; i < text.size(); ++i) {
    if (text[i] == '\\' && i + 1 < text.size() && (text[i + 1] == '(' || text[i + 1] == ')')) {
      out.push_back(text[++i]);
    } else {
      out.push_back(text[i]);
    }
  }
  return out;
}

void append_text(Tokens& out, const Tokenizer& tokenizer, std::string_view text) {
  if (text.empty()) return;
  const std::vector<std::int32_t> ids = tokenizer.encode(text);
  out.ids.insert(out.ids.end(), ids.begin(), ids.end());
  out.tags.insert(out.tags.end(), ids.size(), 1);
}

void append_vision(Tokens& out, const Picture& pic, std::vector<std::pair<int, int>>& spans,
                   double max_pixels = 12845056.0, std::int32_t pad_id = 0) {
  const auto [hb, wb] = smart_resize(pic.h, pic.w, max_pixels);
  const Grid grid{hb / patch, wb / patch};
  const int mh = grid.h / merge, mw = grid.w / merge;
  const int count = mh * mw;

  out.ids.push_back(vision_start);
  out.tags.push_back(0);
  const int start = int(out.ids.size());
  out.ids.resize(std::size_t(start) + count, pad_id);
  out.tags.resize(std::size_t(start) + count, 0);
  for (int k = 0; k < count; ++k) out.vision.push_back(start + k);
  out.grids.push_back(grid);
  spans.emplace_back(start, count);
  out.ids.push_back(vision_end);
  out.tags.push_back(0);
}

void fill_positions(Tokens& out, const std::vector<std::pair<int, int>>& spans, int prefix_rows, float prefix_position) {
  const int rows = int(out.ids.size());
  out.positions.resize(std::size_t(3) * rows);
  auto at = [&](int axis, int r) -> float& { return out.positions[std::size_t(axis) * rows + r]; };

  if (spans.empty()) {
    for (int r = 0; r < rows; ++r) {
      const float p = prefix_position + float(r);
      at(0, r) = at(1, r) = at(2, r) = p;
    }
    out.next = prefix_position + float(rows);
    return;
  }

  for (int r = 0; r < spans[0].first; ++r) {
    const float p = prefix_position + float(r);
    at(0, r) = at(1, r) = at(2, r) = p;
  }

  float offset = prefix_position - float(prefix_rows);
  for (std::size_t s = 0; s < spans.size(); ++s) {
    const int start_local = spans[s].first;
    const int count = spans[s].second;
    const int end_local = start_local + count;
    const Grid g = out.grids[s];
    const int mh = g.h / merge, mw = g.w / merge;
    const int len_max = std::max({1, g.h, g.w}) / 2;
    const int start_global = prefix_rows + start_local;
    const float p0 = float(start_global) + offset;

    for (int k = 0; k < count; ++k) at(0, start_local + k) = p0;
    for (int r = 0; r < mh; ++r) {
      for (int c = 0; c < mw; ++c) {
        const int idx = start_local + r * mw + c;
        at(1, idx) = p0 + float(r);
        at(2, idx) = p0 + float(c);
      }
    }

    const float start_next = float(len_max + start_global) + offset;
    const int next_end = (s + 1 < spans.size()) ? spans[s + 1].first : rows;
    for (int r = end_local; r < next_end; ++r) {
      const float p = start_next + float(r - end_local);
      at(0, r) = at(1, r) = at(2, r) = p;
    }
    if (s + 1 == spans.size()) out.next = start_next + float(rows - end_local);
    offset += float(len_max - count);
  }
}

}

Tokens present(const Tokenizer& tokenizer, std::span<const Picture> sheets, std::string_view picture_label) {
  Tokens out;
  std::vector<std::pair<int, int>> spans;
  for (std::size_t i = 0; i < sheets.size(); ++i) {
    std::string label(picture_label);
    if (const std::size_t at = label.find("%d"); at != std::string::npos)
      label.replace(at, 2, std::to_string(i + 1));
    append_text(out, tokenizer, label);
    append_vision(out, sheets[i], spans);
    out.span_is_video.push_back(0);
  }
  fill_positions(out, spans, 0, 0.f);
  return out;
}

Tokens present(const Tokenizer& tokenizer, const Picture& sheet, std::string_view picture_label) {
  return present(tokenizer, std::span(&sheet, 1), picture_label);
}

Tokens present(const Tokenizer& tokenizer, const Clip& clip, int prefix_rows, float prefix_position,
               int first_picture_index, std::string_view picture_label) {
  Tokens out;
  std::vector<std::pair<int, int>> spans;
  for (std::size_t i = 0; i < clip.keyframes.size(); ++i) {
    std::string label(picture_label);
    if (const std::size_t at = label.find("%d"); at != std::string::npos)
      label.replace(at, 2, std::to_string(first_picture_index + int(i)));
    append_text(out, tokenizer, label);
    append_vision(out, clip.keyframes[i], spans);
    out.span_is_video.push_back(0);
  }
  if (clip.has_soundtrack) append_text(out, tokenizer, "<Audio 1>: ");
  if (!clip.guide.empty()) {
    append_text(out, tokenizer, "<Video 1>: ");
    const int n = int(clip.guide.size());
    const int padded = (n % 2 == 1) ? n + 1 : n;
    for (int i = 0; i < padded; i += 2) {
      const double t0 = double(std::min(i, n - 1)) / 2.0;
      const double t1 = double(std::min(i + 1, n - 1)) / 2.0;
      char ts_buf[32];
      std::snprintf(ts_buf, sizeof(ts_buf), "<%.1f seconds>", (t0 + t1) / 2.0);
      append_text(out, tokenizer, ts_buf);
      append_vision(out, clip.guide[i], spans);
      out.span_is_video.push_back(1);
    }
  }

  append_text(out, tokenizer, unescape_parens(clip.prompt));
  fill_positions(out, spans, prefix_rows, prefix_position);
  return out;
}

Qwen21Tokens present_qwen21(const Tokenizer& tokenizer, std::string_view prompt,
                            std::span<const Picture> refs, std::string_view system_prompt) {
  if (refs.size() > 8)
    throw std::invalid_argument("present_qwen21: at most 8 reference images are supported");

  Qwen21Tokens res;
  std::vector<std::pair<int, int>> spans;

  if (!system_prompt.empty()) append_text(res.tokens, tokenizer, system_prompt);
  res.system_prefix_len = int(res.tokens.ids.size());

  append_text(res.tokens, tokenizer, "<|im_start|>user\n");
  constexpr double qwen3vl_max_pixels = 16777216.0;
  for (std::size_t i = 0; i < refs.size(); ++i) {
    std::string label = (i == 0 ? "" : " ") + std::string("<image") + std::to_string(i + 1) + ">";
    append_text(res.tokens, tokenizer, label);
    append_vision(res.tokens, refs[i], spans, qwen3vl_max_pixels, image_pad);
  }
  append_text(res.tokens, tokenizer, prompt.empty() ? std::string_view(" ") : prompt);
  append_text(res.tokens, tokenizer, "<|im_end|>\n<|im_start|>assistant\n");

  fill_positions(res.tokens, spans, 0, 0.f);

  res.vision_spans.reserve(spans.size());
  res.image_slots.reserve(spans.size());
  int dropped_vision = 0;
  for (const auto& [start, count] : spans) {
    res.vision_spans.push_back({start, count});
    res.image_slots.push_back(start - res.system_prefix_len - dropped_vision);
    dropped_vision += count;
  }
  return res;
}

std::vector<float2> rope(const Tokens& tokens, const Config& cfg) {
  const int rows = int(tokens.ids.size());
  const int pairs = cfg.head_dim / 2;
  std::vector<float> inv_freq(static_cast<std::size_t>(pairs));
  for (int j = 0; j < pairs; ++j)
    inv_freq[j] = 1.0f / std::pow(cfg.rope_theta, float(2 * j) / float(cfg.head_dim));

  std::vector<float2> out(std::size_t(rows) * pairs);
  for (int r = 0; r < rows; ++r) {
    const float t_pos = tokens.positions[r];
    const float h_pos = tokens.positions[std::size_t(rows) + r];
    const float w_pos = tokens.positions[std::size_t(2) * rows + r];
    for (int j = 0; j < pairs; ++j) {
      const float pos = (j < cfg.mrope_hw_pairs && j % 3 == 1) ? h_pos
                      : (j < cfg.mrope_hw_pairs && j % 3 == 2) ? w_pos
                                                               : t_pos;
      const double angle = double(inv_freq[j] * pos);
      out[std::size_t(r) * pairs + j] = float2{float(std::cos(angle)), float(std::sin(angle))};
    }
  }
  return out;
}

}
