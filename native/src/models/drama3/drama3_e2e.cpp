#include "models/drama3/drama3_e2e.h"

#include "models/drama3/codebook_mtp.h"
#include "models/drama3/fish_dac.h"
#include "models/drama3/moe_offload.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::drama3 {

namespace {

constexpr float k_snake_alpha_eps = 1e-12f;

float sigmoid_f32(float x) noexcept {
  if (x >= 0.0f) {
    const float z = std::exp(-x);
    return 1.0f / (1.0f + z);
  }
  const float z = std::exp(x);
  return z / (1.0f + z);
}

float softplus_f32(float x) noexcept {
  if (x > 20.0f) return x;
  if (x < -20.0f) return std::exp(x);
  return std::log1p(std::exp(x));
}

float gelu_f32(float x) noexcept {
  constexpr float k_inv_sqrt2 = 0.7071067811865475244f;
  return 0.5f * x * (1.0f + std::erff(x * k_inv_sqrt2));
}

void write_json_number(std::ostringstream& os, double v) {
  if (!std::isfinite(v)) {
    os << "null";
  } else {
    os << (v == 0.0 ? 0.0 : v);
  }
}

std::size_t leading_speaker_tag_pos(std::string_view text) noexcept {
  const std::size_t lead = text.find_first_not_of(" \t\n\r\f\v");
  constexpr std::string_view k_open = "<|speaker:";
  if (lead == std::string_view::npos || text.size() - lead < k_open.size() + 3u ||
      text.compare(lead, k_open.size(), k_open) != 0) {
    return std::string_view::npos;
  }
  std::size_t i = lead + k_open.size();
  const std::size_t digits = i;
  while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
    ++i;
  }
  return (i > digits && i + 2u <= text.size() && text.compare(i, 2u, "|>") == 0)
             ? lead
             : std::string_view::npos;
}

std::string encode_utf8_codepoint(std::uint32_t cp) {
  std::string out;
  if (cp < 0x80u) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800u) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
  return out;
}

std::array<std::string, 256> build_gpt2_byte_to_unicode() {
  std::array<bool, 256> direct{};
  for (int b = 33; b <= 126; ++b) direct[static_cast<std::size_t>(b)] = true;
  for (int b = 161; b <= 172; ++b) direct[static_cast<std::size_t>(b)] = true;
  for (int b = 174; b <= 255; ++b) direct[static_cast<std::size_t>(b)] = true;

  std::array<std::string, 256> table;
  std::uint32_t next_cp = 256u;
  for (int b = 0; b < 256; ++b) {
    if (direct[static_cast<std::size_t>(b)]) {
      table[static_cast<std::size_t>(b)] = encode_utf8_codepoint(static_cast<std::uint32_t>(b));
    } else {
      table[static_cast<std::size_t>(b)] = encode_utf8_codepoint(next_cp++);
    }
  }
  return table;
}

struct Utf8Step {
  std::uint32_t cp = 0;
  std::size_t bytes = 1;
};

Utf8Step decode_utf8_at(std::string_view s, std::size_t pos) noexcept {
  const auto b0 = static_cast<unsigned char>(s[pos]);
  if (b0 < 0x80u) return {b0, 1u};
  if ((b0 & 0xE0u) == 0xC0u && pos + 1u < s.size()) {
    const auto b1 = static_cast<unsigned char>(s[pos + 1u]);
    if ((b1 & 0xC0u) == 0x80u) {
      return {((static_cast<std::uint32_t>(b0 & 0x1Fu) << 6) | (b1 & 0x3Fu)), 2u};
    }
  } else if ((b0 & 0xF0u) == 0xE0u && pos + 2u < s.size()) {
    const auto b1 = static_cast<unsigned char>(s[pos + 1u]);
    const auto b2 = static_cast<unsigned char>(s[pos + 2u]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
      return {((static_cast<std::uint32_t>(b0 & 0x0Fu) << 12) |
               (static_cast<std::uint32_t>(b1 & 0x3Fu) << 6) | (b2 & 0x3Fu)),
              3u};
    }
  } else if ((b0 & 0xF8u) == 0xF0u && pos + 3u < s.size()) {
    const auto b1 = static_cast<unsigned char>(s[pos + 1u]);
    const auto b2 = static_cast<unsigned char>(s[pos + 2u]);
    const auto b3 = static_cast<unsigned char>(s[pos + 3u]);
    if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
      return {((static_cast<std::uint32_t>(b0 & 0x07u) << 18) |
               (static_cast<std::uint32_t>(b1 & 0x3Fu) << 12) |
               (static_cast<std::uint32_t>(b2 & 0x3Fu) << 6) | (b3 & 0x3Fu)),
              4u};
    }
  }
  return {b0, 1u};
}

bool is_unicode_newline(std::uint32_t cp) noexcept { return cp == '\r' || cp == '\n'; }

bool is_unicode_space(std::uint32_t cp) noexcept {
  return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
         cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) || cp == 0x2028u ||
         cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

bool is_unicode_digit(std::uint32_t cp) noexcept {
  return (cp >= '0' && cp <= '9') || (cp >= 0xFF10u && cp <= 0xFF19u);
}

bool is_unicode_letter(std::uint32_t cp) noexcept {
  if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
  if (cp < 0x80u) return false;
  if (is_unicode_space(cp) || is_unicode_digit(cp)) return false;
  if ((cp >= 0x00C0u && cp <= 0x00D6u) || (cp >= 0x00D8u && cp <= 0x00F6u) ||
      (cp >= 0x00F8u && cp <= 0x02FFu) || (cp >= 0x0370u && cp <= 0x1FFFu) ||
      (cp >= 0x3040u && cp <= 0x30FFu) || (cp >= 0x3400u && cp <= 0x9FFFu) ||
      (cp >= 0xAC00u && cp <= 0xD7AFu) || (cp >= 0xF900u && cp <= 0xFAFFu) ||
      (cp >= 0xFF21u && cp <= 0xFF3Au) || (cp >= 0xFF41u && cp <= 0xFF5Au) ||
      (cp >= 0x20000u && cp <= 0x2FA1Fu)) {
    return true;
  }
  return false;
}

char ascii_lower(char c) noexcept {
  return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

std::size_t match_contraction(std::string_view s, std::size_t pos) noexcept {
  if (pos + 1u >= s.size() || s[pos] != '\'') return 0u;
  const char c1 = ascii_lower(s[pos + 1u]);
  if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2u;
  if (pos + 2u < s.size()) {
    const char c2 = ascii_lower(s[pos + 2u]);
    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
      return 3u;
    }
  }
  return 0u;
}

bool is_unicode_combining_mark(std::uint32_t cp) noexcept {
  return (cp >= 0x0300u && cp <= 0x036Fu) || (cp >= 0x1AB0u && cp <= 0x1AFFu) ||
         (cp >= 0x1DC0u && cp <= 0x1DFFu) || (cp >= 0x20D0u && cp <= 0x20FFu) ||
         (cp >= 0xFE20u && cp <= 0xFE2Fu);
}

bool is_unicode_letter_or_mark(std::uint32_t cp) noexcept {
  return is_unicode_letter(cp) || is_unicode_combining_mark(cp);
}

// Pre-tokenizes UTF-8 text following the Qwen2 / Qwen3.5 byte-level BPE pattern.
std::size_t next_qwen_pretoken_len(std::string_view s, std::size_t pos) noexcept {
  if (const std::size_t clen = match_contraction(s, pos); clen > 0u) return clen;

  const Utf8Step cur = decode_utf8_at(s, pos);
  if (is_unicode_letter_or_mark(cur.cp)) {
    std::size_t end = pos + cur.bytes;
    while (end < s.size()) {
      const Utf8Step st = decode_utf8_at(s, end);
      if (!is_unicode_letter_or_mark(st.cp)) break;
      end += st.bytes;
    }
    return end - pos;
  }

  if (!is_unicode_newline(cur.cp) && !is_unicode_digit(cur.cp) && pos + cur.bytes < s.size()) {
    const Utf8Step nxt = decode_utf8_at(s, pos + cur.bytes);
    if (is_unicode_letter_or_mark(nxt.cp)) {
      std::size_t end = pos + cur.bytes + nxt.bytes;
      while (end < s.size()) {
        const Utf8Step st = decode_utf8_at(s, end);
        if (!is_unicode_letter_or_mark(st.cp)) break;
        end += st.bytes;
      }
      return end - pos;
    }
  }

  if (is_unicode_digit(cur.cp)) return cur.bytes;

  // Optional single ASCII space + non-(space|letter|mark|digit)+ + [\r\n]*
  {
    std::size_t start = pos;
    if (cur.cp == ' ' && pos + 1u < s.size()) {
      const Utf8Step nxt = decode_utf8_at(s, pos + 1u);
      if (!is_unicode_space(nxt.cp) && !is_unicode_letter_or_mark(nxt.cp) &&
          !is_unicode_digit(nxt.cp)) {
        start = pos + 1u;
      }
    }
    const Utf8Step st0 = decode_utf8_at(s, start);
    if (!is_unicode_space(st0.cp) && !is_unicode_letter_or_mark(st0.cp) &&
        !is_unicode_digit(st0.cp)) {
      std::size_t end = start + st0.bytes;
      while (end < s.size()) {
        const Utf8Step st = decode_utf8_at(s, end);
        if (is_unicode_space(st.cp) || is_unicode_letter_or_mark(st.cp) ||
            is_unicode_digit(st.cp)) {
          break;
        }
        end += st.bytes;
      }
      while (end < s.size() && (s[end] == '\r' || s[end] == '\n')) ++end;
      return end - pos;
    }
  }

  // \s*[\r\n]+
  if (is_unicode_space(cur.cp)) {
    std::size_t scan = pos;
    std::size_t last_nl_end = 0u;
    while (scan < s.size()) {
      const Utf8Step st = decode_utf8_at(s, scan);
      if (!is_unicode_space(st.cp)) break;
      scan += st.bytes;
      if (is_unicode_newline(st.cp)) last_nl_end = scan;
    }
    if (last_nl_end > pos) return last_nl_end - pos;

    // \s+(?!\S) or trailing \s+
    if (scan < s.size()) {
      std::size_t prev_space = pos;
      std::size_t cur_p = pos;
      while (cur_p < scan) {
        const Utf8Step st = decode_utf8_at(s, cur_p);
        if (cur_p + st.bytes == scan) {
          prev_space = cur_p;
          break;
        }
        cur_p += st.bytes;
      }
      if (prev_space > pos) return prev_space - pos;
    }
    return scan - pos;
  }

  return cur.bytes;
}

void rms_norm_vec(const float* x, const float* w, float* out, int dim, float eps) {
  double sum_sq = 0.0;
  for (int i = 0; i < dim; ++i) {
    const double v = static_cast<double>(x[i]);
    sum_sq += v * v;
  }
  const float inv = static_cast<float>(
      1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
  for (int i = 0; i < dim; ++i) {
    out[i] = x[i] * inv * w[i];
  }
}

void layer_norm_channels_ct(float* x_ct, const float* w, const float* b, int channels, int frames,
                            float eps) {
  for (int t = 0; t < frames; ++t) {
    double mean = 0.0;
    for (int c = 0; c < channels; ++c) {
      mean += static_cast<double>(x_ct[std::size_t(c) * std::size_t(frames) + t]);
    }
    mean /= static_cast<double>(channels);
    double var = 0.0;
    for (int c = 0; c < channels; ++c) {
      const double d = static_cast<double>(x_ct[std::size_t(c) * std::size_t(frames) + t]) - mean;
      var += d * d;
    }
    var /= static_cast<double>(channels);
    const float inv_std = static_cast<float>(1.0 / std::sqrt(var + static_cast<double>(eps)));
    for (int c = 0; c < channels; ++c) {
      float& cell = x_ct[std::size_t(c) * std::size_t(frames) + t];
      cell = (cell - static_cast<float>(mean)) * inv_std * w[c] + b[c];
    }
  }
}

void l2_normalize_inplace(float* x, int dim, float eps = 1e-6f) {
  double sq = 0.0;
  for (int i = 0; i < dim; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  const float inv = static_cast<float>(1.0 / std::sqrt(sq + static_cast<double>(eps)));
  for (int i = 0; i < dim; ++i) x[i] *= inv;
}

void apply_rope_partial(float* data, int num_heads, int head_dim, int rope_dim, int pos,
                        double freq_base) {
  const int half = rope_dim / 2;
  for (int h = 0; h < num_heads; ++h) {
    float* head = data + std::size_t(h) * std::size_t(head_dim);
    for (int i = 0; i < half; ++i) {
      const double exp_arg = static_cast<double>(2 * i) / static_cast<double>(rope_dim);
      const double angle = static_cast<double>(pos) / std::pow(freq_base, exp_arg);
      const float c = static_cast<float>(std::cos(angle));
      const float s = static_cast<float>(std::sin(angle));
      const float x0 = head[i];
      const float x1 = head[i + half];
      head[i] = x0 * c - x1 * s;
      head[i + half] = x1 * c + x0 * s;
    }
  }
}

void snake_beta_inplace_cpu(float* x_ct, const float* alpha, const float* beta, int channels,
                            int frames) {
  if (!x_ct || !alpha || channels <= 0 || frames <= 0) {
    throw std::invalid_argument("drama3 e2e: invalid arguments to snake_beta_inplace_cpu");
  }
  for (int c = 0; c < channels; ++c) {
    float* row = x_ct + std::size_t(c) * std::size_t(frames);
    if (!beta) {
      const float a = alpha[c];
      if (std::fabs(a) < k_snake_alpha_eps) continue;
      const float inv_a = 1.0f / a;
      for (int t = 0; t < frames; ++t) {
        const float x = row[t];
        const float s = std::sin(a * x);
        row[t] = x + (s * s) * inv_a;
      }
    } else {
      // Drama 3 mmproj stores pre-folded (alpha, inv_beta = 1 / (alpha + 1e-9)).
      const float a = alpha[c];
      const float inv_b = beta[c];
      for (int t = 0; t < frames; ++t) {
        const float x = row[t];
        const float s = std::sin(a * x);
        row[t] = x + (s * s) * inv_b;
      }
    }
  }
}

void causal_conv1d_cpu_impl(const float* x_ct, int in_channels, int out_channels, int in_frames,
                            const float* weight, const float* bias_o, int kernel_size, int stride,
                            int dilation, int groups, float* out_ct) {
  if (!x_ct || !weight || !out_ct || in_channels <= 0 || out_channels <= 0 || in_frames <= 0 ||
      kernel_size <= 0 || stride <= 0 || dilation <= 0) {
    throw std::invalid_argument("drama3 e2e: invalid arguments to causal_conv1d_cpu_impl");
  }
  const int out_frames = causal_conv1d_out_frames(in_frames, stride);
  const int left_pad = (kernel_size - 1) * dilation;
  if (groups == in_channels && in_channels == out_channels) {
    for (int c = 0; c < out_channels; ++c) {
      const float* x_row = x_ct + std::size_t(c) * std::size_t(in_frames);
      const float* w_row = weight + std::size_t(c) * std::size_t(kernel_size);
      float* dst = out_ct + std::size_t(c) * std::size_t(out_frames);
      const float b = bias_o ? bias_o[c] : 0.0f;
      for (int to = 0; to < out_frames; ++to) {
        double acc = static_cast<double>(b);
        const std::int64_t base_t =
            static_cast<std::int64_t>(to) * static_cast<std::int64_t>(stride) -
            static_cast<std::int64_t>(left_pad);
        for (int k = 0; k < kernel_size; ++k) {
          const std::int64_t ti =
              base_t + static_cast<std::int64_t>(k) * static_cast<std::int64_t>(dilation);
          if (ti >= 0 && ti < static_cast<std::int64_t>(in_frames)) {
            acc += static_cast<double>(x_row[static_cast<std::size_t>(ti)]) *
                   static_cast<double>(w_row[k]);
          }
        }
        dst[to] = static_cast<float>(acc);
      }
    }
    return;
  }
  if (groups != 1) {
    throw std::invalid_argument(
        "drama3 e2e: causal_conv1d only supports groups == 1 or depthwise groups == channels");
  }
  for (int oc = 0; oc < out_channels; ++oc) {
    const float b = bias_o ? bias_o[oc] : 0.0f;
    float* dst = out_ct + std::size_t(oc) * std::size_t(out_frames);
    const float* w_oc =
        weight + std::size_t(oc) * std::size_t(in_channels) * std::size_t(kernel_size);
    for (int to = 0; to < out_frames; ++to) {
      double acc = static_cast<double>(b);
      const std::int64_t base_t =
          static_cast<std::int64_t>(to) * static_cast<std::int64_t>(stride) -
          static_cast<std::int64_t>(left_pad);
      for (int ic = 0; ic < in_channels; ++ic) {
        const float* x_row = x_ct + std::size_t(ic) * std::size_t(in_frames);
        const float* w_row = w_oc + std::size_t(ic) * std::size_t(kernel_size);
        for (int k = 0; k < kernel_size; ++k) {
          const std::int64_t ti =
              base_t + static_cast<std::int64_t>(k) * static_cast<std::int64_t>(dilation);
          if (ti >= 0 && ti < static_cast<std::int64_t>(in_frames)) {
            acc += static_cast<double>(x_row[static_cast<std::size_t>(ti)]) *
                   static_cast<double>(w_row[k]);
          }
        }
      }
      dst[to] = static_cast<float>(acc);
    }
  }
}

void causal_conv_transpose1d_cpu_impl(const float* x_ct, int in_channels, int out_channels,
                                      int in_frames, const float* weight, const float* bias_o,
                                      int kernel_size, int stride, float* out_ct) {
  if (!x_ct || !weight || !out_ct || in_channels <= 0 || out_channels <= 0 || in_frames <= 0 ||
      kernel_size <= 0 || stride <= 0) {
    throw std::invalid_argument(
        "drama3 e2e: invalid arguments to causal_conv_transpose1d_cpu_impl");
  }
  const int out_frames = causal_conv_transpose1d_out_frames(in_frames, kernel_size, stride);
  if (out_frames <= 0) {
    throw std::invalid_argument("drama3 e2e: empty output in causal_conv_transpose1d_cpu_impl");
  }
  const std::int64_t stride64 = static_cast<std::int64_t>(stride);
  const std::int64_t kernel64 = static_cast<std::int64_t>(kernel_size);

  for (int oc = 0; oc < out_channels; ++oc) {
    const float b = bias_o ? bias_o[oc] : 0.0f;
    float* dst = out_ct + std::size_t(oc) * std::size_t(out_frames);
    for (int to = 0; to < out_frames; ++to) {
      const std::int64_t t_raw = static_cast<std::int64_t>(to);
      double acc = static_cast<double>(b);
      const std::int64_t k0 = t_raw % stride64;
      for (std::int64_t k = k0; k < kernel64; k += stride64) {
        const std::int64_t diff = t_raw - k;
        if (diff < 0) continue;
        const std::int64_t ti = diff / stride64;
        if (ti >= static_cast<std::int64_t>(in_frames)) continue;
        for (int ic = 0; ic < in_channels; ++ic) {
          const std::size_t w_idx =
              (std::size_t(ic) * std::size_t(out_channels) + std::size_t(oc)) *
                  std::size_t(kernel_size) +
              std::size_t(k);
          acc += static_cast<double>(
                     x_ct[std::size_t(ic) * std::size_t(in_frames) + static_cast<std::size_t>(ti)]) *
                 static_cast<double>(weight[w_idx]);
        }
      }
      dst[to] = static_cast<float>(acc);
    }
  }
}

void read_2d_row(const TensorDesc& desc, int row_idx, float* dst, int cols) {
  if (row_idx < 0 || row_idx >= desc.shape[0] || cols != desc.shape[1]) {
    throw std::out_of_range("drama3 e2e: 2D row index out of bounds for '" + desc.name + "'");
  }
  const std::size_t row_bytes = compute_tensor_bytes(desc.type, {cols});
  const std::size_t off = static_cast<std::size_t>(row_idx) * row_bytes;
  if (off > desc.size_bytes || row_bytes > desc.size_bytes - off) {
    throw std::out_of_range("drama3 e2e: 2D row byte offset out of bounds for '" + desc.name + "'");
  }
  dequant_to_fp32(desc.type, desc.data + off, static_cast<std::size_t>(cols), dst);
}

void read_slice_2d_row(const TensorDesc& desc, int slice_idx, int row_idx, float* dst, int cols) {
  const std::int64_t rows_per_slice = desc.shape[1];
  const std::int64_t flat_row = static_cast<std::int64_t>(slice_idx) * rows_per_slice + row_idx;
  const std::size_t row_bytes = compute_tensor_bytes(desc.type, {cols});
  const std::size_t off = static_cast<std::size_t>(flat_row) * row_bytes;
  if (off > desc.size_bytes || row_bytes > desc.size_bytes - off) {
    throw std::out_of_range("drama3 e2e: 3D slice row out of tensor bounds for '" + desc.name + "'");
  }
  dequant_to_fp32(desc.type, desc.data + off, static_cast<std::size_t>(cols), dst);
}

std::vector<float> read_vec_f32(const TensorDesc& desc) {
  std::vector<float> out(static_cast<std::size_t>(desc.numel()));
  dequant_to_fp32(desc.type, desc.data, out.size(), out.data());
  return out;
}

class Drama3CpuBackend final : public Drama3Backend {
 public:
  Drama3CpuBackend(const Drama3MainSchema& main_schema, const Drama3MmprojSchema& mmproj_schema,
                   int threads)
      : main_schema_(main_schema), mmproj_schema_(mmproj_schema), pool_(threads) {
    const auto& cfg = main_schema_.config;
    exp_gate_.resize(static_cast<std::size_t>(cfg.expert_feed_forward_length));
    exp_up_.resize(static_cast<std::size_t>(cfg.expert_feed_forward_length));
    exp_act_.resize(static_cast<std::size_t>(cfg.expert_feed_forward_length));
    exp_out_.resize(static_cast<std::size_t>(cfg.embedding_length));
    sh_gate_.resize(static_cast<std::size_t>(cfg.expert_shared_feed_forward_length));
    sh_up_.resize(static_cast<std::size_t>(cfg.expert_shared_feed_forward_length));
    sh_act_.resize(static_cast<std::size_t>(cfg.expert_shared_feed_forward_length));

    layer_expert_bytes_.resize(main_schema_.blocks.size());
    const int H = cfg.embedding_length;
    const int exp_ffn = cfg.expert_feed_forward_length;
    for (std::size_t l = 0; l < main_schema_.blocks.size(); ++l) {
      const auto& blk = main_schema_.blocks[l];
      layer_expert_bytes_[l].gate = compute_tensor_bytes(blk.ffn_gate_exps->type, {H, exp_ffn});
      layer_expert_bytes_[l].up = compute_tensor_bytes(blk.ffn_up_exps->type, {H, exp_ffn});
      layer_expert_bytes_[l].down = compute_tensor_bytes(blk.ffn_down_exps->type, {exp_ffn, H});
    }
  }

  bool is_cuda() const noexcept override { return false; }
  const char* name() const noexcept override { return "cpu"; }

  void reset_stats() noexcept override {}

  Drama3BackendStats stats() const noexcept override {
    Drama3BackendStats s;
    s.backend_name = "cpu";
    s.threads_used = pool_.num_threads();
    return s;
  }

  void matvec_desc(const TensorDesc& desc, const float* x, float* y) override {
    const bool is_2d = (desc.shape.size() == 2u);
    const bool is_3d_k1 = (desc.shape.size() == 3u && desc.shape[2] == 1);
    if (!is_2d && !is_3d_k1) {
      throw std::invalid_argument(
          "drama3 e2e: matvec_desc requires 2D or [out, in, 1] tensor '" + desc.name + "'");
    }
    const int rows = static_cast<int>(desc.shape[0]);
    const int cols = static_cast<int>(desc.shape[1]);
    matvec_tensor_fp32_mt(desc.type, desc.data, x, y, rows, cols, &pool_);
  }

  void matvec_desc_row_range(const TensorDesc& desc, int row_start, int num_rows, const float* x,
                             float* y) override {
    const bool is_2d = (desc.shape.size() == 2u);
    const bool is_3d_k1 = (desc.shape.size() == 3u && desc.shape[2] == 1);
    if (!is_2d && !is_3d_k1) {
      throw std::invalid_argument(
          "drama3 e2e: matvec_desc_row_range requires 2D or [out, in, 1] tensor '" + desc.name +
          "'");
    }
    const int total_rows = static_cast<int>(desc.shape[0]);
    const int cols = static_cast<int>(desc.shape[1]);
    if (row_start < 0 || num_rows <= 0 || row_start + num_rows > total_rows) {
      throw std::out_of_range("drama3 e2e: row range out of bounds for '" + desc.name + "'");
    }
    const std::size_t row_bytes = compute_tensor_bytes(desc.type, {cols});
    const std::size_t off = static_cast<std::size_t>(row_start) * row_bytes;
    const std::size_t span_bytes = static_cast<std::size_t>(num_rows) * row_bytes;
    if (off > desc.size_bytes || span_bytes > desc.size_bytes - off) {
      throw std::out_of_range("drama3 e2e: row byte range out of bounds for '" + desc.name + "'");
    }
    matvec_tensor_fp32_mt(desc.type, desc.data + off, x, y, num_rows, cols, &pool_);
  }

  void matvec_slice_3d(const TensorDesc& desc, int slice_idx, const float* x, float* y) override {
    const int rows = static_cast<int>(desc.shape[1]);
    const int cols = static_cast<int>(desc.shape[2]);
    const std::size_t slice_bytes = compute_tensor_bytes(desc.type, {cols, rows});
    const std::size_t off = static_cast<std::size_t>(slice_idx) * slice_bytes;
    if (off > desc.size_bytes || slice_bytes > desc.size_bytes - off) {
      throw std::out_of_range("drama3 e2e: 3D slice out of tensor bounds for '" + desc.name + "'");
    }
    matvec_tensor_fp32_mt(desc.type, desc.data + off, x, y, rows, cols, &pool_);
  }

  void moe_experts_forward(int layer_idx, const int* expert_ids, const float* expert_weights,
                           int top_k, const float* x_normed, float* y_moe_acc) override {
    const auto& cfg = main_schema_.config;
    const auto& blk = main_schema_.blocks[static_cast<std::size_t>(layer_idx)];
    const auto& sb = layer_expert_bytes_[static_cast<std::size_t>(layer_idx)];
    const int H = cfg.embedding_length;
    const int exp_ffn = cfg.expert_feed_forward_length;

    std::fill_n(y_moe_acc, static_cast<std::size_t>(H), 0.0f);
    for (int k_i = 0; k_i < top_k; ++k_i) {
      const int exp_id = expert_ids[k_i];
      const float exp_w = expert_weights[k_i];
      const std::byte* g_ptr = blk.ffn_gate_exps->data + static_cast<std::size_t>(exp_id) * sb.gate;
      const std::byte* u_ptr = blk.ffn_up_exps->data + static_cast<std::size_t>(exp_id) * sb.up;
      const std::byte* d_ptr = blk.ffn_down_exps->data + static_cast<std::size_t>(exp_id) * sb.down;

      matvec_tensor_fp32_mt(blk.ffn_gate_exps->type, g_ptr, x_normed, exp_gate_.data(), exp_ffn, H,
                            &pool_);
      matvec_tensor_fp32_mt(blk.ffn_up_exps->type, u_ptr, x_normed, exp_up_.data(), exp_ffn, H,
                            &pool_);
      for (int i = 0; i < exp_ffn; ++i) {
        exp_act_[static_cast<std::size_t>(i)] =
            silu_f32(exp_gate_[static_cast<std::size_t>(i)]) *
            exp_up_[static_cast<std::size_t>(i)];
      }
      matvec_tensor_fp32_mt(blk.ffn_down_exps->type, d_ptr, exp_act_.data(), exp_out_.data(), H,
                            exp_ffn, &pool_);
      for (int i = 0; i < H; ++i) {
        y_moe_acc[static_cast<std::size_t>(i)] += exp_w * exp_out_[static_cast<std::size_t>(i)];
      }
    }
  }

  void shared_expert_swiglu_forward(int layer_idx, const float* x_normed,
                                    float* y_sh_out) override {
    const auto& cfg = main_schema_.config;
    const auto& blk = main_schema_.blocks[static_cast<std::size_t>(layer_idx)];
    const int sh_ffn = cfg.expert_shared_feed_forward_length;

    matvec_desc(*blk.ffn_gate_shexp, x_normed, sh_gate_.data());
    matvec_desc(*blk.ffn_up_shexp, x_normed, sh_up_.data());
    for (int i = 0; i < sh_ffn; ++i) {
      sh_act_[static_cast<std::size_t>(i)] =
          silu_f32(sh_gate_[static_cast<std::size_t>(i)]) * sh_up_[static_cast<std::size_t>(i)];
    }
    matvec_desc(*blk.ffn_down_shexp, sh_act_.data(), y_sh_out);
  }

  void causal_conv1d(const float* x_ct, int in_channels, int out_channels, int in_frames,
                     const float* weight, const float* bias_o, int kernel_size, int stride,
                     int dilation, int groups, float* out_ct) override {
    causal_conv1d_cpu_impl(x_ct, in_channels, out_channels, in_frames, weight, bias_o, kernel_size,
                           stride, dilation, groups, out_ct);
  }

  void causal_conv_transpose1d(const float* x_ct, int in_channels, int out_channels, int in_frames,
                               const float* weight, const float* bias_o, int kernel_size,
                               int stride, float* out_ct) override {
    causal_conv_transpose1d_cpu_impl(x_ct, in_channels, out_channels, in_frames, weight, bias_o,
                                     kernel_size, stride, out_ct);
  }

  void snake_activation(float* x_ct, int channels, int frames, const float* alpha_c,
                        const float* beta_c) override {
    snake_beta_inplace_cpu(x_ct, alpha_c, beta_c, channels, frames);
  }

  void decode_vocoder_latents(const float* latents_ct, int frames,
                              std::vector<float>& out_pcm) override {
    if (frames <= 0) {
      out_pcm.clear();
      return;
    }
    if (!latents_ct) {
      throw std::invalid_argument("drama3 e2e: null latents_ct in decode_vocoder_latents");
    }
    const auto& mm = mmproj_schema_;
    const auto& cfg = mm.config;
    int cur_ch = cfg.wav_latent_dim;
    int cur_frames = frames;
    std::vector<float> cur_ct(latents_ct,
                              latents_ct + std::size_t(cur_ch) * std::size_t(cur_frames));

    // ---- Stage 3: Causal ConvNeXt Upsampler (a.gen.wav.up.blk.*) ----
    for (const auto& ub : mm.wav_up_blocks) {
      std::vector<float> up_ct;
      int next_frames = cur_frames;
      const std::vector<float> conv_w = read_vec_f32(*ub.conv_weight);
      const std::vector<float> conv_b = read_vec_f32(*ub.conv_bias);
      if (ub.conv_is_transpose) {
        const int stride = (ub.conv_kernel >= 2) ? 2 : 1;
        next_frames = causal_conv_transpose1d_out_frames(cur_frames, ub.conv_kernel, stride);
        up_ct.resize(std::size_t(ub.out_channels) * std::size_t(next_frames));
        causal_conv_transpose1d(cur_ct.data(), ub.in_channels, ub.out_channels, cur_frames,
                                conv_w.data(), conv_b.data(), ub.conv_kernel, stride, up_ct.data());
      } else {
        next_frames = causal_conv1d_out_frames(cur_frames, 1);
        up_ct.resize(std::size_t(ub.out_channels) * std::size_t(next_frames));
        causal_conv1d(cur_ct.data(), ub.in_channels, ub.out_channels, cur_frames, conv_w.data(),
                      conv_b.data(), ub.conv_kernel, 1, 1, 1, up_ct.data());
      }

      const int C = ub.out_channels;
      std::vector<float> dw_out(std::size_t(C) * std::size_t(next_frames));
      const std::vector<float> dw_w = read_vec_f32(*ub.dwconv_weight);
      const std::vector<float> dw_b = read_vec_f32(*ub.dwconv_bias);
      causal_conv1d(up_ct.data(), C, C, next_frames, dw_w.data(), dw_b.data(), ub.dwconv_kernel, 1,
                    1, C, dw_out.data());

      const std::vector<float> norm_w = read_vec_f32(*ub.norm_weight);
      const std::vector<float> norm_b = read_vec_f32(*ub.norm_bias);
      layer_norm_channels_ct(dw_out.data(), norm_w.data(), norm_b.data(), C, next_frames,
                             cfg.rms_norm_eps);

      const std::vector<float> pw1_b = read_vec_f32(*ub.pw1_bias);
      const std::vector<float> pw2_b = read_vec_f32(*ub.pw2_bias);
      const std::vector<float> gamma = read_vec_f32(*ub.gamma);
      std::vector<float> frame_in(static_cast<std::size_t>(C));
      std::vector<float> pw_mid(static_cast<std::size_t>(ub.pw_dim));
      std::vector<float> pw_out(static_cast<std::size_t>(C));

      for (int t = 0; t < next_frames; ++t) {
        for (int c = 0; c < C; ++c) {
          frame_in[static_cast<std::size_t>(c)] =
              dw_out[std::size_t(c) * std::size_t(next_frames) + std::size_t(t)];
        }
        matvec_desc(*ub.pw1_weight, frame_in.data(), pw_mid.data());
        for (int i = 0; i < ub.pw_dim; ++i) {
          pw_mid[static_cast<std::size_t>(i)] =
              gelu_f32(pw_mid[static_cast<std::size_t>(i)] + pw1_b[static_cast<std::size_t>(i)]);
        }
        matvec_desc(*ub.pw2_weight, pw_mid.data(), pw_out.data());
        for (int c = 0; c < C; ++c) {
          const float val =
              pw_out[static_cast<std::size_t>(c)] + pw2_b[static_cast<std::size_t>(c)];
          up_ct[std::size_t(c) * std::size_t(next_frames) + std::size_t(t)] +=
              gamma[static_cast<std::size_t>(c)] * val;
        }
      }

      cur_ct.swap(up_ct);
      cur_ch = C;
      cur_frames = next_frames;
    }

    // ---- Stage 4: Causal 4-Stage SnakeBeta / ConvT DAC Decoder (a.gen.wav.dac.*) ----
    {
      const int entry_k = static_cast<int>(mm.wav_dac_entry_weight->shape[2]);
      const std::vector<float> entry_w = read_vec_f32(*mm.wav_dac_entry_weight);
      const std::vector<float> entry_b = read_vec_f32(*mm.wav_dac_entry_bias);
      const int entry_frames = causal_conv1d_out_frames(cur_frames, 1);
      std::vector<float> next_ct(std::size_t(cfg.wav_dac_decoder_dim) * std::size_t(entry_frames));
      causal_conv1d(cur_ct.data(), cur_ch, cfg.wav_dac_decoder_dim, cur_frames, entry_w.data(),
                    entry_b.data(), entry_k, 1, 1, 1, next_ct.data());
      cur_ct.swap(next_ct);
      cur_ch = cfg.wav_dac_decoder_dim;
      cur_frames = entry_frames;
    }

    for (const auto& db : mm.wav_dac_blocks) {
      const std::vector<float> alpha = read_vec_f32(*db.snake_alpha);
      const std::vector<float> beta =
          db.snake_beta ? read_vec_f32(*db.snake_beta) : std::vector<float>{};
      snake_activation(cur_ct.data(), cur_ch, cur_frames, alpha.data(),
                       beta.empty() ? nullptr : beta.data());

      const std::vector<float> up_w = read_vec_f32(*db.conv_weight);
      const std::vector<float> up_b = read_vec_f32(*db.conv_bias);
      const int up_frames =
          causal_conv_transpose1d_out_frames(cur_frames, db.up_kernel, db.up_stride);
      std::vector<float> next_ct(std::size_t(db.out_channels) * std::size_t(up_frames));
      causal_conv_transpose1d(cur_ct.data(), db.in_channels, db.out_channels, cur_frames,
                              up_w.data(), up_b.data(), db.up_kernel, db.up_stride, next_ct.data());
      cur_ct.swap(next_ct);
      cur_ch = db.out_channels;
      cur_frames = up_frames;

      static constexpr int k_dilations[3] = {1, 3, 9};
      for (std::size_t r = 0; r < db.res_units.size(); ++r) {
        const auto& ru = db.res_units[r];
        const int dil = (r < 3u) ? k_dilations[r] : 1;
        std::vector<float> res_a = cur_ct;

        const std::vector<float> a1 = read_vec_f32(*ru.act1_alpha);
        const std::vector<float> b1 =
            ru.act1_beta ? read_vec_f32(*ru.act1_beta) : std::vector<float>{};
        snake_activation(res_a.data(), cur_ch, cur_frames, a1.data(),
                         b1.empty() ? nullptr : b1.data());

        const int k1 = static_cast<int>(ru.conv1_weight->shape[2]);
        const std::vector<float> c1_w = read_vec_f32(*ru.conv1_weight);
        const std::vector<float> c1_b = read_vec_f32(*ru.conv1_bias);
        const int mid_frames = causal_conv1d_out_frames(cur_frames, 1);
        std::vector<float> res_b(std::size_t(cur_ch) * std::size_t(mid_frames));
        causal_conv1d(res_a.data(), cur_ch, cur_ch, cur_frames, c1_w.data(), c1_b.data(), k1, 1,
                      dil, 1, res_b.data());

        const std::vector<float> a2 = read_vec_f32(*ru.act2_alpha);
        const std::vector<float> b2 =
            ru.act2_beta ? read_vec_f32(*ru.act2_beta) : std::vector<float>{};
        snake_activation(res_b.data(), cur_ch, mid_frames, a2.data(),
                         b2.empty() ? nullptr : b2.data());

        const int k2 = static_cast<int>(ru.conv2_weight->shape[2]);
        const std::vector<float> c2_w = read_vec_f32(*ru.conv2_weight);
        const std::vector<float> c2_b = read_vec_f32(*ru.conv2_bias);
        const int end_frames = causal_conv1d_out_frames(mid_frames, 1);
        if (end_frames != cur_frames) {
          throw std::runtime_error("drama3 e2e: DAC residual unit frame length mismatch");
        }
        causal_conv1d(res_b.data(), cur_ch, cur_ch, mid_frames, c2_w.data(), c2_b.data(), k2, 1, 1,
                      1, res_a.data());
        add_residual_inplace_cpu(cur_ct.data(), res_a.data(), cur_ct.size());
      }
    }

    {
      const std::vector<float> pa = read_vec_f32(*mm.wav_dac_post_snake_alpha);
      const std::vector<float> pb = mm.wav_dac_post_snake_beta
                                        ? read_vec_f32(*mm.wav_dac_post_snake_beta)
                                        : std::vector<float>{};
      snake_activation(cur_ct.data(), cur_ch, cur_frames, pa.data(),
                       pb.empty() ? nullptr : pb.data());

      const int post_k = static_cast<int>(mm.wav_dac_post_conv_weight->shape[2]);
      const std::vector<float> post_w = read_vec_f32(*mm.wav_dac_post_conv_weight);
      const std::vector<float> post_b = read_vec_f32(*mm.wav_dac_post_conv_bias);
      const int out_frames = causal_conv1d_out_frames(cur_frames, 1);
      out_pcm.resize(std::size_t(cfg.wav_out_channels) * std::size_t(out_frames));
      causal_conv1d(cur_ct.data(), cur_ch, cfg.wav_out_channels, cur_frames, post_w.data(),
                    post_b.data(), post_k, 1, 1, 1, out_pcm.data());
      tanh_inplace_cpu(out_pcm.data(), out_pcm.size());
    }
  }

 private:
  struct LayerSliceBytes {
    std::size_t gate = 0;
    std::size_t up = 0;
    std::size_t down = 0;
  };

  const Drama3MainSchema& main_schema_;
  Drama3MmprojSchema mmproj_schema_;
  Drama3ThreadPool pool_;
  std::vector<LayerSliceBytes> layer_expert_bytes_;
  std::vector<float> exp_gate_;
  std::vector<float> exp_up_;
  std::vector<float> exp_act_;
  std::vector<float> exp_out_;
  std::vector<float> sh_gate_;
  std::vector<float> sh_up_;
  std::vector<float> sh_act_;
};

struct CachedMainBlockSmall {
  std::vector<float> attn_norm;
  std::vector<float> post_attention_norm;
  std::vector<float> attn_q_norm;
  std::vector<float> attn_k_norm;
  std::vector<float> ssm_conv1d;
  std::vector<float> ssm_a;
  std::vector<float> ssm_dt;
  std::vector<float> ssm_norm;
  std::vector<float> ffn_gate_inp_shexp;
};

struct CachedCodeBlockSmall {
  std::vector<float> enorm;
  std::vector<float> hnorm;
  std::vector<float> ln1;
  std::vector<float> ln2;
  std::vector<float> out_norm;
  std::vector<float> attn_q_norm;
  std::vector<float> attn_k_norm;
};

struct CachedSmallWeightsData {
  std::vector<CachedMainBlockSmall> main_blocks;
  std::vector<float> output_norm;
  std::vector<CachedCodeBlockSmall> code_blocks;

  void init(const Drama3MainSchema& main_schema, const Drama3MmprojSchema& mmproj_schema) {
    output_norm = read_vec_f32(*main_schema.output_norm);
    main_blocks.resize(main_schema.blocks.size());
    for (std::size_t l = 0; l < main_schema.blocks.size(); ++l) {
      const auto& blk = main_schema.blocks[l];
      auto& dst = main_blocks[l];
      dst.attn_norm = read_vec_f32(*blk.attn_norm);
      dst.post_attention_norm = read_vec_f32(*blk.post_attention_norm);
      dst.ffn_gate_inp_shexp = read_vec_f32(*blk.ffn_gate_inp_shexp);
      if (blk.is_full_attention) {
        dst.attn_q_norm = read_vec_f32(*blk.attn_q_norm);
        dst.attn_k_norm = read_vec_f32(*blk.attn_k_norm);
      } else {
        dst.ssm_conv1d = read_vec_f32(*blk.ssm_conv1d);
        dst.ssm_a = read_vec_f32(*blk.ssm_a);
        dst.ssm_dt = read_vec_f32(*blk.ssm_dt);
        dst.ssm_norm = read_vec_f32(*blk.ssm_norm);
      }
    }

    code_blocks.resize(mmproj_schema.code_blocks.size());
    for (std::size_t b = 0; b < mmproj_schema.code_blocks.size(); ++b) {
      const auto& blk = mmproj_schema.code_blocks[b];
      auto& dst = code_blocks[b];
      dst.enorm = read_vec_f32(*blk.enorm);
      dst.hnorm = read_vec_f32(*blk.hnorm);
      dst.ln1 = read_vec_f32(*blk.ln1);
      dst.ln2 = read_vec_f32(*blk.ln2);
      dst.out_norm = read_vec_f32(*blk.out_norm);
      dst.attn_q_norm = read_vec_f32(*blk.attn_q_norm);
      dst.attn_k_norm = read_vec_f32(*blk.attn_k_norm);
    }
  }
};

struct MainBackboneState {
  int max_seq = 0;
  std::vector<std::vector<float>> full_k_cache;
  std::vector<std::vector<float>> full_v_cache;
  std::vector<std::vector<float>> ssm_conv_buf;
  std::vector<int> ssm_conv_pos;
  std::vector<std::vector<float>> ssm_state;

  void init(const Drama3MainSchema& schema, int max_seq_len) {
    max_seq = max_seq_len;
    const auto& cfg = schema.config;
    const std::size_t L = schema.blocks.size();
    full_k_cache.resize(L);
    full_v_cache.resize(L);
    ssm_conv_buf.resize(L);
    ssm_conv_pos.assign(L, 0);
    ssm_state.resize(L);

    const std::size_t k_dim = std::size_t(cfg.head_count_kv) * std::size_t(cfg.key_length);
    const std::size_t v_dim = std::size_t(cfg.head_count_kv) * std::size_t(cfg.value_length);
    const std::size_t head_v_dim = std::size_t(cfg.ssm_inner_size / cfg.ssm_time_step_rank);
    const std::size_t ssm_state_elems =
        std::size_t(cfg.ssm_time_step_rank) * std::size_t(cfg.ssm_state_size) * head_v_dim;

    for (std::size_t i = 0; i < L; ++i) {
      if (schema.blocks[i].is_full_attention) {
        full_k_cache[i].assign(std::size_t(max_seq) * k_dim, 0.0f);
        full_v_cache[i].assign(std::size_t(max_seq) * v_dim, 0.0f);
      } else {
        const std::size_t qkv_dim = static_cast<std::size_t>(schema.blocks[i].attn_qkv->shape[0]);
        ssm_conv_buf[i].assign(qkv_dim * std::size_t(cfg.ssm_conv_kernel), 0.0f);
        ssm_state[i].assign(ssm_state_elems, 0.0f);
      }
    }
  }
};

struct CodeTowerState {
  int max_seq = 0;
  std::vector<std::vector<float>> k_cache;
  std::vector<std::vector<float>> v_cache;

  void init(const Drama3MmprojSchema& mm, int max_seq_len) {
    max_seq = max_seq_len;
    const std::size_t B = mm.code_blocks.size();
    k_cache.resize(B);
    v_cache.resize(B);
    for (std::size_t b = 0; b < B; ++b) {
      const std::size_t kv_dim = static_cast<std::size_t>(mm.code_blocks[b].kv_dim);
      k_cache[b].assign(static_cast<std::size_t>(max_seq) * kv_dim, 0.0f);
      v_cache[b].assign(static_cast<std::size_t>(max_seq) * kv_dim, 0.0f);
    }
  }
};

void run_main_backbone_step(const Drama3MainSchema& schema,
                            const CachedSmallWeightsData& small_w, Drama3Backend& backend,
                            const float* input_vec, int pos, MainBackboneState& state,
                            std::vector<float>& out_hidden) {
  const auto& cfg = schema.config;
  const int H = cfg.embedding_length;
  const int q_dim = cfg.head_count * cfg.key_length;
  const int k_dim = cfg.head_count_kv * cfg.key_length;
  const int v_dim = cfg.head_count_kv * cfg.value_length;
  const int attn_out_in = cfg.head_count * cfg.value_length;
  const int ssm_inner = cfg.ssm_inner_size;
  const int ssm_rank = cfg.ssm_time_step_rank;
  const int ssm_state_sz = cfg.ssm_state_size;
  const int ssm_groups = cfg.ssm_group_count;
  const int head_v_dim = ssm_inner / ssm_rank;

  std::vector<float> h(input_vec, input_vec + H);
  std::vector<float> normed(static_cast<std::size_t>(H));
  std::vector<float> proj_out(static_cast<std::size_t>(H));
  std::vector<float> router_logits(static_cast<std::size_t>(cfg.expert_count));
  std::vector<float> moe_acc(static_cast<std::size_t>(H));
  std::vector<float> sh_out(static_cast<std::size_t>(H));
  std::vector<int> exp_ids(static_cast<std::size_t>(cfg.expert_used_count));
  std::vector<float> exp_weights(static_cast<std::size_t>(cfg.expert_used_count));

  std::vector<float> q_raw;
  std::vector<float> q_vec(static_cast<std::size_t>(q_dim));
  std::vector<float> q_gate;
  std::vector<float> k_vec(static_cast<std::size_t>(k_dim));
  std::vector<float> v_vec(static_cast<std::size_t>(v_dim));
  std::vector<float> ctx(static_cast<std::size_t>(attn_out_in));
  std::vector<float> qkv;
  std::vector<float> conv_out;
  std::vector<float> z_gate(static_cast<std::size_t>(ssm_inner));
  std::vector<float> alpha_raw(static_cast<std::size_t>(ssm_rank));
  std::vector<float> beta_raw(static_cast<std::size_t>(ssm_rank));
  std::vector<float> y_ssm(static_cast<std::size_t>(ssm_inner));

  RouterConfig router_cfg{};
  router_cfg.num_experts = cfg.expert_count;
  router_cfg.top_k = cfg.expert_used_count;
  router_cfg.normalize_weights = true;
  RouteOutput route_out;

  std::vector<float> scores(static_cast<std::size_t>(pos + 1));

  for (int l = 0; l < cfg.block_count; ++l) {
    const auto& blk = schema.blocks[static_cast<std::size_t>(l)];
    const auto& sb = small_w.main_blocks[static_cast<std::size_t>(l)];
    rms_norm_vec(h.data(), sb.attn_norm.data(), normed.data(), H, cfg.rms_norm_eps);

    if (blk.is_full_attention) {
      q_raw.resize(static_cast<std::size_t>(blk.attn_q->shape[0]));
      backend.matvec_desc(*blk.attn_q, normed.data(), q_raw.data());
      backend.matvec_desc(*blk.attn_k, normed.data(), k_vec.data());
      backend.matvec_desc(*blk.attn_v, normed.data(), v_vec.data());

      if (blk.attn_q_gated) {
        q_gate.resize(static_cast<std::size_t>(q_dim));
        for (int hd = 0; hd < cfg.head_count; ++hd) {
          const int src_off = hd * 2 * cfg.key_length;
          const int dst_off = hd * cfg.key_length;
          std::memcpy(q_vec.data() + dst_off, q_raw.data() + src_off,
                      static_cast<std::size_t>(cfg.key_length) * sizeof(float));
          std::memcpy(q_gate.data() + dst_off, q_raw.data() + src_off + cfg.key_length,
                      static_cast<std::size_t>(cfg.key_length) * sizeof(float));
        }
      } else {
        std::memcpy(q_vec.data(), q_raw.data(), static_cast<std::size_t>(q_dim) * sizeof(float));
      }

      for (int qh = 0; qh < cfg.head_count; ++qh) {
        float* ptr = q_vec.data() + std::size_t(qh) * std::size_t(cfg.key_length);
        rms_norm_vec(ptr, sb.attn_q_norm.data(), ptr, cfg.key_length, cfg.rms_norm_eps);
      }
      for (int kvh = 0; kvh < cfg.head_count_kv; ++kvh) {
        float* ptr = k_vec.data() + std::size_t(kvh) * std::size_t(cfg.key_length);
        rms_norm_vec(ptr, sb.attn_k_norm.data(), ptr, cfg.key_length, cfg.rms_norm_eps);
      }

      apply_rope_partial(q_vec.data(), cfg.head_count, cfg.key_length, cfg.rope_dimension_count,
                         pos, cfg.rope_freq_base);
      apply_rope_partial(k_vec.data(), cfg.head_count_kv, cfg.key_length, cfg.rope_dimension_count,
                         pos, cfg.rope_freq_base);

      auto& kc = state.full_k_cache[static_cast<std::size_t>(l)];
      auto& vc = state.full_v_cache[static_cast<std::size_t>(l)];
      std::memcpy(kc.data() + std::size_t(pos) * std::size_t(k_dim), k_vec.data(),
                  static_cast<std::size_t>(k_dim) * sizeof(float));
      std::memcpy(vc.data() + std::size_t(pos) * std::size_t(v_dim), v_vec.data(),
                  static_cast<std::size_t>(v_dim) * sizeof(float));

      std::fill(ctx.begin(), ctx.end(), 0.0f);
      const int group = cfg.head_count / cfg.head_count_kv;
      const float inv_sqrt_k = 1.0f / std::sqrt(static_cast<float>(cfg.key_length));
      for (int qh = 0; qh < cfg.head_count; ++qh) {
        const int kvh = qh / group;
        const float* qh_ptr = q_vec.data() + std::size_t(qh) * std::size_t(cfg.key_length);
        float max_s = -std::numeric_limits<float>::infinity();
        for (int t = 0; t <= pos; ++t) {
          const float* kh_ptr =
              kc.data() + std::size_t(t) * std::size_t(k_dim) + std::size_t(kvh) * std::size_t(cfg.key_length);
          float dot = 0.0f;
          for (int d = 0; d < cfg.key_length; ++d) dot += qh_ptr[d] * kh_ptr[d];
          scores[static_cast<std::size_t>(t)] = dot * inv_sqrt_k;
          if (scores[static_cast<std::size_t>(t)] > max_s) max_s = scores[static_cast<std::size_t>(t)];
        }
        float denom = 0.0f;
        for (int t = 0; t <= pos; ++t) {
          const float e = std::exp(scores[static_cast<std::size_t>(t)] - max_s);
          scores[static_cast<std::size_t>(t)] = e;
          denom += e;
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* out_h = ctx.data() + std::size_t(qh) * std::size_t(cfg.value_length);
        for (int t = 0; t <= pos; ++t) {
          const float p = scores[static_cast<std::size_t>(t)] * inv_d;
          const float* vh_ptr =
              vc.data() + std::size_t(t) * std::size_t(v_dim) + std::size_t(kvh) * std::size_t(cfg.value_length);
          for (int d = 0; d < cfg.value_length; ++d) out_h[d] += p * vh_ptr[d];
        }
        if (blk.attn_q_gated && cfg.key_length == cfg.value_length) {
          const float* g_ptr = q_gate.data() + std::size_t(qh) * std::size_t(cfg.key_length);
          for (int d = 0; d < cfg.value_length; ++d) out_h[d] *= sigmoid_f32(g_ptr[d]);
        }
      }

      backend.matvec_desc(*blk.attn_output, ctx.data(), proj_out.data());
      for (int i = 0; i < H; ++i) h[static_cast<std::size_t>(i)] += proj_out[static_cast<std::size_t>(i)];
    } else {
      const int qkv_ch = static_cast<int>(blk.attn_qkv->shape[0]);
      qkv.resize(static_cast<std::size_t>(qkv_ch));
      backend.matvec_desc(*blk.attn_qkv, normed.data(), qkv.data());
      backend.matvec_desc(*blk.attn_gate, normed.data(), z_gate.data());

      auto& ring = state.ssm_conv_buf[static_cast<std::size_t>(l)];
      const int K = cfg.ssm_conv_kernel;
      const int write_slot = state.ssm_conv_pos[static_cast<std::size_t>(l)] % K;
      for (int c = 0; c < qkv_ch; ++c) {
        ring[std::size_t(c) * std::size_t(K) + static_cast<std::size_t>(write_slot)] =
            qkv[static_cast<std::size_t>(c)];
      }
      conv_out.assign(static_cast<std::size_t>(qkv_ch), 0.0f);
      for (int c = 0; c < qkv_ch; ++c) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          const int slot = (write_slot - (K - 1 - k) + K) % K;
          acc += ring[std::size_t(c) * std::size_t(K) + static_cast<std::size_t>(slot)] *
                 sb.ssm_conv1d[std::size_t(c) * std::size_t(K) + static_cast<std::size_t>(k)];
        }
        conv_out[static_cast<std::size_t>(c)] = silu_f32(acc);
      }
      state.ssm_conv_pos[static_cast<std::size_t>(l)] += 1;

      const int qk_total = ssm_groups * ssm_state_sz;
      float* q_ssm = conv_out.data();
      float* k_ssm = conv_out.data() + qk_total;
      const float* v_ssm = conv_out.data() + 2 * qk_total;
      for (int g = 0; g < ssm_groups; ++g) {
        l2_normalize_inplace(q_ssm + std::size_t(g) * std::size_t(ssm_state_sz), ssm_state_sz,
                             cfg.rms_norm_eps);
        l2_normalize_inplace(k_ssm + std::size_t(g) * std::size_t(ssm_state_sz), ssm_state_sz,
                             cfg.rms_norm_eps);
      }

      backend.matvec_desc(*blk.ssm_alpha, normed.data(), alpha_raw.data());
      backend.matvec_desc(*blk.ssm_beta, normed.data(), beta_raw.data());

      auto& S = state.ssm_state[static_cast<std::size_t>(l)];
      std::fill(y_ssm.begin(), y_ssm.end(), 0.0f);

      for (int r = 0; r < ssm_rank; ++r) {
        const float dt = softplus_f32(alpha_raw[static_cast<std::size_t>(r)] +
                                      sb.ssm_dt[static_cast<std::size_t>(r)]);
        const float beta = sigmoid_f32(beta_raw[static_cast<std::size_t>(r)]);
        const int g = ssm_qk_head_for_v_head(r, ssm_groups);
        const float* qg = q_ssm + std::size_t(g) * std::size_t(ssm_state_sz);
        const float* kg = k_ssm + std::size_t(g) * std::size_t(ssm_state_sz);
        const float* vr = v_ssm + std::size_t(r) * std::size_t(head_v_dim);
        float* Sr = S.data() + std::size_t(r) * std::size_t(ssm_state_sz) * std::size_t(head_v_dim);
        float* yr = y_ssm.data() + std::size_t(r) * std::size_t(head_v_dim);

        ssm_gated_delta_step_cpu(qg, kg, vr, dt, sb.ssm_a[static_cast<std::size_t>(r)], beta,
                                 ssm_state_sz, head_v_dim, Sr, yr);
        if (static_cast<int>(sb.ssm_norm.size()) == head_v_dim) {
          rms_norm_vec(yr, sb.ssm_norm.data(), yr, head_v_dim, cfg.rms_norm_eps);
        }
      }
      if (static_cast<int>(sb.ssm_norm.size()) == ssm_inner) {
        rms_norm_vec(y_ssm.data(), sb.ssm_norm.data(), y_ssm.data(), ssm_inner, cfg.rms_norm_eps);
      }
      for (int i = 0; i < ssm_inner; ++i) {
        y_ssm[static_cast<std::size_t>(i)] *= silu_f32(z_gate[static_cast<std::size_t>(i)]);
      }

      backend.matvec_desc(*blk.ssm_out, y_ssm.data(), proj_out.data());
      for (int i = 0; i < H; ++i) h[static_cast<std::size_t>(i)] += proj_out[static_cast<std::size_t>(i)];
    }

    rms_norm_vec(h.data(), sb.post_attention_norm.data(), normed.data(), H, cfg.rms_norm_eps);

    backend.matvec_desc(*blk.ffn_gate_inp, normed.data(), router_logits.data());
    route_topk_cpu(router_logits.data(), 1, router_cfg, route_out, nullptr);

    for (int k_i = 0; k_i < cfg.expert_used_count; ++k_i) {
      exp_ids[static_cast<std::size_t>(k_i)] = static_cast<int>(route_out.expert_at(0, k_i));
      exp_weights[static_cast<std::size_t>(k_i)] = route_out.weight_at(0, k_i);
    }
    backend.moe_experts_forward(l, exp_ids.data(), exp_weights.data(), cfg.expert_used_count,
                                normed.data(), moe_acc.data());

    float sh_dot = 0.0f;
    for (int i = 0; i < H; ++i) {
      sh_dot += sb.ffn_gate_inp_shexp[static_cast<std::size_t>(i)] *
                normed[static_cast<std::size_t>(i)];
    }
    const float sh_scale = sigmoid_f32(sh_dot);
    backend.shared_expert_swiglu_forward(l, normed.data(), sh_out.data());

    for (int i = 0; i < H; ++i) {
      h[static_cast<std::size_t>(i)] +=
          moe_acc[static_cast<std::size_t>(i)] + sh_scale * sh_out[static_cast<std::size_t>(i)];
    }
  }

  out_hidden.resize(static_cast<std::size_t>(H));
  rms_norm_vec(h.data(), small_w.output_norm.data(), out_hidden.data(), H, cfg.rms_norm_eps);
}

void run_code_tower_block(const Drama3MmprojConfig& cfg, const Drama3CodeBlockTensors& blk,
                          const CachedCodeBlockSmall& sb, Drama3Backend& backend, int block_idx,
                          const float* h_in, const float* emb_in, int pos, CodeTowerState& tower,
                          std::vector<float>& h_out) {
  const int H = cfg.code_hidden_size;
  std::vector<float> e_normed(static_cast<std::size_t>(H));
  std::vector<float> h_normed(static_cast<std::size_t>(H));
  std::vector<float> eh_in(static_cast<std::size_t>(blk.eh_proj_concat ? (2 * H) : H));
  std::vector<float> h(static_cast<std::size_t>(H));
  std::vector<float> normed(static_cast<std::size_t>(H));
  std::vector<float> proj_out(static_cast<std::size_t>(H));

  rms_norm_vec(emb_in, sb.enorm.data(), e_normed.data(), H, cfg.rms_norm_eps);
  rms_norm_vec(h_in, sb.hnorm.data(), h_normed.data(), H, cfg.rms_norm_eps);
  if (blk.eh_proj_concat) {
    std::memcpy(eh_in.data(), e_normed.data(), static_cast<std::size_t>(H) * sizeof(float));
    std::memcpy(eh_in.data() + H, h_normed.data(), static_cast<std::size_t>(H) * sizeof(float));
  } else {
    for (int i = 0; i < H; ++i) {
      eh_in[static_cast<std::size_t>(i)] =
          e_normed[static_cast<std::size_t>(i)] + h_normed[static_cast<std::size_t>(i)];
    }
  }
  backend.matvec_desc(*blk.eh_proj, eh_in.data(), h.data());

  rms_norm_vec(h.data(), sb.ln1.data(), normed.data(), H, cfg.rms_norm_eps);

  std::vector<float> q(static_cast<std::size_t>(blk.q_dim));
  std::vector<float> k(static_cast<std::size_t>(blk.kv_dim));
  std::vector<float> v(static_cast<std::size_t>(blk.kv_dim));
  std::vector<float> gate(static_cast<std::size_t>(blk.attn_gate->shape[0]));
  backend.matvec_desc(*blk.attn_q, normed.data(), q.data());
  backend.matvec_desc(*blk.attn_k, normed.data(), k.data());
  backend.matvec_desc(*blk.attn_v, normed.data(), v.data());
  backend.matvec_desc(*blk.attn_gate, normed.data(), gate.data());

  const int q_heads = blk.q_dim / blk.head_dim;
  const int kv_heads = blk.kv_dim / blk.head_dim;
  for (int qh = 0; qh < q_heads; ++qh) {
    float* ptr = q.data() + std::size_t(qh) * std::size_t(blk.head_dim);
    rms_norm_vec(ptr, sb.attn_q_norm.data(), ptr, blk.head_dim, cfg.rms_norm_eps);
  }
  for (int kvh = 0; kvh < kv_heads; ++kvh) {
    float* ptr = k.data() + std::size_t(kvh) * std::size_t(blk.head_dim);
    rms_norm_vec(ptr, sb.attn_k_norm.data(), ptr, blk.head_dim, cfg.rms_norm_eps);
  }
  apply_rope_interleaved_partial(q.data(), q_heads, blk.head_dim, cfg.code_rope_dim, pos,
                                 cfg.code_rope_freq_base);
  apply_rope_interleaved_partial(k.data(), kv_heads, blk.head_dim, cfg.code_rope_dim, pos,
                                 cfg.code_rope_freq_base);

  auto& kc = tower.k_cache[static_cast<std::size_t>(block_idx)];
  auto& vc = tower.v_cache[static_cast<std::size_t>(block_idx)];
  std::memcpy(kc.data() + std::size_t(pos) * std::size_t(blk.kv_dim), k.data(),
              static_cast<std::size_t>(blk.kv_dim) * sizeof(float));
  std::memcpy(vc.data() + std::size_t(pos) * std::size_t(blk.kv_dim), v.data(),
              static_cast<std::size_t>(blk.kv_dim) * sizeof(float));

  std::vector<float> ctx(static_cast<std::size_t>(blk.q_dim), 0.0f);
  std::vector<float> attn_scores(static_cast<std::size_t>(pos + 1));
  const int group = q_heads / kv_heads;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(blk.head_dim));
  for (int qh = 0; qh < q_heads; ++qh) {
    const int kvh = qh / group;
    const float* qh_ptr = q.data() + std::size_t(qh) * std::size_t(blk.head_dim);
    float max_s = -std::numeric_limits<float>::infinity();
    for (int t = 0; t <= pos; ++t) {
      const float* kh_ptr = kc.data() + std::size_t(t) * std::size_t(blk.kv_dim) +
                            std::size_t(kvh) * std::size_t(blk.head_dim);
      float dot = 0.0f;
      for (int d = 0; d < blk.head_dim; ++d) dot += qh_ptr[d] * kh_ptr[d];
      attn_scores[static_cast<std::size_t>(t)] = dot * inv_sqrt_d;
      if (attn_scores[static_cast<std::size_t>(t)] > max_s) {
        max_s = attn_scores[static_cast<std::size_t>(t)];
      }
    }
    float denom = 0.0f;
    for (int t = 0; t <= pos; ++t) {
      const float e = std::exp(attn_scores[static_cast<std::size_t>(t)] - max_s);
      attn_scores[static_cast<std::size_t>(t)] = e;
      denom += e;
    }
    const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    float* out_h = ctx.data() + std::size_t(qh) * std::size_t(blk.head_dim);
    for (int t = 0; t <= pos; ++t) {
      const float p = attn_scores[static_cast<std::size_t>(t)] * inv_d;
      const float* vh_ptr = vc.data() + std::size_t(t) * std::size_t(blk.kv_dim) +
                            std::size_t(kvh) * std::size_t(blk.head_dim);
      for (int d = 0; d < blk.head_dim; ++d) out_h[d] += p * vh_ptr[d];
    }
  }
  if (static_cast<int>(gate.size()) == blk.q_dim) {
    for (int i = 0; i < blk.q_dim; ++i) {
      ctx[static_cast<std::size_t>(i)] *= sigmoid_f32(gate[static_cast<std::size_t>(i)]);
    }
  }
  backend.matvec_desc(*blk.attn_out, ctx.data(), proj_out.data());
  if (static_cast<int>(gate.size()) == H && blk.q_dim != H) {
    for (int i = 0; i < H; ++i) {
      proj_out[static_cast<std::size_t>(i)] *= sigmoid_f32(gate[static_cast<std::size_t>(i)]);
    }
  }
  for (int i = 0; i < H; ++i) h[static_cast<std::size_t>(i)] += proj_out[static_cast<std::size_t>(i)];

  rms_norm_vec(h.data(), sb.ln2.data(), normed.data(), H, cfg.rms_norm_eps);
  std::vector<float> fg(static_cast<std::size_t>(blk.ffn_dim));
  std::vector<float> fu(static_cast<std::size_t>(blk.ffn_dim));
  std::vector<float> fa(static_cast<std::size_t>(blk.ffn_dim));
  backend.matvec_desc(*blk.ffn_gate, normed.data(), fg.data());
  backend.matvec_desc(*blk.ffn_up, normed.data(), fu.data());
  for (int i = 0; i < blk.ffn_dim; ++i) {
    fa[static_cast<std::size_t>(i)] =
        silu_f32(fg[static_cast<std::size_t>(i)]) * fu[static_cast<std::size_t>(i)];
  }
  backend.matvec_desc(*blk.ffn_down, fa.data(), proj_out.data());
  for (int i = 0; i < H; ++i) h[static_cast<std::size_t>(i)] += proj_out[static_cast<std::size_t>(i)];

  h_out.resize(static_cast<std::size_t>(H));
  rms_norm_vec(h.data(), sb.out_norm.data(), h_out.data(), H, cfg.rms_norm_eps);
}

void prefill_code_tower_position(const Drama3MmprojSchema& mm,
                                 const CachedSmallWeightsData& small_w, Drama3Backend& backend,
                                 const float* h_slow, const float* next_token_emb, int pos,
                                 CodeTowerState& tower) {
  const auto& cfg = mm.config;
  const int B = cfg.code_block_count;
  const int num_res = cfg.num_residual_codebooks;
  const int num_shared = B - num_res;

  std::vector<float> h_cur(h_slow, h_slow + cfg.code_hidden_size);
  for (int b = 0; b < num_shared; ++b) {
    run_code_tower_block(cfg, mm.code_blocks[static_cast<std::size_t>(b)],
                         small_w.code_blocks[static_cast<std::size_t>(b)], backend, b, h_cur.data(),
                         next_token_emb, pos, tower, h_cur);
  }
  for (int r = 0; r < num_res; ++r) {
    const int b = num_shared + r;
    run_code_tower_block(cfg, mm.code_blocks[static_cast<std::size_t>(b)],
                         small_w.code_blocks[static_cast<std::size_t>(b)], backend, b, h_cur.data(),
                         next_token_emb, pos, tower, h_cur);
  }
}

void predict_residual_codebooks(const Drama3MmprojSchema& mm,
                                const CachedSmallWeightsData& small_w, Drama3Backend& backend,
                                const float* h_slow, std::uint32_t semantic_code, int seq_pos,
                                int frame_idx, const std::vector<std::int32_t>* prev_codes,
                                const SamplingParams& res_params, SamplerWorkspace& ws,
                                CodeTowerState& tower, std::vector<std::int32_t>& out_codes_row) {
  const auto& cfg = mm.config;
  const int H = cfg.code_hidden_size;
  const int B = cfg.code_block_count;
  const int num_res = cfg.num_residual_codebooks;
  const int num_shared = B - num_res;

  out_codes_row.resize(static_cast<std::size_t>(cfg.num_codebooks));
  out_codes_row[0] = static_cast<std::int32_t>(semantic_code);

  std::vector<float> h_cur(h_slow, h_slow + H);
  std::vector<float> emb_vec(static_cast<std::size_t>(H));
  std::vector<float> logits(static_cast<std::size_t>(cfg.code_vocab_size));

  // Run shared prefix blocks (4 blocks in Drama 3) once per sequence position.
  std::vector<float> prev_cb_tmp(static_cast<std::size_t>(H));
  for (int b = 0; b < num_shared; ++b) {
    const auto& blk = mm.code_blocks[static_cast<std::size_t>(b)];
    read_2d_row(*blk.embd, static_cast<int>(semantic_code), emb_vec.data(), H);
    if (b == 0 && prev_codes != nullptr && prev_codes->size() >= static_cast<std::size_t>(cfg.num_codebooks)) {
      for (int cb = 2; cb < cfg.num_codebooks; ++cb) {
        read_slice_2d_row(*mm.code_embd, cb, (*prev_codes)[static_cast<std::size_t>(cb)], prev_cb_tmp.data(), H);
        for (int i = 0; i < H; ++i) {
          emb_vec[static_cast<std::size_t>(i)] += prev_cb_tmp[static_cast<std::size_t>(i)];
        }
      }
    }
    run_code_tower_block(cfg, blk, small_w.code_blocks[static_cast<std::size_t>(b)], backend, b,
                         h_cur.data(), emb_vec.data(), seq_pos, tower, h_cur);
  }

  // Run 1 dedicated block per residual codebook (9 blocks in Drama 3: 4 + 9 = 13).
  const int valid_rest_vocab = std::min(cfg.wav_rest_codebook_size, cfg.code_vocab_size);
  for (int r = 0; r < num_res; ++r) {
    const int b = num_shared + r;
    const auto& blk = mm.code_blocks[static_cast<std::size_t>(b)];
    const int prev_code = out_codes_row[static_cast<std::size_t>(r)];
    read_2d_row(*blk.embd, prev_code, emb_vec.data(), H);
    run_code_tower_block(cfg, blk, small_w.code_blocks[static_cast<std::size_t>(b)], backend, b,
                         h_cur.data(), emb_vec.data(), seq_pos, tower, h_cur);

    backend.matvec_slice_3d(*mm.code_head, r, h_cur.data(), logits.data());
    const std::uint32_t sampled = sample_logits(
        logits.data(), valid_rest_vocab, res_params, nullptr, 0,
        static_cast<std::uint64_t>(frame_idx), static_cast<std::uint64_t>(r + 1), &ws);
    out_codes_row[static_cast<std::size_t>(r + 1)] = static_cast<std::int32_t>(sampled);
  }
}

std::uint32_t resolve_semantic_token_offset(const Drama3WeightStore& main_store,
                                            const Drama3WeightStore& mmproj_store,
                                            const Drama3BpeTokenizer& tokenizer,
                                            const Drama3MainSchema& main_schema,
                                            const Drama3MmprojSchema& mmproj_schema) {
  const int K = mmproj_schema.config.wav_first_codebook_size;
  const int vocab = main_schema.config.vocab_size;
  std::optional<std::uint32_t> begin = tokenizer.token_id("<|semantic:0|>");
  if (begin) {
    if (static_cast<std::uint64_t>(*begin) + static_cast<std::uint64_t>(K) >
        static_cast<std::uint64_t>(vocab)) {
      throw std::runtime_error("drama3 e2e: <|semantic:0|> band exceeds main vocab_size");
    }
    const auto& toks = tokenizer.vocab_tokens();
    for (int i = 0; i < K; ++i) {
      const std::string expected = "<|semantic:" + std::to_string(i) + "|>";
      if (toks[static_cast<std::size_t>(*begin) + static_cast<std::size_t>(i)] != expected) {
        throw std::runtime_error("drama3 e2e: non-contiguous semantic token band at index " +
                                 std::to_string(i));
      }
    }
  } else if (auto meta_begin = mmproj_store.metadata_u64("clip.gen.audio.semantic_begin_id")) {
    if (*meta_begin + static_cast<std::uint64_t>(K) > static_cast<std::uint64_t>(vocab)) {
      throw std::runtime_error("drama3 e2e: clip.gen.audio.semantic_begin_id exceeds vocab_size");
    }
    begin = static_cast<std::uint32_t>(*meta_begin);
  } else if (auto main_begin = main_store.metadata_u64("qwen35moe.semantic_begin_id")) {
    if (*main_begin + static_cast<std::uint64_t>(K) > static_cast<std::uint64_t>(vocab)) {
      throw std::runtime_error("drama3 e2e: qwen35moe.semantic_begin_id exceeds vocab_size");
    }
    begin = static_cast<std::uint32_t>(*main_begin);
  } else {
    throw std::runtime_error(
        "drama3 e2e: missing <|semantic:0|> token band in tokenizer.ggml.tokens");
  }

  const std::uint32_t eos = main_schema.config.eos_token_id;
  if (eos >= *begin && eos < *begin + static_cast<std::uint32_t>(K)) {
    throw std::runtime_error("drama3 e2e: eos_token_id collides with semantic token band");
  }
  return *begin;
}

}  // namespace

float ssm_decay_from_gguf_a(float dt, float ssm_a) noexcept {
  return std::exp(dt * ssm_a);
}

int ssm_qk_head_for_v_head(int v_head, int num_k_heads) noexcept {
  return (num_k_heads > 0) ? (v_head % num_k_heads) : 0;
}

void apply_rope_interleaved_partial(float* data, int num_heads, int head_dim, int rope_dim,
                                    int pos, double freq_base) {
  const int rot = std::min(rope_dim, head_dim);
  const int half = rot / 2;
  for (int h = 0; h < num_heads; ++h) {
    float* head = data + std::size_t(h) * std::size_t(head_dim);
    for (int i = 0; i < half; ++i) {
      const double exp_arg = static_cast<double>(2 * i) / static_cast<double>(rot);
      const double angle = static_cast<double>(pos) / std::pow(freq_base, exp_arg);
      const float c = static_cast<float>(std::cos(angle));
      const float s = static_cast<float>(std::sin(angle));
      const float x0 = head[2 * i];
      const float x1 = head[2 * i + 1];
      head[2 * i] = x0 * c - x1 * s;
      head[2 * i + 1] = x0 * s + x1 * c;
    }
  }
}

void ssm_gated_delta_step_cpu(const float* q, const float* k, const float* v, float dt,
                              float ssm_a, float beta, int state_size, int head_v_dim,
                              float* state, float* out_y) {
  if (!q || !k || !v || !state || !out_y || state_size <= 0 || head_v_dim <= 0) {
    throw std::invalid_argument("drama3 e2e: invalid arguments to ssm_gated_delta_step_cpu");
  }
  const float decay = ssm_decay_from_gguf_a(dt, ssm_a);
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(state_size));
  std::vector<float> pred(static_cast<std::size_t>(head_v_dim), 0.0f);
  for (int i = 0; i < state_size; ++i) {
    float* row = state + std::size_t(i) * std::size_t(head_v_dim);
    const float ki = k[i];
    for (int j = 0; j < head_v_dim; ++j) {
      row[j] *= decay;
      pred[static_cast<std::size_t>(j)] += row[j] * ki;
    }
  }
  std::fill_n(out_y, static_cast<std::size_t>(head_v_dim), 0.0f);
  for (int i = 0; i < state_size; ++i) {
    float* row = state + std::size_t(i) * std::size_t(head_v_dim);
    const float ki = k[i];
    const float qi = q[i];
    for (int j = 0; j < head_v_dim; ++j) {
      row[j] += beta * ki * (v[j] - pred[static_cast<std::size_t>(j)]);
      out_y[j] += row[j] * qi;
    }
  }
  for (int j = 0; j < head_v_dim; ++j) {
    out_y[j] *= q_scale;
  }
}

void causal_depthwise_conv1d_cpu(const float* x_ct, int channels, int frames, const float* w_ck,
                                 const float* bias_c, int kernel_size, int dilation,
                                 float* out_ct) {
  if (!x_ct || !w_ck || !out_ct || channels <= 0 || frames <= 0 || kernel_size <= 0 ||
      dilation <= 0) {
    throw std::invalid_argument("drama3 e2e: invalid arguments to causal_depthwise_conv1d_cpu");
  }
  const int left_pad = (kernel_size - 1) * dilation;
  for (int c = 0; c < channels; ++c) {
    const float* x_row = x_ct + std::size_t(c) * std::size_t(frames);
    const float* w_row = w_ck + std::size_t(c) * std::size_t(kernel_size);
    float* dst = out_ct + std::size_t(c) * std::size_t(frames);
    const float b = bias_c ? bias_c[c] : 0.0f;
    for (int t = 0; t < frames; ++t) {
      double acc = static_cast<double>(b);
      for (int k = 0; k < kernel_size; ++k) {
        const int ti = t + k * dilation - left_pad;
        if (ti >= 0 && ti < frames) {
          acc += static_cast<double>(x_row[ti]) * static_cast<double>(w_row[k]);
        }
      }
      dst[t] = static_cast<float>(acc);
    }
  }
}

bool paths_refer_to_same_file(const std::filesystem::path& a, const std::filesystem::path& b) {
  if (a.empty() || b.empty()) return false;
  std::error_code ec1;
  std::error_code ec2;
  const bool a_exists = std::filesystem::exists(a, ec1) && !ec1;
  const bool b_exists = std::filesystem::exists(b, ec2) && !ec2;
  if (a_exists && b_exists) {
    std::error_code eq_ec;
    if (std::filesystem::equivalent(a, b, eq_ec) && !eq_ec) {
      return true;
    }
  }
  std::error_code c_ec1;
  std::error_code c_ec2;
  const std::filesystem::path ca = std::filesystem::weakly_canonical(a, c_ec1);
  const std::filesystem::path cb = std::filesystem::weakly_canonical(b, c_ec2);
  if (!c_ec1 && !c_ec2 && !ca.empty() && ca == cb) {
    return true;
  }
  return a.lexically_normal() == b.lexically_normal();
}

void reject_output_overwriting_inputs(const std::filesystem::path& out_path,
                                      const std::vector<std::filesystem::path>& input_paths) {
  if (out_path.empty()) {
    throw std::invalid_argument("drama3 e2e: output path must not be empty");
  }
  for (const auto& inp : input_paths) {
    if (!inp.empty() && paths_refer_to_same_file(out_path, inp)) {
      throw std::invalid_argument("drama3 e2e: refusing to overwrite input file '" + inp.string() +
                                  "' with output path '" + out_path.string() + "'");
    }
  }
}

MainSampleResult sample_main_token(
    const float* logits, int vocab_size, std::uint32_t eos_local_idx,
    const SamplingParams& primary_params, const SamplingParams& ras_params,
    bool ras_enabled, const std::uint32_t* history, std::size_t history_len,
    std::uint64_t step, SamplerWorkspace* workspace,
    const std::uint32_t* suppress_tokens, std::size_t suppress_count) {
  MainSampleResult out;
  out.token = sample_logits(logits, vocab_size, primary_params, history, history_len, step, 0ULL,
                            workspace, suppress_tokens, suppress_count);
  if (ras_enabled && primary_params.temperature > 0.0f && primary_params.top_k != 1 &&
      out.token != eos_local_idx && history != nullptr && history_len > 0u &&
      primary_params.repetition_window > 0) {
    const std::size_t win = std::min(history_len,
                                     static_cast<std::size_t>(primary_params.repetition_window));
    const std::uint32_t* win_begin = history + (history_len - win);
    const std::uint32_t* win_end = history + history_len;
    if (std::find(win_begin, win_end, out.token) != win_end) {
      out.ras_triggered = true;
      out.token = sample_logits_top_p_then_k(logits, vocab_size, ras_params, nullptr, 0, step,
                                             1000ULL, workspace, suppress_tokens, suppress_count);
    }
  }
  return out;
}

bool logit_rank_before(float la, std::uint32_t token_a, float lb, std::uint32_t token_b) noexcept {
  const bool fa = std::isfinite(la);
  const bool fb = std::isfinite(lb);
  if (fa != fb) return fa;
  if (fa && la != lb) return la > lb;
  return token_a < token_b;
}

std::string json_escape_utf8(std::string_view s) {
  auto is_cont = [](unsigned char b) noexcept { return (b & 0xC0u) == 0x80u; };
  std::string out;
  out.reserve(s.size() + 8u);
  std::size_t i = 0u;
  while (i < s.size()) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80u) {
      switch (b0) {
        case '"': out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break;
        case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break;
        case '\r': out += "\\r"; break;
        case '\t': out += "\\t"; break;
        default:
          if (b0 < 0x20u) {
            static constexpr char k_hex[] = "0123456789abcdef";
            out += "\\u00";
            out.push_back(k_hex[(b0 >> 4) & 0xFu]);
            out.push_back(k_hex[b0 & 0xFu]);
          } else {
            out.push_back(static_cast<char>(b0));
          }
          break;
      }
      ++i;
      continue;
    }

    if (b0 >= 0xC2u && b0 <= 0xDFu && i + 1u < s.size()) {
      const auto b1 = static_cast<unsigned char>(s[i + 1u]);
      if (is_cont(b1)) {
        out.append(s.data() + i, 2u);
        i += 2u;
        continue;
      }
    } else if (b0 >= 0xE0u && b0 <= 0xEFu && i + 2u < s.size()) {
      const auto b1 = static_cast<unsigned char>(s[i + 1u]);
      const auto b2 = static_cast<unsigned char>(s[i + 2u]);
      const bool b1_ok =
          is_cont(b1) && ((b0 == 0xE0u) ? (b1 >= 0xA0u) : (b0 == 0xEDu) ? (b1 <= 0x9Fu) : true);
      if (b1_ok && is_cont(b2)) {
        out.append(s.data() + i, 3u);
        i += 3u;
        continue;
      }
    } else if (b0 >= 0xF0u && b0 <= 0xF4u && i + 3u < s.size()) {
      const auto b1 = static_cast<unsigned char>(s[i + 1u]);
      const auto b2 = static_cast<unsigned char>(s[i + 2u]);
      const auto b3 = static_cast<unsigned char>(s[i + 3u]);
      const bool b1_ok =
          is_cont(b1) && ((b0 == 0xF0u) ? (b1 >= 0x90u) : (b0 == 0xF4u) ? (b1 <= 0x8Fu) : true);
      if (b1_ok && is_cont(b2) && is_cont(b3)) {
        out.append(s.data() + i, 4u);
        i += 4u;
        continue;
      }
    }

    out += "\\uFFFD";
    ++i;
  }
  return out;
}

void Drama3BpeTokenizer::init(std::vector<std::string> vocab_tokens,
                              const std::vector<std::string>& merges) {
  if (vocab_tokens.empty()) {
    throw std::invalid_argument("drama3 tokenizer: vocab_tokens must not be empty");
  }
  vocab_tokens_ = std::move(vocab_tokens);
  token_to_id_.clear();
  token_to_id_.reserve(vocab_tokens_.size());
  for (std::size_t i = 0; i < vocab_tokens_.size(); ++i) {
    token_to_id_.emplace(vocab_tokens_[i], static_cast<std::uint32_t>(i));
  }

  bpe_ranks_.clear();
  bpe_ranks_.reserve(merges.size());
  for (std::size_t i = 0; i < merges.size(); ++i) {
    const std::string& m = merges[i];
    const std::size_t sp = m.find(' ');
    if (sp == std::string::npos || sp == 0u || sp + 1u >= m.size()) {
      throw std::invalid_argument("drama3 tokenizer: malformed BPE merge entry at index " +
                                  std::to_string(i));
    }
    bpe_ranks_.emplace(m, static_cast<std::uint32_t>(i));
  }
  byte_to_unicode_ = build_gpt2_byte_to_unicode();
}

bool Drama3BpeTokenizer::has_token(std::string_view token) const {
  return token_to_id_.find(std::string(token)) != token_to_id_.end();
}

std::optional<std::uint32_t> Drama3BpeTokenizer::token_id(std::string_view token) const {
  const auto it = token_to_id_.find(std::string(token));
  if (it == token_to_id_.end()) return std::nullopt;
  return it->second;
}

std::vector<std::string> Drama3BpeTokenizer::build_text_only_prompt_segments(
    std::string_view prompt_text) const {
  if (!is_loaded()) {
    throw std::runtime_error("drama3 tokenizer: not initialized");
  }
  if (prompt_text.empty()) {
    throw std::invalid_argument("drama3 tokenizer: prompt_text must not be empty");
  }
  if (prompt_text.find("<|im_start|>") != std::string_view::npos) {
    return {std::string(prompt_text)};
  }
  if (!has_token("<|im_start|>") || !has_token("<|im_end|>")) {
    throw std::runtime_error(
        "drama3 tokenizer: missing required <|im_start|> or <|im_end|> special tokens");
  }

  std::string user_text;
  user_text.reserve(prompt_text.size() + 16u);
  if (leading_speaker_tag_pos(prompt_text) == std::string_view::npos &&
      has_token("<|speaker:0|>")) {
    user_text += "<|speaker:0|> ";
  }
  user_text.append(prompt_text.data(), prompt_text.size());

  std::string assistant_tail = "<|im_start|>assistant\n";
  if (has_token("<|voice|>")) {
    assistant_tail += "<|voice|>";
  }

  return {
      "<|im_start|>system\n",
      "convert the provided text to speech",
      "<|im_end|>\n",
      "<|im_start|>user\n",
      std::move(user_text),
      "<|im_end|>\n",
      std::move(assistant_tail),
  };
}

std::string Drama3BpeTokenizer::format_text_only_speech_prompt(std::string_view prompt_text) const {
  const std::vector<std::string> segs = build_text_only_prompt_segments(prompt_text);
  std::string out;
  for (const auto& s : segs) out += s;
  return out;
}

void Drama3BpeTokenizer::encode_chunk_bpe(std::string_view chunk,
                                          std::vector<std::uint32_t>& out) const {
  if (chunk.empty()) return;
  std::vector<std::string> syms;
  syms.reserve(chunk.size());
  for (unsigned char b : chunk) {
    syms.push_back(byte_to_unicode_[static_cast<std::size_t>(b)]);
  }

  std::string pair_key;
  while (syms.size() > 1u) {
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    std::string best_first;
    std::string best_second;
    for (std::size_t i = 0; i + 1u < syms.size(); ++i) {
      pair_key.clear();
      pair_key.reserve(syms[i].size() + 1u + syms[i + 1u].size());
      pair_key.append(syms[i]);
      pair_key.push_back(' ');
      pair_key.append(syms[i + 1u]);
      const auto it = bpe_ranks_.find(pair_key);
      if (it != bpe_ranks_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_first = syms[i];
        best_second = syms[i + 1u];
      }
    }
    if (best_rank == std::numeric_limits<std::uint32_t>::max()) break;

    std::vector<std::string> merged;
    merged.reserve(syms.size());
    std::size_t i = 0;
    while (i < syms.size()) {
      if (i + 1u < syms.size() && syms[i] == best_first && syms[i + 1u] == best_second) {
        merged.push_back(syms[i] + syms[i + 1u]);
        i += 2u;
      } else {
        merged.push_back(std::move(syms[i]));
        ++i;
      }
    }
    syms.swap(merged);
  }

  for (const std::string& sym : syms) {
    const auto it = token_to_id_.find(sym);
    if (it == token_to_id_.end()) {
      throw std::runtime_error("drama3 tokenizer: unmapped BPE symbol '" + sym + "'");
    }
    out.push_back(it->second);
  }
}

void Drama3BpeTokenizer::encode_plain_span(std::string_view span,
                                           std::vector<std::uint32_t>& out) const {
  std::size_t pos = 0;
  while (pos < span.size()) {
    const std::size_t len = next_qwen_pretoken_len(span, pos);
    encode_chunk_bpe(span.substr(pos, len), out);
    pos += len;
  }
}

std::vector<std::uint32_t> Drama3BpeTokenizer::encode(std::string_view text,
                                                      bool parse_special) const {
  if (!is_loaded()) {
    throw std::runtime_error("drama3 tokenizer: not initialized");
  }
  std::vector<std::uint32_t> ids;
  ids.reserve(text.size());

  std::size_t pos = 0;
  std::size_t span_start = 0;
  while (pos < text.size()) {
    if (parse_special && text[pos] == '<' && pos + 1u < text.size() && text[pos + 1u] == '|') {
      const std::size_t max_end = std::min(text.size(), pos + 64u);
      const std::size_t close = text.find("|>", pos + 2u);
      if (close != std::string_view::npos && close + 2u <= max_end) {
        const std::string_view cand = text.substr(pos, close + 2u - pos);
        if (const auto id = token_id(cand)) {
          if (pos > span_start) {
            encode_plain_span(text.substr(span_start, pos - span_start), ids);
          }
          ids.push_back(*id);
          pos = close + 2u;
          span_start = pos;
          continue;
        }
      }
    }
    ++pos;
  }
  if (span_start < text.size()) {
    encode_plain_span(text.substr(span_start), ids);
  }
  return ids;
}

Drama3Device parse_drama3_device(std::string_view value) {
  if (value == "auto") return Drama3Device::auto_select;
  if (value == "cuda") return Drama3Device::cuda;
  if (value == "cpu") return Drama3Device::cpu;
  throw std::invalid_argument("drama3: invalid --device value '" + std::string(value) +
                              "' (expected auto|cuda|cpu)");
}

const char* drama3_device_name(Drama3Device device) noexcept {
  switch (device) {
    case Drama3Device::auto_select: return "auto";
    case Drama3Device::cuda: return "cuda";
    case Drama3Device::cpu: return "cpu";
  }
  return "auto";
}

struct Drama3Engine::CachedSmallWeights {
  CachedSmallWeightsData data;
};

Drama3Engine::Drama3Engine() = default;

Drama3Engine::Drama3Engine(const std::filesystem::path& main_gguf,
                           const std::filesystem::path& mmproj_gguf,
                           const Drama3EngineOptions& engine_opts) {
  load(main_gguf, mmproj_gguf, engine_opts);
}

Drama3Engine::~Drama3Engine() = default;

Drama3CheckpointAudit Drama3Engine::inspect_checkpoints(
    const std::filesystem::path& main_gguf,
    const std::filesystem::path& mmproj_gguf) {
  return inspect_drama3_checkpoints(main_gguf, mmproj_gguf);
}

void Drama3Engine::load(const std::filesystem::path& main_gguf,
                        const std::filesystem::path& mmproj_gguf,
                        const Drama3EngineOptions& engine_opts) {
  loaded_ = false;
  cuda_backend_.reset();
  cpu_backend_.reset();
  cpu_backend_threads_ = 0;
  small_weights_.reset();

  if (engine_opts.threads < 0) {
    throw std::invalid_argument("drama3 e2e: threads must be >= 0");
  }
  if (engine_opts.device == Drama3Device::cuda &&
      (!drama3_cuda_compiled() || !drama3_cuda_available())) {
    throw std::runtime_error(
        "drama3 e2e: --device cuda requested, but CUDA backend is unavailable on this host");
  }

  Drama3WeightStore main_s = Drama3WeightStore::open(main_gguf);
  Drama3WeightStore mmproj_s = Drama3WeightStore::open(mmproj_gguf);

  Drama3MainSchema main_sch = parse_and_validate_main_gguf(main_s);
  Drama3MmprojSchema mmproj_sch = parse_and_validate_mmproj_gguf(mmproj_s);
  validate_checkpoint_pair(main_sch, mmproj_sch);

  auto vocab_opt = main_s.metadata_string_array("tokenizer.ggml.tokens");
  auto merges_opt = main_s.metadata_string_array("tokenizer.ggml.merges");
  if (!vocab_opt || vocab_opt->size() != static_cast<std::size_t>(main_sch.config.vocab_size)) {
    throw std::runtime_error("drama3 e2e: missing or mismatched tokenizer.ggml.tokens metadata");
  }
  if (!merges_opt) {
    throw std::runtime_error("drama3 e2e: missing required tokenizer.ggml.merges metadata");
  }

  Drama3BpeTokenizer tok;
  tok.init(std::move(*vocab_opt), *merges_opt);
  const std::uint32_t sem_offset =
      resolve_semantic_token_offset(main_s, mmproj_s, tok, main_sch, mmproj_sch);

  Drama3CheckpointAudit aud;
  aud.main_path = main_gguf.string();
  aud.main_file_size_bytes = main_s.file_size_bytes();
  aud.main_gguf_version = main_s.version();
  aud.main_kv_count = main_s.kv_count();
  aud.main_tensor_count = main_s.tensor_count();
  aud.main_config = main_sch.config;
  aud.main_ssm_blocks = main_sch.ssm_block_count;
  aud.main_full_attn_blocks = main_sch.full_attn_block_count;
  aud.main_dtype_counts = main_sch.dtype_counts;

  aud.mmproj_path = mmproj_gguf.string();
  aud.mmproj_file_size_bytes = mmproj_s.file_size_bytes();
  aud.mmproj_gguf_version = mmproj_s.version();
  aud.mmproj_kv_count = mmproj_s.kv_count();
  aud.mmproj_tensor_count = mmproj_s.tensor_count();
  aud.mmproj_config = mmproj_sch.config;
  aud.mmproj_dtype_counts = mmproj_sch.dtype_counts;
  aud.license_policy = k_drama3_license_policy;
  aud.valid = true;

  engine_opts_ = engine_opts;
  main_path_ = main_gguf;
  mmproj_path_ = mmproj_gguf;
  main_store_ = std::move(main_s);
  mmproj_store_ = std::move(mmproj_s);
  main_schema_ = parse_and_validate_main_gguf(main_store_);
  mmproj_schema_ = parse_and_validate_mmproj_gguf(mmproj_store_);
  audit_ = std::move(aud);
  tokenizer_ = std::move(tok);
  semantic_token_offset_ = sem_offset;

  auto cached = std::make_unique<CachedSmallWeights>();
  cached->data.init(main_schema_, mmproj_schema_);
  small_weights_ = std::move(cached);

  const bool want_cuda =
      (engine_opts_.device == Drama3Device::cuda) ||
      (engine_opts_.device == Drama3Device::auto_select && drama3_cuda_compiled() &&
       drama3_cuda_available());
  if (want_cuda) {
    Drama3CudaConfig cuda_cfg;
    cuda_cfg.expert_cache_budget_bytes = engine_opts_.expert_cache_budget_bytes;
    cuda_cfg.max_expert_slots_override = engine_opts_.max_expert_slots_override;
    cuda_backend_ = create_drama3_cuda_backend(main_schema_, mmproj_schema_, cuda_cfg);
  } else {
    const int threads = Drama3ThreadPool::resolve_thread_count(engine_opts_.threads);
    cpu_backend_ = std::make_unique<Drama3CpuBackend>(main_schema_, mmproj_schema_, threads);
    cpu_backend_threads_ = threads;
  }

  loaded_ = true;
}

std::string Drama3Engine::active_backend_name() const noexcept {
  if (cuda_backend_) return cuda_backend_->name();
  if (cpu_backend_) return cpu_backend_->name();
  return "cpu";
}

Drama3BackendStats Drama3Engine::backend_stats() const noexcept {
  if (cuda_backend_) return cuda_backend_->stats();
  if (cpu_backend_) return cpu_backend_->stats();
  return {};
}

Drama3Backend& Drama3Engine::resolve_backend(Drama3Device requested_device,
                                             int requested_threads) const {
  if (requested_threads < 0) {
    throw std::invalid_argument("drama3 e2e: threads must be >= 0");
  }
  const Drama3Device effective_dev =
      (requested_device == Drama3Device::auto_select)
          ? (cuda_backend_ ? Drama3Device::cuda : Drama3Device::cpu)
          : requested_device;

  if (effective_dev == Drama3Device::cuda) {
    if (!cuda_backend_) {
      if (!drama3_cuda_compiled() || !drama3_cuda_available()) {
        throw std::runtime_error(
            "drama3 e2e: --device cuda requested, but CUDA backend is unavailable on this host");
      }
      Drama3CudaConfig cuda_cfg;
      cuda_cfg.expert_cache_budget_bytes = engine_opts_.expert_cache_budget_bytes;
      cuda_cfg.max_expert_slots_override = engine_opts_.max_expert_slots_override;
      cuda_backend_ = create_drama3_cuda_backend(main_schema_, mmproj_schema_, cuda_cfg);
    }
    return *cuda_backend_;
  }

  const int req_t = (requested_threads > 0) ? requested_threads : engine_opts_.threads;
  const int resolved_t = Drama3ThreadPool::resolve_thread_count(req_t);
  if (!cpu_backend_ || cpu_backend_threads_ != resolved_t) {
    cpu_backend_ = std::make_unique<Drama3CpuBackend>(main_schema_, mmproj_schema_, resolved_t);
    cpu_backend_threads_ = resolved_t;
  }
  return *cpu_backend_;
}

const Drama3CheckpointAudit& Drama3Engine::audit() const {
  if (!loaded_) {
    throw std::runtime_error("drama3 e2e: engine not loaded");
  }
  return audit_;
}

const Drama3BpeTokenizer& Drama3Engine::tokenizer() const {
  if (!loaded_) {
    throw std::runtime_error("drama3 e2e: engine not loaded");
  }
  return tokenizer_;
}

std::vector<std::uint32_t> Drama3Engine::tokenize_prompt(std::string_view prompt_text) const {
  if (!loaded_) {
    throw std::runtime_error("drama3 e2e: engine not loaded");
  }
  const std::vector<std::string> segments = tokenizer_.build_text_only_prompt_segments(prompt_text);
  std::vector<std::uint32_t> ids;
  for (const std::string& seg : segments) {
    const std::vector<std::uint32_t> seg_ids = tokenizer_.encode(seg, true);
    ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
  }
  if (ids.empty()) {
    throw std::runtime_error("drama3 e2e: prompt encoded to zero tokens");
  }
  return ids;
}

std::vector<float> Drama3Engine::decode_codes_to_pcm(const std::int32_t* codes_qt,
                                                     int frames) const {
  if (!loaded_) {
    throw std::runtime_error("drama3 e2e: engine not loaded");
  }
  Drama3Backend& backend = resolve_backend(Drama3Device::auto_select, 0);
  return decode_codes_to_pcm_impl(codes_qt, frames, backend);
}

std::vector<float> Drama3Engine::decode_codes_to_pcm_impl(const std::int32_t* codes_qt, int frames,
                                                          Drama3Backend& backend) const {
  if (frames <= 0) return {};
  const auto& mm = mmproj_schema_;
  const auto& cfg = mm.config;
  const int D = cfg.wav_latent_dim;
  const int num_rest = cfg.wav_num_rest_codebooks;

  // ---- Stage 1: RVQ Quantizer Lookup (a.gen.wav.quant.*) ----
  std::vector<float> x_tc(std::size_t(frames) * std::size_t(D), 0.0f);
  std::vector<float> row_tmp(static_cast<std::size_t>(D));
  const std::size_t first_row_bytes = compute_tensor_bytes(mm.wav_first_codebook->type, {D});

  for (int t = 0; t < frames; ++t) {
    float* dst = x_tc.data() + std::size_t(t) * std::size_t(D);
    const int c0 = codes_qt[t];
    if (c0 < 0 || c0 >= cfg.wav_first_codebook_size) {
      throw std::out_of_range("drama3 e2e: semantic code out of quant.first codebook bounds");
    }
    dequant_to_fp32(mm.wav_first_codebook->type,
                    mm.wav_first_codebook->data + std::size_t(c0) * first_row_bytes,
                    static_cast<std::size_t>(D), dst);
    for (int r = 0; r < num_rest; ++r) {
      const int cr = codes_qt[std::size_t(r + 1) * std::size_t(frames) + std::size_t(t)];
      if (cr < 0 || cr >= cfg.wav_rest_codebook_size) {
        throw std::out_of_range("drama3 e2e: residual code out of quant.rest codebook bounds");
      }
      read_slice_2d_row(*mm.wav_rest_codebook, r, cr, row_tmp.data(), D);
      for (int d = 0; d < D; ++d) dst[d] += row_tmp[static_cast<std::size_t>(d)];
    }
  }

  // ---- Stage 2: Pre-DAC Transformer (a.gen.wav.tfm.*) ----
  const int head_dim = cfg.wav_tfm_head_dim;
  std::vector<float> normed_tc(std::size_t(frames) * std::size_t(D));
  std::vector<float> proj_tmp(static_cast<std::size_t>(D));
  std::vector<float> scores(static_cast<std::size_t>(frames));

  for (const auto& tb : mm.wav_tfm_blocks) {
    const std::vector<float> ln1_w = read_vec_f32(*tb.ln1);
    const std::vector<float> ls1_w = read_vec_f32(*tb.ls1);
    for (int t = 0; t < frames; ++t) {
      rms_norm_vec(x_tc.data() + std::size_t(t) * std::size_t(D), ln1_w.data(),
                   normed_tc.data() + std::size_t(t) * std::size_t(D), D,
                   cfg.wav_tfm_rms_norm_eps);
    }

    const int q_heads = tb.q_dim / head_dim;
    const int kv_heads = tb.kv_dim / head_dim;
    std::vector<float> q_all(std::size_t(frames) * std::size_t(tb.q_dim));
    std::vector<float> k_all(std::size_t(frames) * std::size_t(tb.kv_dim));
    std::vector<float> v_all(std::size_t(frames) * std::size_t(tb.kv_dim));
    for (int t = 0; t < frames; ++t) {
      const float* xt = normed_tc.data() + std::size_t(t) * std::size_t(D);
      float* qt = q_all.data() + std::size_t(t) * std::size_t(tb.q_dim);
      float* kt = k_all.data() + std::size_t(t) * std::size_t(tb.kv_dim);
      float* vt = v_all.data() + std::size_t(t) * std::size_t(tb.kv_dim);
      backend.matvec_desc(*tb.attn_q, xt, qt);
      backend.matvec_desc(*tb.attn_k, xt, kt);
      backend.matvec_desc(*tb.attn_v, xt, vt);
      apply_rope_partial(qt, q_heads, head_dim, head_dim, t, cfg.rope_freq_base);
      apply_rope_partial(kt, kv_heads, head_dim, head_dim, t, cfg.rope_freq_base);
    }

    const int group = q_heads / kv_heads;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> ctx_t(static_cast<std::size_t>(tb.q_dim));
    for (int t = 0; t < frames; ++t) {
      const int s_begin = (cfg.wav_tfm_swa > 0) ? std::max(0, t - cfg.wav_tfm_swa + 1) : 0;
      std::fill(ctx_t.begin(), ctx_t.end(), 0.0f);
      for (int qh = 0; qh < q_heads; ++qh) {
        const int kvh = qh / group;
        const float* qh_ptr =
            q_all.data() + std::size_t(t) * std::size_t(tb.q_dim) + std::size_t(qh) * std::size_t(head_dim);
        float max_s = -std::numeric_limits<float>::infinity();
        for (int s = s_begin; s <= t; ++s) {
          const float* kh_ptr =
              k_all.data() + std::size_t(s) * std::size_t(tb.kv_dim) + std::size_t(kvh) * std::size_t(head_dim);
          float dot = 0.0f;
          for (int d = 0; d < head_dim; ++d) dot += qh_ptr[d] * kh_ptr[d];
          scores[static_cast<std::size_t>(s)] = dot * inv_sqrt_d;
          if (scores[static_cast<std::size_t>(s)] > max_s) max_s = scores[static_cast<std::size_t>(s)];
        }
        float denom = 0.0f;
        for (int s = s_begin; s <= t; ++s) {
          const float e = std::exp(scores[static_cast<std::size_t>(s)] - max_s);
          scores[static_cast<std::size_t>(s)] = e;
          denom += e;
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float* out_h = ctx_t.data() + std::size_t(qh) * std::size_t(head_dim);
        for (int s = s_begin; s <= t; ++s) {
          const float p = scores[static_cast<std::size_t>(s)] * inv_d;
          const float* vh_ptr =
              v_all.data() + std::size_t(s) * std::size_t(tb.kv_dim) + std::size_t(kvh) * std::size_t(head_dim);
          for (int d = 0; d < head_dim; ++d) out_h[d] += p * vh_ptr[d];
        }
      }
      backend.matvec_desc(*tb.attn_out, ctx_t.data(), proj_tmp.data());
      float* dst = x_tc.data() + std::size_t(t) * std::size_t(D);
      for (int d = 0; d < D; ++d) {
        dst[d] += ls1_w[static_cast<std::size_t>(d)] * proj_tmp[static_cast<std::size_t>(d)];
      }
    }

    const std::vector<float> ln2_w = read_vec_f32(*tb.ln2);
    const std::vector<float> ls2_w = read_vec_f32(*tb.ls2);
    std::vector<float> fg(static_cast<std::size_t>(tb.ffn_dim));
    std::vector<float> fu(static_cast<std::size_t>(tb.ffn_dim));
    std::vector<float> fa(static_cast<std::size_t>(tb.ffn_dim));
    for (int t = 0; t < frames; ++t) {
      float* dst = x_tc.data() + std::size_t(t) * std::size_t(D);
      rms_norm_vec(dst, ln2_w.data(), normed_tc.data(), D, cfg.wav_tfm_rms_norm_eps);
      backend.matvec_desc(*tb.ffn_gate, normed_tc.data(), fg.data());
      backend.matvec_desc(*tb.ffn_up, normed_tc.data(), fu.data());
      for (int i = 0; i < tb.ffn_dim; ++i) {
        fa[static_cast<std::size_t>(i)] =
            silu_f32(fg[static_cast<std::size_t>(i)]) * fu[static_cast<std::size_t>(i)];
      }
      backend.matvec_desc(*tb.ffn_down, fa.data(), proj_tmp.data());
      for (int d = 0; d < D; ++d) {
        dst[d] += ls2_w[static_cast<std::size_t>(d)] * proj_tmp[static_cast<std::size_t>(d)];
      }
    }
  }

  const std::vector<float> tfm_out_norm = read_vec_f32(*mm.wav_tfm_output_norm);
  for (int t = 0; t < frames; ++t) {
    float* dst = x_tc.data() + std::size_t(t) * std::size_t(D);
    rms_norm_vec(dst, tfm_out_norm.data(), dst, D, cfg.wav_tfm_rms_norm_eps);
  }

  std::vector<float> cur_ct(std::size_t(D) * std::size_t(frames));
  for (int t = 0; t < frames; ++t) {
    for (int c = 0; c < D; ++c) {
      cur_ct[std::size_t(c) * std::size_t(frames) + std::size_t(t)] =
          x_tc[std::size_t(t) * std::size_t(D) + std::size_t(c)];
    }
  }

  // ---- Stages 3 & 4: ConvNeXt Upsampler + 4-Stage SnakeBeta / ConvT Fish DAC ----
  std::vector<float> pcm;
  backend.decode_vocoder_latents(cur_ct.data(), frames, pcm);
  return pcm;
}

Drama3SynthResult Drama3Engine::synthesize_wav(std::string_view prompt_text,
                                               const std::filesystem::path& out_wav_path,
                                               const Drama3SynthOptions& options) const {
  if (!loaded_) {
    throw std::runtime_error("drama3 e2e: engine not loaded");
  }
  if (prompt_text.empty()) {
    throw std::invalid_argument("drama3 e2e: prompt_text must not be empty");
  }
  if (out_wav_path.empty()) {
    throw std::invalid_argument("drama3 e2e: out_wav_path must not be empty");
  }
  reject_output_overwriting_inputs(out_wav_path, {main_path_, mmproj_path_});
  if (!options.dump_diagnostics_path.empty()) {
    reject_output_overwriting_inputs(options.dump_diagnostics_path,
                                     {main_path_, mmproj_path_, out_wav_path});
  }

  if (options.max_frames <= 0 || options.min_frames < 0 || options.min_frames > options.max_frames) {
    throw std::invalid_argument("drama3 e2e: invalid max_frames / min_frames bounds");
  }
  if (!std::isfinite(options.temperature) || options.temperature < 0.0f ||
      !std::isfinite(options.top_p) || options.top_p <= 0.0f || options.top_p > 1.0f ||
      !std::isfinite(options.repetition_penalty) || options.repetition_penalty <= 0.0f) {
    throw std::invalid_argument("drama3 e2e: invalid sampling options");
  }

  if (options.threads < 0) {
    throw std::invalid_argument("drama3 e2e: threads must be >= 0");
  }

  using Clock = std::chrono::steady_clock;
  const auto elapsed_ms = [](Clock::time_point a, Clock::time_point b) -> double {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };

  Drama3Backend& backend = resolve_backend(options.device, options.threads);
  backend.reset_stats();
  const auto t_total_start = Clock::now();

  const std::vector<std::uint32_t> prompt_ids = tokenize_prompt(prompt_text);
  const int prompt_len = static_cast<int>(prompt_ids.size());
  const int H = main_schema_.config.embedding_length;
  const int num_cb = mmproj_schema_.config.num_codebooks;
  const int sem_band = mmproj_schema_.config.wav_first_codebook_size;
  const int max_seq_len = prompt_len + options.max_frames;

  MainBackboneState state;
  state.init(main_schema_, max_seq_len);
  CodeTowerState tower_state;
  tower_state.init(mmproj_schema_, max_seq_len);

  std::vector<float> cur_input(static_cast<std::size_t>(H), 0.0f);
  std::vector<float> zero_emb(static_cast<std::size_t>(H), 0.0f);
  std::vector<float> h_slow(static_cast<std::size_t>(H), 0.0f);

  // 1. Prefill prompt through qwen35moe backbone and maintain code-tower KV cache across prompt positions
  //    (zero code-embedding input on text rows per Fish Omni / Drama 3 tower reference).
  const auto t_prefill_start = Clock::now();
  for (int i = 0; i < prompt_len; ++i) {
    main_store_.read_tensor_row_fp32("token_embd.weight",
                                     static_cast<std::int64_t>(prompt_ids[static_cast<std::size_t>(i)]),
                                     cur_input.data(), static_cast<std::size_t>(H));
    run_main_backbone_step(main_schema_, small_weights_->data, backend, cur_input.data(), i, state,
                           h_slow);
    if (i + 1 < prompt_len) {
      prefill_code_tower_position(mmproj_schema_, small_weights_->data, backend, h_slow.data(),
                                  zero_emb.data(), i, tower_state);
    }
  }
  const auto t_prefill_end = Clock::now();

  // 2. Autoregressively generate acoustic frames: sample semantic+EOS from output.weight,
  //    predict residuals via persistent 4+9 code tower, and feed back
  //    (a.gen.code.out_embd[c0] + a.gen.code.embd[1][c1]) / sqrt(2).
  SamplingParams sp;
  sp.seed = options.seed;
  sp.temperature = options.temperature;
  sp.top_p = options.top_p;
  sp.top_k = options.top_k;
  sp.repetition_penalty = options.repetition_penalty;
  sp.repetition_window = options.repetition_window;

  SamplingParams ras_sp = sp;
  ras_sp.top_k = 30;
  ras_sp.top_p = 0.95f;
  ras_sp.repetition_penalty = 1.0f;

  SamplingParams res_sp = sp;
  res_sp.repetition_penalty = 1.0f;
  if (res_sp.temperature > 0.0f && res_sp.top_k <= 0) {
    res_sp.top_k = 30;
  }

  SamplerWorkspace ws;
  ws.reserve(std::max(mmproj_schema_.config.code_vocab_size, sem_band + 1));

  std::vector<float> sem_eos_logits(static_cast<std::size_t>(sem_band + 1));
  std::vector<std::uint32_t> sem_history;
  sem_history.reserve(static_cast<std::size_t>(options.max_frames));
  std::vector<std::vector<std::int32_t>> frames_codes;
  frames_codes.reserve(static_cast<std::size_t>(options.max_frames));
  std::vector<float> res_emb_tmp(static_cast<std::size_t>(H));
  const std::uint32_t eos_local_idx = static_cast<std::uint32_t>(sem_band);
  constexpr float k_inv_sqrt2 = 0.7071067811865475244f;
  bool stopped_by_eos = false;

  const bool record_diag = !options.dump_diagnostics_path.empty();
  struct TopLogitEntry {
    int local_idx = 0;
    std::uint32_t token_id = 0;
    int semantic_code = -1;
    float logit = 0.0f;
  };
  struct FrameDiag {
    int frame = 0;
    int seq_pos = 0;
    std::uint32_t semantic_code = 0;
    std::uint32_t token_id = 0;
    float eos_logit = 0.0f;
    float picked_logit = 0.0f;
    bool ras_triggered = false;
    std::vector<std::int32_t> codes;
  };
  std::vector<TopLogitEntry> first_step_top10;
  float first_step_eos_logit = 0.0f;
  float eos_stop_logit = 0.0f;
  std::vector<FrameDiag> frame_diags;
  if (record_diag) {
    frame_diags.reserve(static_cast<std::size_t>(options.max_frames));
  }

  const auto t_decode_start = Clock::now();
  for (int t = 0; t < options.max_frames; ++t) {
    const int seq_pos = prompt_len - 1 + t;
    backend.matvec_desc_row_range(*main_schema_.output, static_cast<int>(semantic_token_offset_),
                                  sem_band, h_slow.data(), sem_eos_logits.data());
    backend.matvec_desc_row_range(*main_schema_.output,
                                  static_cast<int>(main_schema_.config.eos_token_id), 1,
                                  h_slow.data(), &sem_eos_logits[static_cast<std::size_t>(sem_band)]);

    const float cur_eos_logit = sem_eos_logits[static_cast<std::size_t>(sem_band)];
    if (record_diag && t == 0) {
      first_step_eos_logit = cur_eos_logit;
      std::vector<int> order(static_cast<std::size_t>(sem_band + 1));
      for (int i = 0; i <= sem_band; ++i) order[static_cast<std::size_t>(i)] = i;
      auto local_to_token_id = [&](int idx) -> std::uint32_t {
        return (idx == sem_band)
                   ? main_schema_.config.eos_token_id
                   : (semantic_token_offset_ + static_cast<std::uint32_t>(idx));
      };
      const int k_top = std::min(10, sem_band + 1);
      std::partial_sort(order.begin(), order.begin() + k_top, order.end(),
                        [&](int a, int b) {
                          return logit_rank_before(
                              sem_eos_logits[static_cast<std::size_t>(a)], local_to_token_id(a),
                              sem_eos_logits[static_cast<std::size_t>(b)], local_to_token_id(b));
                        });
      first_step_top10.reserve(static_cast<std::size_t>(k_top));
      for (int i = 0; i < k_top; ++i) {
        const int idx = order[static_cast<std::size_t>(i)];
        TopLogitEntry e;
        e.local_idx = idx;
        e.logit = sem_eos_logits[static_cast<std::size_t>(idx)];
        e.token_id = local_to_token_id(idx);
        e.semantic_code = (idx == sem_band) ? -1 : idx;
        first_step_top10.push_back(e);
      }
    }

    // Reference Drama 3 never samples semantic code 0 (<|semantic:0|>); also suppress EOS below min_frames.
    std::array<std::uint32_t, 2> suppress_buf{};
    std::size_t suppress_cnt = 0;
    if (sem_band > 1) {
      suppress_buf[suppress_cnt++] = 0u;
    }
    if (t < options.min_frames) {
      suppress_buf[suppress_cnt++] = eos_local_idx;
    }
    const MainSampleResult main_pick = sample_main_token(
        sem_eos_logits.data(), sem_band + 1, eos_local_idx, sp, ras_sp, options.ras_enabled,
        sem_history.data(), sem_history.size(), static_cast<std::uint64_t>(t), &ws,
        suppress_buf.data(), suppress_cnt);
    const std::uint32_t picked = main_pick.token;
    const bool ras_triggered = main_pick.ras_triggered;

    if (picked == eos_local_idx) {
      stopped_by_eos = true;
      eos_stop_logit = cur_eos_logit;
      break;
    }

    const std::uint32_t c0 = picked;
    sem_history.push_back(c0);

    std::vector<std::int32_t> row_codes;
    const std::vector<std::int32_t>* prev_codes = frames_codes.empty() ? nullptr : &frames_codes.back();
    predict_residual_codebooks(mmproj_schema_, small_weights_->data, backend, h_slow.data(), c0,
                               seq_pos, t, prev_codes, res_sp, ws, tower_state, row_codes);
    if (record_diag) {
      FrameDiag fd;
      fd.frame = t;
      fd.seq_pos = seq_pos;
      fd.semantic_code = c0;
      fd.token_id = semantic_token_offset_ + c0;
      fd.eos_logit = cur_eos_logit;
      fd.picked_logit = sem_eos_logits[static_cast<std::size_t>(c0)];
      fd.ras_triggered = ras_triggered;
      fd.codes = row_codes;
      frame_diags.push_back(std::move(fd));
    }
    frames_codes.push_back(std::move(row_codes));

    if (t + 1 < options.max_frames) {
      const auto& last_codes = frames_codes.back();
      // Next backbone input: (a.gen.code.out_embd[c0] + a.gen.code.embd[1][c1]) / sqrt(2)
      // matching llama.cpp tools/mtmd/models/drama3-gen.cpp:200-206.
      read_2d_row(*mmproj_schema_.code_out_embd, static_cast<int>(c0), cur_input.data(), H);
      read_slice_2d_row(*mmproj_schema_.code_embd, 1, last_codes[1], res_emb_tmp.data(), H);
      for (int i = 0; i < H; ++i) {
        cur_input[static_cast<std::size_t>(i)] =
            (cur_input[static_cast<std::size_t>(i)] + res_emb_tmp[static_cast<std::size_t>(i)]) *
            k_inv_sqrt2;
      }
      run_main_backbone_step(main_schema_, small_weights_->data, backend, cur_input.data(),
                             seq_pos + 1, state, h_slow);
    }
  }
  const auto t_decode_end = Clock::now();

  const auto t_dac_start = Clock::now();
  const int T = static_cast<int>(frames_codes.size());
  std::vector<float> pcm;
  if (T > 0) {
    std::vector<std::int32_t> codes_qt(std::size_t(num_cb) * std::size_t(T));
    for (int t = 0; t < T; ++t) {
      for (int cb = 0; cb < num_cb; ++cb) {
        codes_qt[std::size_t(cb) * std::size_t(T) + std::size_t(t)] =
            frames_codes[static_cast<std::size_t>(t)][static_cast<std::size_t>(cb)];
      }
    }
    pcm = decode_codes_to_pcm_impl(codes_qt.data(), T, backend);
  }
  const auto t_dac_end = Clock::now();

  double sq_sum = 0.0;
  for (float s : pcm) {
    if (!std::isfinite(s)) {
      throw std::runtime_error("drama3 e2e: vocoder produced non-finite PCM sample");
    }
    sq_sum += static_cast<double>(s) * static_cast<double>(s);
  }
  const double rms = pcm.empty() ? 0.0 : std::sqrt(sq_sum / static_cast<double>(pcm.size()));

  reject_output_overwriting_inputs(out_wav_path, {main_path_, mmproj_path_});
  const int sr = mmproj_schema_.config.sample_rate_hz;
  const int ch = mmproj_schema_.config.wav_out_channels;
  write_wav_pcm16(out_wav_path, pcm.data(), pcm.size(), sr, ch);
  const auto t_total_end = Clock::now();

  if (record_diag) {
    reject_output_overwriting_inputs(options.dump_diagnostics_path,
                                     {main_path_, mmproj_path_, out_wav_path});
    const auto& vocab_toks = tokenizer_.vocab_tokens();
    auto tok_text = [&](std::uint32_t id) -> std::string_view {
      return (id < vocab_toks.size()) ? std::string_view(vocab_toks[id]) : std::string_view{};
    };
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << std::setprecision(7);
    os << "{\n";
    os << "  \"formatted_prompt\": \""
       << json_escape_utf8(tokenizer_.format_text_only_speech_prompt(prompt_text)) << "\",\n";
    os << "  \"prompt_token_count\": " << prompt_len << ",\n";
    os << "  \"prompt_token_ids\": [";
    for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
      if (i > 0u) os << ", ";
      os << prompt_ids[i];
    }
    os << "],\n";
    os << "  \"prompt_tokens\": [";
    for (std::size_t i = 0; i < prompt_ids.size(); ++i) {
      if (i > 0u) os << ", ";
      os << "\"" << json_escape_utf8(tok_text(prompt_ids[i])) << "\"";
    }
    os << "],\n";
    os << "  \"semantic_token_offset\": " << semantic_token_offset_ << ",\n";
    os << "  \"eos_token_id\": " << main_schema_.config.eos_token_id << ",\n";
    os << "  \"first_step_eos_logit\": ";
    write_json_number(os, static_cast<double>(first_step_eos_logit));
    os << ",\n";
    os << "  \"first_step_top10\": [\n";
    for (std::size_t i = 0; i < first_step_top10.size(); ++i) {
      const auto& e = first_step_top10[i];
      os << "    {\"rank\": " << (i + 1u) << ", \"token_id\": " << e.token_id
         << ", \"semantic_code\": " << e.semantic_code << ", \"token\": \""
         << json_escape_utf8(tok_text(e.token_id)) << "\", \"logit\": ";
      write_json_number(os, static_cast<double>(e.logit));
      os << "}" << (i + 1u < first_step_top10.size() ? "," : "") << "\n";
    }
    os << "  ],\n";
    os << "  \"frames_generated\": " << T << ",\n";
    os << "  \"stopped_by_eos\": " << (stopped_by_eos ? "true" : "false") << ",\n";
    if (stopped_by_eos) {
      os << "  \"eos_stop_logit\": ";
      write_json_number(os, static_cast<double>(eos_stop_logit));
      os << ",\n";
    }
    os << "  \"pcm_samples\": " << pcm.size() << ",\n";
    os << "  \"rms_level\": ";
    write_json_number(os, rms);
    os << ",\n";
    os << "  \"frames\": [\n";
    for (std::size_t i = 0; i < frame_diags.size(); ++i) {
      const auto& f = frame_diags[i];
      os << "    {\"frame\": " << f.frame << ", \"seq_pos\": " << f.seq_pos
         << ", \"semantic_code\": " << f.semantic_code << ", \"token_id\": " << f.token_id
         << ", \"eos_logit\": ";
      write_json_number(os, static_cast<double>(f.eos_logit));
      os << ", \"picked_logit\": ";
      write_json_number(os, static_cast<double>(f.picked_logit));
      os << ", \"ras_triggered\": " << (f.ras_triggered ? "true" : "false") << ", \"codes\": [";
      for (std::size_t c = 0; c < f.codes.size(); ++c) {
        if (c > 0u) os << ", ";
        os << f.codes[c];
      }
      os << "]}" << (i + 1u < frame_diags.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";

    std::ofstream diag_out(options.dump_diagnostics_path, std::ios::binary | std::ios::trunc);
    if (!diag_out) {
      throw std::runtime_error("drama3 e2e: cannot open diagnostics output path '" +
                               options.dump_diagnostics_path.string() + "'");
    }
    const std::string payload = os.str();
    diag_out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    diag_out.close();
    if (!diag_out) {
      throw std::runtime_error("drama3 e2e: failed writing diagnostics JSON to '" +
                               options.dump_diagnostics_path.string() + "'");
    }
  }

  const Drama3BackendStats bstats = backend.stats();
  const double prefill_ms = elapsed_ms(t_prefill_start, t_prefill_end);
  const double decode_ms = elapsed_ms(t_decode_start, t_decode_end);
  const double dac_ms = elapsed_ms(t_dac_start, t_dac_end);
  const double total_ms = elapsed_ms(t_total_start, t_total_end);
  const double backbone_ms = prefill_ms + decode_ms;
  const double tok_per_s =
      (backbone_ms > 0.0) ? (static_cast<double>(prompt_len + T) / (backbone_ms / 1000.0)) : 0.0;

  Drama3SynthResult result;
  result.prompt_tokens = prompt_len;
  result.frames_generated = T;
  result.stopped_by_eos = stopped_by_eos;
  result.sample_rate_hz = sr;
  result.channels = ch;
  result.pcm_samples = pcm.size();
  result.rms_level = rms;
  result.out_wav_path = out_wav_path.string();
  result.backend = bstats.backend_name;
  result.threads_used = bstats.threads_used;
  result.prefill_ms = prefill_ms;
  result.decode_ms = decode_ms;
  result.dac_ms = dac_ms;
  result.total_ms = total_ms;
  result.tok_per_s = tok_per_s;
  result.vram_used_mb = bstats.vram_used_mb();
  result.expert_cache_hit_rate = bstats.expert_cache_hit_rate();
  return result;
}

}  // namespace h3::drama3
