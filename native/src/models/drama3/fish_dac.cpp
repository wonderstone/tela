#include "models/drama3/fish_dac.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::drama3 {

namespace {

constexpr double k_pi = 3.14159265358979323846;
constexpr float k_snake_alpha_zero_eps = 1e-12f;

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("fish_dac: size overflow in ") + what);
  }
  return a * b;
}

int checked_add_int(int a, int b, const char* what) {
  if ((b > 0 && a > std::numeric_limits<int>::max() - b) ||
      (b < 0 && a < std::numeric_limits<int>::min() - b)) {
    throw std::overflow_error(std::string("fish_dac: int overflow in ") + what);
  }
  return a + b;
}

std::uint64_t splitmix64(std::uint64_t& state) {
  state += 0x9E3779B97F4A7C15ull;
  std::uint64_t z = state;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

float uniform_sym(std::uint64_t& state, float scale) {
  const double u = static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
  return static_cast<float>((2.0 * u - 1.0) * static_cast<double>(scale));
}

void fill_weight_norm(Conv1dLayer& layer, std::uint64_t& rng, float scale) {
  const std::size_t row_elems = std::size_t(layer.in_channels) * std::size_t(layer.kernel_size);
  std::vector<float> g(static_cast<std::size_t>(layer.out_channels));
  std::vector<float> v(std::size_t(layer.out_channels) * row_elems);
  for (int o = 0; o < layer.out_channels; ++o) {
    g[static_cast<std::size_t>(o)] =
        (scale == 0.0f) ? 0.0f : (0.5f * scale + 0.5f * std::fabs(uniform_sym(rng, scale)));
  }
  for (float& val : v) val = uniform_sym(rng, 1.0f);
  set_weight_norm(layer, g.data(), v.data());
  layer.bias.resize(static_cast<std::size_t>(layer.out_channels));
  for (float& b : layer.bias) b = uniform_sym(rng, scale * 0.1f);
}

void fill_weight_norm(ConvTranspose1dLayer& layer, std::uint64_t& rng, float scale) {
  const std::size_t row_elems = std::size_t(layer.out_channels) * std::size_t(layer.kernel_size);
  std::vector<float> g(static_cast<std::size_t>(layer.in_channels));
  std::vector<float> v(std::size_t(layer.in_channels) * row_elems);
  const float norm_scale = scale * std::sqrt(static_cast<float>(layer.out_channels) /
                                             static_cast<float>(layer.in_channels));
  for (int i = 0; i < layer.in_channels; ++i) {
    g[static_cast<std::size_t>(i)] =
        (scale == 0.0f) ? 0.0f : (0.5f * norm_scale + 0.5f * std::fabs(uniform_sym(rng, norm_scale)));
  }
  for (float& val : v) val = uniform_sym(rng, 1.0f);
  set_weight_norm(layer, g.data(), v.data());
  layer.bias.resize(static_cast<std::size_t>(layer.out_channels));
  for (float& b : layer.bias) b = uniform_sym(rng, scale * 0.1f);
}

Snake1dLayer make_snake(int channels, std::uint64_t& rng) {
  Snake1dLayer layer;
  layer.channels = channels;
  layer.alpha.resize(static_cast<std::size_t>(channels));
  for (int c = 0; c < channels; ++c) {
    layer.alpha[static_cast<std::size_t>(c)] = 1.0f + uniform_sym(rng, 0.4f);
  }
  return layer;
}

void validate_conv1d(const Conv1dLayer& layer, int expected_in, int expected_out, const char* name) {
  if (layer.in_channels != expected_in || layer.out_channels != expected_out) {
    throw std::invalid_argument(std::string("fish_dac: channel mismatch in ") + name);
  }
  if (layer.kernel_size <= 0 || layer.stride <= 0 || layer.dilation <= 0 ||
      layer.left_pad < 0 || layer.right_pad < 0) {
    throw std::invalid_argument(std::string("fish_dac: invalid conv1d parameters in ") + name);
  }
  const std::size_t need =
      std::size_t(layer.out_channels) * std::size_t(layer.in_channels) * std::size_t(layer.kernel_size);
  if (layer.weight.size() != need) {
    throw std::invalid_argument(std::string("fish_dac: weight size mismatch in ") + name);
  }
  if (!layer.bias.empty() && layer.bias.size() != static_cast<std::size_t>(layer.out_channels)) {
    throw std::invalid_argument(std::string("fish_dac: bias size mismatch in ") + name);
  }
}

void validate_conv_transpose1d(const ConvTranspose1dLayer& layer, int expected_in, int expected_out,
                               const char* name) {
  if (layer.in_channels != expected_in || layer.out_channels != expected_out) {
    throw std::invalid_argument(std::string("fish_dac: channel mismatch in ") + name);
  }
  if (layer.kernel_size <= 0 || layer.stride <= 0 || layer.left_pad < 0 ||
      layer.right_pad < 0 || layer.out_pad < 0) {
    throw std::invalid_argument(std::string("fish_dac: invalid conv_transpose1d parameters in ") + name);
  }
  const std::size_t need =
      std::size_t(layer.in_channels) * std::size_t(layer.out_channels) * std::size_t(layer.kernel_size);
  if (layer.weight.size() != need) {
    throw std::invalid_argument(std::string("fish_dac: weight size mismatch in ") + name);
  }
  if (!layer.bias.empty() && layer.bias.size() != static_cast<std::size_t>(layer.out_channels)) {
    throw std::invalid_argument(std::string("fish_dac: bias size mismatch in ") + name);
  }
}

void validate_snake(const Snake1dLayer& layer, int expected_channels, const char* name) {
  if (layer.channels != expected_channels ||
      layer.alpha.size() != static_cast<std::size_t>(expected_channels)) {
    throw std::invalid_argument(std::string("fish_dac: snake1d shape mismatch in ") + name);
  }
}

void append_u16_le(std::vector<std::uint8_t>& out, std::uint16_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
}

void append_u32_le(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<std::uint8_t>((v >> 24) & 0xFFu));
}

void append_tag(std::vector<std::uint8_t>& out, const char tag[4]) {
  out.insert(out.end(), tag, tag + 4);
}

void hann_crossfade_into(const float* prev_tail, const float* next_head, std::size_t overlap_samples,
                         float* dst) {
  if (overlap_samples == 0) return;
  const double inv_n = 1.0 / static_cast<double>(overlap_samples);
  for (std::size_t i = 0; i < overlap_samples; ++i) {
    const double t = (static_cast<double>(i) + 0.5) * inv_n;
    const double w_in = 0.5 * (1.0 - std::cos(k_pi * t));
    const double w_out = 1.0 - w_in;
    dst[i] = static_cast<float>(static_cast<double>(prev_tail[i]) * w_out +
                                static_cast<double>(next_head[i]) * w_in);
  }
}

}  // namespace

void FishDacConfig::apply_contract(const Drama3CodecContract& contract) {
  contract.validate();
  sample_rate_hz = contract.sample_rate_hz;
  num_codebooks = contract.num_codebooks;
  codebook_size = contract.residual_codebook_size;
  semantic_codebook_size =
      (contract.semantic_codebook_size == contract.residual_codebook_size) ? 0
                                                                           : contract.semantic_codebook_size;
}

int FishDacConfig::hop_length() const {
  if (upsample_rates.empty()) {
    throw std::invalid_argument("fish_dac: upsample_rates must not be empty");
  }
  std::int64_t prod = 1;
  for (int rate : upsample_rates) {
    if (rate <= 0) throw std::invalid_argument("fish_dac: upsample rate must be positive");
    prod *= rate;
    if (prod > std::numeric_limits<int>::max()) {
      throw std::overflow_error("fish_dac: hop_length overflow");
    }
  }
  return static_cast<int>(prod);
}

void FishDacConfig::validate() const {
  if (sample_rate_hz <= 0) throw std::invalid_argument("fish_dac: sample_rate_hz must be positive");
  if (num_codebooks <= 0) throw std::invalid_argument("fish_dac: num_codebooks must be positive");
  if (codebook_size <= 0) throw std::invalid_argument("fish_dac: codebook_size must be positive");
  if (semantic_codebook_size < 0) {
    throw std::invalid_argument("fish_dac: semantic_codebook_size must be non-negative");
  }
  if (codebook_dim <= 0) throw std::invalid_argument("fish_dac: codebook_dim must be positive");
  if (latent_dim <= 0) throw std::invalid_argument("fish_dac: latent_dim must be positive");
  if (decoder_dim <= 0) throw std::invalid_argument("fish_dac: decoder_dim must be positive");
  if (out_channels <= 0) throw std::invalid_argument("fish_dac: out_channels must be positive");
  if (upsample_rates.empty()) throw std::invalid_argument("fish_dac: upsample_rates must not be empty");
  if (residual_dilations.empty()) {
    throw std::invalid_argument("fish_dac: residual_dilations must not be empty");
  }
  for (int d : residual_dilations) {
    if (d <= 0) throw std::invalid_argument("fish_dac: residual dilation must be positive");
  }
  const int num_blocks = static_cast<int>(upsample_rates.size());
  if (num_blocks >= 30 || (decoder_dim % (1 << num_blocks)) != 0) {
    throw std::invalid_argument("fish_dac: decoder_dim must be divisible by 2^num_blocks");
  }
  (void)hop_length();
}

void FishDacWeights::validate() const {
  config.validate();
  if (static_cast<int>(codebooks.size()) != config.num_codebooks) {
    throw std::invalid_argument("fish_dac: codebook count mismatch");
  }
  for (int q = 0; q < config.num_codebooks; ++q) {
    const auto& cb = codebooks[static_cast<std::size_t>(q)];
    const int expected_cb_size = config.codebook_size_for(q);
    if (cb.codebook_size != expected_cb_size || cb.codebook_dim != config.codebook_dim ||
        cb.latent_dim != config.latent_dim) {
      throw std::invalid_argument("fish_dac: codebook dimensions mismatch at index " + std::to_string(q));
    }
    if (cb.embeddings.size() != std::size_t(cb.codebook_size) * std::size_t(cb.codebook_dim)) {
      throw std::invalid_argument("fish_dac: embedding buffer size mismatch");
    }
    if (!cb.out_proj_weight.empty()) {
      if (cb.out_proj_weight.size() != std::size_t(cb.latent_dim) * std::size_t(cb.codebook_dim)) {
        throw std::invalid_argument("fish_dac: out_proj_weight size mismatch");
      }
    } else if (cb.codebook_dim != cb.latent_dim) {
      throw std::invalid_argument("fish_dac: out_proj_weight required when codebook_dim != latent_dim");
    }
    if (!cb.out_proj_bias.empty() &&
        cb.out_proj_bias.size() != static_cast<std::size_t>(cb.latent_dim)) {
      throw std::invalid_argument("fish_dac: out_proj_bias size mismatch");
    }
  }

  validate_conv1d(in_conv, config.latent_dim, config.decoder_dim, "in_conv");
  if (blocks.size() != config.upsample_rates.size()) {
    throw std::invalid_argument("fish_dac: decoder block count mismatch");
  }
  int cur_dim = config.decoder_dim;
  for (std::size_t b = 0; b < blocks.size(); ++b) {
    const int next_dim = cur_dim / 2;
    const auto& blk = blocks[b];
    validate_snake(blk.snake, cur_dim, "block.snake");
    validate_conv_transpose1d(blk.up_conv, cur_dim, next_dim, "block.up_conv");
    if (blk.up_conv.stride != config.upsample_rates[b]) {
      throw std::invalid_argument("fish_dac: up_conv stride mismatch with upsample_rates");
    }
    if (blk.res_units.size() != config.residual_dilations.size()) {
      throw std::invalid_argument("fish_dac: residual unit count mismatch");
    }
    for (std::size_t r = 0; r < blk.res_units.size(); ++r) {
      const auto& ru = blk.res_units[r];
      validate_snake(ru.snake1, next_dim, "res_unit.snake1");
      validate_conv1d(ru.conv1, next_dim, next_dim, "res_unit.conv1");
      validate_snake(ru.snake2, next_dim, "res_unit.snake2");
      validate_conv1d(ru.conv2, next_dim, next_dim, "res_unit.conv2");
    }
    cur_dim = next_dim;
  }
  validate_snake(final_snake, cur_dim, "final_snake");
  validate_conv1d(final_conv, cur_dim, config.out_channels, "final_conv");
}

void ChunkDecodeConfig::validate() const {
  if (chunk_frames <= 0) throw std::invalid_argument("fish_dac: chunk_frames must be positive");
  if (overlap_frames < 0) throw std::invalid_argument("fish_dac: overlap_frames must be non-negative");
  if (overlap_frames > chunk_frames / 2) {
    throw std::invalid_argument("fish_dac: chunk_frames must be >= 2 * overlap_frames");
  }
}

std::vector<float> fold_weight_norm(const float* weight_g, const float* weight_v, int d0, int d1, int d2) {
  if (!weight_g || !weight_v) throw std::invalid_argument("fish_dac: null pointer in fold_weight_norm");
  if (d0 <= 0 || d1 <= 0 || d2 <= 0) {
    throw std::invalid_argument("fish_dac: non-positive dims in fold_weight_norm");
  }
  const std::size_t row_elems = std::size_t(d1) * std::size_t(d2);
  std::vector<float> out(std::size_t(d0) * row_elems);
  for (int o = 0; o < d0; ++o) {
    const std::size_t off = std::size_t(o) * row_elems;
    double norm2 = 0.0;
    for (std::size_t j = 0; j < row_elems; ++j) {
      const double vj = static_cast<double>(weight_v[off + j]);
      norm2 += vj * vj;
    }
    const double norm = std::sqrt(norm2);
    const double scale = (norm > 0.0) ? (static_cast<double>(weight_g[o]) / norm) : 0.0;
    for (std::size_t j = 0; j < row_elems; ++j) {
      out[off + j] = static_cast<float>(static_cast<double>(weight_v[off + j]) * scale);
    }
  }
  return out;
}

void set_weight_norm(Conv1dLayer& layer, const float* weight_g, const float* weight_v) {
  layer.weight = fold_weight_norm(weight_g, weight_v, layer.out_channels, layer.in_channels,
                                  layer.kernel_size);
}

void set_weight_norm(ConvTranspose1dLayer& layer, const float* weight_g, const float* weight_v) {
  layer.weight = fold_weight_norm(weight_g, weight_v, layer.in_channels, layer.out_channels,
                                  layer.kernel_size);
}

int conv1d_out_frames(int in_frames, const Conv1dLayer& layer) {
  if (in_frames <= 0 || layer.stride <= 0 || layer.kernel_size <= 0 || layer.dilation <= 0 ||
      layer.left_pad < 0 || layer.right_pad < 0) {
    return 0;
  }
  const std::int64_t padded = static_cast<std::int64_t>(in_frames) +
                              static_cast<std::int64_t>(layer.left_pad) +
                              static_cast<std::int64_t>(layer.right_pad);
  const std::int64_t eff_k = static_cast<std::int64_t>(layer.dilation) *
                             static_cast<std::int64_t>(layer.kernel_size - 1);
  const std::int64_t num = padded - eff_k - 1;
  if (num < 0) return 0;
  const std::int64_t out = num / static_cast<std::int64_t>(layer.stride) + 1;
  if (out > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("fish_dac: conv1d output frames overflow");
  }
  return static_cast<int>(out);
}

int conv_transpose1d_out_frames(int in_frames, const ConvTranspose1dLayer& layer) {
  if (in_frames <= 0 || layer.stride <= 0 || layer.kernel_size <= 0 ||
      layer.left_pad < 0 || layer.right_pad < 0 || layer.out_pad < 0) {
    return 0;
  }
  const std::int64_t out =
      static_cast<std::int64_t>(in_frames - 1) * static_cast<std::int64_t>(layer.stride) -
      static_cast<std::int64_t>(layer.left_pad) -
      static_cast<std::int64_t>(layer.right_pad) +
      static_cast<std::int64_t>(layer.kernel_size) +
      static_cast<std::int64_t>(layer.out_pad);
  if (out <= 0) return 0;
  if (out > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
    throw std::overflow_error("fish_dac: conv_transpose1d output frames overflow");
  }
  return static_cast<int>(out);
}

void rvq_lookup_sum_cpu(const std::vector<RvqCodebook>& codebooks, const std::int32_t* codes_qt,
                        int num_codebooks, int frames, float* out_ct) {
  if (!codes_qt || !out_ct) throw std::invalid_argument("fish_dac: null pointer in rvq_lookup_sum_cpu");
  if (num_codebooks <= 0 || frames <= 0 || static_cast<int>(codebooks.size()) != num_codebooks) {
    throw std::invalid_argument("fish_dac: invalid dims in rvq_lookup_sum_cpu");
  }
  const int latent_dim = codebooks[0].latent_dim;
  std::fill_n(out_ct, std::size_t(latent_dim) * std::size_t(frames), 0.0f);

  for (int q = 0; q < num_codebooks; ++q) {
    const auto& cb = codebooks[static_cast<std::size_t>(q)];
    if (cb.latent_dim != latent_dim) {
      throw std::invalid_argument("fish_dac: inconsistent codebook latent_dim");
    }
    const bool has_proj = !cb.out_proj_weight.empty();
    const bool has_bias = !cb.out_proj_bias.empty();
    const std::int32_t* q_codes = codes_qt + std::size_t(q) * std::size_t(frames);

    for (int t = 0; t < frames; ++t) {
      const std::int32_t code = q_codes[t];
      if (code < 0 || code >= cb.codebook_size) {
        throw std::out_of_range("fish_dac: RVQ code out of range at codebook " + std::to_string(q));
      }
      const float* emb = cb.embeddings.data() + std::size_t(code) * std::size_t(cb.codebook_dim);
      if (!has_proj) {
        for (int d = 0; d < latent_dim; ++d) {
          out_ct[std::size_t(d) * std::size_t(frames) + t] += emb[d] + (has_bias ? cb.out_proj_bias[d] : 0.0f);
        }
      } else {
        for (int d = 0; d < latent_dim; ++d) {
          const float* w_row = cb.out_proj_weight.data() + std::size_t(d) * std::size_t(cb.codebook_dim);
          double acc = has_bias ? static_cast<double>(cb.out_proj_bias[d]) : 0.0;
          for (int k = 0; k < cb.codebook_dim; ++k) {
            acc += static_cast<double>(w_row[k]) * static_cast<double>(emb[k]);
          }
          out_ct[std::size_t(d) * std::size_t(frames) + t] += static_cast<float>(acc);
        }
      }
    }
  }
}

void snake1d_inplace_cpu(float* x_ct, const Snake1dLayer& layer, int frames) {
  if (!x_ct) throw std::invalid_argument("fish_dac: null pointer in snake1d_inplace_cpu");
  if (frames <= 0 || layer.channels <= 0 ||
      layer.alpha.size() != static_cast<std::size_t>(layer.channels)) {
    throw std::invalid_argument("fish_dac: invalid dims in snake1d_inplace_cpu");
  }
  for (int c = 0; c < layer.channels; ++c) {
    const float alpha = layer.alpha[static_cast<std::size_t>(c)];
    float* row = x_ct + std::size_t(c) * std::size_t(frames);
    if (std::fabs(alpha) < k_snake_alpha_zero_eps) continue;
    const float inv_alpha = 1.0f / alpha;
    for (int t = 0; t < frames; ++t) {
      const float x = row[t];
      const float s = std::sin(alpha * x);
      row[t] = x + (s * s) * inv_alpha;
    }
  }
}

void conv1d_cpu(const float* x_ct, int in_frames, const Conv1dLayer& layer, float* out_ct) {
  if (!x_ct || !out_ct) throw std::invalid_argument("fish_dac: null pointer in conv1d_cpu");
  const int out_frames = conv1d_out_frames(in_frames, layer);
  if (out_frames <= 0) throw std::invalid_argument("fish_dac: empty output in conv1d_cpu");
  const bool has_bias = !layer.bias.empty();

  for (int oc = 0; oc < layer.out_channels; ++oc) {
    const float b = has_bias ? layer.bias[static_cast<std::size_t>(oc)] : 0.0f;
    float* dst = out_ct + std::size_t(oc) * std::size_t(out_frames);
    const float* w_oc = layer.weight.data() +
                        std::size_t(oc) * std::size_t(layer.in_channels) * std::size_t(layer.kernel_size);
    for (int to = 0; to < out_frames; ++to) {
      double acc = static_cast<double>(b);
      const std::int64_t base_t =
          static_cast<std::int64_t>(to) * static_cast<std::int64_t>(layer.stride) -
          static_cast<std::int64_t>(layer.left_pad);
      for (int ic = 0; ic < layer.in_channels; ++ic) {
        const float* x_row = x_ct + std::size_t(ic) * std::size_t(in_frames);
        const float* w_row = w_oc + std::size_t(ic) * std::size_t(layer.kernel_size);
        for (int k = 0; k < layer.kernel_size; ++k) {
          const std::int64_t ti =
              base_t + static_cast<std::int64_t>(k) * static_cast<std::int64_t>(layer.dilation);
          if (ti >= 0 && ti < static_cast<std::int64_t>(in_frames)) {
            acc += static_cast<double>(x_row[static_cast<std::size_t>(ti)]) * static_cast<double>(w_row[k]);
          }
        }
      }
      dst[to] = static_cast<float>(acc);
    }
  }
}

void conv_transpose1d_cpu(const float* x_ct, int in_frames, const ConvTranspose1dLayer& layer, float* out_ct) {
  if (!x_ct || !out_ct) throw std::invalid_argument("fish_dac: null pointer in conv_transpose1d_cpu");
  const int out_frames = conv_transpose1d_out_frames(in_frames, layer);
  if (out_frames <= 0) throw std::invalid_argument("fish_dac: empty output in conv_transpose1d_cpu");
  const bool has_bias = !layer.bias.empty();

  for (int oc = 0; oc < layer.out_channels; ++oc) {
    const float b = has_bias ? layer.bias[static_cast<std::size_t>(oc)] : 0.0f;
    float* dst = out_ct + std::size_t(oc) * std::size_t(out_frames);
    for (int to = 0; to < out_frames; ++to) {
      const std::int64_t t_raw =
          static_cast<std::int64_t>(to) + static_cast<std::int64_t>(layer.left_pad);
      double acc = static_cast<double>(b);
      const std::int64_t stride64 = static_cast<std::int64_t>(layer.stride);
      const std::int64_t k0 = (t_raw >= 0) ? (t_raw % stride64)
                                           : ((t_raw % stride64) + stride64) % stride64;
      const std::int64_t kernel64 = static_cast<std::int64_t>(layer.kernel_size);
      for (std::int64_t k = k0; k < kernel64; k += stride64) {
        const std::int64_t diff = t_raw - k;
        if (diff < 0) continue;
        const std::int64_t ti = diff / stride64;
        if (ti >= static_cast<std::int64_t>(in_frames)) continue;
        for (int ic = 0; ic < layer.in_channels; ++ic) {
          const std::size_t w_idx =
              (std::size_t(ic) * std::size_t(layer.out_channels) + std::size_t(oc)) *
                  std::size_t(layer.kernel_size) +
              std::size_t(k);
          acc += static_cast<double>(
                     x_ct[std::size_t(ic) * std::size_t(in_frames) + static_cast<std::size_t>(ti)]) *
                 static_cast<double>(layer.weight[w_idx]);
        }
      }
      dst[to] = static_cast<float>(acc);
    }
  }
}

void add_residual_inplace_cpu(float* dst, const float* src, std::size_t count) {
  if ((!dst || !src) && count > 0) {
    throw std::invalid_argument("fish_dac: null pointer in add_residual_inplace_cpu");
  }
  for (std::size_t i = 0; i < count; ++i) dst[i] += src[i];
}

void tanh_inplace_cpu(float* x, std::size_t count) {
  if (!x && count > 0) throw std::invalid_argument("fish_dac: null pointer in tanh_inplace_cpu");
  for (std::size_t i = 0; i < count; ++i) x[i] = std::tanh(x[i]);
}

FishDacWeights make_initialized_weights(const FishDacConfig& config, std::uint64_t seed,
                                        float weight_scale) {
  config.validate();
  std::uint64_t rng = seed ^ 0x517CC1B727220A95ull;

  FishDacWeights w;
  w.config = config;
  w.codebooks.resize(static_cast<std::size_t>(config.num_codebooks));
  for (int q = 0; q < config.num_codebooks; ++q) {
    auto& cb = w.codebooks[static_cast<std::size_t>(q)];
    const int cb_size = config.codebook_size_for(q);
    cb.codebook_size = cb_size;
    cb.codebook_dim = config.codebook_dim;
    cb.latent_dim = config.latent_dim;
    cb.embeddings.resize(checked_mul_size(static_cast<std::size_t>(cb_size),
                                          static_cast<std::size_t>(config.codebook_dim),
                                          "codebook embeddings"));
    for (float& e : cb.embeddings) e = uniform_sym(rng, 0.5f);
    if (config.codebook_dim != config.latent_dim) {
      cb.out_proj_weight.resize(std::size_t(config.latent_dim) * std::size_t(config.codebook_dim));
      for (float& p : cb.out_proj_weight) p = uniform_sym(rng, weight_scale);
      cb.out_proj_bias.resize(static_cast<std::size_t>(config.latent_dim));
      for (float& b : cb.out_proj_bias) b = uniform_sym(rng, weight_scale * 0.25f);
    }
  }

  w.in_conv.in_channels = config.latent_dim;
  w.in_conv.out_channels = config.decoder_dim;
  w.in_conv.kernel_size = 7;
  w.in_conv.stride = 1;
  w.in_conv.dilation = 1;
  w.in_conv.left_pad = 3;
  w.in_conv.right_pad = 3;
  fill_weight_norm(w.in_conv, rng, weight_scale);

  w.blocks.resize(config.upsample_rates.size());
  int cur_dim = config.decoder_dim;
  for (std::size_t b = 0; b < config.upsample_rates.size(); ++b) {
    const int stride = config.upsample_rates[b];
    const int next_dim = cur_dim / 2;
    auto& blk = w.blocks[b];
    blk.snake = make_snake(cur_dim, rng);

    blk.up_conv.in_channels = cur_dim;
    blk.up_conv.out_channels = next_dim;
    blk.up_conv.kernel_size = 2 * stride;
    blk.up_conv.stride = stride;
    blk.up_conv.left_pad = (stride + 1) / 2;
    blk.up_conv.right_pad = (stride + 1) / 2;
    blk.up_conv.out_pad = stride % 2;
    fill_weight_norm(blk.up_conv, rng, weight_scale);

    blk.res_units.resize(config.residual_dilations.size());
    for (std::size_t r = 0; r < config.residual_dilations.size(); ++r) {
      const int dil = config.residual_dilations[r];
      auto& ru = blk.res_units[r];
      ru.snake1 = make_snake(next_dim, rng);
      ru.conv1.in_channels = next_dim;
      ru.conv1.out_channels = next_dim;
      ru.conv1.kernel_size = 7;
      ru.conv1.stride = 1;
      ru.conv1.dilation = dil;
      ru.conv1.left_pad = 3 * dil;
      ru.conv1.right_pad = 3 * dil;
      fill_weight_norm(ru.conv1, rng, weight_scale);

      ru.snake2 = make_snake(next_dim, rng);
      ru.conv2.in_channels = next_dim;
      ru.conv2.out_channels = next_dim;
      ru.conv2.kernel_size = 1;
      ru.conv2.stride = 1;
      ru.conv2.dilation = 1;
      ru.conv2.left_pad = 0;
      ru.conv2.right_pad = 0;
      fill_weight_norm(ru.conv2, rng, weight_scale);
    }
    cur_dim = next_dim;
  }

  w.final_snake = make_snake(cur_dim, rng);
  w.final_conv.in_channels = cur_dim;
  w.final_conv.out_channels = config.out_channels;
  w.final_conv.kernel_size = 7;
  w.final_conv.stride = 1;
  w.final_conv.dilation = 1;
  w.final_conv.left_pad = 3;
  w.final_conv.right_pad = 3;
  fill_weight_norm(w.final_conv, rng, weight_scale);
  return w;
}

FishDacDecoder::FishDacDecoder(FishDacWeights weights) : weights_(std::move(weights)) {
  weights_.validate();
  hop_length_ = weights_.config.hop_length();
}

std::vector<float> FishDacDecoder::decode_latents_cpu(const float* latents_ct, int frames) const {
  if (!latents_ct || frames <= 0) {
    throw std::invalid_argument("fish_dac: invalid latents input");
  }

  int cur_frames = conv1d_out_frames(frames, weights_.in_conv);
  if (cur_frames <= 0) throw std::runtime_error("fish_dac: in_conv produced empty output");
  std::vector<float> cur(checked_mul_size(static_cast<std::size_t>(weights_.in_conv.out_channels),
                                          static_cast<std::size_t>(cur_frames), "in_conv output"));
  conv1d_cpu(latents_ct, frames, weights_.in_conv, cur.data());

  std::vector<float> next;
  std::vector<float> res_a;
  std::vector<float> res_b;

  for (const auto& blk : weights_.blocks) {
    snake1d_inplace_cpu(cur.data(), blk.snake, cur_frames);
    const int up_frames = conv_transpose1d_out_frames(cur_frames, blk.up_conv);
    if (up_frames <= 0) throw std::runtime_error("fish_dac: up_conv produced empty output");
    next.resize(checked_mul_size(static_cast<std::size_t>(blk.up_conv.out_channels),
                                 static_cast<std::size_t>(up_frames), "up_conv output"));
    conv_transpose1d_cpu(cur.data(), cur_frames, blk.up_conv, next.data());
    cur.swap(next);
    cur_frames = up_frames;

    for (const auto& ru : blk.res_units) {
      const std::size_t elems = checked_mul_size(static_cast<std::size_t>(ru.conv1.in_channels),
                                                 static_cast<std::size_t>(cur_frames), "res_unit elems");
      res_a.assign(cur.begin(), cur.begin() + static_cast<std::ptrdiff_t>(elems));
      snake1d_inplace_cpu(res_a.data(), ru.snake1, cur_frames);

      const int mid_frames = conv1d_out_frames(cur_frames, ru.conv1);
      if (mid_frames <= 0) throw std::runtime_error("fish_dac: residual conv1 produced empty output");
      res_b.resize(checked_mul_size(static_cast<std::size_t>(ru.conv1.out_channels),
                                    static_cast<std::size_t>(mid_frames), "res_unit conv1 output"));
      conv1d_cpu(res_a.data(), cur_frames, ru.conv1, res_b.data());
      snake1d_inplace_cpu(res_b.data(), ru.snake2, mid_frames);

      const int end_frames = conv1d_out_frames(mid_frames, ru.conv2);
      if (end_frames != cur_frames) {
        throw std::runtime_error("fish_dac: residual unit length mismatch");
      }
      res_a.resize(checked_mul_size(static_cast<std::size_t>(ru.conv2.out_channels),
                                    static_cast<std::size_t>(end_frames), "res_unit conv2 output"));
      conv1d_cpu(res_b.data(), mid_frames, ru.conv2, res_a.data());
      add_residual_inplace_cpu(cur.data(), res_a.data(), elems);
    }
  }

  snake1d_inplace_cpu(cur.data(), weights_.final_snake, cur_frames);
  const int final_frames = conv1d_out_frames(cur_frames, weights_.final_conv);
  if (final_frames <= 0) throw std::runtime_error("fish_dac: final_conv produced empty output");
  std::vector<float> audio(checked_mul_size(static_cast<std::size_t>(weights_.final_conv.out_channels),
                                            static_cast<std::size_t>(final_frames), "final_conv output"));
  conv1d_cpu(cur.data(), cur_frames, weights_.final_conv, audio.data());
  tanh_inplace_cpu(audio.data(), audio.size());
  return audio;
}

std::vector<float> FishDacDecoder::decode_cpu(const std::int32_t* codes_qt, int frames) const {
  if (!codes_qt || frames <= 0) {
    throw std::invalid_argument("fish_dac: invalid codes input");
  }
  std::vector<float> latents(checked_mul_size(static_cast<std::size_t>(weights_.config.latent_dim),
                                              static_cast<std::size_t>(frames), "decode_cpu latents"));
  rvq_lookup_sum_cpu(weights_.codebooks, codes_qt, weights_.config.num_codebooks, frames, latents.data());
  return decode_latents_cpu(latents.data(), frames);
}

std::vector<float> FishDacDecoder::decode_chunked_cpu(const std::int32_t* codes_qt, int frames,
                                                      const ChunkDecodeConfig& chunk_cfg) const {
  chunk_cfg.validate();
  if (!codes_qt || frames <= 0) {
    throw std::invalid_argument("fish_dac: invalid codes input");
  }
  if (frames <= chunk_cfg.chunk_frames) {
    return decode_cpu(codes_qt, frames);
  }

  const int q_count = weights_.config.num_codebooks;
  const int out_c = weights_.config.out_channels;
  const int step = chunk_cfg.chunk_frames - chunk_cfg.overlap_frames;
  const std::size_t total_samples = checked_mul_size(static_cast<std::size_t>(frames),
                                                     static_cast<std::size_t>(hop_length_),
                                                     "decode_chunked_cpu total_samples");
  const std::size_t total_out_elems = checked_mul_size(static_cast<std::size_t>(out_c),
                                                       total_samples,
                                                       "decode_chunked_cpu total_out_elems");
  std::vector<float> out(total_out_elems, 0.0f);
  std::vector<std::int32_t> chunk_codes(checked_mul_size(static_cast<std::size_t>(q_count),
                                                         static_cast<std::size_t>(chunk_cfg.chunk_frames),
                                                         "decode_chunked_cpu chunk_codes"));

  int prev_end = 0;
  for (int start = 0; start < frames; start += step) {
    const int win_frames = std::min(chunk_cfg.chunk_frames, frames - start);
    const int end = start + win_frames;
    for (int q = 0; q < q_count; ++q) {
      std::copy_n(codes_qt + std::size_t(q) * std::size_t(frames) + start, win_frames,
                  chunk_codes.data() + std::size_t(q) * std::size_t(win_frames));
    }

    const std::vector<float> chunk_audio = decode_cpu(chunk_codes.data(), win_frames);
    const std::size_t win_samples = checked_mul_size(static_cast<std::size_t>(win_frames),
                                                     static_cast<std::size_t>(hop_length_),
                                                     "decode_chunked_cpu win_samples");
    const std::size_t expected_chunk_elems = checked_mul_size(static_cast<std::size_t>(out_c),
                                                              win_samples,
                                                              "decode_chunked_cpu chunk_elems");
    if (chunk_audio.size() != expected_chunk_elems) {
      throw std::runtime_error(
          "fish_dac: decoded chunk PCM length mismatch with win_frames * hop_length");
    }
    const int ov_frames = (prev_end > start) ? std::min(prev_end, end) - start : 0;
    const std::size_t ov_samples = checked_mul_size(static_cast<std::size_t>(ov_frames),
                                                    static_cast<std::size_t>(hop_length_),
                                                    "decode_chunked_cpu ov_samples");
    const std::size_t dst_off = checked_mul_size(static_cast<std::size_t>(start),
                                                 static_cast<std::size_t>(hop_length_),
                                                 "decode_chunked_cpu dst_off");
    if (ov_samples > win_samples || dst_off > total_samples ||
        win_samples > total_samples - dst_off) {
      throw std::runtime_error("fish_dac: chunk overlap-add range out of output bounds");
    }

    for (int c = 0; c < out_c; ++c) {
      float* dst_ch = out.data() + std::size_t(c) * total_samples + dst_off;
      const float* src_ch = chunk_audio.data() + std::size_t(c) * win_samples;
      if (ov_samples > 0) {
        hann_crossfade_into(dst_ch, src_ch, ov_samples, dst_ch);
      }
      if (win_samples > ov_samples) {
        std::copy_n(src_ch + ov_samples, win_samples - ov_samples, dst_ch + ov_samples);
      }
    }

    prev_end = end;
    if (end == frames) break;
  }
  return out;
}

OverlapAddStream::OverlapAddStream(const FishDacDecoder& decoder, const ChunkDecodeConfig& chunk_cfg)
    : decoder_(&decoder),
      chunk_cfg_(chunk_cfg),
      num_codebooks_(decoder.config().num_codebooks),
      hop_length_(decoder.hop_length()) {
  chunk_cfg_.validate();
  if (decoder.config().out_channels != 1) {
    throw std::invalid_argument("fish_dac: OverlapAddStream requires mono decoder (out_channels == 1)");
  }
  (void)checked_mul_size(static_cast<std::size_t>(chunk_cfg_.chunk_frames),
                         static_cast<std::size_t>(hop_length_),
                         "OverlapAddStream chunk_samples");
  (void)checked_mul_size(static_cast<std::size_t>(chunk_cfg_.overlap_frames),
                         static_cast<std::size_t>(hop_length_),
                         "OverlapAddStream ov_samples");
}

void OverlapAddStream::append_codes(const std::int32_t* codes_qt, int frames) {
  if (frames == 0) return;
  const int new_total = checked_add_int(buffered_frames_, frames, "OverlapAddStream buffered_frames");
  std::vector<std::int32_t> merged(checked_mul_size(static_cast<std::size_t>(num_codebooks_),
                                                    static_cast<std::size_t>(new_total),
                                                    "OverlapAddStream pending_codes"));
  for (int q = 0; q < num_codebooks_; ++q) {
    std::int32_t* dst = merged.data() + std::size_t(q) * std::size_t(new_total);
    if (buffered_frames_ > 0) {
      std::copy_n(pending_codes_qt_.data() + std::size_t(q) * std::size_t(buffered_frames_),
                  buffered_frames_, dst);
    }
    std::copy_n(codes_qt + std::size_t(q) * std::size_t(frames), frames, dst + buffered_frames_);
  }
  pending_codes_qt_.swap(merged);
  buffered_frames_ = new_total;
}

void OverlapAddStream::drop_front_frames(int count) {
  const int remain = buffered_frames_ - count;
  if (remain <= 0) {
    pending_codes_qt_.clear();
    buffered_frames_ = 0;
    return;
  }
  std::vector<std::int32_t> next(checked_mul_size(static_cast<std::size_t>(num_codebooks_),
                                                  static_cast<std::size_t>(remain),
                                                  "OverlapAddStream drop_front_frames"));
  for (int q = 0; q < num_codebooks_; ++q) {
    std::copy_n(pending_codes_qt_.data() + std::size_t(q) * std::size_t(buffered_frames_) + count,
                remain, next.data() + std::size_t(q) * std::size_t(remain));
  }
  pending_codes_qt_.swap(next);
  buffered_frames_ = remain;
}

std::vector<float> OverlapAddStream::push_codes(const std::int32_t* codes_qt, int frames) {
  if (frames < 0 || (frames > 0 && !codes_qt)) {
    throw std::invalid_argument("fish_dac: invalid push_codes arguments");
  }
  append_codes(codes_qt, frames);

  const int chunk_f = chunk_cfg_.chunk_frames;
  const int ov_f = chunk_cfg_.overlap_frames;
  const int step_f = chunk_f - ov_f;
  const std::size_t ov_samples = checked_mul_size(static_cast<std::size_t>(ov_f),
                                                  static_cast<std::size_t>(hop_length_),
                                                  "OverlapAddStream push ov_samples");
  const std::size_t chunk_samples = checked_mul_size(static_cast<std::size_t>(chunk_f),
                                                     static_cast<std::size_t>(hop_length_),
                                                     "OverlapAddStream push chunk_samples");

  std::vector<float> emitted;
  std::vector<std::int32_t> win_codes(checked_mul_size(static_cast<std::size_t>(num_codebooks_),
                                                       static_cast<std::size_t>(chunk_f),
                                                       "OverlapAddStream win_codes"));

  while (buffered_frames_ >= chunk_f) {
    for (int q = 0; q < num_codebooks_; ++q) {
      std::copy_n(pending_codes_qt_.data() + std::size_t(q) * std::size_t(buffered_frames_),
                  chunk_f, win_codes.data() + std::size_t(q) * std::size_t(chunk_f));
    }
    const std::vector<float> wav = decoder_->decode_cpu(win_codes.data(), chunk_f);
    if (wav.size() != chunk_samples) {
      throw std::runtime_error(
          "fish_dac: OverlapAddStream decoded chunk PCM length mismatch with chunk_frames * hop_length");
    }

    const std::size_t emit_end = chunk_samples - ov_samples;
    if (has_prev_tail_ && ov_samples > 0) {
      if (prev_tail_pcm_.size() != ov_samples || ov_samples > emit_end) {
        throw std::runtime_error("fish_dac: OverlapAddStream invalid overlap crossfade range");
      }
      const std::size_t base = emitted.size();
      emitted.resize(base + ov_samples);
      hann_crossfade_into(prev_tail_pcm_.data(), wav.data(), ov_samples, emitted.data() + base);
      if (emit_end > ov_samples) {
        emitted.insert(emitted.end(), wav.begin() + static_cast<std::ptrdiff_t>(ov_samples),
                       wav.begin() + static_cast<std::ptrdiff_t>(emit_end));
      }
    } else {
      emitted.insert(emitted.end(), wav.begin(), wav.begin() + static_cast<std::ptrdiff_t>(emit_end));
    }

    if (ov_samples > 0) {
      prev_tail_pcm_.assign(wav.begin() + static_cast<std::ptrdiff_t>(emit_end), wav.end());
      has_prev_tail_ = true;
    } else {
      prev_tail_pcm_.clear();
      has_prev_tail_ = false;
    }
    drop_front_frames(step_f);
  }
  return emitted;
}

std::vector<float> OverlapAddStream::flush() {
  std::vector<float> emitted;
  const int ov_f = chunk_cfg_.overlap_frames;
  const std::size_t ov_samples = checked_mul_size(static_cast<std::size_t>(ov_f),
                                                  static_cast<std::size_t>(hop_length_),
                                                  "OverlapAddStream flush ov_samples");

  if (!has_prev_tail_) {
    if (buffered_frames_ > 0) {
      emitted = decoder_->decode_cpu(pending_codes_qt_.data(), buffered_frames_);
    }
  } else if (buffered_frames_ <= ov_f) {
    emitted = prev_tail_pcm_;
  } else {
    const std::size_t expected_samples = checked_mul_size(static_cast<std::size_t>(buffered_frames_),
                                                          static_cast<std::size_t>(hop_length_),
                                                          "OverlapAddStream flush expected_samples");
    const std::vector<float> wav = decoder_->decode_cpu(pending_codes_qt_.data(), buffered_frames_);
    if (wav.size() != expected_samples || wav.size() < ov_samples ||
        prev_tail_pcm_.size() != ov_samples) {
      throw std::runtime_error(
          "fish_dac: OverlapAddStream flush decoded PCM length shorter than overlap range");
    }
    emitted.resize(ov_samples);
    hann_crossfade_into(prev_tail_pcm_.data(), wav.data(), ov_samples, emitted.data());
    emitted.insert(emitted.end(), wav.begin() + static_cast<std::ptrdiff_t>(ov_samples), wav.end());
  }

  reset();
  return emitted;
}

void OverlapAddStream::reset() {
  pending_codes_qt_.clear();
  prev_tail_pcm_.clear();
  buffered_frames_ = 0;
  has_prev_tail_ = false;
}

std::vector<std::uint8_t> encode_wav_pcm16(const float* samples, std::size_t num_samples,
                                           int sample_rate_hz, int channels) {
  if (sample_rate_hz <= 0 || channels <= 0 || channels > 65535) {
    throw std::invalid_argument("fish_dac: invalid WAV format parameters");
  }
  if (num_samples > 0 && !samples) {
    throw std::invalid_argument("fish_dac: null samples pointer in encode_wav_pcm16");
  }
  if (num_samples % static_cast<std::size_t>(channels) != 0) {
    throw std::invalid_argument("fish_dac: num_samples must be divisible by channels");
  }
  const std::size_t max_samples = (std::size_t(std::numeric_limits<std::uint32_t>::max()) - 36u) / 2u;
  if (num_samples > max_samples) {
    throw std::overflow_error("fish_dac: WAV data size exceeds RIFF 4 GiB limit");
  }

  const std::uint16_t ch = static_cast<std::uint16_t>(channels);
  const std::uint32_t sr = static_cast<std::uint32_t>(sample_rate_hz);
  const std::uint16_t bits_per_sample = 16;
  const std::uint16_t block_align = static_cast<std::uint16_t>(ch * (bits_per_sample / 8));
  const std::uint32_t byte_rate = sr * static_cast<std::uint32_t>(block_align);
  const std::uint32_t data_bytes = static_cast<std::uint32_t>(num_samples * sizeof(std::int16_t));

  std::vector<std::uint8_t> wav;
  wav.reserve(44u + static_cast<std::size_t>(data_bytes));

  append_tag(wav, "RIFF");
  append_u32_le(wav, 36u + data_bytes);
  append_tag(wav, "WAVE");
  append_tag(wav, "fmt ");
  append_u32_le(wav, 16u);
  append_u16_le(wav, 1u);
  append_u16_le(wav, ch);
  append_u32_le(wav, sr);
  append_u32_le(wav, byte_rate);
  append_u16_le(wav, block_align);
  append_u16_le(wav, bits_per_sample);
  append_tag(wav, "data");
  append_u32_le(wav, data_bytes);

  for (std::size_t i = 0; i < num_samples; ++i) {
    const float raw = samples[i];
    const float safe = std::isfinite(raw) ? std::clamp(raw, -1.0f, 1.0f) : 0.0f;
    const long scaled = std::lround(static_cast<double>(safe) * 32767.0);
    const std::int16_t pcm = static_cast<std::int16_t>(std::clamp<long>(scaled, -32768L, 32767L));
    append_u16_le(wav, static_cast<std::uint16_t>(pcm));
  }
  return wav;
}

void write_wav_pcm16(const std::filesystem::path& path, const float* samples, std::size_t num_samples,
                     int sample_rate_hz, int channels) {
  const std::vector<std::uint8_t> bytes = encode_wav_pcm16(samples, num_samples, sample_rate_hz, channels);
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("fish_dac: cannot open WAV for write: " + path.string());
  out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
  if (!out) throw std::runtime_error("fish_dac: failed writing WAV: " + path.string());
}

}  // namespace h3::drama3
