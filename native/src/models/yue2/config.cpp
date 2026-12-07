#include "models/yue2/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace h3::yue2 {

void SamplingConfig::validate(const char* name) const {
  if (!std::isfinite(temperature) || temperature < 0.0f || temperature > 5.0f) {
    throw std::invalid_argument(std::string("yue2: invalid temperature in ") + name);
  }
  if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) {
    throw std::invalid_argument(std::string("yue2: invalid top_p in ") + name);
  }
  if (top_k < 1) throw std::invalid_argument(std::string("yue2: top_k < 1 in ") + name);
  if (!std::isfinite(repetition_penalty) || repetition_penalty <= 0.0f) {
    throw std::invalid_argument(std::string("yue2: invalid repetition_penalty in ") + name);
  }
  if (penalty_window < 1 || penalty_window > 100) {
    throw std::invalid_argument(std::string("yue2: penalty_window must be 1..100 in ") + name);
  }
  if (min_tokens < 0 || min_tokens > max_tokens || max_tokens < 1) {
    throw std::invalid_argument(std::string("yue2: invalid min/max_tokens in ") + name);
  }
}

std::string_view instruction_for_cot(std::string_view cot) {
  if (cot == "off") {
    return "Generate music with codec tokens from the given conditions.";
  }
  if (cot == "melody") {
    return "Generate a melody-only ABC transcription without chord symbols, then generate music with codec tokens from the given conditions.";
  }
  if (cot == "full") {
    return "Generate a chord-annotated ABC transcription, then generate music with codec tokens from the given conditions.";
  }
  throw std::invalid_argument("yue2: cot must be off, melody, or full");
}

void SongRequest::validate() const {
  (void)instruction_for_cot(cot);
  if (!abc.empty()) {
    if (cot == "off") throw std::invalid_argument("yue2: external ABC requires cot=melody or full");
    bool any_non_ws = false;
    for (unsigned char c : abc) {
      if (c > ' ') {
        any_non_ws = true;
        break;
      }
    }
    if (!any_non_ws) throw std::invalid_argument("yue2: external ABC cannot be whitespace-only");
  }
  if (has_cfg_scale && (!std::isfinite(cfg_scale) || cfg_scale < 0.0f || cfg_scale > 20.0f)) {
    throw std::invalid_argument("yue2: cfg_scale must be finite and in [0, 20]");
  }
}

float SongRequest::guidance() const {
  if (has_cfg_scale) return cfg_scale;
  return (cot == "off") ? 1.01f : 1.0f;
}

std::string SongRequest::text() const {
  return std::string(instruction_for_cot(cot)) + "\n[Tags]\n" + style + "\n[Lyrics]\n" + lyrics + "\n";
}

YuE2Config load_yue2_config(const std::filesystem::path& config_json) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) throw std::runtime_error("yue2: cannot open config " + config_json.string());
  const auto j = nlohmann::json::parse(in);
  YuE2Config c;
  c.hidden_size = j.value("hidden_size", c.hidden_size);
  c.num_hidden_layers = j.value("num_hidden_layers", c.num_hidden_layers);
  c.num_attention_heads = j.value("num_attention_heads", c.num_attention_heads);
  c.num_key_value_heads = j.value("num_key_value_heads", c.num_key_value_heads);
  c.head_dim = j.value("head_dim", c.head_dim);
  c.intermediate_size = j.value("intermediate_size", c.intermediate_size);
  c.vocab_size = j.value("vocab_size", c.vocab_size);
  c.rms_norm_eps = j.value("rms_norm_eps", c.rms_norm_eps);
  c.rope_theta = j.value("rope_theta", c.rope_theta);
  c.max_position_embeddings = j.value("max_position_embeddings", c.max_position_embeddings);
  c.latent_dim = j.value("latent_dim", c.latent_dim);
  c.max_latent_frames = j.value("max_latent_frames", c.max_latent_frames);
  c.timestep_shift = j.value("timestep_shift", c.timestep_shift);
  if (c.head_dim != 128) throw std::runtime_error("yue2: expected head_dim=128");
  return c;
}

YuE2VaeConfig load_yue2_vae_config(const std::filesystem::path& config_json) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) throw std::runtime_error("yue2: cannot open vae config " + config_json.string());
  const auto j = nlohmann::json::parse(in);
  YuE2VaeConfig c;
  c.sample_rate = j.value("sample_rate", c.sample_rate);
  c.latent_dim = j.value("latent_dim", c.latent_dim);
  c.downsampling_ratio = j.value("downsampling_ratio", c.downsampling_ratio);
  c.out_channels = j.value("audio_channels", c.out_channels);
  c.decode_core_frames = j.value("decode_core_frames", c.decode_core_frames);
  c.decode_halo_frames = j.value("decode_halo_frames", c.decode_halo_frames);
  if (j.contains("decoder_config") && j["decoder_config"].is_object()) {
    const auto& d = j["decoder_config"];
    c.out_channels = d.value("out_channels", c.out_channels);
    c.channels = d.value("channels", c.channels);
    c.latent_dim = d.value("latent_dim", c.latent_dim);
    c.use_snake = d.value("use_snake", c.use_snake);
    c.final_tanh = d.value("final_tanh", c.final_tanh);
    if (d.contains("c_mults")) c.c_mults = d.at("c_mults").get<std::vector<int>>();
    if (d.contains("strides")) c.strides = d.at("strides").get<std::vector<int>>();
  }
  if (c.strides.empty() || c.c_mults.size() != c.strides.size()) {
    throw std::runtime_error("yue2_vae: invalid c_mults/strides");
  }
  return c;
}

std::vector<std::pair<int, int>> chunk_ranges(int frames, int prefix_tokens, int context) {
  const int size = std::min((context - prefix_tokens - 3) / 2, context);
  if (frames < 1 || size < 1) {
    throw std::invalid_argument("yue2: empty codec or prefix leaves no acoustic context");
  }
  std::vector<std::pair<int, int>> out;
  for (int a = 0; a < frames; a += size) {
    out.emplace_back(a, std::min(a + size, frames));
  }
  return out;
}

}  // namespace h3::yue2
