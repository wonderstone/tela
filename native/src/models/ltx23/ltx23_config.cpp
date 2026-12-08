#include "models/ltx23/ltx23_config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace h3::ltx23 {
namespace {

std::vector<VaeBlockSpec> default_video_encoder_blocks() {
  return {
      {"res_x", 4, 1, false, false},
      {"compress_space_res", 1, 2, false, false},
      {"res_x", 6, 1, false, false},
      {"compress_time_res", 1, 2, false, false},
      {"res_x", 4, 1, false, false},
      {"compress_all_res", 1, 2, false, false},
      {"res_x", 2, 1, false, false},
      {"compress_all_res", 1, 1, false, false},
      {"res_x", 2, 1, false, false},
  };
}

std::vector<VaeBlockSpec> default_video_decoder_blocks() {
  return {
      {"res_x", 4, 1, false, false},
      {"compress_space", 1, 2, false, false},
      {"res_x", 6, 1, false, false},
      {"compress_time", 1, 2, false, false},
      {"res_x", 4, 1, false, false},
      {"compress_all", 1, 1, false, false},
      {"res_x", 2, 1, false, false},
      {"compress_all", 1, 2, false, false},
      {"res_x", 2, 1, false, false},
  };
}

std::vector<VaeBlockSpec> parse_vae_blocks(const nlohmann::json& arr) {
  std::vector<VaeBlockSpec> out;
  for (const auto& entry : arr) {
    if (!entry.is_array() || entry.size() < 2 || !entry[0].is_string()) {
      throw std::runtime_error("ltx23 config: malformed vae block entry");
    }
    VaeBlockSpec spec;
    spec.kind = entry[0].get<std::string>();
    if (entry[1].is_number_integer()) {
      spec.num_layers = entry[1].get<int>();
    } else if (entry[1].is_object()) {
      const auto& o = entry[1];
      spec.num_layers = o.value("num_layers", 1);
      spec.multiplier = o.value("multiplier", 1);
      spec.residual = o.value("residual", false);
      spec.inject_noise = o.value("inject_noise", false);
    }
    out.push_back(std::move(spec));
  }
  return out;
}

VocoderStageConfig parse_vocoder_stage(const nlohmann::json& j, const VocoderStageConfig& def) {
  VocoderStageConfig s = def;
  s.upsample_initial_channel = j.value("upsample_initial_channel", s.upsample_initial_channel);
  if (j.contains("upsample_rates") && j["upsample_rates"].is_array()) {
    s.upsample_rates = j["upsample_rates"].get<std::vector<int>>();
  }
  if (j.contains("upsample_kernel_sizes") && j["upsample_kernel_sizes"].is_array()) {
    s.upsample_kernel_sizes = j["upsample_kernel_sizes"].get<std::vector<int>>();
  }
  if (j.contains("resblock_kernel_sizes") && j["resblock_kernel_sizes"].is_array()) {
    s.resblock_kernel_sizes = j["resblock_kernel_sizes"].get<std::vector<int>>();
  }
  if (j.contains("resblock_dilation_sizes") && j["resblock_dilation_sizes"].is_array()) {
    s.resblock_dilation_sizes = j["resblock_dilation_sizes"].get<std::vector<std::vector<int>>>();
  }
  s.stereo = j.value("stereo", s.stereo);
  s.in_channels = s.stereo ? 128 : 64;
  s.snakebeta = (j.value("activation", std::string("snakebeta")) == "snakebeta");
  s.use_bias_at_final = j.value("use_bias_at_final", s.use_bias_at_final);
  s.apply_final_activation = j.value("apply_final_activation", s.apply_final_activation);
  s.use_tanh_at_final = j.value("use_tanh_at_final", s.use_tanh_at_final);
  return s;
}

}  // namespace

Ltx23ModelConfig default_ltx23_config() {
  Ltx23ModelConfig cfg;
  cfg.video_vae.encoder_blocks = default_video_encoder_blocks();
  cfg.video_vae.decoder_blocks = default_video_decoder_blocks();
  cfg.vocoder.bwe.upsample_initial_channel = 512;
  cfg.vocoder.bwe.upsample_rates = {6, 5, 2, 2, 2};
  cfg.vocoder.bwe.upsample_kernel_sizes = {12, 11, 4, 4, 4};
  cfg.vocoder.bwe.apply_final_activation = false;
  return cfg;
}

Ltx23ModelConfig parse_ltx23_config_json(std::string_view json_text) {
  Ltx23ModelConfig cfg = default_ltx23_config();
  const auto root = nlohmann::json::parse(json_text, nullptr, false);
  if (!root.is_object()) {
    throw std::runtime_error("ltx23 config: invalid config JSON");
  }

  if (root.contains("transformer") && root["transformer"].is_object()) {
    const auto& t = root["transformer"];
    cfg.dit.in_channels = t.value("in_channels", cfg.dit.in_channels);
    cfg.dit.audio_in_channels = t.value("audio_out_channels", cfg.dit.audio_in_channels);
    cfg.dit.num_layers = t.value("num_layers", cfg.dit.num_layers);
    cfg.dit.video_heads = t.value("num_attention_heads", cfg.dit.video_heads);
    cfg.dit.video_head_dim = t.value("attention_head_dim", cfg.dit.video_head_dim);
    cfg.dit.video_dim = cfg.dit.video_heads * cfg.dit.video_head_dim;
    cfg.dit.audio_heads = t.value("audio_num_attention_heads", cfg.dit.audio_heads);
    cfg.dit.audio_head_dim = t.value("audio_attention_head_dim", cfg.dit.audio_head_dim);
    cfg.dit.audio_dim = cfg.dit.audio_heads * cfg.dit.audio_head_dim;
    cfg.dit.cross_attention_dim = t.value("cross_attention_dim", cfg.dit.cross_attention_dim);
    cfg.dit.audio_cross_attention_dim = t.value("audio_cross_attention_dim", cfg.dit.audio_cross_attention_dim);
    cfg.dit.norm_eps = t.value("norm_eps", cfg.dit.norm_eps);
    cfg.dit.rope_theta = t.value("positional_embedding_theta", cfg.dit.rope_theta);
    cfg.dit.timestep_scale_multiplier = t.value("timestep_scale_multiplier", cfg.dit.timestep_scale_multiplier);
    cfg.dit.av_ca_timestep_scale_multiplier =
        t.value("av_ca_timestep_scale_multiplier", cfg.dit.av_ca_timestep_scale_multiplier);
    cfg.dit.gated_attention = t.value("apply_gated_attention", cfg.dit.gated_attention);
    cfg.dit.cross_attention_adaln = t.value("cross_attention_adaln", cfg.dit.cross_attention_adaln);
    cfg.dit.caption_proj_before_connector =
        t.value("caption_proj_before_connector", cfg.dit.caption_proj_before_connector);
    cfg.dit.use_middle_indices_grid = t.value("use_middle_indices_grid", cfg.dit.use_middle_indices_grid);
    cfg.dit.split_rope = (t.value("rope_type", std::string("split")) == "split");
    cfg.dit.double_precision_rope =
        (t.value("frequencies_precision", std::string("float64")) == "float64");
    if (t.contains("positional_embedding_max_pos") && t["positional_embedding_max_pos"].is_array() &&
        t["positional_embedding_max_pos"].size() == 3) {
      for (int i = 0; i < 3; ++i) cfg.dit.video_max_pos[i] = t["positional_embedding_max_pos"][i].get<double>();
    }
    if (t.contains("audio_positional_embedding_max_pos") && t["audio_positional_embedding_max_pos"].is_array() &&
        !t["audio_positional_embedding_max_pos"].empty()) {
      cfg.dit.audio_max_pos = t["audio_positional_embedding_max_pos"][0].get<double>();
    }
    cfg.connector.gemma_hidden = t.value("caption_channels", cfg.connector.gemma_hidden);
    cfg.connector.video_heads = t.value("connector_num_attention_heads", cfg.connector.video_heads);
    cfg.connector.video_head_dim = t.value("connector_attention_head_dim", cfg.connector.video_head_dim);
    cfg.connector.video_dim = cfg.connector.video_heads * cfg.connector.video_head_dim;
    cfg.connector.audio_heads = t.value("audio_connector_num_attention_heads", cfg.connector.audio_heads);
    cfg.connector.audio_head_dim = t.value("audio_connector_attention_head_dim", cfg.connector.audio_head_dim);
    cfg.connector.audio_dim = cfg.connector.audio_heads * cfg.connector.audio_head_dim;
    cfg.connector.num_layers = t.value("connector_num_layers", cfg.connector.num_layers);
    cfg.connector.num_registers = t.value("connector_num_learnable_registers", cfg.connector.num_registers);
    cfg.connector.gated_attention = t.value("connector_apply_gated_attention", cfg.connector.gated_attention);
    cfg.connector.norm_output = t.value("connector_norm_output", cfg.connector.norm_output);
    cfg.connector.split_rope = cfg.dit.split_rope;
    cfg.connector.double_precision_rope = cfg.dit.double_precision_rope;
  }

  if (root.contains("vae") && root["vae"].is_object()) {
    const auto& v = root["vae"];
    cfg.video_vae.latent_channels = v.value("latent_channels", cfg.video_vae.latent_channels);
    cfg.video_vae.patch_size = v.value("patch_size", cfg.video_vae.patch_size);
    cfg.video_vae.encoder_base_channels = v.value("encoder_base_channels", cfg.video_vae.encoder_base_channels);
    cfg.video_vae.decoder_base_channels = v.value("decoder_base_channels", cfg.video_vae.decoder_base_channels);
    cfg.video_vae.causal_decoder = v.value("causal_decoder", cfg.video_vae.causal_decoder);
    cfg.video_vae.timestep_conditioning = v.value("timestep_conditioning", cfg.video_vae.timestep_conditioning);
    cfg.video_vae.decode_noise_scale = v.value("decode_noise_scale", cfg.video_vae.decode_noise_scale);
    cfg.video_vae.decode_timestep = v.value("decode_timestep", cfg.video_vae.decode_timestep);
    cfg.video_vae.norm_layer = v.value("norm_layer", cfg.video_vae.norm_layer);
    cfg.video_vae.spatial_padding_mode = v.value("spatial_padding_mode", cfg.video_vae.spatial_padding_mode);
    if (v.contains("encoder_blocks") && v["encoder_blocks"].is_array()) {
      cfg.video_vae.encoder_blocks = parse_vae_blocks(v["encoder_blocks"]);
    }
    if (v.contains("decoder_blocks") && v["decoder_blocks"].is_array()) {
      cfg.video_vae.decoder_blocks = parse_vae_blocks(v["decoder_blocks"]);
    }
  }

  if (root.contains("audio_vae") && root["audio_vae"].is_object()) {
    const auto& av = root["audio_vae"];
    if (av.contains("model") && av["model"].contains("params")) {
      const auto& p = av["model"]["params"];
      cfg.audio_vae.sample_rate = p.value("sampling_rate", cfg.audio_vae.sample_rate);
      if (p.contains("ddconfig") && p["ddconfig"].is_object()) {
        const auto& d = p["ddconfig"];
        cfg.audio_vae.mel_bins = d.value("mel_bins", cfg.audio_vae.mel_bins);
        cfg.audio_vae.z_channels = d.value("z_channels", cfg.audio_vae.z_channels);
        cfg.audio_vae.base_ch = d.value("ch", cfg.audio_vae.base_ch);
        cfg.audio_vae.num_res_blocks = d.value("num_res_blocks", cfg.audio_vae.num_res_blocks);
        if (d.contains("ch_mult") && d["ch_mult"].is_array()) {
          cfg.audio_vae.ch_mult = d["ch_mult"].get<std::vector<int>>();
        }
        cfg.audio_vae.latent_freq_bins = cfg.audio_vae.mel_bins / 4;
      }
    }
    if (av.contains("preprocessing") && av["preprocessing"].contains("stft")) {
      const auto& stft = av["preprocessing"]["stft"];
      cfg.audio_vae.hop_length = stft.value("hop_length", cfg.audio_vae.hop_length);
      cfg.audio_vae.n_fft = stft.value("filter_length", cfg.audio_vae.n_fft);
    }
  }

  if (root.contains("vocoder") && root["vocoder"].is_object()) {
    const auto& vo = root["vocoder"];
    if (vo.contains("vocoder") && vo["vocoder"].is_object()) {
      cfg.vocoder.base = parse_vocoder_stage(vo["vocoder"], cfg.vocoder.base);
    }
    if (vo.contains("bwe") && vo["bwe"].is_object()) {
      cfg.vocoder.has_bwe = true;
      const auto& bwe = vo["bwe"];
      cfg.vocoder.bwe = parse_vocoder_stage(bwe, cfg.vocoder.bwe);
      cfg.vocoder.input_sample_rate = bwe.value("input_sampling_rate", cfg.vocoder.input_sample_rate);
      cfg.vocoder.output_sample_rate = bwe.value("output_sampling_rate", cfg.vocoder.output_sample_rate);
      cfg.vocoder.bwe_hop_length = bwe.value("hop_length", cfg.vocoder.bwe_hop_length);
      cfg.vocoder.bwe_n_fft = bwe.value("n_fft", cfg.vocoder.bwe_n_fft);
      cfg.vocoder.bwe_num_mels = bwe.value("num_mels", cfg.vocoder.bwe_num_mels);
    } else {
      cfg.vocoder.has_bwe = false;
    }
  }

  return cfg;
}

LatentUpsamplerConfig parse_upsampler_config_json(std::string_view json_text) {
  LatentUpsamplerConfig cfg;
  const auto j = nlohmann::json::parse(json_text, nullptr, false);
  if (!j.is_object()) {
    throw std::runtime_error("ltx23 upsampler: invalid config JSON");
  }
  cfg.in_channels = j.value("in_channels", cfg.in_channels);
  cfg.mid_channels = j.value("mid_channels", cfg.mid_channels);
  cfg.num_blocks_per_stage = j.value("num_blocks_per_stage", cfg.num_blocks_per_stage);
  cfg.dims = j.value("dims", cfg.dims);
  cfg.spatial_upsample = j.value("spatial_upsample", cfg.spatial_upsample);
  cfg.temporal_upsample = j.value("temporal_upsample", cfg.temporal_upsample);
  cfg.spatial_scale = j.value("spatial_scale", cfg.spatial_scale);
  cfg.rational_resampler = j.value("rational_resampler", cfg.rational_resampler);
  return cfg;
}

std::vector<float> compute_ltxv_sigmas(int steps, int latent_tokens, float max_shift, float base_shift,
                                       bool stretch, float terminal) {
  if (steps < 1) throw std::invalid_argument("ltx23: steps must be >= 1");
  const int tokens = latent_tokens > 0 ? latent_tokens : 4096;
  constexpr float x1 = 1024.0f, x2 = 4096.0f;
  const float mm = (max_shift - base_shift) / (x2 - x1);
  const float b = base_shift - mm * x1;
  const float shift = static_cast<float>(tokens) * mm + b;
  const double exp_shift = std::exp(static_cast<double>(shift));

  std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1, 0.0f);
  for (int i = 0; i < steps; ++i) {
    const double s = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
    sigmas[static_cast<std::size_t>(i)] = static_cast<float>(exp_shift / (exp_shift + (1.0 / s - 1.0)));
  }
  sigmas.back() = 0.0f;

  if (stretch && steps > 0) {
    const float last_one_minus = 1.0f - sigmas[static_cast<std::size_t>(steps - 1)];
    if (last_one_minus > 0.0f) {
      const float scale_factor = last_one_minus / (1.0f - terminal);
      for (int i = 0; i < steps; ++i) {
        const float one_minus = 1.0f - sigmas[static_cast<std::size_t>(i)];
        sigmas[static_cast<std::size_t>(i)] = 1.0f - (one_minus / scale_factor);
      }
    }
  }
  return sigmas;
}

std::vector<float> distilled_stage1_sigmas() {
  return {1.0f, 0.99375f, 0.9875f, 0.98125f, 0.975f, 0.909375f, 0.725f, 0.421875f, 0.0f};
}

std::vector<float> distilled_stage2_sigmas() {
  return {0.85f, 0.725f, 0.4219f, 0.0f};
}

int audio_latent_frames_for_video(int video_frames, float fps, int sample_rate, int hop_length, int downsample) {
  const double latents_per_sec =
      static_cast<double>(sample_rate) / static_cast<double>(hop_length) / static_cast<double>(downsample);
  return static_cast<int>(std::llround((static_cast<double>(video_frames) / static_cast<double>(fps)) * latents_per_sec));
}

std::string format_gemma3_prompt(std::string_view user_prompt, std::string_view system_prompt) {
  if (user_prompt.starts_with("<start_of_turn>")) {
    return std::string(user_prompt);
  }
  const std::string_view sys =
      system_prompt.empty() ? std::string_view("You are a helpful assistant.") : system_prompt;
  std::string out;
  out.reserve(sys.size() + user_prompt.size() + 96);
  out += "<start_of_turn>system\n";
  out += sys;
  out += "<end_of_turn>\n<start_of_turn>user\n";
  out += user_prompt;
  out += "<end_of_turn>\n<start_of_turn>model\n";
  return out;
}

}  // namespace h3::ltx23
