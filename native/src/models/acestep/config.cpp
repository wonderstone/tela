#include "models/acestep/config.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <stdexcept>
#include <string>

namespace h3::acestep {

const std::vector<std::string>& valid_languages() {
  static const std::vector<std::string> langs = {
      "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en",
      "es", "fa", "fi", "fr", "he", "hi", "hr", "ht", "hu", "id",
      "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no",
      "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw",
      "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh",
      "unknown",
  };
  return langs;
}

const std::vector<std::string>& valid_keyscales() {
  static const std::vector<std::string> ks = [] {
    std::vector<std::string> out;
    const char* notes[] = {"A", "B", "C", "D", "E", "F", "G"};
    const char* accs[] = {"", "#", "b", "\xe2\x99\xaf", "\xe2\x99\xad"};
    const char* modes[] = {"major", "minor"};
    for (const char* n : notes) {
      for (const char* a : accs) {
        for (const char* m : modes) {
          out.push_back(std::string(n) + a + " " + m);
        }
      }
    }
    return out;
  }();
  return ks;
}

std::string format_sft_prompt(std::string_view instruction, std::string_view caption, std::string_view metas) {
  std::string s;
  s.reserve(instruction.size() + caption.size() + metas.size() + 64);
  s.append("# Instruction\n").append(instruction).append("\n\n# Caption\n").append(caption)
      .append("\n\n# Metas\n").append(metas).append("<|endoftext|>\n");
  return s;
}

std::string format_lyrics_prompt(std::string_view lyrics, std::string_view language) {
  std::string s;
  s.reserve(lyrics.size() + language.size() + 48);
  s.append("# Languages\n").append(language).append("\n\n# Lyric\n").append(lyrics).append("<|endoftext|>");
  return s;
}

Qwen3Config load_qwen3_config(const std::filesystem::path& config_json) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) throw std::runtime_error("acestep: cannot open " + config_json.string());
  const auto j = nlohmann::json::parse(in);
  Qwen3Config c;
  c.vocab_size = j.value("vocab_size", c.vocab_size);
  c.hidden_size = j.value("hidden_size", c.hidden_size);
  c.intermediate_size = j.value("intermediate_size", c.intermediate_size);
  c.num_hidden_layers = j.value("num_hidden_layers", c.num_hidden_layers);
  c.num_attention_heads = j.value("num_attention_heads", c.num_attention_heads);
  c.num_key_value_heads = j.value("num_key_value_heads", c.num_key_value_heads);
  c.head_dim = j.value("head_dim", c.head_dim);
  c.max_position_embeddings = j.value("max_position_embeddings", c.max_position_embeddings);
  c.rms_norm_eps = j.value("rms_norm_eps", c.rms_norm_eps);
  c.rope_theta = j.value("rope_theta", c.rope_theta);
  c.tie_word_embeddings = j.value("tie_word_embeddings", c.tie_word_embeddings);
  c.attention_bias = j.value("attention_bias", c.attention_bias);
  c.bos_token_id = j.value("bos_token_id", c.bos_token_id);
  c.eos_token_id = j.value("eos_token_id", c.eos_token_id);
  c.pad_token_id = j.value("pad_token_id", c.pad_token_id);
  return c;
}

AceStepDiTConfig load_acestep_dit_config(const std::filesystem::path& config_json) {
  std::ifstream in(config_json, std::ios::binary);
  if (!in) throw std::runtime_error("acestep: cannot open " + config_json.string());
  const auto j = nlohmann::json::parse(in);
  AceStepDiTConfig c;
  c.hidden_size = j.value("hidden_size", c.hidden_size);
  c.intermediate_size = j.value("intermediate_size", c.intermediate_size);
  c.num_hidden_layers = j.value("num_hidden_layers", c.num_hidden_layers);
  c.num_attention_heads = j.value("num_attention_heads", c.num_attention_heads);
  c.num_key_value_heads = j.value("num_key_value_heads", c.num_key_value_heads);
  c.head_dim = j.value("head_dim", c.head_dim);
  c.in_channels = j.value("in_channels", c.in_channels);
  c.audio_acoustic_hidden_dim = j.value("audio_acoustic_hidden_dim", c.audio_acoustic_hidden_dim);
  c.patch_size = j.value("patch_size", c.patch_size);
  c.pool_window_size = j.value("pool_window_size", c.pool_window_size);

  c.encoder_hidden_size = j.value("encoder_hidden_size", c.hidden_size);
  c.encoder_intermediate_size = j.value("encoder_intermediate_size", c.intermediate_size);
  c.encoder_num_attention_heads = j.value("encoder_num_attention_heads", c.num_attention_heads);
  c.encoder_num_key_value_heads = j.value("encoder_num_key_value_heads", c.num_key_value_heads);
  c.num_lyric_encoder_hidden_layers = j.value("num_lyric_encoder_hidden_layers", c.num_lyric_encoder_hidden_layers);
  c.num_timbre_encoder_hidden_layers = j.value("num_timbre_encoder_hidden_layers", c.num_timbre_encoder_hidden_layers);
  c.num_attention_pooler_hidden_layers =
      j.value("num_attention_pooler_hidden_layers", c.num_attention_pooler_hidden_layers);
  c.text_hidden_dim = j.value("text_hidden_dim", c.text_hidden_dim);
  c.timbre_hidden_dim = j.value("timbre_hidden_dim", c.timbre_hidden_dim);
  c.timbre_fix_frame = j.value("timbre_fix_frame", c.timbre_fix_frame);

  c.fsq_dim = j.value("fsq_dim", c.fsq_dim);
  if (j.contains("fsq_input_levels") && j["fsq_input_levels"].is_array()) {
    c.fsq_input_levels = j["fsq_input_levels"].get<std::vector<int>>();
  }
  c.rms_norm_eps = j.value("rms_norm_eps", c.rms_norm_eps);
  c.rope_theta = j.value("rope_theta", c.rope_theta);
  c.max_position_embeddings = j.value("max_position_embeddings", c.max_position_embeddings);
  c.sliding_window = j.value("sliding_window", c.sliding_window);
  c.use_sliding_window = j.value("use_sliding_window", c.use_sliding_window);
  c.is_turbo = j.value("is_turbo", c.is_turbo);
  if (j.contains("encoder_hidden_size")) c.prepend_timbre_special_token = true;
  if (j.contains("auto_map") && j["auto_map"].contains("AutoModel")) {
    if (j["auto_map"]["AutoModel"].get<std::string>().find("xl") != std::string::npos) {
      c.prepend_timbre_special_token = true;
    }
  }
  c.layer_is_sliding.clear();
  if (j.contains("layer_types") && j["layer_types"].is_array()) {
    for (const auto& lt : j["layer_types"]) {
      c.layer_is_sliding.push_back(lt.get<std::string>() == "sliding_attention");
    }
  }
  if (static_cast<int>(c.layer_is_sliding.size()) < c.num_hidden_layers) {
    c.layer_is_sliding.resize(c.num_hidden_layers);
    for (int i = 0; i < c.num_hidden_layers; ++i) {
      c.layer_is_sliding[i] = ((i % 2) == 0);
    }
  }
  return c;
}

}  // namespace h3::acestep
