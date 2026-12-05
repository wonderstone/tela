#include "models/qwen3_tts/config.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>

namespace h3::qwen3_tts {
namespace {

nlohmann::json read_json_file(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("qwen3_tts: cannot open " + path.string());
  return nlohmann::json::parse(in);
}

}  // namespace

std::string ascii_lower(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

ModelConfig load_config(const std::filesystem::path& model_dir) {
  const auto root = read_json_file(model_dir / "config.json");
  ModelConfig cfg;

  const std::string sz = root.value("tts_model_size", "1b7");
  if (sz == "0b6") cfg.size = ModelSize::b0_6;
  else if (sz == "1b7") cfg.size = ModelSize::b1_7;
  else throw std::runtime_error("qwen3_tts: unsupported tts_model_size " + sz);

  const std::string tp = root.value("tts_model_type", "custom_voice");
  if (tp == "custom_voice") cfg.type = ModelType::custom_voice;
  else if (tp == "base") cfg.type = ModelType::base;
  else if (tp == "voice_design") cfg.type = ModelType::voice_design;
  else throw std::runtime_error("qwen3_tts: unsupported tts_model_type " + tp);

  cfg.assistant_token_id = root.value("assistant_token_id", 77091);
  cfg.im_start_token_id = root.value("im_start_token_id", 151644);
  cfg.im_end_token_id = root.value("im_end_token_id", 151645);
  cfg.tts_pad_token_id = root.value("tts_pad_token_id", 151671);
  cfg.tts_bos_token_id = root.value("tts_bos_token_id", 151672);
  cfg.tts_eos_token_id = root.value("tts_eos_token_id", 151673);

  const auto& tc = root.at("talker_config");
  cfg.talker.vocab_size = tc.value("vocab_size", 3072);
  cfg.talker.text_vocab_size = tc.value("text_vocab_size", 151936);
  cfg.talker.hidden_size = tc.value("hidden_size", 2048);
  cfg.talker.text_hidden_size = tc.value("text_hidden_size", 2048);
  cfg.talker.intermediate_size = tc.value("intermediate_size", 6144);
  cfg.talker.num_hidden_layers = tc.value("num_hidden_layers", 28);
  cfg.talker.num_attention_heads = tc.value("num_attention_heads", 16);
  cfg.talker.num_key_value_heads = tc.value("num_key_value_heads", 8);
  cfg.talker.head_dim = tc.value("head_dim", 128);
  cfg.talker.num_code_groups = tc.value("num_code_groups", 16);
  cfg.talker.max_position_embeddings = tc.value("max_position_embeddings", 32768);
  cfg.talker.rms_norm_eps = tc.value("rms_norm_eps", 1e-6f);
  cfg.talker.rope_theta = tc.value("rope_theta", 1000000.0f);

  cfg.talker.codec_pad_id = tc.value("codec_pad_id", 2148);
  cfg.talker.codec_bos_id = tc.value("codec_bos_id", 2149);
  cfg.talker.codec_eos_token_id = tc.value("codec_eos_token_id", 2150);
  cfg.talker.codec_think_id = tc.value("codec_think_id", 2154);
  cfg.talker.codec_nothink_id = tc.value("codec_nothink_id", 2155);
  cfg.talker.codec_think_bos_id = tc.value("codec_think_bos_id", 2156);
  cfg.talker.codec_think_eos_id = tc.value("codec_think_eos_id", 2157);

  if (tc.contains("spk_id") && tc["spk_id"].is_object()) {
    for (const auto& [k, v] : tc["spk_id"].items()) {
      cfg.talker.spk_id.emplace(ascii_lower(k), v.get<int>());
    }
  }
  if (tc.contains("spk_is_dialect") && tc["spk_is_dialect"].is_object()) {
    for (const auto& [k, v] : tc["spk_is_dialect"].items()) {
      if (v.is_string()) cfg.talker.spk_dialect.emplace(ascii_lower(k), ascii_lower(v.get<std::string>()));
    }
  }
  if (tc.contains("codec_language_id") && tc["codec_language_id"].is_object()) {
    for (const auto& [k, v] : tc["codec_language_id"].items()) {
      cfg.talker.codec_language_id.emplace(ascii_lower(k), v.get<int>());
    }
  }

  const auto& cp = tc.at("code_predictor_config");
  cfg.talker.code_predictor.vocab_size = cp.value("vocab_size", 2048);
  cfg.talker.code_predictor.hidden_size = cp.value("hidden_size", 1024);
  cfg.talker.code_predictor.intermediate_size = cp.value("intermediate_size", 3072);
  cfg.talker.code_predictor.num_hidden_layers = cp.value("num_hidden_layers", 5);
  cfg.talker.code_predictor.num_attention_heads = cp.value("num_attention_heads", 16);
  cfg.talker.code_predictor.num_key_value_heads = cp.value("num_key_value_heads", 8);
  cfg.talker.code_predictor.head_dim = cp.value("head_dim", 128);
  cfg.talker.code_predictor.num_code_groups = cp.value("num_code_groups", 16);
  cfg.talker.code_predictor.rms_norm_eps = cp.value("rms_norm_eps", 1e-6f);
  cfg.talker.code_predictor.rope_theta = cp.value("rope_theta", 1000000.0f);

  if (root.contains("speaker_encoder_config") && root["speaker_encoder_config"].is_object()) {
    const auto& sc = root["speaker_encoder_config"];
    cfg.speaker_encoder.enc_dim = sc.value("enc_dim", cfg.talker.hidden_size);
    cfg.speaker_encoder.sample_rate = sc.value("sample_rate", 24000);
    cfg.speaker_encoder.mel_dim = sc.value("mel_dim", 128);
    cfg.speaker_encoder.res2net_scale = sc.value("enc_res2net_scale", 8);
    cfg.speaker_encoder.se_channels = sc.value("enc_se_channels", 128);
    cfg.speaker_encoder.attention_channels = sc.value("enc_attention_channels", 128);
  } else {
    cfg.speaker_encoder.enc_dim = cfg.talker.hidden_size;
  }

  const auto st_cfg_path = model_dir / "speech_tokenizer" / "config.json";
  if (std::filesystem::exists(st_cfg_path)) {
    const auto st = read_json_file(st_cfg_path);
    cfg.vocoder.decode_upsample_rate = st.value("decode_upsample_rate", 1920);
    cfg.vocoder.output_sample_rate = st.value("output_sample_rate", 24000);
    if (st.contains("decoder_config")) {
      const auto& dc = st["decoder_config"];
      cfg.vocoder.latent_dim = dc.value("latent_dim", 1024);
      cfg.vocoder.codebook_dim = dc.value("codebook_dim", 512);
      cfg.vocoder.codebook_size = dc.value("codebook_size", 2048);
      cfg.vocoder.decoder_dim = dc.value("decoder_dim", 1536);
      cfg.vocoder.hidden_size = dc.value("hidden_size", 512);
      cfg.vocoder.intermediate_size = dc.value("intermediate_size", 1024);
      cfg.vocoder.head_dim = dc.value("head_dim", 64);
      cfg.vocoder.num_attention_heads = dc.value("num_attention_heads", 16);
      cfg.vocoder.num_key_value_heads = dc.value("num_key_value_heads", 16);
      cfg.vocoder.num_hidden_layers = dc.value("num_hidden_layers", 8);
      cfg.vocoder.num_quantizers = dc.value("num_quantizers", 16);
      cfg.vocoder.num_semantic_quantizers = dc.value("num_semantic_quantizers", 1);
      cfg.vocoder.sliding_window = dc.value("sliding_window", 72);
      cfg.vocoder.rms_norm_eps = dc.value("rms_norm_eps", 1e-5f);
      cfg.vocoder.rope_theta = dc.value("rope_theta", 10000.0f);
      if (dc.contains("upsample_rates")) cfg.vocoder.upsample_rates = dc["upsample_rates"].get<std::vector<int>>();
      if (dc.contains("upsampling_ratios"))
        cfg.vocoder.upsampling_ratios = dc["upsampling_ratios"].get<std::vector<int>>();
    }
  }

  const auto gen_path = model_dir / "generation_config.json";
  if (std::filesystem::exists(gen_path)) {
    const auto g = read_json_file(gen_path);
    cfg.gen.do_sample = g.value("do_sample", true);
    cfg.gen.top_k = g.value("top_k", 50);
    cfg.gen.top_p = g.value("top_p", 1.0f);
    cfg.gen.temperature = g.value("temperature", 0.9f);
    cfg.gen.repetition_penalty = g.value("repetition_penalty", 1.05f);
    cfg.gen.subtalker_dosample = g.value("subtalker_dosample", true);
    cfg.gen.subtalker_top_k = g.value("subtalker_top_k", 50);
    cfg.gen.subtalker_top_p = g.value("subtalker_top_p", 1.0f);
    cfg.gen.subtalker_temperature = g.value("subtalker_temperature", 0.9f);
    cfg.gen.max_new_tokens = g.value("max_new_tokens", 2048);
  }

  return cfg;
}

int resolve_speaker_id(const ModelConfig& cfg, const std::string& speaker) {
  if (speaker.empty()) return -1;
  const std::string key = ascii_lower(speaker);
  const auto it = cfg.talker.spk_id.find(key);
  if (it == cfg.talker.spk_id.end()) {
    throw std::invalid_argument("qwen3_tts: unsupported speaker '" + speaker + "'");
  }
  return it->second;
}

int resolve_language_id(const ModelConfig& cfg, const std::string& language, const std::string& speaker) {
  std::string lang = language.empty() ? std::string("auto") : ascii_lower(language);
  const std::string spk = ascii_lower(speaker);
  if ((lang == "chinese" || lang == "auto") && !spk.empty()) {
    if (const auto dit = cfg.talker.spk_dialect.find(spk); dit != cfg.talker.spk_dialect.end()) {
      lang = dit->second;
    }
  }
  if (lang == "auto") return -1;
  const auto it = cfg.talker.codec_language_id.find(lang);
  if (it == cfg.talker.codec_language_id.end()) {
    throw std::invalid_argument("qwen3_tts: unsupported language '" + language + "'");
  }
  return it->second;
}

}  // namespace h3::qwen3_tts
