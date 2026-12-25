// DiffRhythm 2 native text frontend (pure C++20, zero CUDA):
//   - MuQ-MuLan style encoder (XLM-RoBERTa SentencePiece Unigram tokenizer + XLM-RoBERTa encoder + MuQ-MuLan
//     TextTransformer + latent projection + L2 norm -> float[cond_dim], 512-d)
//   - DiffRhythm 2 lyric tokenizer (upstream STRUCT_INFO 500..512 + optional converted g2p phone vocab/lexicon)
// Reads a converted component directory (<model_dir>/text_encoder/) produced by
// tools/convert_diffrhythm2_text_encoder.py. Fails closed on missing/mismatched weights or vocab — never fabricates
// conditioning tensors.
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace h3::diffrhythm2 {

constexpr const char* k_text_encoder_format = "diffrhythm2_mulan_text/1";
constexpr int k_default_cond_dim = 512;

// Upstream ASLP-lab/DiffRhythm2 STRUCT_INFO ids (inference.py).
constexpr std::int32_t k_struct_start = 500;
constexpr std::int32_t k_struct_end = 501;
constexpr std::int32_t k_struct_intro = 502;
constexpr std::int32_t k_struct_verse = 503;
constexpr std::int32_t k_struct_chorus = 504;
constexpr std::int32_t k_struct_outro = 505;
constexpr std::int32_t k_struct_inst = 506;
constexpr std::int32_t k_struct_solo = 507;
constexpr std::int32_t k_struct_bridge = 508;
constexpr std::int32_t k_struct_hook = 509;
constexpr std::int32_t k_struct_break = 510;
constexpr std::int32_t k_struct_stop = 511;
constexpr std::int32_t k_struct_space = 512;

struct RobertaConfig {
  int vocab_size = 250002;
  int hidden_size = 768;
  int num_hidden_layers = 12;
  int num_attention_heads = 12;
  int intermediate_size = 3072;
  int max_position_embeddings = 514;
  int type_vocab_size = 1;
  int pad_token_id = 1;
  int bos_token_id = 0;
  int eos_token_id = 2;
  int unk_token_id = 3;
  float layer_norm_eps = 1e-5f;

  int head_dim() const { return num_attention_heads > 0 ? hidden_size / num_attention_heads : 0; }
};

struct MulanHeadConfig {
  int dim = 768;
  int tf_depth = 8;
  int heads = 8;
  int dim_head = 64;
  int ff_hidden = 2048;  // int(dim * ff_mult * 2 / 3) for GEGLU
  int max_seq_len = 1024;
  bool has_pre_proj = false;
  bool has_cls_token = false;
  bool has_pos_emb = false;
  bool has_final_norm = true;
  bool qk_norm = true;
  float attn_scale = 0.0f;  // <= 0 defaults to dim_head^-0.5
  std::string ff_activation = "geglu";  // "geglu" | "gelu"
  std::string pooling = "mean";         // "mean" | "cls"
  bool l2_norm = true;
  float layer_norm_eps = 1e-5f;
};

struct TextEncoderConfig {
  std::string format = k_text_encoder_format;
  int dim_latent = k_default_cond_dim;
  RobertaConfig roberta;
  MulanHeadConfig mulan;
};

struct TextFrontendStatus {
  bool ready = false;
  std::string error;
  bool lyric_g2p_ready = false;
  std::string lyric_g2p_error;
  TextEncoderConfig config;
};

// Actionable fail-closed messages naming the upstream HuggingFace repos and converter command.
std::string missing_text_encoder_error(const std::filesystem::path& text_encoder_dir, const std::string& detail);
std::string missing_lyric_g2p_error(const std::filesystem::path& text_encoder_dir, const std::string& detail);

TextEncoderConfig load_text_encoder_config(const std::filesystem::path& config_json);

// Header-only validation of <dir>/{config.json,weights.safetensors,tokenizer.json} and optional lyric G2P tables
// without uploading or allocating full model weights. Never throws on missing/invalid files; reports in status.
TextFrontendStatus probe_text_encoder(const std::filesystem::path& text_encoder_dir,
                                      int expected_cond_dim = k_default_cond_dim);

// Returns true if `lyrics` contains any non-empty line that is not a recognized [struct] tag (thus needing G2P).
bool lyrics_need_g2p(std::string_view lyrics);

// Lookup for upstream STRUCT_INFO tags (case-insensitive, e.g. "[verse]" -> 503); returns -1 when unrecognized.
std::int32_t struct_tag_id(std::string_view line);

class TextEncoder {
 public:
  TextEncoder();
  ~TextEncoder();
  TextEncoder(const TextEncoder&) = delete;
  TextEncoder& operator=(const TextEncoder&) = delete;
  TextEncoder(TextEncoder&&) noexcept;
  TextEncoder& operator=(TextEncoder&&) noexcept;

  // Loads and validates config.json, weights.safetensors, tokenizer.json, and optional lyric_vocab/lyric_lexicon.
  void load(const std::filesystem::path& text_encoder_dir, int expected_cond_dim = k_default_cond_dim);
  void release();

  bool loaded() const noexcept;
  bool lyric_g2p_loaded() const noexcept;
  const TextEncoderConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;
  const std::filesystem::path& dir() const noexcept;

  // SentencePiece Unigram tokenization (<s> + pieces + </s>) for testing and diagnostics.
  std::vector<std::int32_t> tokenize_style(std::string_view text) const;

  // Runs XLM-RoBERTa + MuQ-MuLan TextTransformer + latent projection -> float[dim_latent] (512-d).
  std::vector<float> encode_style(std::string_view text) const;

  // Encodes lyrics / instrumental mode into DiffRhythm 2 text_ids in [1, max_token_id].
  // instrumental == true (or empty lyrics) emits [start, stop, inst, stop] = {500, 511, 506, 511}.
  // Non-structure lyric lines require loaded lyric_vocab.json + lyric_lexicon.json and fail closed otherwise.
  std::vector<std::int32_t> encode_lyrics(std::string_view lyrics, bool instrumental, int max_token_id = 1000,
                                          int max_tokens = 8192) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace h3::diffrhythm2
