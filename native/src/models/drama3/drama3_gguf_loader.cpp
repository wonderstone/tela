#include "models/drama3/drama3_gguf_loader.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace h3::drama3 {

namespace {

int require_positive_int_kv(const Drama3WeightStore& store, std::string_view key) {
  const auto val = store.metadata_u64(key);
  if (!val || *val == 0 || *val > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("drama3 loader: missing or invalid positive integer KV '" +
                             std::string(key) + "'");
  }
  return static_cast<int>(*val);
}

int optional_positive_int_kv(const Drama3WeightStore& store, std::string_view key, int fallback) {
  if (!store.has_metadata(key)) return fallback;
  return require_positive_int_kv(store, key);
}

std::uint32_t require_u32_kv(const Drama3WeightStore& store, std::string_view key) {
  const auto val = store.metadata_u64(key);
  if (!val || *val > static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
    throw std::runtime_error("drama3 loader: missing or invalid u32 KV '" + std::string(key) + "'");
  }
  return static_cast<std::uint32_t>(*val);
}

double optional_positive_f64_kv(const Drama3WeightStore& store, std::string_view key,
                                double fallback) {
  if (!store.has_metadata(key)) return fallback;
  const auto val = store.metadata_f64(key);
  if (!val || !std::isfinite(*val) || *val <= 0.0) {
    throw std::runtime_error("drama3 loader: invalid positive float KV '" + std::string(key) + "'");
  }
  return *val;
}

const TensorDesc* find_any(const Drama3WeightStore& store, std::string_view primary,
                           std::string_view alt) noexcept {
  if (const TensorDesc* t = store.find_tensor(primary)) return t;
  return store.find_tensor(alt);
}

const TensorDesc& require_any(const Drama3WeightStore& store, std::string_view primary,
                              std::string_view alt) {
  if (const TensorDesc* t = find_any(store, primary, alt)) return *t;
  throw std::runtime_error("drama3 loader: missing required tensor '" + std::string(primary) +
                           "' (or '" + std::string(alt) + "')");
}

void require_rank(const TensorDesc& t, std::size_t expected_rank) {
  if (t.shape.size() != expected_rank) {
    throw std::runtime_error("drama3 loader: tensor '" + t.name + "' expected rank " +
                             std::to_string(expected_rank) + ", got " +
                             std::to_string(t.shape.size()));
  }
}

void require_1d(const TensorDesc& t, std::int64_t d0) {
  require_rank(t, 1u);
  if (t.shape[0] != d0) {
    throw std::runtime_error("drama3 loader: tensor '" + t.name + "' expected shape [" +
                             std::to_string(d0) + "], got [" + std::to_string(t.shape[0]) + "]");
  }
}

void require_numel(const TensorDesc& t, std::int64_t expected_numel) {
  if (expected_numel <= 0 || t.numel() != static_cast<std::uint64_t>(expected_numel)) {
    throw std::runtime_error("drama3 loader: tensor '" + t.name + "' expected numel " +
                             std::to_string(expected_numel) + ", got " +
                             std::to_string(t.numel()));
  }
}

void require_2d(const TensorDesc& t, std::int64_t d0, std::int64_t d1) {
  require_rank(t, 2u);
  if (t.shape[0] != d0 || t.shape[1] != d1) {
    throw std::runtime_error("drama3 loader: tensor '" + t.name + "' expected shape [" +
                             std::to_string(d0) + ", " + std::to_string(d1) + "], got [" +
                             std::to_string(t.shape[0]) + ", " + std::to_string(t.shape[1]) + "]");
  }
}

void require_3d(const TensorDesc& t, std::int64_t d0, std::int64_t d1, std::int64_t d2) {
  require_rank(t, 3u);
  if (t.shape[0] != d0 || t.shape[1] != d1 || t.shape[2] != d2) {
    throw std::runtime_error("drama3 loader: tensor '" + t.name + "' expected shape [" +
                             std::to_string(d0) + ", " + std::to_string(d1) + ", " +
                             std::to_string(d2) + "], got [" + std::to_string(t.shape[0]) + ", " +
                             std::to_string(t.shape[1]) + ", " + std::to_string(t.shape[2]) + "]");
  }
}

std::map<std::string, std::size_t> build_dtype_histogram(const Drama3WeightStore& store) {
  std::map<std::string, std::size_t> hist;
  for (const TensorDesc& t : store.tensors()) {
    ++hist[std::string(tensor_type_name(t.type))];
  }
  return hist;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8u);
  for (unsigned char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (c < 0x20u) {
          static constexpr char k_hex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(k_hex[(c >> 4) & 0xFu]);
          out.push_back(k_hex[c & 0xFu]);
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

void write_dtype_map_json(std::ostringstream& os, const std::map<std::string, std::size_t>& m) {
  os << "{";
  bool first = true;
  for (const auto& kv : m) {
    if (!first) os << ", ";
    first = false;
    os << "\"" << json_escape(kv.first) << "\": " << kv.second;
  }
  os << "}";
}

int infer_head_dim(int q_dim, int kv_dim, int fallback_head_dim) {
  if (fallback_head_dim > 0 && q_dim % fallback_head_dim == 0 && kv_dim % fallback_head_dim == 0) {
    return fallback_head_dim;
  }
  for (int cand : {128, 64, 32, 16, 8, 4}) {
    if (q_dim % cand == 0 && kv_dim % cand == 0) return cand;
  }
  throw std::runtime_error("drama3 loader: cannot infer valid even head_dim for q_dim=" +
                           std::to_string(q_dim) + ", kv_dim=" + std::to_string(kv_dim));
}

int scan_max_block_index(const Drama3WeightStore& store, std::string_view prefix) {
  int max_idx = -1;
  for (const TensorDesc& t : store.tensors()) {
    if (t.name.size() <= prefix.size() || t.name.compare(0, prefix.size(), prefix) != 0) {
      continue;
    }
    const std::size_t start = prefix.size();
    std::size_t end = start;
    while (end < t.name.size() && t.name[end] >= '0' && t.name[end] <= '9') {
      ++end;
    }
    if (end == start || end >= t.name.size() || t.name[end] != '.') {
      throw std::runtime_error("drama3 loader: malformed block tensor name '" + t.name + "'");
    }
    const long idx = std::stol(t.name.substr(start, end - start));
    if (idx < 0 || idx > 10000L) {
      throw std::runtime_error("drama3 loader: implausible block index in '" + t.name + "'");
    }
    if (static_cast<int>(idx) > max_idx) {
      max_idx = static_cast<int>(idx);
    }
  }
  return max_idx;
}

}  // namespace

Drama3MainSchema parse_and_validate_main_gguf(const Drama3WeightStore& store) {
  Drama3MainSchema schema;
  auto& cfg = schema.config;

  const auto arch = store.metadata_string("general.architecture");
  if (!arch || *arch != k_drama3_main_arch) {
    throw std::runtime_error("drama3 loader: main GGUF general.architecture must be '" +
                             std::string(k_drama3_main_arch) + "', got '" +
                             (arch ? *arch : "<missing>") + "'");
  }
  cfg.architecture = *arch;

  cfg.block_count = require_positive_int_kv(store, "qwen35moe.block_count");
  cfg.embedding_length = require_positive_int_kv(store, "qwen35moe.embedding_length");
  cfg.feed_forward_length = require_positive_int_kv(store, "qwen35moe.feed_forward_length");
  cfg.expert_count = require_positive_int_kv(store, "qwen35moe.expert_count");
  cfg.expert_used_count = require_positive_int_kv(store, "qwen35moe.expert_used_count");
  if (cfg.expert_used_count > cfg.expert_count) {
    throw std::runtime_error("drama3 loader: expert_used_count exceeds expert_count");
  }
  cfg.expert_feed_forward_length =
      require_positive_int_kv(store, "qwen35moe.expert_feed_forward_length");
  cfg.expert_shared_feed_forward_length =
      require_positive_int_kv(store, "qwen35moe.expert_shared_feed_forward_length");

  cfg.full_attention_interval =
      optional_positive_int_kv(store, "qwen35moe.full_attention_interval", 4);
  cfg.head_count = require_positive_int_kv(store, "qwen35moe.attention.head_count");
  cfg.head_count_kv = require_positive_int_kv(store, "qwen35moe.attention.head_count_kv");
  if (cfg.head_count % cfg.head_count_kv != 0) {
    throw std::runtime_error("drama3 loader: head_count must be divisible by head_count_kv");
  }
  cfg.key_length = require_positive_int_kv(store, "qwen35moe.attention.key_length");
  cfg.value_length = require_positive_int_kv(store, "qwen35moe.attention.value_length");
  cfg.rope_dimension_count =
      optional_positive_int_kv(store, "qwen35moe.rope.dimension_count", cfg.key_length);
  if (cfg.rope_dimension_count % 2 != 0 || cfg.rope_dimension_count > cfg.key_length) {
    throw std::runtime_error("drama3 loader: invalid rope.dimension_count");
  }
  cfg.rope_freq_base = optional_positive_f64_kv(store, "qwen35moe.rope.freq_base", 10000000.0);
  cfg.rms_norm_eps = static_cast<float>(
      optional_positive_f64_kv(store, "qwen35moe.attention.layer_norm_rms_epsilon", 1e-6));

  cfg.ssm_conv_kernel = require_positive_int_kv(store, "qwen35moe.ssm.conv_kernel");
  cfg.ssm_state_size = require_positive_int_kv(store, "qwen35moe.ssm.state_size");
  cfg.ssm_group_count = require_positive_int_kv(store, "qwen35moe.ssm.group_count");
  cfg.ssm_time_step_rank = require_positive_int_kv(store, "qwen35moe.ssm.time_step_rank");
  cfg.ssm_inner_size = require_positive_int_kv(store, "qwen35moe.ssm.inner_size");
  if (cfg.ssm_inner_size % cfg.ssm_time_step_rank != 0) {
    throw std::runtime_error("drama3 loader: ssm.inner_size must be divisible by ssm.time_step_rank");
  }

  const auto tok_model = store.metadata_string("tokenizer.ggml.model");
  if (!tok_model || tok_model->empty()) {
    throw std::runtime_error("drama3 loader: missing required KV 'tokenizer.ggml.model'");
  }
  if (*tok_model != "gpt2") {
    throw std::runtime_error("drama3 loader: unsupported tokenizer.ggml.model '" + *tok_model +
                             "' (expected 'gpt2')");
  }
  cfg.tokenizer_model = *tok_model;
  cfg.tokenizer_pre = store.metadata_string("tokenizer.ggml.pre").value_or("qwen35");
  cfg.eos_token_id = require_u32_kv(store, "tokenizer.ggml.eos_token_id");
  if (store.has_metadata("tokenizer.ggml.padding_token_id")) {
    cfg.padding_token_id = require_u32_kv(store, "tokenizer.ggml.padding_token_id");
    cfg.has_padding_token_id = true;
  }

  schema.token_embd = &store.require_tensor("token_embd.weight");
  require_rank(*schema.token_embd, 2u);
  if (schema.token_embd->shape[1] != cfg.embedding_length) {
    throw std::runtime_error("drama3 loader: token_embd.weight hidden dim mismatch");
  }
  if (schema.token_embd->shape[0] <= 0 ||
      schema.token_embd->shape[0] > static_cast<std::int64_t>(std::numeric_limits<int>::max())) {
    throw std::runtime_error("drama3 loader: invalid token_embd.weight vocab size");
  }
  cfg.vocab_size = static_cast<int>(schema.token_embd->shape[0]);
  if (cfg.eos_token_id >= static_cast<std::uint32_t>(cfg.vocab_size)) {
    throw std::runtime_error("drama3 loader: eos_token_id out of vocab_size bounds");
  }
  if (cfg.has_padding_token_id &&
      cfg.padding_token_id >= static_cast<std::uint32_t>(cfg.vocab_size)) {
    throw std::runtime_error("drama3 loader: padding_token_id out of vocab_size bounds");
  }
  const MetadataValue* tok_arr = store.find_metadata("tokenizer.ggml.tokens");
  if (!tok_arr || tok_arr->type != MetadataType::array ||
      tok_arr->array_elem_type != MetadataType::string) {
    throw std::runtime_error(
        "drama3 loader: missing or invalid required string array 'tokenizer.ggml.tokens'");
  }
  if (tok_arr->array_count != static_cast<std::uint64_t>(cfg.vocab_size)) {
    throw std::runtime_error("drama3 loader: tokenizer.ggml.tokens count (" +
                             std::to_string(tok_arr->array_count) +
                             ") disagrees with token_embd.weight vocab_size (" +
                             std::to_string(cfg.vocab_size) + ")");
  }
  const MetadataValue* merges_arr = store.find_metadata("tokenizer.ggml.merges");
  if (!merges_arr || merges_arr->type != MetadataType::array ||
      merges_arr->array_elem_type != MetadataType::string) {
    throw std::runtime_error(
        "drama3 loader: missing or invalid required string array 'tokenizer.ggml.merges'");
  }

  schema.output_norm = &store.require_tensor("output_norm.weight");
  require_1d(*schema.output_norm, cfg.embedding_length);

  schema.output = &store.require_tensor("output.weight");
  require_2d(*schema.output, cfg.vocab_size, cfg.embedding_length);

  schema.blocks.resize(static_cast<std::size_t>(cfg.block_count));
  const std::int64_t H = cfg.embedding_length;
  const std::int64_t q_dim = static_cast<std::int64_t>(cfg.head_count) * cfg.key_length;
  const std::int64_t k_dim = static_cast<std::int64_t>(cfg.head_count_kv) * cfg.key_length;
  const std::int64_t v_dim = static_cast<std::int64_t>(cfg.head_count_kv) * cfg.value_length;
  const std::int64_t attn_out_in = static_cast<std::int64_t>(cfg.head_count) * cfg.value_length;

  for (int i = 0; i < cfg.block_count; ++i) {
    auto& blk = schema.blocks[static_cast<std::size_t>(i)];
    blk.block_index = i;
    const std::string p = "blk." + std::to_string(i) + ".";

    blk.attn_norm = &store.require_tensor(p + "attn_norm.weight");
    require_1d(*blk.attn_norm, H);
    blk.post_attention_norm = &store.require_tensor(p + "post_attention_norm.weight");
    require_1d(*blk.post_attention_norm, H);

    const bool has_full_q = store.find_tensor(p + "attn_q.weight") != nullptr;
    const bool has_ssm_out = store.find_tensor(p + "ssm_out.weight") != nullptr;
    if (has_full_q == has_ssm_out) {
      throw std::runtime_error("drama3 loader: block " + std::to_string(i) +
                               " must be strictly either Full Attention (attn_q.weight) or "
                               "Gated DeltaNet SSM (ssm_out.weight)");
    }

    blk.is_full_attention = has_full_q;
    if (blk.is_full_attention) {
      ++schema.full_attn_block_count;
      blk.attn_q = &store.require_tensor(p + "attn_q.weight");
      require_rank(*blk.attn_q, 2u);
      if (blk.attn_q->shape[1] != H ||
          (blk.attn_q->shape[0] != q_dim && blk.attn_q->shape[0] != 2 * q_dim)) {
        throw std::runtime_error("drama3 loader: invalid attn_q.weight shape at block " +
                                 std::to_string(i));
      }
      blk.attn_q_gated = (blk.attn_q->shape[0] == 2 * q_dim);

      blk.attn_k = &store.require_tensor(p + "attn_k.weight");
      require_2d(*blk.attn_k, k_dim, H);
      blk.attn_v = &store.require_tensor(p + "attn_v.weight");
      require_2d(*blk.attn_v, v_dim, H);
      blk.attn_output = &store.require_tensor(p + "attn_output.weight");
      require_2d(*blk.attn_output, H, attn_out_in);
      blk.attn_q_norm = &store.require_tensor(p + "attn_q_norm.weight");
      require_1d(*blk.attn_q_norm, cfg.key_length);
      blk.attn_k_norm = &store.require_tensor(p + "attn_k_norm.weight");
      require_1d(*blk.attn_k_norm, cfg.key_length);
    } else {
      ++schema.ssm_block_count;
      blk.attn_qkv = &store.require_tensor(p + "attn_qkv.weight");
      require_rank(*blk.attn_qkv, 2u);
      if (blk.attn_qkv->shape[1] != H) {
        throw std::runtime_error("drama3 loader: invalid attn_qkv.weight hidden dim at block " +
                                 std::to_string(i));
      }
      const std::int64_t qkv_channels = blk.attn_qkv->shape[0];
      const std::int64_t min_qkv =
          static_cast<std::int64_t>(cfg.ssm_inner_size) +
          2 * static_cast<std::int64_t>(cfg.ssm_group_count) * cfg.ssm_state_size;
      if (qkv_channels != min_qkv) {
        throw std::runtime_error("drama3 loader: attn_qkv.weight rows (" +
                                 std::to_string(qkv_channels) +
                                 ") mismatch ssm_inner + 2*groups*state (" +
                                 std::to_string(min_qkv) + ") at block " + std::to_string(i));
      }

      blk.attn_gate = &store.require_tensor(p + "attn_gate.weight");
      require_2d(*blk.attn_gate, cfg.ssm_inner_size, H);

      blk.ssm_a = &require_any(store, p + "ssm_a", p + "ssm_a.weight");
      require_numel(*blk.ssm_a, cfg.ssm_time_step_rank);

      blk.ssm_alpha = &store.require_tensor(p + "ssm_alpha.weight");
      require_2d(*blk.ssm_alpha, cfg.ssm_time_step_rank, H);

      blk.ssm_beta = &store.require_tensor(p + "ssm_beta.weight");
      require_2d(*blk.ssm_beta, cfg.ssm_time_step_rank, H);

      blk.ssm_conv1d = &store.require_tensor(p + "ssm_conv1d.weight");
      if (blk.ssm_conv1d->shape.size() == 2u) {
        require_2d(*blk.ssm_conv1d, qkv_channels, cfg.ssm_conv_kernel);
      } else if (blk.ssm_conv1d->shape.size() == 3u) {
        require_3d(*blk.ssm_conv1d, qkv_channels, 1, cfg.ssm_conv_kernel);
      } else {
        throw std::runtime_error("drama3 loader: invalid ssm_conv1d.weight rank at block " +
                                 std::to_string(i));
      }

      blk.ssm_dt = &require_any(store, p + "ssm_dt.bias", p + "ssm_dt.weight");
      require_numel(*blk.ssm_dt, cfg.ssm_time_step_rank);

      blk.ssm_norm = &store.require_tensor(p + "ssm_norm.weight");
      const std::int64_t head_v_dim = cfg.ssm_inner_size / cfg.ssm_time_step_rank;
      if (blk.ssm_norm->numel() != static_cast<std::uint64_t>(head_v_dim) &&
          blk.ssm_norm->numel() != static_cast<std::uint64_t>(cfg.ssm_state_size) &&
          blk.ssm_norm->numel() != static_cast<std::uint64_t>(cfg.ssm_inner_size)) {
        throw std::runtime_error("drama3 loader: invalid ssm_norm.weight numel at block " +
                                 std::to_string(i));
      }

      blk.ssm_out = &store.require_tensor(p + "ssm_out.weight");
      require_2d(*blk.ssm_out, H, cfg.ssm_inner_size);
    }

    blk.ffn_gate_inp = &store.require_tensor(p + "ffn_gate_inp.weight");
    require_2d(*blk.ffn_gate_inp, cfg.expert_count, H);

    blk.ffn_gate_exps = &store.require_tensor(p + "ffn_gate_exps.weight");
    require_3d(*blk.ffn_gate_exps, cfg.expert_count, cfg.expert_feed_forward_length, H);

    blk.ffn_up_exps = &store.require_tensor(p + "ffn_up_exps.weight");
    require_3d(*blk.ffn_up_exps, cfg.expert_count, cfg.expert_feed_forward_length, H);

    blk.ffn_down_exps = &store.require_tensor(p + "ffn_down_exps.weight");
    require_3d(*blk.ffn_down_exps, cfg.expert_count, H, cfg.expert_feed_forward_length);

    blk.ffn_gate_shexp = &store.require_tensor(p + "ffn_gate_shexp.weight");
    require_2d(*blk.ffn_gate_shexp, cfg.expert_shared_feed_forward_length, H);

    blk.ffn_up_shexp = &store.require_tensor(p + "ffn_up_shexp.weight");
    require_2d(*blk.ffn_up_shexp, cfg.expert_shared_feed_forward_length, H);

    blk.ffn_down_shexp = &store.require_tensor(p + "ffn_down_shexp.weight");
    require_2d(*blk.ffn_down_shexp, H, cfg.expert_shared_feed_forward_length);

    blk.ffn_gate_inp_shexp = &store.require_tensor(p + "ffn_gate_inp_shexp.weight");
    require_numel(*blk.ffn_gate_inp_shexp, H);
  }

  const int max_main_blk = scan_max_block_index(store, "blk.");
  if (max_main_blk + 1 != cfg.block_count) {
    throw std::runtime_error("drama3 loader: main blk.* max index (" +
                             std::to_string(max_main_blk) + ") disagrees with block_count (" +
                             std::to_string(cfg.block_count) + ")");
  }

  schema.dtype_counts = build_dtype_histogram(store);
  return schema;
}

Drama3MmprojSchema parse_and_validate_mmproj_gguf(const Drama3WeightStore& store) {
  Drama3MmprojSchema schema;
  auto& cfg = schema.config;

  const auto proj_type = store.metadata_string("clip.gen.audio.projector_type");
  if (!proj_type || *proj_type != k_drama3_mmproj_type) {
    throw std::runtime_error("drama3 loader: mmproj clip.gen.audio.projector_type must be '" +
                             std::string(k_drama3_mmproj_type) + "', got '" +
                             (proj_type ? *proj_type : "<missing>") + "'");
  }
  cfg.projector_type = *proj_type;
  cfg.sample_rate_hz = optional_positive_int_kv(store, "clip.gen.audio.sample_rate", 44100);
  if (store.has_metadata("clip.gen.audio.attention.layer_norm_epsilon")) {
    cfg.rms_norm_eps = static_cast<float>(
        optional_positive_f64_kv(store, "clip.gen.audio.attention.layer_norm_epsilon", 1e-6));
  } else {
    cfg.rms_norm_eps =
        static_cast<float>(optional_positive_f64_kv(store, "clip.gen.audio.rms_norm_eps", 1e-6));
  }
  cfg.wav_tfm_rms_norm_eps = static_cast<float>(
      optional_positive_f64_kv(store, "clip.gen.audio.wav.tfm.rms_norm_eps", 1e-5));
  cfg.wav_tfm_swa = optional_positive_int_kv(store, "clip.gen.audio.wav.tfm.swa", 128);
  cfg.code_rope_dim = optional_positive_int_kv(store, "clip.gen.audio.code.rope_dim", 64);
  cfg.code_rope_freq_base =
      optional_positive_f64_kv(store, "clip.gen.audio.code.rope_freq_base", 10000000.0);
  cfg.rope_freq_base = optional_positive_f64_kv(store, "clip.gen.audio.rope_freq_base", 10000.0);

  // ---- 1. Codebook-MTP (a.gen.code.*) ----
  schema.code_embd = &store.require_tensor("a.gen.code.embd.weight");
  require_rank(*schema.code_embd, 3u);
  cfg.num_codebooks = static_cast<int>(schema.code_embd->shape[0]);
  cfg.code_vocab_size = static_cast<int>(schema.code_embd->shape[1]);
  cfg.code_hidden_size = static_cast<int>(schema.code_embd->shape[2]);
  if (cfg.num_codebooks < 2 || cfg.code_vocab_size <= 0 || cfg.code_hidden_size <= 0) {
    throw std::runtime_error("drama3 loader: invalid a.gen.code.embd.weight dimensions");
  }
  cfg.num_residual_codebooks = cfg.num_codebooks - 1;

  schema.code_out_embd = &store.require_tensor("a.gen.code.out_embd.weight");
  require_2d(*schema.code_out_embd, cfg.code_vocab_size, cfg.code_hidden_size);

  schema.code_head = &store.require_tensor("a.gen.code.head.weight");
  require_3d(*schema.code_head, cfg.num_residual_codebooks, cfg.code_vocab_size,
             cfg.code_hidden_size);

  const int scanned_code_count = scan_max_block_index(store, "a.gen.code.blk.") + 1;
  int expected_code_count = 0;
  const bool has_std_code_count = store.has_metadata("clip.gen.audio.block_count");
  const bool has_alt_code_count = store.has_metadata("clip.gen.audio.code.block_count");
  if (has_std_code_count) {
    expected_code_count = require_positive_int_kv(store, "clip.gen.audio.block_count");
    if (has_alt_code_count) {
      const int alt = require_positive_int_kv(store, "clip.gen.audio.code.block_count");
      if (alt != expected_code_count) {
        throw std::runtime_error(
            "drama3 loader: clip.gen.audio.block_count disagrees with "
            "clip.gen.audio.code.block_count");
      }
    }
  } else if (has_alt_code_count) {
    expected_code_count = require_positive_int_kv(store, "clip.gen.audio.code.block_count");
  }

  const int code_blk_count =
      (expected_code_count > 0) ? expected_code_count : scanned_code_count;
  if (code_blk_count <= 0) {
    throw std::runtime_error("drama3 loader: no a.gen.code.blk.* transformer blocks found");
  }
  if (expected_code_count > 0 && scanned_code_count != expected_code_count) {
    throw std::runtime_error("drama3 loader: a.gen.code.blk.* count (" +
                             std::to_string(scanned_code_count) +
                             ") disagrees with metadata block_count (" +
                             std::to_string(expected_code_count) + ")");
  }
  if (code_blk_count < cfg.num_residual_codebooks) {
    throw std::runtime_error("drama3 loader: code_block_count (" +
                             std::to_string(code_blk_count) +
                             ") is smaller than num_residual_codebooks (" +
                             std::to_string(cfg.num_residual_codebooks) + ")");
  }
  cfg.code_block_count = code_blk_count;

  schema.code_blocks.resize(static_cast<std::size_t>(code_blk_count));
  for (int b = 0; b < code_blk_count; ++b) {
    auto& blk = schema.code_blocks[static_cast<std::size_t>(b)];
    blk.block_index = b;
    const std::string p = "a.gen.code.blk." + std::to_string(b) + ".";

    blk.embd = &store.require_tensor(p + "embd.weight");
    require_rank(*blk.embd, 2u);
    if (blk.embd->shape[1] != cfg.code_hidden_size || blk.embd->shape[0] <= 0) {
      throw std::runtime_error("drama3 loader: invalid shape for " + blk.embd->name);
    }

    blk.eh_proj = &store.require_tensor(p + "eh_proj.weight");
    require_rank(*blk.eh_proj, 2u);
    if (blk.eh_proj->shape[0] != cfg.code_hidden_size ||
        (blk.eh_proj->shape[1] != cfg.code_hidden_size &&
         blk.eh_proj->shape[1] != 2 * cfg.code_hidden_size)) {
      throw std::runtime_error("drama3 loader: invalid shape for " + blk.eh_proj->name);
    }
    blk.eh_proj_concat = (blk.eh_proj->shape[1] == 2 * cfg.code_hidden_size);

    blk.enorm = &store.require_tensor(p + "enorm.weight");
    require_1d(*blk.enorm, cfg.code_hidden_size);
    blk.hnorm = &store.require_tensor(p + "hnorm.weight");
    require_1d(*blk.hnorm, cfg.code_hidden_size);
    blk.out_norm = &store.require_tensor(p + "out_norm.weight");
    require_1d(*blk.out_norm, cfg.code_hidden_size);
    blk.ln1 = &store.require_tensor(p + "ln1.weight");
    require_1d(*blk.ln1, cfg.code_hidden_size);
    blk.ln2 = &store.require_tensor(p + "ln2.weight");
    require_1d(*blk.ln2, cfg.code_hidden_size);

    blk.attn_q = &store.require_tensor(p + "attn_q.weight");
    require_rank(*blk.attn_q, 2u);
    if (blk.attn_q->shape[1] != cfg.code_hidden_size) {
      throw std::runtime_error("drama3 loader: invalid attn_q hidden dim in " + blk.attn_q->name);
    }
    blk.q_dim = static_cast<int>(blk.attn_q->shape[0]);

    blk.attn_k = &store.require_tensor(p + "attn_k.weight");
    require_rank(*blk.attn_k, 2u);
    if (blk.attn_k->shape[1] != cfg.code_hidden_size) {
      throw std::runtime_error("drama3 loader: invalid attn_k hidden dim in " + blk.attn_k->name);
    }
    blk.kv_dim = static_cast<int>(blk.attn_k->shape[0]);
    if (blk.q_dim % blk.kv_dim != 0) {
      throw std::runtime_error("drama3 loader: q_dim not divisible by kv_dim in code block " +
                               std::to_string(b));
    }

    blk.attn_v = &store.require_tensor(p + "attn_v.weight");
    require_2d(*blk.attn_v, blk.kv_dim, cfg.code_hidden_size);
    blk.attn_out = &store.require_tensor(p + "attn_out.weight");
    require_2d(*blk.attn_out, cfg.code_hidden_size, blk.q_dim);

    blk.attn_gate = &store.require_tensor(p + "attn_gate.weight");
    require_rank(*blk.attn_gate, 2u);
    if (blk.attn_gate->shape[1] != cfg.code_hidden_size ||
        (blk.attn_gate->shape[0] != blk.q_dim && blk.attn_gate->shape[0] != cfg.code_hidden_size)) {
      throw std::runtime_error("drama3 loader: invalid shape for " + blk.attn_gate->name);
    }

    blk.attn_q_norm = &store.require_tensor(p + "attn_q_norm.weight");
    require_rank(*blk.attn_q_norm, 1u);
    blk.head_dim = static_cast<int>(blk.attn_q_norm->shape[0]);
    if (blk.head_dim <= 0 || blk.head_dim % 2 != 0 || blk.q_dim % blk.head_dim != 0 ||
        blk.kv_dim % blk.head_dim != 0) {
      throw std::runtime_error("drama3 loader: invalid head_dim from " + blk.attn_q_norm->name);
    }
    blk.attn_k_norm = &store.require_tensor(p + "attn_k_norm.weight");
    require_1d(*blk.attn_k_norm, blk.head_dim);

    blk.ffn_gate = &store.require_tensor(p + "ffn_gate.weight");
    require_rank(*blk.ffn_gate, 2u);
    if (blk.ffn_gate->shape[1] != cfg.code_hidden_size) {
      throw std::runtime_error("drama3 loader: invalid shape for " + blk.ffn_gate->name);
    }
    blk.ffn_dim = static_cast<int>(blk.ffn_gate->shape[0]);
    blk.ffn_up = &store.require_tensor(p + "ffn_up.weight");
    require_2d(*blk.ffn_up, blk.ffn_dim, cfg.code_hidden_size);
    blk.ffn_down = &store.require_tensor(p + "ffn_down.weight");
    require_2d(*blk.ffn_down, cfg.code_hidden_size, blk.ffn_dim);
  }

  // ---- 2. Fish DAC Quantizer Codebooks (a.gen.wav.quant.*) ----
  schema.wav_first_codebook = &store.require_tensor("a.gen.wav.quant.first.codebook.weight");
  require_rank(*schema.wav_first_codebook, 2u);
  cfg.wav_first_codebook_size = static_cast<int>(schema.wav_first_codebook->shape[0]);
  cfg.wav_latent_dim = static_cast<int>(schema.wav_first_codebook->shape[1]);

  schema.wav_rest_codebook = &store.require_tensor("a.gen.wav.quant.rest.codebook.weight");
  require_rank(*schema.wav_rest_codebook, 3u);
  cfg.wav_num_rest_codebooks = static_cast<int>(schema.wav_rest_codebook->shape[0]);
  cfg.wav_rest_codebook_size = static_cast<int>(schema.wav_rest_codebook->shape[1]);
  if (schema.wav_rest_codebook->shape[2] != cfg.wav_latent_dim) {
    throw std::runtime_error("drama3 loader: quant.rest.codebook latent_dim mismatch");
  }
  if (1 + cfg.wav_num_rest_codebooks != cfg.num_codebooks) {
    throw std::runtime_error("drama3 loader: quantizer codebook count (" +
                             std::to_string(1 + cfg.wav_num_rest_codebooks) +
                             ") mismatches code.embd num_codebooks (" +
                             std::to_string(cfg.num_codebooks) + ")");
  }

  // ---- 3. Pre-DAC Transformer (a.gen.wav.tfm.*) ----
  const int scanned_tfm_count = scan_max_block_index(store, "a.gen.wav.tfm.blk.") + 1;
  int tfm_count = scanned_tfm_count;
  if (store.has_metadata("clip.gen.audio.wav.tfm.block_count")) {
    const int expected = require_positive_int_kv(store, "clip.gen.audio.wav.tfm.block_count");
    if (expected != scanned_tfm_count) {
      throw std::runtime_error("drama3 loader: a.gen.wav.tfm.blk.* count (" +
                               std::to_string(scanned_tfm_count) +
                               ") disagrees with metadata (" + std::to_string(expected) + ")");
    }
    tfm_count = expected;
  }
  if (tfm_count <= 0) {
    throw std::runtime_error("drama3 loader: no a.gen.wav.tfm.blk.* blocks found");
  }
  cfg.wav_tfm_block_count = tfm_count;
  schema.wav_tfm_blocks.resize(static_cast<std::size_t>(tfm_count));
  const int D = cfg.wav_latent_dim;
  for (int b = 0; b < tfm_count; ++b) {
    auto& tb = schema.wav_tfm_blocks[static_cast<std::size_t>(b)];
    tb.block_index = b;
    const std::string p = "a.gen.wav.tfm.blk." + std::to_string(b) + ".";

    tb.ln1 = &store.require_tensor(p + "ln1.weight");
    require_1d(*tb.ln1, D);
    tb.ls1 = &require_any(store, p + "ls1.weight", p + "ls1");
    require_1d(*tb.ls1, D);

    tb.attn_q = &store.require_tensor(p + "attn_q.weight");
    require_rank(*tb.attn_q, 2u);
    if (tb.attn_q->shape[1] != D) {
      throw std::runtime_error("drama3 loader: invalid wav.tfm attn_q dim at block " +
                               std::to_string(b));
    }
    tb.q_dim = static_cast<int>(tb.attn_q->shape[0]);

    tb.attn_k = &store.require_tensor(p + "attn_k.weight");
    require_rank(*tb.attn_k, 2u);
    if (tb.attn_k->shape[1] != D) {
      throw std::runtime_error("drama3 loader: invalid wav.tfm attn_k dim at block " +
                               std::to_string(b));
    }
    tb.kv_dim = static_cast<int>(tb.attn_k->shape[0]);
    if (tb.q_dim % tb.kv_dim != 0) {
      throw std::runtime_error("drama3 loader: wav.tfm q_dim not divisible by kv_dim");
    }

    tb.attn_v = &store.require_tensor(p + "attn_v.weight");
    require_2d(*tb.attn_v, tb.kv_dim, D);
    tb.attn_out = &store.require_tensor(p + "attn_out.weight");
    require_2d(*tb.attn_out, D, tb.q_dim);

    tb.ln2 = &store.require_tensor(p + "ln2.weight");
    require_1d(*tb.ln2, D);
    tb.ls2 = &require_any(store, p + "ls2.weight", p + "ls2");
    require_1d(*tb.ls2, D);

    tb.ffn_gate = &store.require_tensor(p + "ffn_gate.weight");
    require_rank(*tb.ffn_gate, 2u);
    if (tb.ffn_gate->shape[1] != D) {
      throw std::runtime_error("drama3 loader: invalid wav.tfm ffn_gate dim");
    }
    tb.ffn_dim = static_cast<int>(tb.ffn_gate->shape[0]);
    tb.ffn_up = &store.require_tensor(p + "ffn_up.weight");
    require_2d(*tb.ffn_up, tb.ffn_dim, D);
    tb.ffn_down = &store.require_tensor(p + "ffn_down.weight");
    require_2d(*tb.ffn_down, D, tb.ffn_dim);
  }
  cfg.wav_tfm_head_dim = infer_head_dim(
      schema.wav_tfm_blocks[0].q_dim, schema.wav_tfm_blocks[0].kv_dim,
      optional_positive_int_kv(store, "clip.gen.audio.wav.tfm.head_dim", 64));

  schema.wav_tfm_output_norm = &store.require_tensor("a.gen.wav.tfm.output_norm.weight");
  require_1d(*schema.wav_tfm_output_norm, D);

  // ---- 4. ConvNeXt Upsampler (a.gen.wav.up.blk.*) ----
  const int scanned_up_count = scan_max_block_index(store, "a.gen.wav.up.blk.") + 1;
  int up_count = scanned_up_count;
  if (store.has_metadata("clip.gen.audio.wav.up.block_count")) {
    const int expected = require_positive_int_kv(store, "clip.gen.audio.wav.up.block_count");
    if (expected != scanned_up_count) {
      throw std::runtime_error("drama3 loader: a.gen.wav.up.blk.* count (" +
                               std::to_string(scanned_up_count) +
                               ") disagrees with metadata (" + std::to_string(expected) + ")");
    }
    up_count = expected;
  }
  if (up_count <= 0) {
    throw std::runtime_error("drama3 loader: no a.gen.wav.up.blk.* blocks found");
  }
  cfg.wav_up_block_count = up_count;
  schema.wav_up_blocks.resize(static_cast<std::size_t>(up_count));
  int cur_ch = D;
  for (int u = 0; u < up_count; ++u) {
    auto& ub = schema.wav_up_blocks[static_cast<std::size_t>(u)];
    ub.block_index = u;
    const std::string p = "a.gen.wav.up.blk." + std::to_string(u) + ".";

    ub.conv_weight = &store.require_tensor(p + "conv.weight");
    require_rank(*ub.conv_weight, 3u);
    ub.conv_bias = &store.require_tensor(p + "conv.bias");
    require_rank(*ub.conv_bias, 1u);
    const int next_ch = static_cast<int>(ub.conv_bias->shape[0]);
    if (ub.conv_weight->shape[0] == cur_ch && ub.conv_weight->shape[1] == next_ch) {
      ub.conv_is_transpose = true;
    } else if (ub.conv_weight->shape[0] == next_ch && ub.conv_weight->shape[1] == cur_ch) {
      ub.conv_is_transpose = false;
    } else {
      throw std::runtime_error("drama3 loader: invalid up.blk." + std::to_string(u) +
                               ".conv.weight channels");
    }
    ub.in_channels = cur_ch;
    ub.out_channels = next_ch;
    ub.conv_kernel = static_cast<int>(ub.conv_weight->shape[2]);

    ub.dwconv_weight = &store.require_tensor(p + "dwconv.weight");
    if (ub.dwconv_weight->shape.size() == 3u) {
      if (ub.dwconv_weight->shape[0] != next_ch || ub.dwconv_weight->shape[1] != 1) {
        throw std::runtime_error("drama3 loader: invalid dwconv.weight shape at up block " +
                                 std::to_string(u));
      }
      ub.dwconv_kernel = static_cast<int>(ub.dwconv_weight->shape[2]);
    } else if (ub.dwconv_weight->shape.size() == 2u) {
      if (ub.dwconv_weight->shape[0] != next_ch) {
        throw std::runtime_error("drama3 loader: invalid 2D dwconv.weight shape at up block " +
                                 std::to_string(u));
      }
      ub.dwconv_kernel = static_cast<int>(ub.dwconv_weight->shape[1]);
    } else {
      throw std::runtime_error("drama3 loader: invalid dwconv.weight rank at up block " +
                               std::to_string(u));
    }
    ub.dwconv_bias = &store.require_tensor(p + "dwconv.bias");
    require_1d(*ub.dwconv_bias, next_ch);

    ub.norm_weight = &store.require_tensor(p + "norm.weight");
    require_1d(*ub.norm_weight, next_ch);
    ub.norm_bias = &store.require_tensor(p + "norm.bias");
    require_1d(*ub.norm_bias, next_ch);

    ub.pw1_weight = &store.require_tensor(p + "pw1.weight");
    const bool pw1_2d = (ub.pw1_weight->shape.size() == 2u);
    const bool pw1_3d_k1 = (ub.pw1_weight->shape.size() == 3u && ub.pw1_weight->shape[2] == 1);
    if ((!pw1_2d && !pw1_3d_k1) || ub.pw1_weight->shape[1] != next_ch) {
      throw std::runtime_error("drama3 loader: invalid pw1.weight shape at up block " +
                               std::to_string(u));
    }
    ub.pw_dim = static_cast<int>(ub.pw1_weight->shape[0]);
    ub.pw1_bias = &store.require_tensor(p + "pw1.bias");
    require_1d(*ub.pw1_bias, ub.pw_dim);

    ub.pw2_weight = &store.require_tensor(p + "pw2.weight");
    const bool pw2_2d = (ub.pw2_weight->shape.size() == 2u);
    const bool pw2_3d_k1 = (ub.pw2_weight->shape.size() == 3u && ub.pw2_weight->shape[2] == 1);
    if ((!pw2_2d && !pw2_3d_k1) || ub.pw2_weight->shape[0] != next_ch ||
        ub.pw2_weight->shape[1] != ub.pw_dim) {
      throw std::runtime_error("drama3 loader: invalid pw2.weight shape at up block " +
                               std::to_string(u));
    }
    ub.pw2_bias = &store.require_tensor(p + "pw2.bias");
    require_1d(*ub.pw2_bias, next_ch);

    ub.gamma = &require_any(store, p + "gamma", p + "gamma.weight");
    require_numel(*ub.gamma, next_ch);

    cur_ch = next_ch;
  }

  // ---- 5. 4-Stage Snake/ConvT DAC Decoder (a.gen.wav.dac.*) ----
  schema.wav_dac_entry_weight = &store.require_tensor("a.gen.wav.dac.entry.weight");
  require_rank(*schema.wav_dac_entry_weight, 3u);
  if (schema.wav_dac_entry_weight->shape[1] != cur_ch) {
    throw std::runtime_error("drama3 loader: dac.entry.weight in_channels mismatch with upsampler");
  }
  cfg.wav_dac_decoder_dim = static_cast<int>(schema.wav_dac_entry_weight->shape[0]);
  schema.wav_dac_entry_bias = &store.require_tensor("a.gen.wav.dac.entry.bias");
  require_1d(*schema.wav_dac_entry_bias, cfg.wav_dac_decoder_dim);

  const int scanned_dac_count = scan_max_block_index(store, "a.gen.wav.dac.blk.") + 1;
  int dac_count = scanned_dac_count;
  if (store.has_metadata("clip.gen.audio.wav.dac.block_count")) {
    const int expected = require_positive_int_kv(store, "clip.gen.audio.wav.dac.block_count");
    if (expected != scanned_dac_count) {
      throw std::runtime_error("drama3 loader: a.gen.wav.dac.blk.* count (" +
                               std::to_string(scanned_dac_count) +
                               ") disagrees with metadata (" + std::to_string(expected) + ")");
    }
    dac_count = expected;
  }
  if (dac_count <= 0) {
    throw std::runtime_error("drama3 loader: no a.gen.wav.dac.blk.* blocks found");
  }
  cfg.wav_dac_block_count = dac_count;
  schema.wav_dac_blocks.resize(static_cast<std::size_t>(dac_count));

  cur_ch = cfg.wav_dac_decoder_dim;
  for (int b = 0; b < dac_count; ++b) {
    auto& db = schema.wav_dac_blocks[static_cast<std::size_t>(b)];
    db.block_index = b;
    const std::string p = "a.gen.wav.dac.blk." + std::to_string(b) + ".";

    db.snake_alpha = &require_any(store, p + "snake.alpha", p + "snake.weight");
    require_numel(*db.snake_alpha, cur_ch);
    db.snake_beta = store.find_tensor(p + "snake.beta");
    if (db.snake_beta) require_numel(*db.snake_beta, cur_ch);

    db.conv_weight = &store.require_tensor(p + "conv.weight");
    require_rank(*db.conv_weight, 3u);
    db.conv_bias = &store.require_tensor(p + "conv.bias");
    require_rank(*db.conv_bias, 1u);
    const int next_ch = static_cast<int>(db.conv_bias->shape[0]);
    if (db.conv_weight->shape[0] != cur_ch || db.conv_weight->shape[1] != next_ch) {
      throw std::runtime_error("drama3 loader: invalid dac.blk." + std::to_string(b) +
                               ".conv.weight channels");
    }
    db.in_channels = cur_ch;
    db.out_channels = next_ch;
    db.up_kernel = static_cast<int>(db.conv_weight->shape[2]);
    db.up_stride = (db.up_kernel >= 2) ? (db.up_kernel / 2) : 1;

    const int res_count = scan_max_block_index(store, p + "res.") + 1;
    if (res_count <= 0) {
      throw std::runtime_error("drama3 loader: missing res units in dac.blk." + std::to_string(b));
    }
    if (b == 0) {
      cfg.wav_dac_res_count = res_count;
    } else if (res_count != cfg.wav_dac_res_count) {
      throw std::runtime_error("drama3 loader: inconsistent res unit count across dac blocks");
    }

    db.res_units.resize(static_cast<std::size_t>(res_count));
    for (int r = 0; r < res_count; ++r) {
      auto& ru = db.res_units[static_cast<std::size_t>(r)];
      const std::string rp = p + "res." + std::to_string(r) + ".";

      ru.act1_alpha = &require_any(store, rp + "act1.alpha", rp + "act1.weight");
      require_numel(*ru.act1_alpha, next_ch);
      ru.act1_beta = store.find_tensor(rp + "act1.beta");
      if (ru.act1_beta) require_numel(*ru.act1_beta, next_ch);

      ru.conv1_weight = &store.require_tensor(rp + "conv1.weight");
      require_rank(*ru.conv1_weight, 3u);
      if (ru.conv1_weight->shape[0] != next_ch || ru.conv1_weight->shape[1] != next_ch) {
        throw std::runtime_error("drama3 loader: invalid channel shape for " +
                                 ru.conv1_weight->name);
      }
      ru.conv1_bias = &store.require_tensor(rp + "conv1.bias");
      require_1d(*ru.conv1_bias, next_ch);

      ru.act2_alpha = &require_any(store, rp + "act2.alpha", rp + "act2.weight");
      require_numel(*ru.act2_alpha, next_ch);
      ru.act2_beta = store.find_tensor(rp + "act2.beta");
      if (ru.act2_beta) require_numel(*ru.act2_beta, next_ch);

      ru.conv2_weight = &store.require_tensor(rp + "conv2.weight");
      require_rank(*ru.conv2_weight, 3u);
      if (ru.conv2_weight->shape[0] != next_ch || ru.conv2_weight->shape[1] != next_ch) {
        throw std::runtime_error("drama3 loader: invalid channel shape for " +
                                 ru.conv2_weight->name);
      }
      ru.conv2_bias = &store.require_tensor(rp + "conv2.bias");
      require_1d(*ru.conv2_bias, next_ch);
    }

    cur_ch = next_ch;
  }

  schema.wav_dac_post_snake_alpha =
      &require_any(store, "a.gen.wav.dac.post_snake.alpha", "a.gen.wav.dac.post_snake.weight");
  require_numel(*schema.wav_dac_post_snake_alpha, cur_ch);
  schema.wav_dac_post_snake_beta = store.find_tensor("a.gen.wav.dac.post_snake.beta");
  if (schema.wav_dac_post_snake_beta) require_numel(*schema.wav_dac_post_snake_beta, cur_ch);

  schema.wav_dac_post_conv_weight = &store.require_tensor("a.gen.wav.dac.post_conv.weight");
  require_rank(*schema.wav_dac_post_conv_weight, 3u);
  if (schema.wav_dac_post_conv_weight->shape[1] != cur_ch) {
    throw std::runtime_error("drama3 loader: dac.post_conv.weight in_channels mismatch");
  }
  cfg.wav_out_channels = static_cast<int>(schema.wav_dac_post_conv_weight->shape[0]);
  schema.wav_dac_post_conv_bias = &store.require_tensor("a.gen.wav.dac.post_conv.bias");
  require_1d(*schema.wav_dac_post_conv_bias, cfg.wav_out_channels);

  schema.dtype_counts = build_dtype_histogram(store);
  return schema;
}

void validate_checkpoint_pair(const Drama3MainSchema& main_schema,
                              const Drama3MmprojSchema& mmproj_schema) {
  if (main_schema.config.embedding_length != mmproj_schema.config.code_hidden_size) {
    throw std::runtime_error(
        "drama3 loader: checkpoint dimension mismatch: main.embedding_length (" +
        std::to_string(main_schema.config.embedding_length) + ") != mmproj.code_hidden_size (" +
        std::to_string(mmproj_schema.config.code_hidden_size) + ")");
  }
  if (mmproj_schema.config.wav_first_codebook_size != mmproj_schema.config.code_vocab_size) {
    throw std::runtime_error(
        "drama3 loader: mmproj semantic codebook mismatch: wav.quant.first (" +
        std::to_string(mmproj_schema.config.wav_first_codebook_size) + ") != code_vocab_size (" +
        std::to_string(mmproj_schema.config.code_vocab_size) + ")");
  }
  if (mmproj_schema.config.wav_rest_codebook_size > mmproj_schema.config.code_vocab_size) {
    throw std::runtime_error(
        "drama3 loader: mmproj wav.quant.rest codebook size exceeds code head vocab size");
  }
}

Drama3CheckpointAudit inspect_drama3_checkpoints(const std::filesystem::path& main_gguf_path,
                                                 const std::filesystem::path& mmproj_gguf_path) {
  const Drama3WeightStore main_store = Drama3WeightStore::open(main_gguf_path);
  const Drama3WeightStore mmproj_store = Drama3WeightStore::open(mmproj_gguf_path);

  const Drama3MainSchema main_schema = parse_and_validate_main_gguf(main_store);
  const Drama3MmprojSchema mmproj_schema = parse_and_validate_mmproj_gguf(mmproj_store);
  validate_checkpoint_pair(main_schema, mmproj_schema);

  Drama3CheckpointAudit audit;
  audit.main_path = main_gguf_path.string();
  audit.main_file_size_bytes = main_store.file_size_bytes();
  audit.main_gguf_version = main_store.version();
  audit.main_kv_count = main_store.kv_count();
  audit.main_tensor_count = main_store.tensor_count();
  audit.main_config = main_schema.config;
  audit.main_ssm_blocks = main_schema.ssm_block_count;
  audit.main_full_attn_blocks = main_schema.full_attn_block_count;
  audit.main_dtype_counts = main_schema.dtype_counts;

  audit.mmproj_path = mmproj_gguf_path.string();
  audit.mmproj_file_size_bytes = mmproj_store.file_size_bytes();
  audit.mmproj_gguf_version = mmproj_store.version();
  audit.mmproj_kv_count = mmproj_store.kv_count();
  audit.mmproj_tensor_count = mmproj_store.tensor_count();
  audit.mmproj_config = mmproj_schema.config;
  audit.mmproj_dtype_counts = mmproj_schema.dtype_counts;

  audit.license_policy = k_drama3_license_policy;
  audit.valid = true;
  return audit;
}

std::string audit_to_json(const Drama3CheckpointAudit& a) {
  std::ostringstream os;
  os << "{\n";
  os << "  \"valid\": " << (a.valid ? "true" : "false") << ",\n";
  os << "  \"license_policy\": \"" << json_escape(a.license_policy) << "\",\n";

  os << "  \"main\": {\n";
  os << "    \"path\": \"" << json_escape(a.main_path) << "\",\n";
  os << "    \"file_size_bytes\": " << a.main_file_size_bytes << ",\n";
  os << "    \"gguf_version\": " << a.main_gguf_version << ",\n";
  os << "    \"kv_count\": " << a.main_kv_count << ",\n";
  os << "    \"tensor_count\": " << a.main_tensor_count << ",\n";
  os << "    \"architecture\": \"" << json_escape(a.main_config.architecture) << "\",\n";
  os << "    \"block_count\": " << a.main_config.block_count << ",\n";
  os << "    \"ssm_block_count\": " << a.main_ssm_blocks << ",\n";
  os << "    \"full_attn_block_count\": " << a.main_full_attn_blocks << ",\n";
  os << "    \"embedding_length\": " << a.main_config.embedding_length << ",\n";
  os << "    \"feed_forward_length\": " << a.main_config.feed_forward_length << ",\n";
  os << "    \"expert_count\": " << a.main_config.expert_count << ",\n";
  os << "    \"expert_used_count\": " << a.main_config.expert_used_count << ",\n";
  os << "    \"expert_feed_forward_length\": " << a.main_config.expert_feed_forward_length << ",\n";
  os << "    \"expert_shared_feed_forward_length\": "
     << a.main_config.expert_shared_feed_forward_length << ",\n";
  os << "    \"vocab_size\": " << a.main_config.vocab_size << ",\n";
  os << "    \"eos_token_id\": " << a.main_config.eos_token_id << ",\n";
  os << "    \"dtypes\": ";
  write_dtype_map_json(os, a.main_dtype_counts);
  os << "\n  },\n";

  os << "  \"mmproj\": {\n";
  os << "    \"path\": \"" << json_escape(a.mmproj_path) << "\",\n";
  os << "    \"file_size_bytes\": " << a.mmproj_file_size_bytes << ",\n";
  os << "    \"gguf_version\": " << a.mmproj_gguf_version << ",\n";
  os << "    \"kv_count\": " << a.mmproj_kv_count << ",\n";
  os << "    \"tensor_count\": " << a.mmproj_tensor_count << ",\n";
  os << "    \"projector_type\": \"" << json_escape(a.mmproj_config.projector_type) << "\",\n";
  os << "    \"code_block_count\": " << a.mmproj_config.code_block_count << ",\n";
  os << "    \"code_hidden_size\": " << a.mmproj_config.code_hidden_size << ",\n";
  os << "    \"code_vocab_size\": " << a.mmproj_config.code_vocab_size << ",\n";
  os << "    \"num_codebooks\": " << a.mmproj_config.num_codebooks << ",\n";
  os << "    \"wav_latent_dim\": " << a.mmproj_config.wav_latent_dim << ",\n";
  os << "    \"wav_first_codebook_size\": " << a.mmproj_config.wav_first_codebook_size << ",\n";
  os << "    \"wav_rest_codebook_size\": " << a.mmproj_config.wav_rest_codebook_size << ",\n";
  os << "    \"wav_tfm_block_count\": " << a.mmproj_config.wav_tfm_block_count << ",\n";
  os << "    \"wav_up_block_count\": " << a.mmproj_config.wav_up_block_count << ",\n";
  os << "    \"wav_dac_block_count\": " << a.mmproj_config.wav_dac_block_count << ",\n";
  os << "    \"wav_dac_res_count\": " << a.mmproj_config.wav_dac_res_count << ",\n";
  os << "    \"sample_rate_hz\": " << a.mmproj_config.sample_rate_hz << ",\n";
  os << "    \"dtypes\": ";
  write_dtype_map_json(os, a.mmproj_dtype_counts);
  os << "\n  }\n";
  os << "}\n";
  return os.str();
}

}  // namespace h3::drama3
