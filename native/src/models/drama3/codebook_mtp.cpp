#include "models/drama3/codebook_mtp.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace h3::drama3 {
namespace {

constexpr float k_neg_inf = -std::numeric_limits<float>::infinity();

std::size_t checked_mul_size(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::overflow_error(std::string("drama3::codebook_mtp: size overflow in ") + what);
  }
  return a * b;
}

int checked_mul_int(int a, int b, const char* what) {
  if (a <= 0 || b <= 0) {
    throw std::invalid_argument(std::string("drama3::codebook_mtp: non-positive dim in ") + what);
  }
  if (a > std::numeric_limits<int>::max() / b) {
    throw std::overflow_error(std::string("drama3::codebook_mtp: int overflow in ") + what);
  }
  return a * b;
}

void rms_norm(const float* x, const float* weight, float* out, int dim, float eps) {
  double sum_sq = 0.0;
  for (int i = 0; i < dim; ++i) {
    const double v = static_cast<double>(x[i]);
    sum_sq += v * v;
  }
  const float inv_rms = static_cast<float>(1.0 / std::sqrt(sum_sq / static_cast<double>(dim) + static_cast<double>(eps)));
  for (int i = 0; i < dim; ++i) {
    out[i] = x[i] * inv_rms * weight[i];
  }
}

void matvec(const float* w, const float* x, const float* bias, float* y, int rows, int cols) {
  for (int r = 0; r < rows; ++r) {
    const float* row = w + static_cast<std::size_t>(r) * static_cast<std::size_t>(cols);
    float acc = bias ? bias[r] : 0.0f;
    for (int c = 0; c < cols; ++c) {
      acc += row[c] * x[c];
    }
    y[r] = acc;
  }
}

void apply_rope_heads(float* data, int num_heads, int head_dim, const float* cos_row, const float* sin_row) {
  const int half = head_dim / 2;
  for (int h = 0; h < num_heads; ++h) {
    float* head = data + static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
    for (int i = 0; i < half; ++i) {
      const float x0 = head[i];
      const float x1 = head[i + half];
      const float c = cos_row[i];
      const float s = sin_row[i];
      head[i] = x0 * c - x1 * s;
      head[i + half] = x1 * c + x0 * s;
    }
  }
}

void gqa_causal_attend(const float* q, const MtpKvCache& kv, int layer, int pos,
                       int q_heads, int kv_heads, int head_dim,
                       float* scores, float* attn_out) {
  const int group_size = q_heads / kv_heads;
  const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(head_dim));
  for (int qh = 0; qh < q_heads; ++qh) {
    const int kvh = qh / group_size;
    const float* q_head = q + static_cast<std::size_t>(qh) * static_cast<std::size_t>(head_dim);
    float max_score = k_neg_inf;
    for (int t = 0; t <= pos; ++t) {
      const float* k_head = kv.key_slot(layer, t) + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
      float dot = 0.0f;
      for (int d = 0; d < head_dim; ++d) dot += q_head[d] * k_head[d];
      const float score = dot * inv_sqrt_d;
      scores[t] = score;
      if (score > max_score) max_score = score;
    }

    float denom = 0.0f;
    for (int t = 0; t <= pos; ++t) {
      const float w = std::exp(scores[t] - max_score);
      scores[t] = w;
      denom += w;
    }
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    float* out_head = attn_out + static_cast<std::size_t>(qh) * static_cast<std::size_t>(head_dim);
    std::fill(out_head, out_head + head_dim, 0.0f);
    for (int t = 0; t <= pos; ++t) {
      const float prob = scores[t] * inv_denom;
      const float* v_head = kv.value_slot(layer, t) + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(head_dim);
      for (int d = 0; d < head_dim; ++d) out_head[d] += prob * v_head[d];
    }
  }
}

void validate_sampling_params(const SamplingParams& params) {
  if (!std::isfinite(params.temperature) || params.temperature < 0.0f) {
    throw std::invalid_argument("drama3::sample_logits: temperature must be finite and >= 0");
  }
  if (!std::isfinite(params.top_p) || params.top_p <= 0.0f || params.top_p > 1.0f) {
    throw std::invalid_argument("drama3::sample_logits: top_p must be in (0, 1]");
  }
  if (!std::isfinite(params.repetition_penalty) || params.repetition_penalty <= 0.0f) {
    throw std::invalid_argument("drama3::sample_logits: repetition_penalty must be finite and > 0");
  }
  if (params.repetition_window < 0) {
    throw std::invalid_argument("drama3::sample_logits: repetition_window must be >= 0");
  }
}

}  // namespace

void SamplerWorkspace::reserve(int max_vocab_size) {
  if (max_vocab_size <= 0) return;
  const std::size_t n = static_cast<std::size_t>(max_vocab_size);
  if (logits.size() < n) logits.resize(n);
  if (candidates.size() < n) candidates.resize(n);
  if (probs.size() < n) probs.resize(n);
  if (seen_mask.size() < n) seen_mask.assign(n, 0);
  touched_ids.reserve(256);
}

void MtpKvCache::init(int num_layers, int num_kv_heads, int head_dim, int max_codebooks) {
  if (num_layers <= 0 || num_kv_heads <= 0 || head_dim <= 0) {
    throw std::invalid_argument("drama3::MtpKvCache::init: dimensions must be positive");
  }
  if (max_codebooks <= 0 || max_codebooks > k_num_codebooks) {
    throw std::invalid_argument("drama3::MtpKvCache::init: max_codebooks must be in [1, 10]");
  }
  const int kv_dim = checked_mul_int(num_kv_heads, head_dim, "MtpKvCache kv_dim");
  const std::size_t layer_slots = checked_mul_size(static_cast<std::size_t>(num_layers),
                                                   static_cast<std::size_t>(max_codebooks),
                                                   "MtpKvCache layer_slots");
  const std::size_t total =
      checked_mul_size(layer_slots, static_cast<std::size_t>(kv_dim), "MtpKvCache total elements");
  const std::size_t one_buf_bytes =
      checked_mul_size(total, sizeof(float), "MtpKvCache buffer bytes");
  (void)checked_mul_size(one_buf_bytes, 2u, "MtpKvCache total bytes");

  std::vector<float> new_k(total, 0.0f);
  std::vector<float> new_v(total, 0.0f);

  num_layers_ = num_layers;
  num_kv_heads_ = num_kv_heads;
  head_dim_ = head_dim;
  max_codebooks_ = max_codebooks;
  seq_len_ = 0;
  k_data_.swap(new_k);
  v_data_.swap(new_v);
}

void MtpKvCache::advance() {
  if (seq_len_ >= max_codebooks_) {
    throw std::out_of_range("drama3::MtpKvCache::advance: exceeded max_codebooks bound");
  }
  ++seq_len_;
}

std::size_t MtpKvCache::slot_offset(int layer, int pos) const {
  if (layer < 0 || layer >= num_layers_) {
    throw std::out_of_range("drama3::MtpKvCache: layer index out of range");
  }
  if (pos < 0 || pos >= max_codebooks_) {
    throw std::out_of_range("drama3::MtpKvCache: position index out of range");
  }
  const std::size_t kv_dim = static_cast<std::size_t>(num_kv_heads_) * static_cast<std::size_t>(head_dim_);
  return (static_cast<std::size_t>(layer) * static_cast<std::size_t>(max_codebooks_) +
          static_cast<std::size_t>(pos)) *
         kv_dim;
}

float* MtpKvCache::key_slot(int layer, int pos) {
  return k_data_.data() + slot_offset(layer, pos);
}

const float* MtpKvCache::key_slot(int layer, int pos) const {
  return k_data_.data() + slot_offset(layer, pos);
}

float* MtpKvCache::value_slot(int layer, int pos) {
  return v_data_.data() + slot_offset(layer, pos);
}

const float* MtpKvCache::value_slot(int layer, int pos) const {
  return v_data_.data() + slot_offset(layer, pos);
}

float uniform_f32(std::uint64_t seed, std::uint64_t stream_id, std::uint64_t step) noexcept {
  // SplitMix64 mixing across (seed, stream_id, step) for cross-platform bit-exact uniform [0, 1).
  std::uint64_t z = seed + 0x9E3779B97F4A7C15ULL * (stream_id + 1ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z ^= 0x94D049BB133111EBULL * (step + 1ULL);
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return static_cast<float>(z & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

void apply_repetition_penalty(float* logits, int vocab_size, const std::uint32_t* history,
                              std::size_t history_len, float penalty, SamplerWorkspace* workspace) {
  if (logits == nullptr || vocab_size <= 0) {
    throw std::invalid_argument("drama3::apply_repetition_penalty: invalid logits buffer");
  }
  if (!std::isfinite(penalty) || penalty <= 0.0f) {
    throw std::invalid_argument("drama3::apply_repetition_penalty: penalty must be finite and > 0");
  }
  if (history == nullptr || history_len == 0 || penalty == 1.0f) return;

  SamplerWorkspace local_ws;
  SamplerWorkspace& ws = workspace ? *workspace : local_ws;
  const std::size_t v = static_cast<std::size_t>(vocab_size);
  if (ws.seen_mask.size() < v) {
    ws.seen_mask.assign(v, 0);
  }
  ws.touched_ids.clear();

  for (std::size_t i = 0; i < history_len; ++i) {
    const std::uint32_t id = history[i];
    if (id >= static_cast<std::uint32_t>(vocab_size)) continue;
    if (ws.seen_mask[id] != 0) continue;
    ws.seen_mask[id] = 1;
    ws.touched_ids.push_back(id);
    if (std::isfinite(logits[id])) {
      logits[id] = (logits[id] > 0.0f) ? (logits[id] / penalty) : (logits[id] * penalty);
    }
  }

  for (std::uint32_t id : ws.touched_ids) {
    ws.seen_mask[id] = 0;
  }
  ws.touched_ids.clear();
}

namespace {

std::uint32_t sample_logits_impl(const float* logits, int vocab_size, const SamplingParams& params,
                                 const std::uint32_t* history, std::size_t history_len,
                                 std::uint64_t stream_id, std::uint64_t step,
                                 SamplerWorkspace* workspace,
                                 const std::uint32_t* suppress_tokens,
                                 std::size_t suppress_count,
                                 bool top_k_before_top_p) {
  if (logits == nullptr || vocab_size <= 0) {
    throw std::invalid_argument("drama3::sample_logits: invalid logits buffer");
  }
  validate_sampling_params(params);

  SamplerWorkspace local_ws;
  SamplerWorkspace& ws = workspace ? *workspace : local_ws;
  ws.reserve(vocab_size);

  float* buf = ws.logits.data();
  int finite_count = 0;
  for (int i = 0; i < vocab_size; ++i) {
    const float v = logits[i];
    if (std::isfinite(v)) {
      buf[i] = v;
      ++finite_count;
    } else {
      buf[i] = k_neg_inf;
    }
  }

  if (suppress_tokens != nullptr) {
    for (std::size_t i = 0; i < suppress_count; ++i) {
      const std::uint32_t id = suppress_tokens[i];
      if (id < static_cast<std::uint32_t>(vocab_size)) {
        if (std::isfinite(buf[id])) --finite_count;
        buf[id] = k_neg_inf;
      }
    }
  }
  if (finite_count <= 0) {
    throw std::runtime_error("drama3::sample_logits: no finite candidate logits");
  }

  if (history != nullptr && history_len > 0 && params.repetition_penalty != 1.0f) {
    const std::size_t window =
        (params.repetition_window > 0 && static_cast<std::size_t>(params.repetition_window) < history_len)
            ? static_cast<std::size_t>(params.repetition_window)
            : history_len;
    const std::uint32_t* win_ptr = history + (history_len - window);
    apply_repetition_penalty(buf, vocab_size, win_ptr, window, params.repetition_penalty, &ws);
  }

  if (params.temperature <= 0.0f || params.top_k == 1) {
    int best_id = -1;
    float best_val = k_neg_inf;
    for (int i = 0; i < vocab_size; ++i) {
      if (buf[i] > best_val) {
        best_val = buf[i];
        best_id = i;
      }
    }
    return static_cast<std::uint32_t>(best_id);
  }

  int cand_count = 0;
  for (int i = 0; i < vocab_size; ++i) {
    if (std::isfinite(buf[i])) {
      ws.candidates[static_cast<std::size_t>(cand_count++)] = i;
    }
  }

  const auto cmp_desc = [buf](int a, int b) {
    if (buf[a] != buf[b]) return buf[a] > buf[b];
    return a < b;
  };

  int keep = cand_count;
  if (top_k_before_top_p && params.top_k > 0 && params.top_k < keep) {
    keep = params.top_k;
    std::partial_sort(ws.candidates.begin(), ws.candidates.begin() + keep,
                      ws.candidates.begin() + cand_count, cmp_desc);
  } else {
    std::sort(ws.candidates.begin(), ws.candidates.begin() + keep, cmp_desc);
  }

  const float inv_t = 1.0f / params.temperature;
  const float max_scaled = buf[ws.candidates[0]] * inv_t;
  double sum_exp = 0.0;
  for (int i = 0; i < keep; ++i) {
    const float e = std::exp(buf[ws.candidates[static_cast<std::size_t>(i)]] * inv_t - max_scaled);
    ws.probs[static_cast<std::size_t>(i)] = e;
    sum_exp += static_cast<double>(e);
  }

  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
    return static_cast<std::uint32_t>(ws.candidates[0]);
  }

  if (top_k_before_top_p) {
    const float inv_sum = static_cast<float>(1.0 / sum_exp);
    for (int i = 0; i < keep; ++i) {
      ws.probs[static_cast<std::size_t>(i)] *= inv_sum;
    }
  } else {
    const double inv_sum = 1.0 / sum_exp;
    for (int i = 0; i < keep; ++i) {
      ws.probs[static_cast<std::size_t>(i)] =
          static_cast<float>(static_cast<double>(ws.probs[static_cast<std::size_t>(i)]) * inv_sum);
    }
  }

  int nucleus = keep;
  if (params.top_p < 1.0f) {
    double cum = 0.0;
    for (int i = 0; i < keep; ++i) {
      cum += static_cast<double>(ws.probs[static_cast<std::size_t>(i)]);
      if (cum >= static_cast<double>(params.top_p)) {
        nucleus = i + 1;
        break;
      }
    }
  }

  if (!top_k_before_top_p && params.top_k > 0 && params.top_k < nucleus) {
    nucleus = params.top_k;
  }

  double sub_sum = 0.0;
  for (int i = 0; i < nucleus; ++i) {
    sub_sum += static_cast<double>(ws.probs[static_cast<std::size_t>(i)]);
  }
  const double target = static_cast<double>(uniform_f32(params.seed, stream_id, step)) * sub_sum;
  double cdf = 0.0;
  for (int i = 0; i < nucleus; ++i) {
    cdf += static_cast<double>(ws.probs[static_cast<std::size_t>(i)]);
    if (target < cdf) {
      return static_cast<std::uint32_t>(ws.candidates[static_cast<std::size_t>(i)]);
    }
  }
  return static_cast<std::uint32_t>(ws.candidates[static_cast<std::size_t>(nucleus - 1)]);
}

}  // namespace

std::uint32_t sample_logits(const float* logits, int vocab_size, const SamplingParams& params,
                            const std::uint32_t* history, std::size_t history_len,
                            std::uint64_t stream_id, std::uint64_t step,
                            SamplerWorkspace* workspace,
                            const std::uint32_t* suppress_tokens,
                            std::size_t suppress_count) {
  return sample_logits_impl(logits, vocab_size, params, history, history_len, stream_id, step,
                            workspace, suppress_tokens, suppress_count,
                            /*top_k_before_top_p=*/true);
}

std::uint32_t sample_logits_top_p_then_k(const float* logits, int vocab_size,
                                         const SamplingParams& params,
                                         const std::uint32_t* history, std::size_t history_len,
                                         std::uint64_t stream_id, std::uint64_t step,
                                         SamplerWorkspace* workspace,
                                         const std::uint32_t* suppress_tokens,
                                         std::size_t suppress_count) {
  return sample_logits_impl(logits, vocab_size, params, history, history_len, stream_id, step,
                            workspace, suppress_tokens, suppress_count,
                            /*top_k_before_top_p=*/false);
}

std::vector<std::uint32_t> pack_frames_codebook_major(const std::vector<MtpFrame>& frames) {
  std::size_t valid_frames = 0;
  for (const auto& f : frames) {
    if (!f.is_eos) ++valid_frames;
  }
  const std::size_t total = checked_mul_size(static_cast<std::size_t>(k_num_codebooks),
                                             valid_frames, "pack_frames_codebook_major");
  std::vector<std::uint32_t> packed(total, 0);
  std::size_t t = 0;
  for (const auto& f : frames) {
    if (f.is_eos) continue;
    for (int cb = 0; cb < k_num_codebooks; ++cb) {
      packed[static_cast<std::size_t>(cb) * valid_frames + t] = f.codes[cb];
    }
    ++t;
  }
  return packed;
}

std::vector<std::int32_t> pack_frames_for_fish_dac(const std::vector<MtpFrame>& frames,
                                                   const Drama3CodecContract& contract) {
  contract.validate();
  std::size_t valid_frames = 0;
  for (const auto& f : frames) {
    if (!f.is_eos) ++valid_frames;
  }
  const std::size_t total = checked_mul_size(static_cast<std::size_t>(contract.num_codebooks),
                                             valid_frames, "pack_frames_for_fish_dac");
  std::vector<std::int32_t> packed(total, 0);
  std::size_t t = 0;
  for (const auto& f : frames) {
    if (f.is_eos) continue;
    for (int cb = 0; cb < contract.num_codebooks; ++cb) {
      std::uint32_t raw_code = f.codes[cb];
      if (cb == 0) {
        if (raw_code < contract.semantic_token_offset) {
          throw std::out_of_range(
              "drama3::pack_frames_for_fish_dac: semantic code below semantic_token_offset");
        }
        raw_code -= contract.semantic_token_offset;
      }
      const int max_code = contract.codebook_size_for(cb);
      if (raw_code >= static_cast<std::uint32_t>(max_code)) {
        throw std::out_of_range("drama3::pack_frames_for_fish_dac: code " +
                                std::to_string(raw_code) + " out of range [0, " +
                                std::to_string(max_code) + ") at codebook " + std::to_string(cb));
      }
      packed[static_cast<std::size_t>(cb) * valid_frames + t] = static_cast<std::int32_t>(raw_code);
    }
    ++t;
  }
  return packed;
}

void CodebookMtpDecoder::validate_config_and_weights(const MtpConfig& cfg,
                                                     const MtpWeights& weights) const {
  if (cfg.num_codebooks <= 0 || cfg.num_codebooks > k_num_codebooks) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: num_codebooks must be in [1, 10]");
  }
  if (cfg.max_codebooks < cfg.num_codebooks || cfg.max_codebooks > k_num_codebooks) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: max_codebooks must be in [num_codebooks, 10]");
  }
  if (cfg.semantic_vocab_size <= 0 || cfg.codebook_vocab_size <= 0) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: vocab sizes must be positive");
  }
  if (cfg.slow_hidden_size <= 0 || cfg.hidden_size <= 0 || cfg.intermediate_size <= 0) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: hidden/intermediate dims must be positive");
  }
  if (cfg.num_layers <= 0 || cfg.num_attention_heads <= 0 || cfg.num_key_value_heads <= 0) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: layer and head counts must be positive");
  }
  if (cfg.num_attention_heads % cfg.num_key_value_heads != 0) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: num_attention_heads must be divisible by num_key_value_heads");
  }
  if (cfg.head_dim <= 0 || (cfg.head_dim % 2) != 0) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: head_dim must be positive and even");
  }
  if (!std::isfinite(cfg.rms_norm_eps) || cfg.rms_norm_eps <= 0.0f) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: rms_norm_eps must be positive");
  }
  if (!std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0f) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: rope_theta must be positive");
  }

  // Checked products and narrowing guards before storing dimensions or allocating buffers.
  const int q_dim = checked_mul_int(cfg.num_attention_heads, cfg.head_dim, "q_dim");
  const int kv_dim = checked_mul_int(cfg.num_key_value_heads, cfg.head_dim, "kv_dim");
  (void)checked_mul_size(static_cast<std::size_t>(q_dim), sizeof(float), "q buffer bytes");
  (void)checked_mul_size(static_cast<std::size_t>(kv_dim), sizeof(float), "kv buffer bytes");
  (void)checked_mul_size(static_cast<std::size_t>(cfg.hidden_size), sizeof(float), "h buffer bytes");
  (void)checked_mul_size(static_cast<std::size_t>(cfg.max_codebooks),
                         static_cast<std::size_t>(cfg.head_dim / 2), "rope table size");
  (void)checked_mul_size(static_cast<std::size_t>(q_dim), static_cast<std::size_t>(cfg.hidden_size),
                         "wq matrix elems");
  (void)checked_mul_size(static_cast<std::size_t>(kv_dim),
                         static_cast<std::size_t>(cfg.hidden_size), "wk/wv matrix elems");
  (void)checked_mul_size(static_cast<std::size_t>(cfg.intermediate_size),
                         static_cast<std::size_t>(cfg.hidden_size), "mlp matrix elems");
  (void)checked_mul_size(static_cast<std::size_t>(cfg.semantic_vocab_size),
                         static_cast<std::size_t>(cfg.slow_hidden_size), "semantic_lm_head elems");
  (void)checked_mul_size(static_cast<std::size_t>(cfg.semantic_vocab_size),
                         static_cast<std::size_t>(cfg.hidden_size), "semantic emb elems");
  (void)checked_mul_size(static_cast<std::size_t>(cfg.codebook_vocab_size),
                         static_cast<std::size_t>(cfg.hidden_size), "residual emb/head elems");

  if (cfg.slow_hidden_size != cfg.hidden_size && weights.input_proj_w == nullptr) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: input_proj_w required when slow_hidden_size != hidden_size");
  }
  if (weights.final_norm == nullptr) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: final_norm is null");
  }
  if (weights.layers.size() != static_cast<std::size_t>(cfg.num_layers)) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder: weights.layers size mismatch");
  }
  for (int l = 0; l < cfg.num_layers; ++l) {
    const auto& lw = weights.layers[static_cast<std::size_t>(l)];
    if (!lw.input_norm || !lw.wq || !lw.wk || !lw.wv || !lw.wo ||
        !lw.post_attn_norm || !lw.w_gate || !lw.w_up || !lw.w_down) {
      throw std::invalid_argument("drama3::CodebookMtpDecoder: null layer weight pointer");
    }
  }
  for (int r = 0; r < cfg.num_codebooks - 1; ++r) {
    if (weights.codebook_emb[static_cast<std::size_t>(r)] == nullptr) {
      throw std::invalid_argument("drama3::CodebookMtpDecoder: null codebook_emb pointer");
    }
    if (weights.lm_head[static_cast<std::size_t>(r)] == nullptr) {
      throw std::invalid_argument("drama3::CodebookMtpDecoder: null residual lm_head pointer");
    }
  }
}

void CodebookMtpDecoder::build_rope_table() {
  const int half = cfg_.head_dim / 2;
  const std::size_t n = static_cast<std::size_t>(cfg_.max_codebooks) * static_cast<std::size_t>(half);
  rope_cos_.resize(n);
  rope_sin_.resize(n);
  for (int pos = 0; pos < cfg_.max_codebooks; ++pos) {
    for (int i = 0; i < half; ++i) {
      const double exponent = static_cast<double>(2 * i) / static_cast<double>(cfg_.head_dim);
      const double freq = 1.0 / std::pow(static_cast<double>(cfg_.rope_theta), exponent);
      const double angle = static_cast<double>(pos) * freq;
      const std::size_t idx = static_cast<std::size_t>(pos) * static_cast<std::size_t>(half) +
                              static_cast<std::size_t>(i);
      rope_cos_[idx] = static_cast<float>(std::cos(angle));
      rope_sin_[idx] = static_cast<float>(std::sin(angle));
    }
  }
}

void CodebookMtpDecoder::init(const MtpConfig& cfg, const MtpWeights& weights) {
  initialized_ = false;
  validate_config_and_weights(cfg, weights);

  const int q_dim = checked_mul_int(cfg.num_attention_heads, cfg.head_dim, "q_dim");
  const int kv_dim = checked_mul_int(cfg.num_key_value_heads, cfg.head_dim, "kv_dim");

  kv_cache_.init(cfg.num_layers, cfg.num_key_value_heads, cfg.head_dim, cfg.max_codebooks);
  cfg_ = cfg;
  weights_ = weights;
  build_rope_table();

  h_.assign(static_cast<std::size_t>(cfg_.hidden_size), 0.0f);
  normed_.assign(static_cast<std::size_t>(cfg_.hidden_size), 0.0f);
  q_.assign(static_cast<std::size_t>(q_dim), 0.0f);
  k_.assign(static_cast<std::size_t>(kv_dim), 0.0f);
  v_.assign(static_cast<std::size_t>(kv_dim), 0.0f);
  attn_out_.assign(static_cast<std::size_t>(q_dim), 0.0f);
  proj_out_.assign(static_cast<std::size_t>(cfg_.hidden_size), 0.0f);
  gate_.assign(static_cast<std::size_t>(cfg_.intermediate_size), 0.0f);
  up_.assign(static_cast<std::size_t>(cfg_.intermediate_size), 0.0f);
  mlp_act_.assign(static_cast<std::size_t>(cfg_.intermediate_size), 0.0f);
  attn_scores_.assign(static_cast<std::size_t>(cfg_.max_codebooks), 0.0f);
  semantic_logits_buf_.assign(static_cast<std::size_t>(cfg_.semantic_vocab_size), 0.0f);
  residual_logits_.assign(static_cast<std::size_t>(cfg_.codebook_vocab_size), 0.0f);

  sampler_ws_.reserve(std::max(cfg_.semantic_vocab_size, cfg_.codebook_vocab_size));
  reset_sequence();
  initialized_ = true;
}

void CodebookMtpDecoder::reset_sequence() noexcept {
  kv_cache_.reset();
  semantic_history_.clear();
  frame_count_ = 0;
  eos_reached_ = false;
}

void CodebookMtpDecoder::run_fast_transformer_step(int pos) {
  if (pos != kv_cache_.seq_len() || pos >= kv_cache_.max_len()) {
    throw std::out_of_range("drama3::CodebookMtpDecoder: fast-head position out of KV bounds");
  }
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int half = D / 2;
  const float* cos_row = rope_cos_.data() + static_cast<std::size_t>(pos) * static_cast<std::size_t>(half);
  const float* sin_row = rope_sin_.data() + static_cast<std::size_t>(pos) * static_cast<std::size_t>(half);

  for (int l = 0; l < cfg_.num_layers; ++l) {
    const auto& lw = weights_.layers[static_cast<std::size_t>(l)];
    rms_norm(h_.data(), lw.input_norm, normed_.data(), H, cfg_.rms_norm_eps);

    matvec(lw.wq, normed_.data(), nullptr, q_.data(), q_dim, H);
    matvec(lw.wk, normed_.data(), nullptr, k_.data(), kv_dim, H);
    matvec(lw.wv, normed_.data(), nullptr, v_.data(), kv_dim, H);

    if (lw.q_norm != nullptr) {
      for (int qh = 0; qh < Q; ++qh) {
        float* ptr = q_.data() + static_cast<std::size_t>(qh) * static_cast<std::size_t>(D);
        rms_norm(ptr, lw.q_norm, ptr, D, cfg_.rms_norm_eps);
      }
    }
    if (lw.k_norm != nullptr) {
      for (int kvh = 0; kvh < KV; ++kvh) {
        float* ptr = k_.data() + static_cast<std::size_t>(kvh) * static_cast<std::size_t>(D);
        rms_norm(ptr, lw.k_norm, ptr, D, cfg_.rms_norm_eps);
      }
    }

    apply_rope_heads(q_.data(), Q, D, cos_row, sin_row);
    apply_rope_heads(k_.data(), KV, D, cos_row, sin_row);

    std::memcpy(kv_cache_.key_slot(l, pos), k_.data(), static_cast<std::size_t>(kv_dim) * sizeof(float));
    std::memcpy(kv_cache_.value_slot(l, pos), v_.data(), static_cast<std::size_t>(kv_dim) * sizeof(float));

    gqa_causal_attend(q_.data(), kv_cache_, l, pos, Q, KV, D, attn_scores_.data(), attn_out_.data());

    matvec(lw.wo, attn_out_.data(), nullptr, proj_out_.data(), H, q_dim);
    for (int i = 0; i < H; ++i) h_[static_cast<std::size_t>(i)] += proj_out_[static_cast<std::size_t>(i)];

    rms_norm(h_.data(), lw.post_attn_norm, normed_.data(), H, cfg_.rms_norm_eps);
    matvec(lw.w_gate, normed_.data(), nullptr, gate_.data(), I, H);
    matvec(lw.w_up, normed_.data(), nullptr, up_.data(), I, H);
    for (int i = 0; i < I; ++i) {
      const float g = gate_[static_cast<std::size_t>(i)];
      mlp_act_[static_cast<std::size_t>(i)] = (g / (1.0f + std::exp(-g))) * up_[static_cast<std::size_t>(i)];
    }
    matvec(lw.w_down, mlp_act_.data(), nullptr, proj_out_.data(), H, I);
    for (int i = 0; i < H; ++i) h_[static_cast<std::size_t>(i)] += proj_out_[static_cast<std::size_t>(i)];
  }
  kv_cache_.advance();
}

MtpFrame CodebookMtpDecoder::step_frame(const float* backbone_hidden, const float* semantic_logits,
                                        const SamplingConfig& sampling) {
  if (!initialized_) {
    throw std::runtime_error("drama3::CodebookMtpDecoder: decoder not initialized");
  }
  if (backbone_hidden == nullptr || semantic_logits == nullptr) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder::step_frame: null input pointer");
  }
  if (eos_reached_) {
    MtpFrame eos_frame;
    eos_frame.codes[0] = cfg_.eos_token_id;
    eos_frame.is_eos = true;
    eos_frame.frame_index = frame_count_;
    return eos_frame;
  }

  std::uint32_t suppress[2]{};
  std::size_t suppress_count = 0;
  const bool allow_stop = frame_count_ >= sampling.min_eos_frame;
  if (!allow_stop) {
    suppress[suppress_count++] = cfg_.eos_token_id;
    if (cfg_.semantic_stop_token_id != k_invalid_token_id &&
        cfg_.semantic_stop_token_id != cfg_.eos_token_id) {
      suppress[suppress_count++] = cfg_.semantic_stop_token_id;
    }
  }

  // Mask out-of-contract token IDs (e.g., IDs below semantic_token_offset or between ranges)
  // so sampling can only emit in-range semantic tokens or eligible stop tokens.
  const float* logits_to_sample = semantic_logits;
  const bool needs_range_mask =
      cfg_.semantic_token_offset > 0 ||
      cfg_.semantic_codebook_size < cfg_.semantic_vocab_size;
  if (needs_range_mask) {
    if (semantic_logits_buf_.size() < static_cast<std::size_t>(cfg_.semantic_vocab_size)) {
      semantic_logits_buf_.resize(static_cast<std::size_t>(cfg_.semantic_vocab_size));
    }
    for (int i = 0; i < cfg_.semantic_vocab_size; ++i) {
      const std::uint32_t uid = static_cast<std::uint32_t>(i);
      const bool allowed =
          cfg_.is_valid_semantic_token(uid) || (allow_stop && cfg_.is_stop_token(uid));
      semantic_logits_buf_[static_cast<std::size_t>(i)] =
          allowed ? semantic_logits[i] : k_neg_inf;
    }
    logits_to_sample = semantic_logits_buf_.data();
  }

  const std::uint32_t c0 = sample_logits(
      logits_to_sample, cfg_.semantic_vocab_size, sampling.semantic,
      semantic_history_.data(), semantic_history_.size(),
      static_cast<std::uint64_t>(frame_count_), 0ULL,
      &sampler_ws_, suppress, suppress_count);

  return step_frame_with_semantic(backbone_hidden, c0, sampling);
}

MtpFrame CodebookMtpDecoder::step_frame_from_hidden(const float* backbone_hidden,
                                                    const SamplingConfig& sampling) {
  if (!initialized_) {
    throw std::runtime_error("drama3::CodebookMtpDecoder: decoder not initialized");
  }
  if (backbone_hidden == nullptr) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder::step_frame_from_hidden: null hidden");
  }
  if (weights_.semantic_lm_head == nullptr) {
    throw std::runtime_error("drama3::CodebookMtpDecoder: semantic_lm_head weight not provided");
  }
  matvec(weights_.semantic_lm_head, backbone_hidden, nullptr, semantic_logits_buf_.data(),
         cfg_.semantic_vocab_size, cfg_.slow_hidden_size);
  return step_frame(backbone_hidden, semantic_logits_buf_.data(), sampling);
}

MtpFrame CodebookMtpDecoder::step_frame_with_semantic(const float* backbone_hidden,
                                                      std::uint32_t semantic_token,
                                                      const SamplingConfig& sampling) {
  if (!initialized_) {
    throw std::runtime_error("drama3::CodebookMtpDecoder: decoder not initialized");
  }
  if (backbone_hidden == nullptr) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder::step_frame_with_semantic: null hidden");
  }

  MtpFrame frame;
  frame.frame_index = frame_count_;

  if (eos_reached_) {
    frame.codes[0] = cfg_.eos_token_id;
    frame.is_eos = true;
    return frame;
  }
  if (cfg_.is_stop_token(semantic_token)) {
    eos_reached_ = true;
    frame.codes[0] = semantic_token;
    frame.is_eos = true;
    return frame;
  }

  if (semantic_token >= static_cast<std::uint32_t>(cfg_.semantic_vocab_size)) {
    throw std::out_of_range("drama3::CodebookMtpDecoder: semantic token out of vocab bounds");
  }

  frame.codes[0] = semantic_token;
  kv_cache_.reset();

  // Position 0: prime fast MTP KV cache with slow backbone hidden state.
  if (weights_.input_proj_w != nullptr) {
    matvec(weights_.input_proj_w, backbone_hidden, weights_.input_proj_b, h_.data(),
           cfg_.hidden_size, cfg_.slow_hidden_size);
  } else {
    std::memcpy(h_.data(), backbone_hidden, static_cast<std::size_t>(cfg_.hidden_size) * sizeof(float));
    if (weights_.input_proj_b != nullptr) {
      for (int i = 0; i < cfg_.hidden_size; ++i) {
        h_[static_cast<std::size_t>(i)] += weights_.input_proj_b[i];
      }
    }
  }
  run_fast_transformer_step(0);

  // Positions 1..num_codebooks-1: autoregressively predict residual acoustic codebooks 1..9.
  const SamplingParams& res_params = sampling.residual_params();
  for (int cb = 1; cb < cfg_.num_codebooks; ++cb) {
    const std::uint32_t prev_code = frame.codes[cb - 1];
    const float* emb_table = weights_.codebook_emb[static_cast<std::size_t>(cb - 1)];
    const float* emb_row = emb_table + static_cast<std::size_t>(prev_code) * static_cast<std::size_t>(cfg_.hidden_size);
    std::memcpy(h_.data(), emb_row, static_cast<std::size_t>(cfg_.hidden_size) * sizeof(float));

    run_fast_transformer_step(cb);
    rms_norm(h_.data(), weights_.final_norm, normed_.data(), cfg_.hidden_size, cfg_.rms_norm_eps);
    matvec(weights_.lm_head[static_cast<std::size_t>(cb - 1)], normed_.data(), nullptr,
           residual_logits_.data(), cfg_.codebook_vocab_size, cfg_.hidden_size);

    frame.codes[cb] = sample_logits(
        residual_logits_.data(), cfg_.codebook_vocab_size, res_params,
        nullptr, 0,
        static_cast<std::uint64_t>(frame_count_), static_cast<std::uint64_t>(cb),
        &sampler_ws_);
  }

  semantic_history_.push_back(semantic_token);
  ++frame_count_;
  return frame;
}

DecodeResult CodebookMtpDecoder::decode_sequence(
    int max_frames, const SamplingConfig& sampling,
    const std::function<FrameInputs(int frame_idx)>& provider) {
  if (!initialized_) {
    throw std::runtime_error("drama3::CodebookMtpDecoder: decoder not initialized");
  }
  if (max_frames < 0) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder::decode_sequence: max_frames < 0");
  }
  if (!provider) {
    throw std::invalid_argument("drama3::CodebookMtpDecoder::decode_sequence: null provider");
  }

  DecodeResult res;
  res.frames.reserve(static_cast<std::size_t>(max_frames));
  for (int i = 0; i < max_frames; ++i) {
    const FrameInputs in = provider(i);
    if (in.backbone_hidden == nullptr) {
      throw std::invalid_argument("drama3::CodebookMtpDecoder::decode_sequence: provider returned null hidden");
    }
    const MtpFrame frame = (in.semantic_logits != nullptr)
                               ? step_frame(in.backbone_hidden, in.semantic_logits, sampling)
                               : step_frame_from_hidden(in.backbone_hidden, sampling);
    if (frame.is_eos) {
      res.stopped_by_eos = true;
      res.stop_token_id = frame.codes[0];
      break;
    }
    res.frames.push_back(frame);
  }
  return res;
}

}  // namespace h3::drama3
