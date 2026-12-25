#include "models/drama3/codebook_mtp.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace h3::drama3;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
}

template <typename Fn>
bool throws_exception(Fn&& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

float det_weight(std::uint64_t tag, std::size_t idx, float scale = 0.2f) {
  const float u = uniform_f32(0xD3A4A3ULL, tag, static_cast<std::uint64_t>(idx));
  return (u * 2.0f - 1.0f) * scale;
}

struct SyntheticMtpFixture {
  MtpConfig cfg;
  std::vector<float> input_proj_w;
  std::vector<float> input_proj_b;
  std::vector<float> semantic_lm_head;
  std::vector<float> final_norm;

  struct LayerBuf {
    std::vector<float> input_norm;
    std::vector<float> wq;
    std::vector<float> wk;
    std::vector<float> wv;
    std::vector<float> wo;
    std::vector<float> q_norm;
    std::vector<float> k_norm;
    std::vector<float> post_attn_norm;
    std::vector<float> w_gate;
    std::vector<float> w_up;
    std::vector<float> w_down;
  };
  std::vector<LayerBuf> layer_bufs;
  std::array<std::vector<float>, k_num_residual_codebooks> codebook_embs;
  std::array<std::vector<float>, k_num_residual_codebooks> lm_heads;
  MtpWeights weights;

  SyntheticMtpFixture() {
    cfg.num_codebooks = 10;
    cfg.max_codebooks = 10;
    cfg.semantic_vocab_size = 33;  // 0..31 semantic + 32 EOS
    cfg.codebook_vocab_size = 32;
    cfg.slow_hidden_size = 24;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 32;
    cfg.num_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;
    cfg.rms_norm_eps = 1e-6f;
    cfg.rope_theta = 10000.0f;
    cfg.eos_token_id = 32;
    cfg.semantic_stop_token_id = 31;

    const int H = cfg.hidden_size;
    const int SH = cfg.slow_hidden_size;
    const int I = cfg.intermediate_size;
    const int Q = cfg.num_attention_heads * cfg.head_dim;
    const int KV = cfg.num_key_value_heads * cfg.head_dim;

    input_proj_w.resize(static_cast<std::size_t>(H * SH));
    for (std::size_t i = 0; i < input_proj_w.size(); ++i) input_proj_w[i] = det_weight(1, i, 0.25f);
    input_proj_b.resize(static_cast<std::size_t>(H));
    for (std::size_t i = 0; i < input_proj_b.size(); ++i) input_proj_b[i] = det_weight(2, i, 0.05f);

    semantic_lm_head.resize(static_cast<std::size_t>(cfg.semantic_vocab_size * SH));
    for (std::size_t i = 0; i < semantic_lm_head.size(); ++i) semantic_lm_head[i] = det_weight(3, i, 0.3f);

    final_norm.assign(static_cast<std::size_t>(H), 1.0f);

    layer_bufs.resize(static_cast<std::size_t>(cfg.num_layers));
    weights.layers.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
      auto& lb = layer_bufs[static_cast<std::size_t>(l)];
      const std::uint64_t base = 100ULL * static_cast<std::uint64_t>(l + 1);
      lb.input_norm.assign(static_cast<std::size_t>(H), 1.0f);
      lb.post_attn_norm.assign(static_cast<std::size_t>(H), 1.0f);
      lb.q_norm.assign(static_cast<std::size_t>(cfg.head_dim), 1.0f);
      lb.k_norm.assign(static_cast<std::size_t>(cfg.head_dim), 1.0f);
      lb.wq.resize(static_cast<std::size_t>(Q * H));
      lb.wk.resize(static_cast<std::size_t>(KV * H));
      lb.wv.resize(static_cast<std::size_t>(KV * H));
      lb.wo.resize(static_cast<std::size_t>(H * Q));
      lb.w_gate.resize(static_cast<std::size_t>(I * H));
      lb.w_up.resize(static_cast<std::size_t>(I * H));
      lb.w_down.resize(static_cast<std::size_t>(H * I));

      auto fill = [](std::vector<float>& v, std::uint64_t tag) {
        for (std::size_t i = 0; i < v.size(); ++i) v[i] = det_weight(tag, i, 0.2f);
      };
      fill(lb.wq, base + 1);
      fill(lb.wk, base + 2);
      fill(lb.wv, base + 3);
      fill(lb.wo, base + 4);
      fill(lb.w_gate, base + 5);
      fill(lb.w_up, base + 6);
      fill(lb.w_down, base + 7);

      auto& lw = weights.layers[static_cast<std::size_t>(l)];
      lw.input_norm = lb.input_norm.data();
      lw.wq = lb.wq.data();
      lw.wk = lb.wk.data();
      lw.wv = lb.wv.data();
      lw.wo = lb.wo.data();
      lw.q_norm = lb.q_norm.data();
      lw.k_norm = lb.k_norm.data();
      lw.post_attn_norm = lb.post_attn_norm.data();
      lw.w_gate = lb.w_gate.data();
      lw.w_up = lb.w_up.data();
      lw.w_down = lb.w_down.data();
    }

    for (int r = 0; r < k_num_residual_codebooks; ++r) {
      const int emb_vocab = (r == 0) ? cfg.semantic_vocab_size : cfg.codebook_vocab_size;
      codebook_embs[static_cast<std::size_t>(r)].resize(static_cast<std::size_t>(emb_vocab * H));
      for (std::size_t i = 0; i < codebook_embs[static_cast<std::size_t>(r)].size(); ++i) {
        codebook_embs[static_cast<std::size_t>(r)][i] = det_weight(500ULL + static_cast<std::uint64_t>(r), i, 0.35f);
      }
      lm_heads[static_cast<std::size_t>(r)].resize(static_cast<std::size_t>(cfg.codebook_vocab_size * H));
      for (std::size_t i = 0; i < lm_heads[static_cast<std::size_t>(r)].size(); ++i) {
        lm_heads[static_cast<std::size_t>(r)][i] = det_weight(600ULL + static_cast<std::uint64_t>(r), i, 0.35f);
      }
      weights.codebook_emb[static_cast<std::size_t>(r)] = codebook_embs[static_cast<std::size_t>(r)].data();
      weights.lm_head[static_cast<std::size_t>(r)] = lm_heads[static_cast<std::size_t>(r)].data();
    }

    weights.input_proj_w = input_proj_w.data();
    weights.input_proj_b = input_proj_b.data();
    weights.semantic_lm_head = semantic_lm_head.data();
    weights.final_norm = final_norm.data();
  }
};

void test_deterministic_seeded_sampling() {
  const std::vector<float> logits = {0.2f, 1.4f, 0.9f, 1.35f, -0.5f, 1.1f, 0.4f, 1.25f};
  SamplingParams params;
  params.seed = 20261225ULL;
  params.temperature = 0.9f;
  params.top_p = 0.95f;
  params.top_k = 8;
  params.repetition_penalty = 1.0f;

  // Same seed & coordinates must be bit-for-bit identical.
  for (std::uint64_t step = 0; step < 32; ++step) {
    const auto a = sample_logits(logits.data(), static_cast<int>(logits.size()), params, nullptr, 0, 7, step);
    const auto b = sample_logits(logits.data(), static_cast<int>(logits.size()), params, nullptr, 0, 7, step);
    require(a == b, "seeded sampling must be deterministic");
  }

  // Distinct seeds must produce diversity across high-probability tokens.
  std::set<std::uint32_t> observed;
  for (std::uint64_t s = 1; s <= 64; ++s) {
    params.seed = s;
    observed.insert(sample_logits(logits.data(), static_cast<int>(logits.size()), params, nullptr, 0, 0, 0));
  }
  require(observed.size() >= 4, "distinct seeds should sample multiple tokens");

  // Greedy (temperature == 0 and top_k == 1) with smallest-index tie breaking.
  const std::vector<float> tie_logits = {1.0f, 3.5f, 3.5f, 2.0f};
  SamplingParams greedy_t0;
  greedy_t0.temperature = 0.0f;
  require(sample_logits(tie_logits.data(), 4, greedy_t0, nullptr, 0, 0, 0) == 1u,
          "greedy temperature=0 must pick lowest-index tie");
  SamplingParams greedy_k1;
  greedy_k1.temperature = 1.5f;
  greedy_k1.top_k = 1;
  require(sample_logits(tie_logits.data(), 4, greedy_k1, nullptr, 0, 0, 0) == 1u,
          "top_k=1 must pick greedy argmax");

  // Non-finite logits are ignored; all-non-finite fails closed.
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  const float neg_inf = -std::numeric_limits<float>::infinity();
  const std::vector<float> bad_mix = {nan_val, neg_inf, 0.5f, nan_val};
  require(sample_logits(bad_mix.data(), 4, params, nullptr, 0, 0, 0) == 2u,
          "NaN/-inf logits must never be sampled");
  const std::vector<float> all_bad = {nan_val, neg_inf};
  require(throws_exception([&] { sample_logits(all_bad.data(), 2, params, nullptr, 0, 0, 0); }),
          "all non-finite logits must throw");
}

void test_top_k_filtering() {
  std::vector<float> logits(16, 1.0f);
  logits[2] = 2.4f;
  logits[5] = 2.6f;
  logits[11] = 2.5f;

  SamplingParams params;
  params.seed = 777;
  params.temperature = 1.0f;
  params.top_k = 3;
  params.top_p = 1.0f;
  params.repetition_penalty = 1.0f;

  const std::set<std::uint32_t> allowed = {2u, 5u, 11u};
  std::set<std::uint32_t> seen;
  SamplerWorkspace ws;
  for (std::uint64_t step = 0; step < 512; ++step) {
    const std::uint32_t tok = sample_logits(logits.data(), 16, params, nullptr, 0, 1, step, &ws);
    require(allowed.count(tok) == 1, "top_k=3 sampled token outside top-3 set");
    seen.insert(tok);
  }
  require(seen == allowed, "top_k=3 should visit all three top candidates");
}

void test_top_p_filtering() {
  // Exact probabilities: [0.55, 0.25, 0.12, 0.05, 0.03]
  const std::vector<float> target_probs = {0.55f, 0.25f, 0.12f, 0.05f, 0.03f};
  std::vector<float> logits(target_probs.size());
  for (std::size_t i = 0; i < target_probs.size(); ++i) logits[i] = std::log(target_probs[i]);

  SamplingParams params;
  params.seed = 9001;
  params.temperature = 1.0f;
  params.top_k = 0;  // disabled
  params.top_p = 0.75f;  // cum(0)=0.55, cum(0..1)=0.80 >= 0.75 -> nucleus {0, 1}
  params.repetition_penalty = 1.0f;

  int count0 = 0;
  int count1 = 0;
  SamplerWorkspace ws;
  constexpr int k_trials = 1000;
  for (int i = 0; i < k_trials; ++i) {
    const std::uint32_t tok = sample_logits(
        logits.data(), static_cast<int>(logits.size()), params, nullptr, 0, 3, static_cast<std::uint64_t>(i), &ws);
    require(tok == 0u || tok == 1u, "top_p=0.75 sampled token outside nucleus {0, 1}");
    if (tok == 0u) ++count0;
    else ++count1;
  }
  require(count0 > 0 && count1 > 0, "top_p=0.75 should sample both tokens in nucleus");
  const float ratio0 = static_cast<float>(count0) / static_cast<float>(k_trials);
  const float expected0 = 0.55f / (0.55f + 0.25f);  // 0.6875
  require(std::fabs(ratio0 - expected0) < 0.06f, "top_p renormalized distribution drifted from expected ratio");

  // top_p smaller than top-1 probability must still keep token 0.
  params.top_p = 0.20f;
  for (int i = 0; i < 128; ++i) {
    const std::uint32_t tok = sample_logits(
        logits.data(), static_cast<int>(logits.size()), params, nullptr, 0, 4, static_cast<std::uint64_t>(i), &ws);
    require(tok == 0u, "top_p=0.20 must collapse nucleus to top-1 token");
  }
}

void test_repetition_penalty() {
  std::vector<float> logits = {4.0f, -4.0f, 3.0f, 2.5f};
  const std::vector<std::uint32_t> dup_hist = {0u, 1u, 0u, 0u, 1u};
  apply_repetition_penalty(logits.data(), 4, dup_hist.data(), dup_hist.size(), 2.0f);

  require(std::fabs(logits[0] - 2.0f) < 1e-6f, "positive seen logit must divide by penalty once");
  require(std::fabs(logits[1] - (-8.0f)) < 1e-6f, "negative seen logit must multiply by penalty once");
  require(std::fabs(logits[2] - 3.0f) < 1e-6f, "unseen logit must be unchanged");

  // Greedy sampling switches from token 0 (4.0 -> 2.0) to token 2 (3.0) when token 0 is in history.
  const std::vector<float> base_logits = {4.0f, -4.0f, 3.0f, 2.5f};
  SamplingParams params;
  params.temperature = 0.0f;
  params.repetition_penalty = 2.0f;
  params.repetition_window = 2;

  require(sample_logits(base_logits.data(), 4, params, nullptr, 0, 0, 0) == 0u,
          "without history greedy picks token 0");
  const std::vector<std::uint32_t> recent_hist = {3u, 0u};
  require(sample_logits(base_logits.data(), 4, params, recent_hist.data(), recent_hist.size(), 0, 0) == 2u,
          "with token 0 in window greedy must switch to token 2");

  // Window=2 ignores token 0 when pushed out by {1, 3}.
  const std::vector<std::uint32_t> aged_hist = {0u, 1u, 3u};
  require(sample_logits(base_logits.data(), 4, params, aged_hist.data(), aged_hist.size(), 0, 0) == 0u,
          "token outside repetition_window must not be penalized");
}

void test_kv_cache_bounds_and_reset() {
  MtpKvCache kv;
  require(throws_exception([&] { kv.init(2, 2, 4, 0); }), "max_codebooks=0 must throw");
  require(throws_exception([&] { kv.init(2, 2, 4, 11); }), "max_codebooks=11 must throw");

  kv.init(2, 2, 4, 10);
  const std::size_t alloc_bytes = kv.bytes_allocated();
  require(alloc_bytes == 2u * 10u * 2u * 4u * 2u * sizeof(float), "unexpected KV allocation size");
  require(kv.max_len() == 10 && kv.seq_len() == 0 && !kv.is_full(), "initial KV state mismatch");

  for (int pos = 0; pos < 10; ++pos) {
    kv.key_slot(0, pos)[0] = static_cast<float>(pos);
    kv.value_slot(1, pos)[0] = static_cast<float>(pos * 2);
    kv.advance();
  }
  require(kv.seq_len() == 10 && kv.is_full(), "KV should be full at pos 10");
  require(throws_exception([&] { kv.advance(); }), "advancing beyond max_codebooks=10 must throw");
  require(throws_exception([&] { (void)kv.key_slot(0, 10); }), "slot index 10 must throw");

  kv.reset();
  require(kv.seq_len() == 0 && !kv.is_full(), "reset must zero seq_len");
  require(kv.bytes_allocated() == alloc_bytes, "reset must not reallocate KV storage");
}

void test_10_codebook_emission_and_kv_isolation() {
  SyntheticMtpFixture fx;
  CodebookMtpDecoder dec_a;
  CodebookMtpDecoder dec_b;
  dec_a.init(fx.cfg, fx.weights);
  dec_b.init(fx.cfg, fx.weights);

  SamplingConfig sc;
  sc.semantic.seed = 12345;
  sc.semantic.temperature = 0.8f;
  sc.semantic.top_k = 16;
  sc.semantic.top_p = 0.9f;
  sc.semantic.repetition_penalty = 1.15f;

  auto make_hidden = [&](int frame_idx) {
    std::vector<float> h(static_cast<std::size_t>(fx.cfg.slow_hidden_size));
    for (int i = 0; i < fx.cfg.slow_hidden_size; ++i) {
      h[static_cast<std::size_t>(i)] = det_weight(800ULL + static_cast<std::uint64_t>(frame_idx),
                                                  static_cast<std::size_t>(i), 1.0f);
    }
    return h;
  };
  auto make_sem_logits = [&](int frame_idx) {
    std::vector<float> lg(static_cast<std::size_t>(fx.cfg.semantic_vocab_size), 0.0f);
    for (int i = 0; i < 31; ++i) {
      lg[static_cast<std::size_t>(i)] = det_weight(900ULL + static_cast<std::uint64_t>(frame_idx),
                                                   static_cast<std::size_t>(i), 2.0f);
    }
    lg[fx.cfg.eos_token_id] = -100.0f;
    lg[fx.cfg.semantic_stop_token_id] = -100.0f;
    return lg;
  };

  std::vector<MtpFrame> frames_a;
  for (int t = 0; t < 5; ++t) {
    const auto h = make_hidden(t);
    const auto lg = make_sem_logits(t);
    const MtpFrame fa = dec_a.step_frame(h.data(), lg.data(), sc);
    const MtpFrame fb = dec_b.step_frame(h.data(), lg.data(), sc);

    require(!fa.is_eos && !fb.is_eos, "non-EOS frame flagged as EOS");
    require(fa.frame_index == t && fb.frame_index == t, "frame_index mismatch");
    require(dec_a.kv_cache().seq_len() == 10, "10-codebook frame must occupy exactly 10 KV slots");
    require(fa.codes[0] < 31u, "semantic code out of valid non-stop range");
    for (int cb = 0; cb < k_num_codebooks; ++cb) {
      require(fa.codes[cb] == fb.codes[cb], "identical decoders with same seed must emit identical 10 codes");
      if (cb > 0) {
        require(fa.codes[cb] < static_cast<std::uint32_t>(fx.cfg.codebook_vocab_size),
                "residual codebook id out of bounds");
      }
    }
    frames_a.push_back(fa);
  }
  require(dec_a.frames_emitted() == 5, "frames_emitted mismatch");
  require(dec_a.semantic_history().size() == 5, "semantic_history size mismatch");

  // Verify KV reset isolation: pollute dec_b with a wildly different frame, then reset and re-run frame 0.
  const std::vector<float> noisy_h(static_cast<std::size_t>(fx.cfg.slow_hidden_size), 50.0f);
  const auto lg0 = make_sem_logits(0);
  (void)dec_b.step_frame(noisy_h.data(), lg0.data(), sc);
  dec_b.reset_sequence();
  const auto h0 = make_hidden(0);
  const MtpFrame replay0 = dec_b.step_frame(h0.data(), lg0.data(), sc);
  for (int cb = 0; cb < k_num_codebooks; ++cb) {
    require(replay0.codes[cb] == frames_a[0].codes[cb], "KV cache leaked state across reset/frames");
  }

  // Verify M4 Fish DAC packing [10, T] skips EOS frames and aligns codebook-major layout.
  std::vector<MtpFrame> with_eos = frames_a;
  MtpFrame eos_f;
  eos_f.codes[0] = fx.cfg.eos_token_id;
  eos_f.is_eos = true;
  with_eos.push_back(eos_f);
  const auto packed = pack_frames_codebook_major(with_eos);
  require(packed.size() == 10u * 5u, "packed M4 tensor size mismatch");
  for (int cb = 0; cb < k_num_codebooks; ++cb) {
    for (int t = 0; t < 5; ++t) {
      require(packed[static_cast<std::size_t>(cb) * 5u + static_cast<std::size_t>(t)] == frames_a[static_cast<std::size_t>(t)].codes[cb],
              "packed codebook-major entry mismatch");
    }
  }

  // Verify step_frame_from_hidden matches explicit semantic_lm_head projection.
  dec_a.reset_sequence();
  dec_b.reset_sequence();
  std::vector<float> manual_logits(static_cast<std::size_t>(fx.cfg.semantic_vocab_size), 0.0f);
  for (int r = 0; r < fx.cfg.semantic_vocab_size; ++r) {
    float acc = 0.0f;
    for (int c = 0; c < fx.cfg.slow_hidden_size; ++c) {
      acc += fx.semantic_lm_head[static_cast<std::size_t>(r * fx.cfg.slow_hidden_size + c)] * h0[static_cast<std::size_t>(c)];
    }
    manual_logits[static_cast<std::size_t>(r)] = acc;
  }
  const MtpFrame from_hidden = dec_a.step_frame_from_hidden(h0.data(), sc);
  const MtpFrame from_logits = dec_b.step_frame(h0.data(), manual_logits.data(), sc);
  require(from_hidden.is_eos == from_logits.is_eos, "step_frame_from_hidden EOS mismatch");
  for (int cb = 0; cb < k_num_codebooks; ++cb) {
    require(from_hidden.codes[cb] == from_logits.codes[cb], "step_frame_from_hidden code mismatch");
  }
}

void test_eos_and_stop_termination() {
  SyntheticMtpFixture fx;
  CodebookMtpDecoder dec;
  dec.init(fx.cfg, fx.weights);

  const std::vector<float> hidden(static_cast<std::size_t>(fx.cfg.slow_hidden_size), 0.25f);
  std::vector<float> normal_logits(static_cast<std::size_t>(fx.cfg.semantic_vocab_size), -5.0f);
  normal_logits[3] = 6.0f;

  std::vector<float> eos_logits(static_cast<std::size_t>(fx.cfg.semantic_vocab_size), -5.0f);
  eos_logits[fx.cfg.eos_token_id] = 10.0f;

  std::vector<float> stop_logits(static_cast<std::size_t>(fx.cfg.semantic_vocab_size), -5.0f);
  stop_logits[fx.cfg.semantic_stop_token_id] = 10.0f;

  SamplingConfig greedy;
  greedy.semantic.temperature = 0.0f;
  greedy.semantic.repetition_penalty = 1.0f;

  // 1. Primary EOS on frame 3 stops decode_sequence immediately after 3 valid frames.
  const DecodeResult r1 = dec.decode_sequence(10, greedy, [&](int frame_idx) {
    FrameInputs in;
    in.backbone_hidden = hidden.data();
    in.semantic_logits = (frame_idx == 3) ? eos_logits.data() : normal_logits.data();
    return in;
  });
  require(r1.stopped_by_eos, "decode_sequence must stop on EOS");
  require(r1.stop_token_id == fx.cfg.eos_token_id, "stop_token_id must match eos_token_id");
  require(r1.frames.size() == 3u, "expected exactly 3 frames before EOS");
  require(dec.eos_reached() && dec.frames_emitted() == 3, "decoder EOS state mismatch");

  // Calling step_frame after EOS stays idempotently EOS without advancing frames.
  const MtpFrame after_eos = dec.step_frame(hidden.data(), normal_logits.data(), greedy);
  require(after_eos.is_eos && dec.frames_emitted() == 3, "post-EOS step_frame must stay EOS");

  // 2. Secondary semantic_stop_token_id terminates cleanly after reset_sequence().
  dec.reset_sequence();
  require(!dec.eos_reached() && dec.frames_emitted() == 0, "reset_sequence must clear EOS");
  const DecodeResult r2 = dec.decode_sequence(8, greedy, [&](int frame_idx) {
    FrameInputs in;
    in.backbone_hidden = hidden.data();
    in.semantic_logits = (frame_idx == 2) ? stop_logits.data() : normal_logits.data();
    return in;
  });
  require(r2.stopped_by_eos && r2.stop_token_id == fx.cfg.semantic_stop_token_id,
          "semantic_stop_token_id must terminate sequence");
  require(r2.frames.size() == 2u, "expected 2 frames before semantic stop");

  // 3. min_eos_frame suppresses early EOS and permits EOS once frame_index >= min_eos_frame.
  dec.reset_sequence();
  SamplingConfig min_eos = greedy;
  min_eos.min_eos_frame = 2;
  std::vector<float> eos_preferred = normal_logits;
  eos_preferred[fx.cfg.eos_token_id] = 12.0f;
  const DecodeResult r3 = dec.decode_sequence(6, min_eos, [&](int) {
    FrameInputs in;
    in.backbone_hidden = hidden.data();
    in.semantic_logits = eos_preferred.data();
    return in;
  });
  require(r3.stopped_by_eos && r3.frames.size() == 2u, "min_eos_frame=2 must emit 2 frames then stop");
  require(r3.frames[0].codes[0] == 3u && r3.frames[1].codes[0] == 3u, "suppressed frames must select best non-EOS token");
}

void test_negative_validation() {
  CodebookMtpDecoder uninit;
  const std::vector<float> dummy(33, 0.0f);
  SamplingConfig sc;
  require(throws_exception([&] { (void)uninit.step_frame(dummy.data(), dummy.data(), sc); }),
          "uninitialized decoder must throw");

  SyntheticMtpFixture fx;
  {
    MtpConfig bad = fx.cfg;
    bad.num_codebooks = 11;
    require(throws_exception([&] { uninit.init(bad, fx.weights); }), "num_codebooks=11 must throw");
  }
  {
    MtpConfig bad = fx.cfg;
    bad.head_dim = 5;
    require(throws_exception([&] { uninit.init(bad, fx.weights); }), "odd head_dim must throw");
  }
  {
    MtpConfig bad = fx.cfg;
    bad.num_attention_heads = 5;
    bad.num_key_value_heads = 2;
    require(throws_exception([&] { uninit.init(bad, fx.weights); }), "non-divisible GQA heads must throw");
  }
  {
    MtpWeights bad_w = fx.weights;
    bad_w.input_proj_w = nullptr;
    require(throws_exception([&] { uninit.init(fx.cfg, bad_w); }),
            "missing input_proj_w with slow_hidden != hidden must throw");
  }
  // Blocker #7 regression tests: overflowing KV and attention dim products must throw before allocating.
  {
    MtpKvCache kv;
    require(throws_exception([&] { kv.init(1, 1 << 20, 1 << 12, 10); }),
            "MtpKvCache::init signed int kv_dim overflow must throw");
  }
  {
    MtpConfig bad = fx.cfg;
    bad.num_attention_heads = 1 << 20;
    bad.num_key_value_heads = 1 << 10;
    bad.head_dim = 1 << 12;
    require(throws_exception([&] { uninit.init(bad, fx.weights); }),
            "CodebookMtpDecoder::init q_dim overflow must throw");
  }
}

}  // namespace

int main() {
  try {
    test_deterministic_seeded_sampling();
    test_top_k_filtering();
    test_top_p_filtering();
    test_repetition_penalty();
    test_kv_cache_bounds_and_reset();
    test_10_codebook_emission_and_kv_isolation();
    test_eos_and_stop_termination();
    test_negative_validation();
    std::printf("test_drama3_codebook_mtp: all 8 test suites passed\n");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "test_drama3_codebook_mtp FAILED: %s\n", ex.what());
    return 1;
  }
}
