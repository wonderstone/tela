#include "models/drama3/codebook_mtp.h"
#include "models/drama3/codec_contract.h"
#include "models/drama3/fish_dac.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

float det_weight(std::uint64_t tag, std::size_t idx, float scale = 0.25f) {
  const float u = uniform_f32(0x522D3A3ULL, tag, static_cast<std::uint64_t>(idx));
  return (u * 2.0f - 1.0f) * scale;
}

struct ContractMtpFixture {
  MtpConfig cfg;
  std::vector<float> input_proj_w;
  std::vector<float> input_proj_b;
  std::vector<float> final_norm;

  struct LayerBuf {
    std::vector<float> input_norm;
    std::vector<float> wq;
    std::vector<float> wk;
    std::vector<float> wv;
    std::vector<float> wo;
    std::vector<float> post_attn_norm;
    std::vector<float> w_gate;
    std::vector<float> w_up;
    std::vector<float> w_down;
  };
  std::vector<LayerBuf> layer_bufs;
  std::array<std::vector<float>, k_num_residual_codebooks> codebook_embs;
  std::array<std::vector<float>, k_num_residual_codebooks> lm_heads;
  MtpWeights weights;

  explicit ContractMtpFixture(const Drama3CodecContract& contract) {
    cfg.apply_contract(contract);
    cfg.slow_hidden_size = 16;
    cfg.hidden_size = 16;
    cfg.intermediate_size = 24;
    cfg.num_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 4;

    const int H = cfg.hidden_size;
    const int I = cfg.intermediate_size;
    const int Q = cfg.num_attention_heads * cfg.head_dim;
    const int KV = cfg.num_key_value_heads * cfg.head_dim;

    input_proj_b.assign(static_cast<std::size_t>(H), 0.0f);
    final_norm.assign(static_cast<std::size_t>(H), 1.0f);

    layer_bufs.resize(static_cast<std::size_t>(cfg.num_layers));
    weights.layers.resize(static_cast<std::size_t>(cfg.num_layers));
    for (int l = 0; l < cfg.num_layers; ++l) {
      auto& lb = layer_bufs[static_cast<std::size_t>(l)];
      const std::uint64_t base = 100ULL * static_cast<std::uint64_t>(l + 1);
      lb.input_norm.assign(static_cast<std::size_t>(H), 1.0f);
      lb.post_attn_norm.assign(static_cast<std::size_t>(H), 1.0f);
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
      lw.post_attn_norm = lb.post_attn_norm.data();
      lw.w_gate = lb.w_gate.data();
      lw.w_up = lb.w_up.data();
      lw.w_down = lb.w_down.data();
    }

    for (int r = 0; r < k_num_residual_codebooks; ++r) {
      const int emb_vocab = (r == 0) ? cfg.semantic_vocab_size : cfg.codebook_vocab_size;
      codebook_embs[static_cast<std::size_t>(r)].resize(static_cast<std::size_t>(emb_vocab) *
                                                        static_cast<std::size_t>(H));
      for (std::size_t i = 0; i < codebook_embs[static_cast<std::size_t>(r)].size(); ++i) {
        codebook_embs[static_cast<std::size_t>(r)][i] =
            det_weight(500ULL + static_cast<std::uint64_t>(r), i, 0.35f);
      }
      lm_heads[static_cast<std::size_t>(r)].resize(
          static_cast<std::size_t>(cfg.codebook_vocab_size) * static_cast<std::size_t>(H));
      for (std::size_t i = 0; i < lm_heads[static_cast<std::size_t>(r)].size(); ++i) {
        lm_heads[static_cast<std::size_t>(r)][i] =
            det_weight(600ULL + static_cast<std::uint64_t>(r), i, 0.35f);
      }
      weights.codebook_emb[static_cast<std::size_t>(r)] =
          codebook_embs[static_cast<std::size_t>(r)].data();
      weights.lm_head[static_cast<std::size_t>(r)] = lm_heads[static_cast<std::size_t>(r)].data();
    }
    weights.input_proj_b = input_proj_b.data();
    weights.final_norm = final_norm.data();
  }
};

void test_default_contract_alignment() {
  const Drama3CodecContract contract{};
  contract.validate();

  const MtpConfig mtp_defaults{};
  const FishDacConfig dac_defaults{};

  require(mtp_defaults.num_codebooks == dac_defaults.num_codebooks,
          "M3 and M4 default num_codebooks must agree");
  require(mtp_defaults.codebook_vocab_size == dac_defaults.codebook_size,
          "M3 and M4 default residual codebook vocab size must agree (1024)");
  require(mtp_defaults.eos_token_id == static_cast<std::uint32_t>(dac_defaults.codebook_size_for(0)),
          "M3 default EOS must sit right above M4 codebook 0 range");
  require(mtp_defaults.semantic_vocab_size == dac_defaults.codebook_size_for(0) + 1,
          "M3 default semantic_vocab_size must equal M4 codebook 0 size + 1 (EOS)");
  require(dac_defaults.sample_rate_hz == 44100, "M4 default sample rate must be 44.1 kHz");
  require(dac_defaults.hop_length() == 512, "M4 default hop length must be 512");
}

void test_m3_to_m4_default_1024_pipeline() {
  const Drama3CodecContract contract{};
  ContractMtpFixture mtp_fx(contract);
  CodebookMtpDecoder mtp;
  mtp.init(mtp_fx.cfg, mtp_fx.weights);

  // Full 1024-entry RVQ codebooks + 10 codebooks + authentic {8, 8, 4, 2} hop=512 at 44.1 kHz.
  FishDacConfig dac_cfg;
  dac_cfg.apply_contract(contract);
  dac_cfg.codebook_dim = 4;
  dac_cfg.latent_dim = 8;
  dac_cfg.decoder_dim = 16;  // compact channels for fast CPU smoke test; authentic hop=512 & vocab=1024
  dac_cfg.out_channels = 1;
  dac_cfg.upsample_rates = {8, 8, 4, 2};
  dac_cfg.residual_dilations = {1, 3, 9};
  FishDacDecoder dac(make_initialized_weights(dac_cfg, /*seed=*/2026, /*weight_scale=*/0.25f));

  SamplingConfig sc;
  sc.semantic.seed = 522;
  sc.semantic.temperature = 0.85f;
  sc.semantic.top_k = 32;
  sc.semantic.top_p = 0.95f;
  sc.semantic.repetition_penalty = 1.1f;

  constexpr int k_target_frames = 6;
  std::vector<std::vector<float>> hiddens(k_target_frames + 1);
  std::vector<std::vector<float>> sem_logits(k_target_frames + 1);
  for (int t = 0; t <= k_target_frames; ++t) {
    hiddens[static_cast<std::size_t>(t)].resize(static_cast<std::size_t>(mtp_fx.cfg.slow_hidden_size));
    for (int i = 0; i < mtp_fx.cfg.slow_hidden_size; ++i) {
      hiddens[static_cast<std::size_t>(t)][static_cast<std::size_t>(i)] =
          det_weight(900ULL + static_cast<std::uint64_t>(t), static_cast<std::size_t>(i), 1.0f);
    }
    sem_logits[static_cast<std::size_t>(t)].assign(
        static_cast<std::size_t>(mtp_fx.cfg.semantic_vocab_size), -1.0f);
    if (t == k_target_frames) {
      sem_logits[static_cast<std::size_t>(t)][mtp_fx.cfg.eos_token_id] = 20.0f;
    } else {
      for (int v = 0; v < contract.semantic_codebook_size; ++v) {
        sem_logits[static_cast<std::size_t>(t)][static_cast<std::size_t>(v)] =
            det_weight(1200ULL + static_cast<std::uint64_t>(t), static_cast<std::size_t>(v), 2.5f);
      }
      // Exercise high end of the 1024 vocab directly to prove no off-by-one boundary rejection.
      sem_logits[static_cast<std::size_t>(t)][static_cast<std::size_t>(contract.semantic_codebook_size - 1)] =
          (t == 0) ? 15.0f : 0.0f;
      sem_logits[static_cast<std::size_t>(t)][mtp_fx.cfg.eos_token_id] = -100.0f;
    }
  }

  const DecodeResult decoded = mtp.decode_sequence(12, sc, [&](int frame_idx) {
    FrameInputs in;
    in.backbone_hidden = hiddens[static_cast<std::size_t>(frame_idx)].data();
    in.semantic_logits = sem_logits[static_cast<std::size_t>(frame_idx)].data();
    return in;
  });

  require(decoded.stopped_by_eos, "M3 pipeline sequence must stop on EOS");
  require(decoded.stop_token_id == contract.eos_token_id, "M3 stop token mismatch");
  require(decoded.frames.size() == static_cast<std::size_t>(k_target_frames),
          "M3 emitted unexpected frame count");
  require(decoded.frames[0].codes[0] == 1023u, "expected boundary semantic code 1023 on frame 0");

  // Pack generated M3 frames via shared contract and decode through M4 FishDacDecoder.
  const std::vector<std::int32_t> codes_qt = pack_frames_for_fish_dac(decoded.frames, contract);
  require(codes_qt.size() == static_cast<std::size_t>(contract.num_codebooks) * k_target_frames,
          "packed Fish DAC code buffer size mismatch");

  const std::vector<float> pcm = dac.decode_cpu(codes_qt.data(), k_target_frames);
  const std::size_t expected_samples = static_cast<std::size_t>(k_target_frames) * 512u;
  require(pcm.size() == expected_samples, "M4 PCM sample count mismatch (expected T * 512)");

  double energy = 0.0;
  for (float s : pcm) {
    require(std::isfinite(s), "M4 decoded non-finite PCM sample from M3 output");
    require(s >= -1.0f && s <= 1.0f, "M4 decoded sample outside [-1, 1]");
    energy += static_cast<double>(s) * static_cast<double>(s);
  }
  require(energy > 1e-6, "M4 decoded silent PCM from non-trivial M3 frames");

  // Also verify chunked + streaming overlap-add produce identical finite 44.1 kHz PCM.
  ChunkDecodeConfig chunk_cfg;
  chunk_cfg.chunk_frames = 4;
  chunk_cfg.overlap_frames = 1;
  const std::vector<float> chunked = dac.decode_chunked_cpu(codes_qt.data(), k_target_frames, chunk_cfg);
  require(chunked.size() == expected_samples, "M4 chunked PCM sample count mismatch");

  OverlapAddStream stream(dac, chunk_cfg);
  std::vector<float> streamed = stream.push_codes(codes_qt.data(), k_target_frames);
  const std::vector<float> tail = stream.flush();
  streamed.insert(streamed.end(), tail.begin(), tail.end());
  require(streamed.size() == chunked.size(), "M4 streamed PCM size mismatch vs chunked");
  for (std::size_t i = 0; i < chunked.size(); ++i) {
    require(std::isfinite(streamed[i]) && std::fabs(streamed[i] - chunked[i]) < 1e-6f,
            "M4 streamed PCM diverged from chunked PCM");
  }

  // Verify 44.1 kHz WAV PCM16 serialization of the M3 -> M4 output.
  const std::vector<std::uint8_t> wav =
      encode_wav_pcm16(pcm.data(), pcm.size(), dac.config().sample_rate_hz, 1);
  require(wav.size() == 44u + expected_samples * 2u, "44.1 kHz WAV byte size mismatch");
  require(std::memcmp(wav.data(), "RIFF", 4) == 0 && std::memcmp(wav.data() + 8, "WAVE", 4) == 0,
          "invalid WAV header from M3 -> M4 pipeline");
}

void test_asymmetric_semantic_contract_and_bounds() {
  // Checkpoint with distinct semantic codebook size (2048) + offset (64) and 1024 residual codebooks.
  Drama3CodecContract contract;
  contract.semantic_codebook_size = 2048;
  contract.residual_codebook_size = 1024;
  contract.semantic_token_offset = 64;
  contract.eos_token_id = 64u + 2048u;
  contract.validate();

  ContractMtpFixture mtp_fx(contract);
  CodebookMtpDecoder mtp;
  mtp.init(mtp_fx.cfg, mtp_fx.weights);

  FishDacConfig dac_cfg;
  dac_cfg.apply_contract(contract);
  dac_cfg.codebook_dim = 4;
  dac_cfg.latent_dim = 8;
  dac_cfg.decoder_dim = 16;
  dac_cfg.upsample_rates = {4, 2};  // hop = 8 for fast verification
  dac_cfg.residual_dilations = {1, 3, 9};
  FishDacDecoder dac(make_initialized_weights(dac_cfg, /*seed=*/77, /*weight_scale=*/0.2f));

  SamplingConfig sc;
  sc.semantic.temperature = 0.0f;
  sc.semantic.repetition_penalty = 1.0f;

  std::vector<float> h(static_cast<std::size_t>(mtp_fx.cfg.slow_hidden_size), 0.3f);
  std::vector<float> lg(static_cast<std::size_t>(mtp_fx.cfg.semantic_vocab_size), -5.0f);
  lg[0] = 100.0f;            // out-of-contract ID below offset=64 must be masked out during sampling
  lg[64u + 2047u] = 10.0f;   // highest valid offset semantic token -> maps to RVQ code 2047

  const MtpFrame f = mtp.step_frame(h.data(), lg.data(), sc);
  require(!f.is_eos && f.codes[0] == 64u + 2047u, "expected offset semantic token (must mask ID 0)");

  const std::vector<std::int32_t> codes_qt = pack_frames_for_fish_dac({f}, contract);
  require(codes_qt[0] == 2047, "semantic_token_offset must map to 0-based RVQ index");

  const std::vector<float> pcm = dac.decode_cpu(codes_qt.data(), 1);
  require(pcm.size() == 8u, "asymmetric contract decode sample count mismatch");
  for (float s : pcm) {
    require(std::isfinite(s) && s >= -1.0f && s <= 1.0f, "asymmetric contract sample out of bounds");
  }

  // Out-of-contract frame must fail closed in pack_frames_for_fish_dac.
  MtpFrame bad_frame = f;
  bad_frame.codes[1] = 1024u;  // exceeds residual_codebook_size = 1024
  require(throws_exception([&] { (void)pack_frames_for_fish_dac({bad_frame}, contract); }),
          "out-of-range residual code must fail closed");
}

}  // namespace

int main() {
  try {
    test_default_contract_alignment();
    test_m3_to_m4_default_1024_pipeline();
    test_asymmetric_semantic_contract_and_bounds();
    std::printf("test_drama3_pipeline: ALL 3 SUITES PASSED\n");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "test_drama3_pipeline FAILED: %s\n", ex.what());
    return 1;
  }
}
