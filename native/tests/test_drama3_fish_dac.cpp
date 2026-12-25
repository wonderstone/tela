#include "models/drama3/fish_dac.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

static_assert(std::is_constructible_v<h3::drama3::OverlapAddStream, const h3::drama3::FishDacDecoder&>,
              "OverlapAddStream must accept lvalue FishDacDecoder");
static_assert(!std::is_constructible_v<h3::drama3::OverlapAddStream, h3::drama3::FishDacDecoder&&>,
              "OverlapAddStream must reject rvalue FishDacDecoder");
static_assert(!std::is_constructible_v<h3::drama3::OverlapAddStream, const h3::drama3::FishDacDecoder&&>,
              "OverlapAddStream must reject const rvalue FishDacDecoder");
static_assert(!std::is_constructible_v<h3::drama3::OverlapAddStream, h3::drama3::FishDacDecoder&&,
                                       h3::drama3::ChunkDecodeConfig>,
              "OverlapAddStream must reject rvalue FishDacDecoder with config");

namespace {

constexpr double k_pi = 3.14159265358979323846;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error(msg);
}

std::uint16_t read_u16_le(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0]) | static_cast<std::uint16_t>(std::uint16_t(p[1]) << 8);
}

std::uint32_t read_u32_le(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

void test_weight_norm_folding() {
  const float g[2] = {2.5f, 4.0f};
  const float v[2 * 2 * 3] = {
      3.0f, 4.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // norm = 5.0 -> scale = 0.5
      0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,  // zero norm -> exact 0 without NaN
  };
  const std::vector<float> w = h3::drama3::fold_weight_norm(g, v, 2, 2, 3);
  require(w.size() == 12, "weight_norm size mismatch");
  require(std::fabs(w[0] - 1.5f) < 1e-6f && std::fabs(w[1] - 2.0f) < 1e-6f, "weight_norm row 0 mismatch");
  double norm0 = 0.0;
  for (int j = 0; j < 6; ++j) norm0 += double(w[j]) * double(w[j]);
  require(std::fabs(std::sqrt(norm0) - 2.5) < 1e-6, "weight_norm row 0 L2 norm mismatch");
  for (int j = 6; j < 12; ++j) {
    require(std::isfinite(w[j]) && w[j] == 0.0f, "weight_norm zero row must be exact 0");
  }
}

void test_rvq_lookup_sum() {
  using namespace h3::drama3;
  constexpr int Q = k_fish_dac_num_codebooks;
  constexpr int V = 16;
  constexpr int T = 4;

  // 1) Direct summation (codebook_dim == latent_dim)
  {
    constexpr int D = 6;
    std::vector<RvqCodebook> cbs(Q);
    for (int q = 0; q < Q; ++q) {
      cbs[q].codebook_size = V;
      cbs[q].codebook_dim = D;
      cbs[q].latent_dim = D;
      cbs[q].embeddings.resize(std::size_t(V) * D);
      for (int c = 0; c < V; ++c) {
        for (int d = 0; d < D; ++d) {
          cbs[q].embeddings[std::size_t(c) * D + d] = float((q + 1) * 0.1 + c * 0.01 + d * 0.001);
        }
      }
    }

    std::vector<std::int32_t> codes(std::size_t(Q) * T);
    for (int q = 0; q < Q; ++q) {
      for (int t = 0; t < T; ++t) {
        codes[std::size_t(q) * T + t] = (q * 3 + t * 2) % V;
      }
    }

    std::vector<float> out(std::size_t(D) * T, -99.0f);
    rvq_lookup_sum_cpu(cbs, codes.data(), Q, T, out.data());

    for (int d = 0; d < D; ++d) {
      for (int t = 0; t < T; ++t) {
        double expected = 0.0;
        for (int q = 0; q < Q; ++q) {
          const int code = codes[std::size_t(q) * T + t];
          expected += double(cbs[q].embeddings[std::size_t(code) * D + d]);
        }
        const float got = out[std::size_t(d) * T + t];
        require(std::fabs(double(got) - expected) < 1e-5, "RVQ direct sum mismatch");
      }
    }

    // Out-of-range token guard
    std::vector<std::int32_t> bad_codes = codes;
    bad_codes[0] = V;
    bool threw = false;
    try {
      rvq_lookup_sum_cpu(cbs, bad_codes.data(), Q, T, out.data());
    } catch (const std::out_of_range&) {
      threw = true;
    }
    require(threw, "RVQ out-of-range code did not throw");
  }

  // 2) Factorized RVQ (codebook_dim < latent_dim with out_proj + bias)
  {
    constexpr int C = 4;
    constexpr int D = 8;
    std::vector<RvqCodebook> cbs(Q);
    for (int q = 0; q < Q; ++q) {
      cbs[q].codebook_size = V;
      cbs[q].codebook_dim = C;
      cbs[q].latent_dim = D;
      cbs[q].embeddings.resize(std::size_t(V) * C);
      cbs[q].out_proj_weight.resize(std::size_t(D) * C);
      cbs[q].out_proj_bias.resize(D);
      for (int idx = 0; idx < V * C; ++idx) {
        cbs[q].embeddings[idx] = std::sin(float(q * 13 + idx) * 0.25f);
      }
      for (int idx = 0; idx < D * C; ++idx) {
        cbs[q].out_proj_weight[idx] = std::cos(float(q * 7 + idx) * 0.17f) * 0.5f;
      }
      for (int d = 0; d < D; ++d) {
        cbs[q].out_proj_bias[d] = 0.05f * float(q - d);
      }
    }

    std::vector<std::int32_t> codes(std::size_t(Q) * T);
    for (int q = 0; q < Q; ++q) {
      for (int t = 0; t < T; ++t) {
        codes[std::size_t(q) * T + t] = (q + t * 5) % V;
      }
    }

    std::vector<float> out(std::size_t(D) * T);
    rvq_lookup_sum_cpu(cbs, codes.data(), Q, T, out.data());

    for (int d = 0; d < D; ++d) {
      for (int t = 0; t < T; ++t) {
        double expected = 0.0;
        for (int q = 0; q < Q; ++q) {
          const int code = codes[std::size_t(q) * T + t];
          double proj = double(cbs[q].out_proj_bias[d]);
          for (int k = 0; k < C; ++k) {
            proj += double(cbs[q].out_proj_weight[std::size_t(d) * C + k]) *
                    double(cbs[q].embeddings[std::size_t(code) * C + k]);
          }
          expected += proj;
        }
        const float got = out[std::size_t(d) * T + t];
        require(std::fabs(double(got) - expected) < 1e-5, "RVQ factorized sum mismatch");
      }
    }
  }
}

void test_snake1d_math() {
  using namespace h3::drama3;
  Snake1dLayer snake;
  snake.channels = 5;
  snake.alpha = {0.5f, 1.0f, 2.5f, -1.5f, 0.0f};

  const float inputs[6] = {-2.3f, -0.7f, 0.0f, 0.4f, 1.25f, 3.1f};
  constexpr int T = 6;
  std::vector<float> x(std::size_t(snake.channels) * T);
  for (int c = 0; c < snake.channels; ++c) {
    for (int t = 0; t < T; ++t) x[std::size_t(c) * T + t] = inputs[t];
  }

  snake1d_inplace_cpu(x.data(), snake, T);

  for (int c = 0; c < snake.channels; ++c) {
    const double a = double(snake.alpha[c]);
    for (int t = 0; t < T; ++t) {
      const double xv = double(inputs[t]);
      const double s = std::sin(a * xv);
      const double expected = (std::fabs(a) < 1e-12) ? xv : (xv + (s * s) / a);
      const float got = x[std::size_t(c) * T + t];
      require(std::isfinite(got), "Snake1d produced non-finite output");
      require(std::fabs(double(got) - expected) < 1e-5, "Snake1d formula mismatch");
    }
    if (a > 0.0) {
      for (int t = 1; t < T; ++t) {
        require(x[std::size_t(c) * T + t] >= x[std::size_t(c) * T + t - 1] - 1e-6f,
                "Snake1d violated monotonicity for alpha > 0");
      }
    }
  }
}

void test_conv1d_and_transconv1d() {
  using namespace h3::drama3;

  // Dilated Conv1d with dilations {1, 3, 9} and k=7 preserves exact length
  for (int dil : k_fish_dac_res_dilations) {
    Conv1dLayer conv;
    conv.in_channels = 1;
    conv.out_channels = 1;
    conv.kernel_size = 7;
    conv.stride = 1;
    conv.dilation = dil;
    conv.left_pad = 3 * dil;
    conv.right_pad = 3 * dil;
    conv.weight = {1.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, -1.0f};
    conv.bias = {0.25f};

    constexpr int T = 32;
    require(conv1d_out_frames(T, conv) == T, "Dilated conv1d length mismatch");
    std::vector<float> x(T, 0.0f);
    x[15] = 1.0f;  // impulse at t=15
    std::vector<float> y(T, 0.0f);
    conv1d_cpu(x.data(), T, conv, y.data());

    for (int t = 0; t < T; ++t) {
      float expected = 0.25f;
      if (t == 15 + 3 * dil) expected += 1.0f;   // k=0: ti = t - 3*dil == 15
      if (t == 15) expected += 2.0f;             // k=3: ti = t == 15
      if (t == 15 - 3 * dil) expected += -1.0f;  // k=6: ti = t + 3*dil == 15
      require(std::fabs(y[t] - expected) < 1e-6f, "Dilated conv1d impulse response mismatch");
    }
  }

  // ConvTranspose1d for both even (2, 4, 8) and odd (3) strides
  const int strides[4] = {2, 3, 4, 8};
  for (int stride : strides) {
    ConvTranspose1dLayer tc;
    tc.in_channels = 2;
    tc.out_channels = 2;
    tc.kernel_size = 2 * stride;
    tc.stride = stride;
    tc.left_pad = (stride + 1) / 2;
    tc.right_pad = (stride + 1) / 2;
    tc.out_pad = stride % 2;
    tc.weight.resize(std::size_t(tc.in_channels) * tc.out_channels * tc.kernel_size);
    for (std::size_t i = 0; i < tc.weight.size(); ++i) {
      tc.weight[i] = 0.1f * float(static_cast<int>(i % 7) - 3);
    }
    tc.bias = {0.05f, -0.05f};

    constexpr int Tin = 5;
    const int Tout = conv_transpose1d_out_frames(Tin, tc);
    require(Tout == Tin * stride, "ConvTranspose1d upsampled length mismatch");

    std::vector<float> x(std::size_t(tc.in_channels) * Tin);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(float(i + 1) * 0.6f);

    std::vector<float> got(std::size_t(tc.out_channels) * Tout, 0.0f);
    conv_transpose1d_cpu(x.data(), Tin, tc, got.data());

    // Reference scatter-add oracle
    std::vector<double> ref(std::size_t(tc.out_channels) * Tout, 0.0);
    for (int oc = 0; oc < tc.out_channels; ++oc) {
      for (int to = 0; to < Tout; ++to) ref[std::size_t(oc) * Tout + to] = tc.bias[oc];
    }
    for (int ic = 0; ic < tc.in_channels; ++ic) {
      for (int ti = 0; ti < Tin; ++ti) {
        const double xv = double(x[std::size_t(ic) * Tin + ti]);
        for (int oc = 0; oc < tc.out_channels; ++oc) {
          for (int k = 0; k < tc.kernel_size; ++k) {
            const int to = ti * stride + k - tc.left_pad;
            if (to >= 0 && to < Tout) {
              const std::size_t w_idx =
                  (std::size_t(ic) * tc.out_channels + oc) * tc.kernel_size + k;
              ref[std::size_t(oc) * Tout + to] += xv * double(tc.weight[w_idx]);
            }
          }
        }
      }
    }
    for (std::size_t i = 0; i < got.size(); ++i) {
      require(std::fabs(double(got[i]) - ref[i]) < 1e-5, "ConvTranspose1d scatter-add mismatch");
    }
  }
}

void test_full_decoder_upsampling_and_bounds() {
  using namespace h3::drama3;

  // Verify default 44.1 kHz DAC metadata
  FishDacConfig default_cfg;
  default_cfg.validate();
  require(default_cfg.sample_rate_hz == 44100, "default sample rate must be 44100 Hz");
  require(default_cfg.num_codebooks == 10, "default num_codebooks must be 10");
  require(default_cfg.hop_length() == 512, "default hop_length must be 512");

  // Compact channel dims with authentic 10 codebooks, {8, 8, 4, 2} upsampling (hop=512), {1, 3, 9} dilations
  FishDacConfig cfg;
  cfg.num_codebooks = 10;
  cfg.codebook_size = 32;
  cfg.codebook_dim = 4;
  cfg.latent_dim = 8;
  cfg.decoder_dim = 32;
  cfg.out_channels = 1;
  cfg.upsample_rates = {8, 8, 4, 2};
  cfg.residual_dilations = {1, 3, 9};

  FishDacWeights weights = make_initialized_weights(cfg, /*seed=*/42, /*weight_scale=*/0.5f);
  FishDacDecoder decoder(std::move(weights));
  require(decoder.hop_length() == 512, "decoder hop_length mismatch");

  constexpr int T = 3;
  std::vector<std::int32_t> codes_a(std::size_t(cfg.num_codebooks) * T);
  std::vector<std::int32_t> codes_b(std::size_t(cfg.num_codebooks) * T);
  for (int q = 0; q < cfg.num_codebooks; ++q) {
    for (int t = 0; t < T; ++t) {
      codes_a[std::size_t(q) * T + t] = (q * 3 + t * 7) % cfg.codebook_size;
      codes_b[std::size_t(q) * T + t] = (q * 5 + t * 11 + 1) % cfg.codebook_size;
    }
  }

  const std::vector<float> wav_a1 = decoder.decode_cpu(codes_a.data(), T);
  const std::vector<float> wav_a2 = decoder.decode_cpu(codes_a.data(), T);
  const std::vector<float> wav_b = decoder.decode_cpu(codes_b.data(), T);

  require(wav_a1.size() == std::size_t(T) * 512u, "full decode upsampled sample count mismatch");
  require(wav_a1 == wav_a2, "decode_cpu must be deterministic");

  double max_diff_ab = 0.0;
  for (std::size_t i = 0; i < wav_a1.size(); ++i) {
    require(std::isfinite(wav_a1[i]), "decoded sample is non-finite");
    require(wav_a1[i] >= -1.0f && wav_a1[i] <= 1.0f, "decoded sample exceeds [-1, 1] tanh bounds");
    max_diff_ab = std::max(max_diff_ab, std::fabs(double(wav_a1[i]) - double(wav_b[i])));
  }
  require(max_diff_ab > 1e-6, "different RVQ tokens produced identical audio");
}

void test_chunked_and_streaming_overlap_add() {
  using namespace h3::drama3;

  // Fast tiny config for multi-chunk and streaming overlap-add tests
  FishDacConfig cfg;
  cfg.num_codebooks = 10;
  cfg.codebook_size = 16;
  cfg.codebook_dim = 4;
  cfg.latent_dim = 4;
  cfg.decoder_dim = 8;
  cfg.out_channels = 1;
  cfg.upsample_rates = {4, 2};  // hop = 8
  cfg.residual_dilations = {1, 3, 9};

  // 1) Partition-of-unity check: zero weights + non-zero final bias => exact constant tanh(bias)
  {
    FishDacWeights const_w = make_initialized_weights(cfg, /*seed=*/7, /*weight_scale=*/0.0f);
    std::fill(const_w.final_conv.weight.begin(), const_w.final_conv.weight.end(), 0.0f);
    const_w.final_conv.bias = {0.5f};
    const float expected_val = std::tanh(0.5f);

    FishDacDecoder const_dec(std::move(const_w));
    constexpr int T = 23;
    std::vector<std::int32_t> codes(std::size_t(cfg.num_codebooks) * T, 0);
    ChunkDecodeConfig chunk_cfg;
    chunk_cfg.chunk_frames = 8;
    chunk_cfg.overlap_frames = 2;

    const std::vector<float> chunked = const_dec.decode_chunked_cpu(codes.data(), T, chunk_cfg);
    require(chunked.size() == std::size_t(T) * 8u, "chunked constant length mismatch");
    for (float s : chunked) {
      require(std::fabs(s - expected_val) < 1e-6f, "Hann crossfade partition-of-unity ripple detected");
    }
  }

  // 2) Full non-trivial weights: decode_chunked_cpu vs OverlapAddStream equivalence across lengths
  FishDacDecoder decoder(make_initialized_weights(cfg, /*seed=*/123, /*weight_scale=*/0.04f));
  const int test_lengths[5] = {5, 8, 14, 17, 25};
  const int overlaps[2] = {0, 2};

  for (int ov : overlaps) {
    ChunkDecodeConfig chunk_cfg;
    chunk_cfg.chunk_frames = 8;
    chunk_cfg.overlap_frames = ov;

    for (int T : test_lengths) {
      std::vector<std::int32_t> codes(std::size_t(cfg.num_codebooks) * T);
      for (int q = 0; q < cfg.num_codebooks; ++q) {
        for (int t = 0; t < T; ++t) {
          codes[std::size_t(q) * T + t] = (q * 3 + t * 5) % cfg.codebook_size;
        }
      }

      const std::vector<float> batch = decoder.decode_chunked_cpu(codes.data(), T, chunk_cfg);
      require(batch.size() == std::size_t(T) * std::size_t(decoder.hop_length()),
              "decode_chunked_cpu sample count mismatch");

      OverlapAddStream stream(decoder, chunk_cfg);
      std::vector<float> streamed;
      const int push_pattern[4] = {1, 3, 5, 2};
      int cursor = 0;
      int pat_idx = 0;
      while (cursor < T) {
        const int take = std::min(push_pattern[pat_idx++ % 4], T - cursor);
        std::vector<std::int32_t> slice(std::size_t(cfg.num_codebooks) * take);
        for (int q = 0; q < cfg.num_codebooks; ++q) {
          for (int t = 0; t < take; ++t) {
            slice[std::size_t(q) * take + t] = codes[std::size_t(q) * T + cursor + t];
          }
        }
        const std::vector<float> part = stream.push_codes(slice.data(), take);
        streamed.insert(streamed.end(), part.begin(), part.end());
        cursor += take;
      }
      const std::vector<float> tail = stream.flush();
      streamed.insert(streamed.end(), tail.begin(), tail.end());

      require(stream.buffered_frames() == 0, "stream buffered_frames must be 0 after flush");
      require(streamed.size() == batch.size(), "OverlapAddStream length mismatch vs decode_chunked_cpu");
      for (std::size_t i = 0; i < batch.size(); ++i) {
        require(std::isfinite(streamed[i]) && streamed[i] >= -1.0f && streamed[i] <= 1.0f,
                "streamed sample out of finite [-1, 1] bounds");
        require(std::fabs(streamed[i] - batch[i]) < 1e-6f,
                "OverlapAddStream diverged from decode_chunked_cpu");
      }
    }
  }
}

void test_wav_pcm16_44100() {
  using namespace h3::drama3;

  constexpr int sr = k_fish_dac_sample_rate_hz;
  constexpr std::size_t tone_len = 441;  // 10 ms at 44.1 kHz
  std::vector<float> samples;
  samples.reserve(tone_len + 6);
  for (std::size_t i = 0; i < tone_len; ++i) {
    samples.push_back(0.5f * static_cast<float>(std::sin(2.0 * k_pi * 440.0 * double(i) / double(sr))));
  }
  samples.push_back(-1.0f);
  samples.push_back(0.0f);
  samples.push_back(1.0f);
  samples.push_back(1.75f);                                // clamp high
  samples.push_back(-1.75f);                               // clamp low
  samples.push_back(std::numeric_limits<float>::quiet_NaN());  // sanitize NaN -> 0

  const std::vector<std::uint8_t> wav = encode_wav_pcm16(samples.data(), samples.size(), sr, 1);
  const std::uint32_t expected_data_bytes = static_cast<std::uint32_t>(samples.size() * 2u);
  require(wav.size() == 44u + expected_data_bytes, "WAV total byte size mismatch");

  // Validate 44-byte RIFF/WAVE header
  require(std::memcmp(wav.data() + 0, "RIFF", 4) == 0, "missing RIFF tag");
  require(read_u32_le(wav.data() + 4) == 36u + expected_data_bytes, "invalid RIFF chunk size");
  require(std::memcmp(wav.data() + 8, "WAVE", 4) == 0, "missing WAVE tag");
  require(std::memcmp(wav.data() + 12, "fmt ", 4) == 0, "missing fmt chunk");
  require(read_u32_le(wav.data() + 16) == 16u, "invalid PCM fmt chunk size");
  require(read_u16_le(wav.data() + 20) == 1u, "format tag must be 1 (PCM)");
  require(read_u16_le(wav.data() + 22) == 1u, "channels must be 1");
  require(read_u32_le(wav.data() + 24) == 44100u, "sample rate must be 44100");
  require(read_u32_le(wav.data() + 28) == 88200u, "byte rate must be 88200");
  require(read_u16_le(wav.data() + 32) == 2u, "block align must be 2");
  require(read_u16_le(wav.data() + 34) == 16u, "bits per sample must be 16");
  require(std::memcmp(wav.data() + 36, "data", 4) == 0, "missing data chunk");
  require(read_u32_le(wav.data() + 40) == expected_data_bytes, "data chunk size mismatch");

  // Validate PCM sample decoding & clamping
  auto sample_i16 = [&](std::size_t idx) -> std::int16_t {
    return static_cast<std::int16_t>(read_u16_le(wav.data() + 44u + idx * 2u));
  };
  double max_tone_err = 0.0;
  for (std::size_t i = 0; i < tone_len; ++i) {
    const double decoded = double(sample_i16(i)) / 32767.0;
    max_tone_err = std::max(max_tone_err, std::fabs(decoded - double(samples[i])));
  }
  require(max_tone_err < 1e-4, "PCM16 sine quantization error too large");
  require(sample_i16(tone_len + 0) == -32767, "-1.0f PCM16 encoding mismatch");
  require(sample_i16(tone_len + 1) == 0, "0.0f PCM16 encoding mismatch");
  require(sample_i16(tone_len + 2) == 32767, "1.0f PCM16 encoding mismatch");
  require(sample_i16(tone_len + 3) == 32767, ">1.0f clamp mismatch");
  require(sample_i16(tone_len + 4) == -32767, "<-1.0f clamp mismatch");
  require(sample_i16(tone_len + 5) == 0, "NaN sanitization mismatch");

  // Verify write_wav_pcm16 file output matches encode_wav_pcm16 byte-for-byte
  const std::filesystem::path tmp_wav =
      std::filesystem::temp_directory_path() / "test_drama3_fish_dac_44100.wav";
  write_wav_pcm16(tmp_wav, samples.data(), samples.size(), sr, 1);
  std::ifstream in(tmp_wav, std::ios::binary | std::ios::ate);
  require(static_cast<bool>(in), "failed to reopen written WAV file");
  const std::streamsize fsize = in.tellg();
  require(fsize == static_cast<std::streamsize>(wav.size()), "written WAV file size mismatch");
  in.seekg(0);
  std::vector<std::uint8_t> disk_bytes(static_cast<std::size_t>(fsize));
  require(static_cast<bool>(in.read(reinterpret_cast<char*>(disk_bytes.data()), fsize)),
          "failed reading written WAV bytes");
  require(disk_bytes == wav, "written WAV file bytes differ from encode_wav_pcm16");
  in.close();
  std::filesystem::remove(tmp_wav);
}

void test_shortened_pcm_and_checked_arithmetic() {
  using namespace h3::drama3;

  // Blocker #9: shortened final_conv padding must fail closed in chunked/streaming overlap-add
  // instead of reading past decoded audio.
  FishDacConfig cfg;
  cfg.num_codebooks = 10;
  cfg.codebook_size = 16;
  cfg.codebook_dim = 4;
  cfg.latent_dim = 4;
  cfg.decoder_dim = 8;
  cfg.out_channels = 1;
  cfg.upsample_rates = {4, 2};
  cfg.residual_dilations = {1, 3, 9};

  FishDacWeights short_w = make_initialized_weights(cfg, /*seed=*/99, /*weight_scale=*/0.1f);
  short_w.final_conv.left_pad = 0;
  short_w.final_conv.right_pad = 0;  // k=7 without padding shortens PCM by 6 samples
  FishDacDecoder short_dec(std::move(short_w));

  ChunkDecodeConfig chunk_cfg;
  chunk_cfg.chunk_frames = 8;
  chunk_cfg.overlap_frames = 2;
  std::vector<std::int32_t> codes(std::size_t(cfg.num_codebooks) * 16u, 0);

  bool chunked_threw = false;
  try {
    (void)short_dec.decode_chunked_cpu(codes.data(), 16, chunk_cfg);
  } catch (const std::runtime_error&) {
    chunked_threw = true;
  }
  require(chunked_threw, "decode_chunked_cpu with shortened PCM must throw fail-closed");

  OverlapAddStream stream(short_dec, chunk_cfg);
  bool stream_threw = false;
  try {
    (void)stream.push_codes(codes.data(), 16);
  } catch (const std::runtime_error&) {
    stream_threw = true;
  }
  require(stream_threw, "OverlapAddStream with shortened PCM must throw fail-closed");

  // Checked signed arithmetic on conv lengths and ChunkDecodeConfig.
  ChunkDecodeConfig ovf_chunk;
  ovf_chunk.chunk_frames = 10;
  ovf_chunk.overlap_frames = std::numeric_limits<int>::max();
  bool chunk_cfg_threw = false;
  try {
    ovf_chunk.validate();
  } catch (const std::invalid_argument&) {
    chunk_cfg_threw = true;
  }
  require(chunk_cfg_threw, "overflowing overlap_frames in ChunkDecodeConfig must fail");

  ConvTranspose1dLayer huge_tc;
  huge_tc.stride = 8;
  huge_tc.kernel_size = 16;
  bool tc_threw = false;
  try {
    (void)conv_transpose1d_out_frames(std::numeric_limits<int>::max() / 2, huge_tc);
  } catch (const std::overflow_error&) {
    tc_threw = true;
  }
  require(tc_threw, "overflowing conv_transpose1d_out_frames must throw overflow_error");

  Conv1dLayer huge_c;
  huge_c.stride = 1;
  huge_c.kernel_size = 1;
  huge_c.dilation = 1;
  huge_c.left_pad = std::numeric_limits<int>::max();
  huge_c.right_pad = 1;
  bool c_threw = false;
  try {
    (void)conv1d_out_frames(100, huge_c);
  } catch (const std::overflow_error&) {
    c_threw = true;
  }
  require(c_threw, "overflowing conv1d_out_frames must throw overflow_error");
}

}  // namespace

int main() {
  try {
    test_weight_norm_folding();
    test_rvq_lookup_sum();
    test_snake1d_math();
    test_conv1d_and_transconv1d();
    test_full_decoder_upsampling_and_bounds();
    test_chunked_and_streaming_overlap_add();
    test_wav_pcm16_44100();
    test_shortened_pcm_and_checked_arithmetic();
    std::printf("test_drama3_fish_dac: ALL 8 SUITES PASSED\n");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "test_drama3_fish_dac FAILED: %s\n", ex.what());
    return 1;
  }
}
