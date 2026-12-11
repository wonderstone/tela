#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/qwen3_tts/qwen3_tts.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path find_dir(const char* env_name, const fs::path& win_default) {
  if (const std::string e = h3::os::env_var(env_name); !e.empty()) return e;
  std::error_code ec;
  if (fs::exists(win_default, ec)) return win_default;
  return {};
}

double cosine_sim(const float* a, const float* b, std::size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    dot += double(a[i]) * double(b[i]);
    na += double(a[i]) * double(a[i]);
    nb += double(b[i]) * double(b[i]);
  }
  return (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
}

}  // namespace

int main() {
  return check::run("qwen3_tts_clone", [] {
    // 0. Pure unit check for ICL trailing-silence padding helper
    {
      constexpr int sr = 24000;
      std::vector<float> short_tail(sr + 2400, 0.0f);  // 1.0s tone + 100ms silence
      for (int i = 0; i < sr; ++i) short_tail[i] = 0.25f;
      const auto padded = h3::qwen3_tts::ensure_icl_trailing_silence(
          short_tail.data(), static_cast<int>(short_tail.size()), sr, 550);
      check::require(padded.size() == std::size_t(sr + 13200),
                     "expected 100ms tail to be padded to 550ms (13200 samples)");
      // Idempotent when already >= 550ms
      const auto padded2 = h3::qwen3_tts::ensure_icl_trailing_silence(
          padded.data(), static_cast<int>(padded.size()), sr, 550);
      check::require(padded2.size() == padded.size(), "already-padded audio should not grow");
      // Disabled when min_silence_ms == 0
      const auto raw = h3::qwen3_tts::ensure_icl_trailing_silence(
          short_tail.data(), static_cast<int>(short_tail.size()), sr, 0);
      check::require(raw.size() == short_tail.size(), "min_silence_ms=0 should disable padding");
    }

    const fs::path golden_dir = find_dir("TELA_QWEN3_GOLDEN", R"(E:\TelaBuild\tmp\qwen3_golden)");
    const fs::path base_dir = find_dir("TELA_QWEN3_BASE_MODEL", R"(D:\Shared-Models\tts\qwen3_tts_12hz_1_7b_base)");
    if (golden_dir.empty() || base_dir.empty()) {
      throw check::Skip{"Qwen3-TTS Base model or golden dir not found"};
    }

    h3::Safetensors sf(golden_dir / "base_17b_clone_ref.safetensors");
    const auto ref_wav = check::read<float>(sf, "ref_wav");
    const auto g_mel = check::read<float>(sf, "mel");
    const auto g_spk = check::read<float>(sf, "spk_emb");
    const auto g_codes_i64 = check::read<std::int64_t>(sf, sf.has("ref_codes_fp32") ? "ref_codes_fp32" : "ref_codes");

    // 1. Slaney mel spectrogram numerical match
    int mel_frames = 0;
    const auto got_mel = h3::qwen3_tts::compute_mel_spectrogram_f32(
        ref_wav.data(), static_cast<int>(ref_wav.size()), mel_frames);
    check::require(got_mel.size() == g_mel.size(),
                   "mel size mismatch got=" + std::to_string(got_mel.size()) +
                       " gold=" + std::to_string(g_mel.size()));
    const double mel_cos = cosine_sim(got_mel.data(), g_mel.data(), got_mel.size());
    std::printf("  mel: frames=%d cos=%.6f\n", mel_frames, mel_cos);
    check::require(mel_cos > 0.99999, "mel spectrogram mismatch");

    // 2. SpeakerEncoder & Mimi SpeechEncoder vs PyTorch golden
    h3::qwen3_tts::Qwen3TTS base_tts;
    base_tts.load(base_dir);

    cudaStream_t enc_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&enc_stream));

    const auto got_spk = base_tts.speaker_encoder().encode_wav(
        base_tts.weights(), ref_wav.data(), static_cast<int>(ref_wav.size()), enc_stream);
    check::require(got_spk.size() == g_spk.size(), "spk_emb size mismatch");
    const double spk_cos = cosine_sim(got_spk.data(), g_spk.data(), got_spk.size());
    std::printf("  speaker_encoder: dim=%zu cos=%.6f\n", got_spk.size(), spk_cos);
    check::require(spk_cos > 0.9995, "speaker embedding mismatch");

    int ref_frames = 0;
    const auto got_codes = base_tts.speech_encoder().encode_wav(
        base_tts.weights(), ref_wav.data(), static_cast<int>(ref_wav.size()), ref_frames, enc_stream);
    cudaStreamDestroy(enc_stream);

    const int g_frames = static_cast<int>(sf.at("ref_codes").shape[0]);
    const int n_groups = static_cast<int>(sf.at("ref_codes").shape[1]);
    check::require(ref_frames == g_frames, "ref_codes frame count mismatch");
    int exact = 0;
    for (std::size_t i = 0; i < got_codes.size(); ++i) {
      if (got_codes[i] == static_cast<std::int32_t>(g_codes_i64[i])) ++exact;
    }
    const double match_rate = double(exact) / double(got_codes.size());
    std::printf("  speech_encoder: frames=%d groups=%d exact=%d/%zu (%.2f%%)\n",
                ref_frames, n_groups, exact, got_codes.size(), match_rate * 100.0);
    check::require(match_rate > 0.95, "speech_encoder ref_codes match rate too low");

    // 3. Zero-Shot VoiceClone E2E (both ICL mode and X-Vector mode)
    h3::qwen3_tts::GenerateRequest icl_req;
    icl_req.text = "这是一段零样本声音克隆的测试。";
    icl_req.language = "Chinese";
    icl_req.ref_wav_24k = ref_wav.data();
    icl_req.ref_wav_samples = static_cast<int>(ref_wav.size());
    icl_req.ref_text = "今天天气真好。";
    icl_req.x_vector_only_mode = false;
    const auto icl_res = base_tts.synthesize(icl_req);
    std::printf("  clone ICL: frames=%d wav=%zu total=%.1fms\n",
                icl_res.frames, icl_res.wav.size(), icl_res.total_ms);
    check::require(icl_res.frames > 0 && !icl_res.wav.empty(), "ICL VoiceClone failed");
    const std::size_t exp_samples = std::size_t(icl_res.frames) * 1920 - 555;
    check::require(icl_res.wav.size() == exp_samples,
                   "ICL prefixed vocoder decode sample count mismatch");
    for (float v : icl_res.wav) check::require(std::isfinite(v), "ICL wav contains non-finite sample");

    // Repeated ICL synthesis with identical seed must be bit-identical
    const auto icl_res2 = base_tts.synthesize(icl_req);
    check::require(icl_res2.wav.size() == icl_res.wav.size() && icl_res2.wav == icl_res.wav,
                   "ICL repeated synthesis with same seed drifted");

    // Streaming ICL synthesis with ref_codes left context must match frame/sample count
    const auto icl_stream = base_tts.synthesize_streaming(icl_req, nullptr, 12, 24);
    check::require(icl_stream.frames == icl_res.frames && icl_stream.wav.size() == icl_res.wav.size(),
                   "ICL streaming wav length mismatch vs non-streaming");

    h3::qwen3_tts::GenerateRequest xv_req = icl_req;
    xv_req.x_vector_only_mode = true;
    xv_req.ref_text.clear();
    const auto xv_res = base_tts.synthesize(xv_req);
    std::printf("  clone XV: frames=%d wav=%zu total=%.1fms\n",
                xv_res.frames, xv_res.wav.size(), xv_res.total_ms);
    check::require(xv_res.frames > 0 && !xv_res.wav.empty(), "XV VoiceClone failed");
  });
}
