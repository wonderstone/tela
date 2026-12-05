#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/qwen3_tts/vocoder.h"
#include "models/qwen3_tts/weights.h"
#include "models/text/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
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

float max_abs_diff(const float* a, const float* b, std::size_t n) {
  float m = 0.0f;
  for (std::size_t i = 0; i < n; ++i) {
    m = std::max(m, std::abs(a[i] - b[i]));
  }
  return m;
}

}  // namespace

int main() {
  return check::run("qwen3_tts_ops", [] {
    const fs::path golden_dir = find_dir("TELA_QWEN3_GOLDEN", R"(E:\TelaBuild\tmp\qwen3_golden)");
    const fs::path model_dir = find_dir("TELA_QWEN3_MODEL", R"(D:\Shared-Models\tts\qwen3_tts_12hz_1_7b_customvoice)");
    if (golden_dir.empty() || model_dir.empty()) {
      throw check::Skip{"Qwen3-TTS model or golden dir not found"};
    }

    // 1. Tokenizer exact ID parity against tokenizer_cases.json
    {
      const fs::path tok_json = golden_dir / "tokenizer_cases.json";
      std::ifstream in(tok_json);
      check::require(static_cast<bool>(in), "missing " + tok_json.string());
      const auto cases = nlohmann::json::parse(in);
      h3::text_encoder::Tokenizer tok(model_dir, /*add_h3_extras=*/false);
      for (std::size_t idx = 0; idx < cases.size(); ++idx) {
        const std::string text = cases[idx].at("text").get<std::string>();
        const auto expected = cases[idx].at("ids").get<std::vector<std::int32_t>>();
        const auto got = tok.encode(text);
        check::require(got == expected, "tokenizer mismatch at case " + std::to_string(idx));
      }
      std::printf("  tokenizer: %zu cases exact match\n", cases.size());
    }

    // 2. Vocoder stage-by-stage numerical parity vs PyTorch golden
    const fs::path sf_path = golden_dir / "customvoice_17b_greedy.safetensors";
    h3::Safetensors sf(sf_path);
    const auto codec_i64 = check::read<std::int64_t>(sf, "codec_ids");
    const auto& cview = sf.at("codec_ids");
    const int frames = static_cast<int>(cview.shape[0]);
    const int groups = static_cast<int>(cview.shape[1]);
    check::require(groups == 16 && frames > 0, "unexpected codec_ids shape");

    std::vector<std::int32_t> codes_i32(codec_i64.size());
    for (std::size_t i = 0; i < codec_i64.size(); ++i) codes_i32[i] = static_cast<std::int32_t>(codec_i64[i]);

    const auto g_rvq = check::read<float>(sf, "vocoder_rvq_out");
    const auto g_pre_conv = check::read<float>(sf, "vocoder_pre_conv_out");
    const auto g_pre_tf = check::read<float>(sf, "vocoder_pre_tf_out");
    const auto g_wav = check::read<float>(sf, "vocoder_wav");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    h3::qwen3_tts::Weights weights;
    weights.load(model_dir, stream);
    h3::qwen3_tts::VocoderRunner voc;
    voc.init(weights, 325, stream);
    voc.set_use_tf32(false);

    h3::qwen3_tts::VocoderDebug dbg;
    const auto wav = voc.decode_window(weights, codes_i32.data(), frames, stream, &dbg);

    const float rvq_err = max_abs_diff(dbg.rvq_out.data(), g_rvq.data(), g_rvq.size());
    const double rvq_cos = cosine_sim(dbg.rvq_out.data(), g_rvq.data(), g_rvq.size());
    const float pc_err = max_abs_diff(dbg.pre_conv_out.data(), g_pre_conv.data(), g_pre_conv.size());
    const double pc_cos = cosine_sim(dbg.pre_conv_out.data(), g_pre_conv.data(), g_pre_conv.size());
    const float ptf_err = max_abs_diff(dbg.pre_tf_out.data(), g_pre_tf.data(), g_pre_tf.size());
    const double ptf_cos = cosine_sim(dbg.pre_tf_out.data(), g_pre_tf.data(), g_pre_tf.size());

    const std::size_t n_cmp = std::min(wav.size(), g_wav.size());
    const float wav_err = max_abs_diff(wav.data(), g_wav.data(), n_cmp);
    const double wav_cos = cosine_sim(wav.data(), g_wav.data(), n_cmp);

    std::printf("  vocoder frames=%d wav_got=%zu wav_gold=%zu rvq(err=%.6f cos=%.6f) pre_conv(err=%.6f cos=%.6f) pre_tf(err=%.6f cos=%.6f) wav(err=%.6f cos=%.6f)\n",
                frames, wav.size(), g_wav.size(), rvq_err, rvq_cos, pc_err, pc_cos, ptf_err, ptf_cos, wav_err, wav_cos);

    // PyTorch golden was captured under bfloat16 decoder weights/activations (ULP=0.5 near 89.5, 0.0156 near 3.75).
    check::require(rvq_cos > 0.9999 && rvq_err < 1.0f, "rvq mismatch");
    check::require(pc_cos > 0.9999 && pc_err < 0.025f, "pre_conv mismatch");
    check::require(ptf_cos > 0.9999 && ptf_err < 0.005f, "pre_tf mismatch");
    check::require(wav.size() >= g_wav.size() && wav_cos > 0.9995, "vocoder_wav mismatch");

    cudaStreamDestroy(stream);
  });
}
