#include "check.h"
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

int argmax_idx(const float* v, std::size_t n, int skip_begin = -1, int skip_end = -1, int keep_id = -1) {
  int best_i = 0;
  float best_v = -1e35f;
  for (std::size_t i = 0; i < n; ++i) {
    const int ii = static_cast<int>(i);
    if (ii >= skip_begin && ii < skip_end && ii != keep_id) continue;
    if (v[i] > best_v) {
      best_v = v[i];
      best_i = ii;
    }
  }
  return best_i;
}

}  // namespace

int main() {
  return check::run("qwen3_tts_e2e", [] {
    const fs::path golden_dir = find_dir("TELA_QWEN3_GOLDEN", R"(E:\TelaBuild\tmp\qwen3_golden)");
    const fs::path model_dir = find_dir("TELA_QWEN3_MODEL", R"(D:\Shared-Models\tts\qwen3_tts_12hz_1_7b_customvoice)");
    if (golden_dir.empty() || model_dir.empty()) {
      throw check::Skip{"Qwen3-TTS 1.7B model or golden dir not found"};
    }

    h3::Safetensors sf(golden_dir / "customvoice_17b_greedy.safetensors");
    const auto g_t_logits = check::read<float>(sf, "talker_first_logits");
    const auto g_cp_logits = check::read<float>(sf, "cp_step0_logits");
    const auto g_codes_i64 = check::read<std::int64_t>(sf, "codec_ids");
    const auto g_wav = check::read<float>(sf, "vocoder_wav");

    h3::qwen3_tts::Qwen3TTS engine;
    engine.load(model_dir);

    h3::qwen3_tts::GenerateRequest req;
    req.text = "今天天气真好。";
    req.speaker = "Vivian";
    req.language = "Chinese";
    req.instruct = "用温柔的语气说";
    req.non_streaming_mode = true;
    req.greedy = true;
    req.sampling.repetition_penalty = 1.0f;
    req.sampling.max_new_tokens = 200;

    std::vector<float> first_logits;
    std::vector<float> first_cp_logits;
    const auto res = engine.synthesize(req, &first_logits, &first_cp_logits);

    const double t_cos = cosine_sim(first_logits.data(), g_t_logits.data(), g_t_logits.size());
    const auto& tc = engine.config().talker;
    const int t_arg_got = argmax_idx(first_logits.data(), first_logits.size(),
                                     tc.vocab_size - 1024, tc.vocab_size, tc.codec_eos_token_id);
    const int t_arg_gold = argmax_idx(g_t_logits.data(), g_t_logits.size(),
                                      tc.vocab_size - 1024, tc.vocab_size, tc.codec_eos_token_id);

    const double cp_cos = cosine_sim(first_cp_logits.data(), g_cp_logits.data(), g_cp_logits.size());
    const int cp_arg_got = argmax_idx(first_cp_logits.data(), first_cp_logits.size());
    const int cp_arg_gold = argmax_idx(g_cp_logits.data(), g_cp_logits.size());

    int exact_tokens = 0;
    const std::size_t cmp_tokens = std::min(res.codes.size(), g_codes_i64.size());
    for (std::size_t i = 0; i < cmp_tokens; ++i) {
      if (res.codes[i] == static_cast<std::int32_t>(g_codes_i64[i])) ++exact_tokens;
    }

    std::printf("  1.7b greedy: frames=%d (gold=%lld) t_cos=%.6f t_argmax=%d/%d cp_cos=%.6f cp_argmax=%d/%d exact_tok=%d/%zu prefill=%.1fms decode=%.1fms voc=%.1fms\n",
                res.frames, static_cast<long long>(sf.at("codec_ids").shape[0]),
                t_cos, t_arg_got, t_arg_gold, cp_cos, cp_arg_got, cp_arg_gold,
                exact_tokens, cmp_tokens, res.prefill_ms, res.decode_ms, res.vocoder_ms);

    check::require(t_cos > 0.999, "talker_first_logits cosine similarity too low");
    check::require(cp_cos > 0.999, "cp_step0_logits cosine similarity too low");
    check::require(t_arg_got == t_arg_gold, "talker first argmax diverged");
    check::require(cp_arg_got == cp_arg_gold, "cp step0 argmax diverged");
    check::require(res.frames > 0 && !res.wav.empty(), "empty synthesized output");

    // Verify streaming synthesis consistency on greedy request
    std::vector<float> streamed_pcm;
    int chunk_cnt = 0;
    bool saw_final = false;
    const auto sres = engine.synthesize_streaming(req, [&](const float* s, int n, bool is_final) -> bool {
      if (n > 0) streamed_pcm.insert(streamed_pcm.end(), s, s + n);
      ++chunk_cnt;
      if (is_final) saw_final = true;
      return true;
    });
    check::require(saw_final && chunk_cnt >= 1, "streaming callback did not complete");
    const std::size_t n_scmp = std::min(streamed_pcm.size(), res.wav.size());
    const double s_cos = cosine_sim(streamed_pcm.data(), res.wav.data(), n_scmp);
    std::printf("  streaming: chunks=%d samples=%zu vs=%zu cos=%.6f\n",
                chunk_cnt, streamed_pcm.size(), res.wav.size(), s_cos);
    check::require(sres.frames == res.frames && s_cos > 0.995, "streaming diverged from offline");

    // Verify early abort on streaming disconnect (callback returns false on chunk 0)
    int abort_chunks = 0;
    const auto ares = engine.synthesize_streaming(
        req,
        [&](const float*, int n, bool) -> bool {
          if (n > 0) ++abort_chunks;
          return false;
        },
        /*first_chunk_frames=*/4, /*step_chunk_frames=*/4);
    check::require(abort_chunks == 1 && ares.frames < res.frames, "streaming early abort did not stop decode");
    std::printf("  streaming_abort: chunks=%d frames=%d (< %d)\n", abort_chunks, ares.frames, res.frames);

    // Verify >1024-token prompt fails closed cleanly
    h3::qwen3_tts::GenerateRequest huge_req = req;
    huge_req.text.clear();
    for (int i = 0; i < 600; ++i) huge_req.text += "今天天气真好。";
    bool rejected_huge = false;
    try {
      (void)engine.synthesize(huge_req);
    } catch (const std::invalid_argument&) {
      rejected_huge = true;
    }
    check::require(rejected_huge, "oversized prompt (>1024 tokens) was not rejected");

    h3::qwen3_tts::GenerateRequest huge_inst = req;
    huge_inst.instruct.clear();
    for (int i = 0; i < 600; ++i) huge_inst.instruct += "用温柔的语气说";
    bool rejected_inst = false;
    try {
      (void)engine.synthesize(huge_inst);
    } catch (const std::invalid_argument&) {
      rejected_inst = true;
    }
    check::require(rejected_inst, "oversized instruct (>1024 tokens) was not rejected");
    std::printf("  prefill_bounds: >1024 text & instruct rejected cleanly\n");
  });
}
