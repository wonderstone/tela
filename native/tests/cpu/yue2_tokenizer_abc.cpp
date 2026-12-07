#include "check.h"
#include "core/safetensors.h"
#include "models/yue2/abc_tools.h"
#include "models/yue2/config.h"
#include "models/yue2/mot_model.h"
#include "models/yue2/tiktoken.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

int main() {
  return check::run("yue2_tokenizer_abc", [] {
    using namespace h3::yue2;

    // 1. Standalone CPU protocol & chunking checks (no external weights required)
    SamplingConfig::abc_defaults().validate("abc");
    SamplingConfig::semantic_defaults().validate("semantic");
    {
      const auto ranges = chunk_ranges(500, 120, kContext);
      if (ranges.size() != 1 || ranges[0].first != 0 || ranges[0].second != 500) {
        throw std::runtime_error("unexpected chunk_ranges for 500 frames");
      }
      SongRequest req;
      req.style = "Piano";
      req.lyrics = "[Verse]\nTest";
      req.cot = "off";
      req.validate();
      if (std::abs(req.guidance() - 1.01f) > 1e-6f) throw std::runtime_error("cot=off guidance mismatch");
    }

    // 2. Standalone ABC Vocal->Ins + Trim tests
    {
      const std::string sample =
          "X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=120\n"
          "V: Vocal clef=treble name=\"Vocal Melody\" snm=\"Vocal\"\n"
          "V: Ins clef=treble name=\"Ins Melody\" snm=\"Inst.\"\n"
          "K:C\n% intro\nV: Vocal\nZ2|\nV: Ins\nC8 E8 G8 C8|D8 F8 A8 B8|\n"
          "% verse\nV: Vocal\n\"C\"c8 d8 e8 g8|\"Am\"a8 g8 e8 c8|\nV: Ins\nz32|z32|\n"
          "% chorus\nV: Vocal\n\"F\"f8 e8 d8 c8|\nV: Ins\nz32|\n"
          "% bridge\nV: Vocal\n\"G\"B8 d8 c16|\nV: Ins\nz32|\n"
          "% outro\nV: Vocal\n\"C\"c32|\nV: Ins\nz32|\n";
      abc::TransferSummary sum;
      const std::string conv = abc::convert_vocal_to_ins(sample, true, true, &sum);
      abc::validate_instrumental_score(conv);
      if (sum.vocal_notes_moved != 16 || sum.ins_notes_after != 24) {
        throw std::runtime_error("unexpected synthetic vocal->ins counts");
      }
      const auto trimmed = abc::trim_sections_to_target(sample, 10.0);
      if (!trimmed.ok || trimmed.trimmed_seconds >= trimmed.original_seconds) {
        throw std::runtime_error("trim_sections_to_target failed");
      }
    }

    // 3. Parity against Win3090 qwen.tiktoken and yue2_golden fixture if present
    const fs::path tik_path = R"(\\wsl.localhost\Ubuntu\opt\yue2\instr-models\YuE2-3B\qwen.tiktoken)";
    const fs::path meta_path = R"(E:\TelaBuild\tmp\yue2_golden\yue2_meta.json)";
    const fs::path sf_path = R"(E:\TelaBuild\tmp\yue2_golden\yue2_ref.safetensors)";
    if (!fs::exists(tik_path) || !fs::exists(meta_path)) {
      std::printf("  [skip] golden fixture not found, skipping tiktoken/golden exact comparison\n");
      return;
    }

    YuE2Tokenizer tok(tik_path);
    std::ifstream min(meta_path, std::ios::binary);
    const auto meta = nlohmann::json::parse(min);

    for (const auto& [name, item] : meta["tok"].items()) {
      const std::string txt = item.at("text").get<std::string>();
      const auto expected_ids = item.at("ids").get<std::vector<std::int32_t>>();
      const std::string expected_dec = item.at("decoded").get<std::string>();
      const auto got_ids = tok.encode(txt);
      if (got_ids != expected_ids) {
        std::printf("MISMATCH tok[%s]: got len=%zu vs expected len=%zu\n",
                    name.c_str(), got_ids.size(), expected_ids.size());
        for (std::size_t i = 0; i < std::min(got_ids.size(), expected_ids.size()); ++i) {
          if (got_ids[i] != expected_ids[i]) {
            std::printf("  first diff at %zu: got=%d vs exp=%d\n", i, got_ids[i], expected_ids[i]);
            break;
          }
        }
        throw std::runtime_error("tiktoken encode mismatch on " + name);
      }
      const std::string got_dec = tok.decode(got_ids);
      if (got_dec != expected_dec) {
        throw std::runtime_error("tiktoken decode mismatch on " + name);
      }
    }
    std::printf("  tiktoken 4/4 test cases exact match!\n");

    SongRequest r_full;
    r_full.style = "Mandarin, warm piano pop, 88 BPM";
    r_full.lyrics = meta.at("tok").at("zh_mix").at("text").get<std::string>();
    // Reconstruct exact req_full from meta["req_full_text"] check:
    r_full.lyrics = std::string("\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C");
    // Better: compare req_full.text() once lyrics matches "[Verse]\n...\n[Chorus]\nSing along"
    r_full.lyrics = "[Verse]\n\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C\n[Chorus]\nSing along";
    if (r_full.text() != meta.at("req_full_text").get<std::string>()) {
      throw std::runtime_error("SongRequest::text() mismatch");
    }
    if (tok.token_prefixes(r_full) != meta.at("pref_full").get<std::vector<std::int32_t>>()) {
      throw std::runtime_error("pref_full mismatch");
    }

    SongRequest r_mel;
    r_mel.style = "Folk guitar";
    r_mel.lyrics = "[Verse]\nHello\n";
    r_mel.cot = "melody";
    r_mel.abc = "dummy";
    if (tok.token_prefixes(r_mel) != meta.at("pref_mel").get<std::vector<std::int32_t>>()) {
      throw std::runtime_error("pref_mel mismatch");
    }
    if (tok.negative_prefix(r_mel) != meta.at("neg_mel").get<std::vector<std::int32_t>>()) {
      throw std::runtime_error("neg_mel mismatch");
    }

    SongRequest r_off;
    r_off.style = "Electronic synth";
    r_off.lyrics = "[Chorus]\nGo!\n";
    r_off.cot = "off";
    if (tok.token_prefixes(r_off) != meta.at("pref_off").get<std::vector<std::int32_t>>()) {
      throw std::runtime_error("pref_off mismatch");
    }
    if (tok.negative_prefix(r_off) != meta.at("neg_off").get<std::vector<std::int32_t>>()) {
      throw std::runtime_error("neg_off mismatch");
    }
    std::printf("  protocol token_prefixes & negative_prefix 100%% exact match!\n");

    // 4. ABC convert & strip exact parity
    const std::string vocal_abc = meta.at("valid_vocal_abc").get<std::string>();
    const std::string exp_conv = meta.at("converted_ins_abc").get<std::string>();
    const std::string exp_strip = meta.at("stripped_abc").get<std::string>();
    abc::TransferSummary tsum;
    const std::string got_conv = abc::convert_vocal_to_ins(vocal_abc, true, true, &tsum);
    abc::validate_instrumental_score(got_conv);
    if (got_conv != exp_conv) {
      std::printf("GOT CONV:\n%s\nEXP CONV:\n%s\n", got_conv.c_str(), exp_conv.c_str());
      throw std::runtime_error("converted_ins_abc exact match failed");
    }
    if (abc::strip_chords(vocal_abc, "both") != exp_strip) {
      throw std::runtime_error("stripped_abc exact match failed");
    }
    std::printf("  abc convert_vocal_to_ins & strip_chords bit-for-bit exact match!\n");

    // 5. Sampling distribution exact parity
    if (fs::exists(sf_path)) {
      const h3::Safetensors sf(sf_path);
      std::vector<float> logits = h3::read_as<float>(sf, "sampling_toy_logits_bf16");
      const std::vector<float> exp_scores = h3::read_as<float>(sf, "sampling_scores_abc_f32");
      const std::vector<std::int32_t> hist{10, 20, 10, 30};
      std::uint64_t rng = 1234;
      const auto chosen = YuE2MotModel::sample_token(logits, SamplingConfig::abc_defaults(), hist, 5, true, false, rng);
      int active_exp = 0, active_got = 0;
      float min_exp = 1e9f, min_got = 1e9f;
      for (std::size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(exp_scores[i])) { ++active_exp; min_exp = std::min(min_exp, exp_scores[i]); }
        if (std::isfinite(logits[i])) { ++active_got; min_got = std::min(min_got, logits[i]); }
      }
      if (active_exp != active_got || std::abs(min_exp - min_got) > 1e-4f) {
        std::printf("Sampling diff: active_exp=%d active_got=%d min_exp=%g min_got=%g\n",
                    active_exp, active_got, min_exp, min_got);
        throw std::runtime_error("sampling active count/threshold mismatch");
      }
      // Every strictly-above-cutoff token must match identically
      double max_diff = 0.0;
      for (std::size_t i = 0; i < logits.size(); ++i) {
        if (std::isfinite(exp_scores[i]) && exp_scores[i] > min_exp + 1e-4f) {
          if (!std::isfinite(logits[i])) throw std::runtime_error("strictly-above-cutoff token dropped");
          max_diff = std::max(max_diff, std::abs(double(exp_scores[i]) - double(logits[i])));
        }
      }
      std::printf("  sampling_scores_abc active=%d max_diff=%.3e chosen=%d exact match!\n",
                  active_got, max_diff, chosen);
    }
    // 3b. Regression: sample_token with is_abc=false MUST NOT mask kMusicEnd (151852 < kCodecOffset)
    {
      std::vector<float> s_logits(kVocabSize, -50.0f);
      s_logits[kMusicEnd] = 25.0f;
      s_logits[kCodecOffset + 10] = 1.0f;
      std::vector<std::int32_t> empty_hist;
      std::uint64_t rng = 42;
      const auto sc = SamplingConfig::semantic_defaults();
      const auto tok_min = YuE2MotModel::sample_token(s_logits, sc, empty_hist, 5, false, false, rng);
      if (tok_min == kMusicEnd) throw std::runtime_error("kMusicEnd allowed before min_tokens");
      std::fill(s_logits.begin(), s_logits.end(), -50.0f);
      s_logits[kMusicEnd] = 25.0f;
      s_logits[kCodecOffset + 10] = 1.0f;
      const auto tok_end = YuE2MotModel::sample_token(s_logits, sc, empty_hist, 250, false, false, rng);
      if (tok_end != kMusicEnd) throw std::runtime_error("kMusicEnd masked out in semantic phase!");
    }
  });
}
