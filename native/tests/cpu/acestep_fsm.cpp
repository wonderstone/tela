#include "check.h"
#include "models/acestep/fsm.h"
#include "models/text/tokenizer.h"

#include <cstdio>
#include <filesystem>
#include <limits>
#include <vector>

int main() {
  return check::run("acestep_fsm", [] {
    const std::filesystem::path lm_dir(R"(D:\ACE-Step\checkpoints\acestep-5Hz-lm-1.7B)");
    if (!std::filesystem::exists(lm_dir)) {
      throw check::Skip{"missing acestep-5Hz-lm-1.7B tokenizer"};
    }

    const h3::text_encoder::Tokenizer tok(lm_dir, /*add_h3_extras=*/false);
    h3::acestep::MetadataConstrainedFsm fsm(tok);

    // 1. Test Phase 2 ("codes"): detect </think> in prompt -> allow ONLY audio codes until target_codes reached, then EOS.
    const std::string prompt_codes = h3::acestep::build_lm_prompt(
        "jazz piano", "[Instrumental]", false, "codes",
        "<think>\nbpm: 92\nduration: 2\nkeyscale: C major\ntimesignature: 4\n</think>");
    const auto prompt_ids = tok.encode(prompt_codes);

    h3::acestep::UserMetadata empty_meta;
    fsm.configure("codes", false, true, true, 2.0, empty_meta);
    fsm.notify_prompt_ids(prompt_ids);
    check::require(fsm.state() == h3::acestep::FsmState::CODES_GENERATION, "must skip straight to CODES_GENERATION");
    check::require(fsm.target_codes() == 10, "target duration 2s -> 10 codes");

    std::vector<float> scores(tok.vocab_size(), 0.0f);
    fsm.mask_logits(scores);
    check::require(!std::isfinite(scores[fsm.eos_token_id()]), "EOS must be masked before target_codes");
    check::require(!std::isfinite(scores[0]), "non-audio token must be masked");
    const auto c0 = *tok.token_to_id("<|audio_code_0|>");
    const auto c64k = *tok.token_to_id("<|audio_code_65000|>");
    check::require(std::isfinite(scores[c0]), "audio_code_0 must be allowed");
    check::require(!std::isfinite(scores[c64k]), "audio_code_65000 > 63999 must be blocked");

    for (int i = 0; i < 10; ++i) {
      fsm.update_state(c0 + i);
    }
    std::fill(scores.begin(), scores.end(), 1.0f);
    fsm.mask_logits(scores);
    check::require(std::isfinite(scores[fsm.eos_token_id()]) && !std::isfinite(scores[c0]),
                   "after 10 codes, only EOS must be allowed");

    // 2. Test parse_lm_output
    h3::acestep::GeneratedMetadata meta;
    std::vector<int> codes;
    const std::string lm_out =
        "<think>\nbpm: 120\ncaption: Upbeat synthwave.\n  With warm bass.\nduration: 30\nkeyscale: A minor\nlanguage: en\ntimesignature: 4\n</think>\n<|audio_code_10|><|audio_code_63999|>";
    h3::acestep::parse_lm_output(lm_out, meta, codes);
    check::require(meta.bpm == 120 && meta.duration == 30 && meta.keyscale == "A minor", "meta parse mismatch");
    check::require(meta.caption == "Upbeat synthwave. With warm bass.", "caption postprocess mismatch: " + meta.caption);
    check::require(meta.language == "en" && meta.timesignature == "4", "lang/tsig mismatch");
    check::require(codes == std::vector<int>({10, 63999}), "audio codes parse mismatch");

    std::printf("acestep_fsm: all Phase-2 masking + metadata parser checks passed\n");
  });
}
