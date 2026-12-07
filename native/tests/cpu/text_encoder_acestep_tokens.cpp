#include "check.h"
#include "models/text/tokenizer.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using h3::text_encoder::Tokenizer;

struct Case {
  const char* name;
  const char* text;
  std::vector<std::int32_t> lm_ids;
  const char* lm_dec_raw;
  const char* lm_dec_skip;
  std::vector<std::int32_t> emb_ids;
  const char* emb_dec_raw;
  const char* emb_dec_skip;
};

}  // namespace

int main() {
  return check::run("text_encoder_acestep_tokens", [] {
    const std::filesystem::path lm_dir(R"(D:\ACE-Step\checkpoints\acestep-5Hz-lm-1.7B)");
    const std::filesystem::path emb_dir(R"(D:\ACE-Step\checkpoints\Qwen3-Embedding-0.6B)");
    if (!std::filesystem::exists(lm_dir) || !std::filesystem::exists(emb_dir)) {
      throw check::Skip{"missing ACE-Step tokenizer checkpoints on this host"};
    }

    const auto t0 = std::chrono::steady_clock::now();
    const Tokenizer tok_lm(lm_dir, /*add_h3_extras=*/false);
    const auto t1 = std::chrono::steady_clock::now();
    const Tokenizer tok_emb(emb_dir, /*add_h3_extras=*/false);
    const auto t2 = std::chrono::steady_clock::now();

    const double lm_open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double emb_open_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("text_encoder_acestep_tokens: open lm=%.1f ms (vocab=%zu), open emb=%.1f ms (vocab=%zu)\n",
                lm_open_ms, tok_lm.vocab_size(), emb_open_ms, tok_emb.vocab_size());

    check::require(tok_lm.vocab_size() == 217204, "unexpected 5Hz LM vocab_size");
    check::require(tok_emb.vocab_size() == 151669, "unexpected Qwen3-Embedding vocab_size");
    check::require(tok_lm.token_to_id("<|audio_code_0|>") == 151669, "audio_code_0 id mismatch");
    check::require(tok_lm.token_to_id("<|audio_code_65534|>") == 217203, "audio_code_65534 id mismatch");
    check::require(tok_lm.token_to_id("<think>") == 151667, "think id mismatch");
    check::require(tok_lm.token_to_id("</think>") == 151668, "/think id mismatch");
    check::require(tok_lm.id_to_token(151669) == "<|audio_code_0|>", "id_to_token audio_code_0 mismatch");

    const Case cases[] = {
        {
            "prompt_sft",
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\nupbeat synthwave pop with warm analog bassline\n\n# Metas\n- bpm: 120\n- timesignature: 4\n- keyscale: C major\n- duration: 30 seconds\n- language: en\n<|endoftext|>\n",
            {2, 29051, 198, 31115, 7699, 41733, 11211, 3118, 389, 279, 2661, 4682, 1447, 2, 37600, 198, 454, 22227, 42898, 30398, 2420, 448, 8205, 23400, 21529, 1056, 271, 2, 6212, 300, 198, 12, 97724, 25, 220, 16, 17, 15, 198, 12, 3039, 622, 1568, 25, 220, 19, 198, 12, 6894, 2246, 25, 356, 3598, 198, 12, 8090, 25, 220, 18, 15, 6486, 198, 12, 4128, 25, 662, 198, 151643, 198},
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\nupbeat synthwave pop with warm analog bassline\n\n# Metas\n- bpm: 120\n- timesignature: 4\n- keyscale: C major\n- duration: 30 seconds\n- language: en\n<|endoftext|>\n",
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\nupbeat synthwave pop with warm analog bassline\n\n# Metas\n- bpm: 120\n- timesignature: 4\n- keyscale: C major\n- duration: 30 seconds\n- language: en\n\n",
            {2, 29051, 198, 31115, 7699, 41733, 11211, 3118, 389, 279, 2661, 4682, 1447, 2, 37600, 198, 454, 22227, 42898, 30398, 2420, 448, 8205, 23400, 21529, 1056, 271, 2, 6212, 300, 198, 12, 97724, 25, 220, 16, 17, 15, 198, 12, 3039, 622, 1568, 25, 220, 19, 198, 12, 6894, 2246, 25, 356, 3598, 198, 12, 8090, 25, 220, 18, 15, 6486, 198, 12, 4128, 25, 662, 198, 151643, 198},
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\nupbeat synthwave pop with warm analog bassline\n\n# Metas\n- bpm: 120\n- timesignature: 4\n- keyscale: C major\n- duration: 30 seconds\n- language: en\n<|endoftext|>\n",
            "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n# Caption\nupbeat synthwave pop with warm analog bassline\n\n# Metas\n- bpm: 120\n- timesignature: 4\n- keyscale: C major\n- duration: 30 seconds\n- language: en\n\n",
        },
        {
            "lyrics_bilingual",
            "# Languages\nen, zh\n\n# Lyric\n[Verse 1]\nCity lights, Don't stop 'em, running through the rain\n夜色温柔像海浪  don't fade away\n[Chorus]\nOh yeah!\n<|endoftext|>",
            {2, 54964, 198, 268, 11, 59748, 271, 2, 15953, 2216, 198, 58, 68043, 220, 16, 921, 12730, 12711, 11, 4320, 944, 2936, 364, 336, 11, 4303, 1526, 279, 11174, 198, 99530, 38035, 106665, 65101, 55135, 99964, 220, 1513, 944, 15016, 3123, 198, 58, 1143, 29869, 921, 11908, 21639, 4894, 151643},
            "# Languages\nen, zh\n\n# Lyric\n[Verse 1]\nCity lights, Don't stop 'em, running through the rain\n夜色温柔像海浪  don't fade away\n[Chorus]\nOh yeah!\n<|endoftext|>",
            "# Languages\nen, zh\n\n# Lyric\n[Verse 1]\nCity lights, Don't stop 'em, running through the rain\n夜色温柔像海浪  don't fade away\n[Chorus]\nOh yeah!\n",
            {2, 54964, 198, 268, 11, 59748, 271, 2, 15953, 2216, 198, 58, 68043, 220, 16, 921, 12730, 12711, 11, 4320, 944, 2936, 364, 336, 11, 4303, 1526, 279, 11174, 198, 99530, 38035, 106665, 65101, 55135, 99964, 220, 1513, 944, 15016, 3123, 198, 58, 1143, 29869, 921, 11908, 21639, 4894, 151643},
            "# Languages\nen, zh\n\n# Lyric\n[Verse 1]\nCity lights, Don't stop 'em, running through the rain\n夜色温柔像海浪  don't fade away\n[Chorus]\nOh yeah!\n<|endoftext|>",
            "# Languages\nen, zh\n\n# Lyric\n[Verse 1]\nCity lights, Don't stop 'em, running through the rain\n夜色温柔像海浪  don't fade away\n[Chorus]\nOh yeah!\n",
        },
        {
            "cot_and_codes",
            "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n<|im_end|>\n<|im_start|>user\n# Caption\njazz piano\n\n# Metas\n- bpm: 92\n<|im_end|>\n<|im_start|>assistant\n<think>\nbpm: 92\ncaption: jazz piano\nduration: 30\nkeyscale: G major\nlanguage: instrumental\ntimesignature: 4\n</think>\n\n<|audio_code_0|><|audio_code_42|><|audio_code_63999|><|audio_code_65534|><|im_end|>",
            {151644, 8948, 198, 2, 29051, 198, 31115, 7699, 41733, 11211, 3118, 389, 279, 2661, 4682, 1447, 151645, 198, 151644, 872, 198, 2, 37600, 198, 73, 9802, 26278, 271, 2, 6212, 300, 198, 12, 97724, 25, 220, 24, 17, 198, 151645, 198, 151644, 77091, 198, 151667, 198, 65, 5187, 25, 220, 24, 17, 198, 23347, 25, 33897, 26278, 198, 17021, 25, 220, 18, 15, 198, 10563, 2246, 25, 479, 3598, 198, 11528, 25, 40945, 198, 15136, 622, 1568, 25, 220, 19, 198, 151668, 271, 151669, 151711, 215668, 217203, 151645},
            "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n<|im_end|>\n<|im_start|>user\n# Caption\njazz piano\n\n# Metas\n- bpm: 92\n<|im_end|>\n<|im_start|>assistant\n<think>\nbpm: 92\ncaption: jazz piano\nduration: 30\nkeyscale: G major\nlanguage: instrumental\ntimesignature: 4\n</think>\n\n<|audio_code_0|><|audio_code_42|><|audio_code_63999|><|audio_code_65534|><|im_end|>",
            "system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n\nuser\n# Caption\njazz piano\n\n# Metas\n- bpm: 92\n\nassistant\n<think>\nbpm: 92\ncaption: jazz piano\nduration: 30\nkeyscale: G major\nlanguage: instrumental\ntimesignature: 4\n</think>\n\n",
            {151644, 8948, 198, 2, 29051, 198, 31115, 7699, 41733, 11211, 3118, 389, 279, 2661, 4682, 1447, 151645, 198, 151644, 872, 198, 2, 37600, 198, 73, 9802, 26278, 271, 2, 6212, 300, 198, 12, 97724, 25, 220, 24, 17, 198, 151645, 198, 151644, 77091, 198, 151667, 198, 65, 5187, 25, 220, 24, 17, 198, 23347, 25, 33897, 26278, 198, 17021, 25, 220, 18, 15, 198, 10563, 2246, 25, 479, 3598, 198, 11528, 25, 40945, 198, 15136, 622, 1568, 25, 220, 19, 198, 151668, 271, 27, 91, 16736, 4136, 62, 15, 91, 1784, 91, 16736, 4136, 62, 19, 17, 91, 1784, 91, 16736, 4136, 62, 21, 18, 24, 24, 24, 91, 1784, 91, 16736, 4136, 62, 21, 20, 20, 18, 19, 91, 29, 151645},
            "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n<|im_end|>\n<|im_start|>user\n# Caption\njazz piano\n\n# Metas\n- bpm: 92\n<|im_end|>\n<|im_start|>assistant\n<think>\nbpm: 92\ncaption: jazz piano\nduration: 30\nkeyscale: G major\nlanguage: instrumental\ntimesignature: 4\n</think>\n\n<|audio_code_0|><|audio_code_42|><|audio_code_63999|><|audio_code_65534|><|im_end|>",
            "system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n\nuser\n# Caption\njazz piano\n\n# Metas\n- bpm: 92\n\nassistant\n<think>\nbpm: 92\ncaption: jazz piano\nduration: 30\nkeyscale: G major\nlanguage: instrumental\ntimesignature: 4\n</think>\n\n<|audio_code_0|><|audio_code_42|><|audio_code_63999|><|audio_code_65534|>",
        },
        {
            "utf8_emoji_punct",
            "Cafe\xcc\x81 na\xc3\xafve \xe2\x80\x94 C\xe2\x80\x99" "est la vie! \xf0\x9f\x8e\xb5 \xe5\xa4\x9c\xe7\xa9\xba\xe4\xb8\xad\xe6\x9c\x80\xe4\xba\xae\xe7\x9a\x84\xe6\x98\x9f...   12345  \'ll \'d \'ve",
            {34, 2577, 963, 94880, 586, 1959, 356, 21402, 1187, 17098, 0, 11162, 236, 113, 40666, 250, 105438, 31235, 99538, 9370, 77419, 1112, 256, 220, 16, 17, 18, 19, 20, 220, 364, 654, 364, 67, 364, 586},
            "Café naïve — C’est la vie! 🎵 夜空中最亮的星...   12345  'll 'd 've",
            "Café naïve — C’est la vie! 🎵 夜空中最亮的星...   12345  'll 'd 've",
            {34, 2577, 963, 94880, 586, 1959, 356, 21402, 1187, 17098, 0, 11162, 236, 113, 40666, 250, 105438, 31235, 99538, 9370, 77419, 1112, 256, 220, 16, 17, 18, 19, 20, 220, 364, 654, 364, 67, 364, 586},
            "Café naïve — C’est la vie! 🎵 夜空中最亮的星...   12345  'll 'd 've",
            "Café naïve — C’est la vie! 🎵 夜空中最亮的星...   12345  'll 'd 've",
        },
        {
            "adjacent_added",
            "<|audio_code_1|><|audio_code_10|><|audio_code_100|><|audio_code_1000|><|audio_code_10000|></think>",
            {151670, 151679, 151769, 152669, 161669, 151668},
            "<|audio_code_1|><|audio_code_10|><|audio_code_100|><|audio_code_1000|><|audio_code_10000|></think>",
            "</think>",
            {27, 91, 16736, 4136, 62, 16, 91, 1784, 91, 16736, 4136, 62, 16, 15, 91, 1784, 91, 16736, 4136, 62, 16, 15, 15, 91, 1784, 91, 16736, 4136, 62, 16, 15, 15, 15, 91, 1784, 91, 16736, 4136, 62, 16, 15, 15, 15, 15, 91, 29, 151668},
            "<|audio_code_1|><|audio_code_10|><|audio_code_100|><|audio_code_1000|><|audio_code_10000|></think>",
            "<|audio_code_1|><|audio_code_10|><|audio_code_100|><|audio_code_1000|><|audio_code_10000|></think>",
        },
    };

    for (const auto& c : cases) {
      const auto lm_got = tok_lm.encode(c.text);
      check::require(lm_got == c.lm_ids, std::string(c.name) + ": lm encode mismatch");
      check::require(tok_lm.decode(lm_got, false) == c.lm_dec_raw, std::string(c.name) + ": lm decode(raw) mismatch");
      check::require(tok_lm.decode(lm_got, true) == c.lm_dec_skip, std::string(c.name) + ": lm decode(skip) mismatch");

      const auto emb_got = tok_emb.encode(c.text);
      check::require(emb_got == c.emb_ids, std::string(c.name) + ": emb encode mismatch");
      check::require(tok_emb.decode(emb_got, false) == c.emb_dec_raw, std::string(c.name) + ": emb decode(raw) mismatch");
      check::require(tok_emb.decode(emb_got, true) == c.emb_dec_skip, std::string(c.name) + ": emb decode(skip) mismatch");
    }

    const std::string bad_err = check::error_of([&] {
      const std::int32_t bad[] = {999999};
      (void)tok_lm.decode(bad);
    });
    check::require(!bad_err.empty(), "decoding invalid token id must fail closed");

    std::printf("text_encoder_acestep_tokens: all 5 ACE-Step/Embedding parity cases passed\n");
  });
}
