#include "check.h"
#include "core/safetensors.h"
#include "models/music3/config.h"
#include "models/text/tokenizer.h"

#include <cstdio>
#include <filesystem>
#include <vector>

int main() {
  return check::run("music3_prompt", [] {
    check::require(h3::music3::clean_caption("## **Bright** Synth\n* Warm bass\n---\n• Solo") ==
                   "Bright Synth\nWarm bass\nSolo",
                   "clean_caption markdown strip mismatch: " +
                   h3::music3::clean_caption("## **Bright** Synth\n* Warm bass\n---\n• Solo"));
    check::require(h3::music3::clean_caption("<|genre pop|> ^ <|mood chill|>") == "genre is pop ^ mood is chill",
                   "clean_caption special tag mismatch");
    check::require(h3::music3::normalize_lyrics("[Verse 1]\nHello ^ world") ==
                   "[start]\n[verse 1]\nHello\nworld",
                   "normalize_lyrics mismatch: " + h3::music3::normalize_lyrics("[Verse 1]\nHello ^ world"));
    check::require(h3::music3::latent_length_for_frames(25) == 86, "25 frames -> 86 latents");
    check::require(h3::music3::latent_length_for_frames(200) == 689, "200 frames -> 689 latents");
    check::require(h3::music3::derive_music3_seed(42, "ar") == 146933486985881370ULL,
                   "blake2b seed derivation mismatch");

    const std::filesystem::path te_p(
        R"(D:\ComfyUI_windows_portable_music3\ComfyUI\models\text_encoders\minimax_music3_text_encoder_pruned_int8_convrot.safetensors)");
    const std::filesystem::path ref_p(R"(E:\TelaBuild\tmp\music3_golden\music3_ref.safetensors)");
    if (!std::filesystem::exists(te_p) || !std::filesystem::exists(ref_p)) {
      throw check::Skip{"missing Music3 checkpoint or music3_ref.safetensors"};
    }

    h3::Safetensors sf(te_p);
    const auto& tj = sf.at("tokenizer_json");
    const auto tok = h3::text_encoder::Tokenizer::from_json_str(
        std::string_view(reinterpret_cast<const char*>(tj.data), tj.bytes), false);

    const std::string prompt = h3::music3::build_prompt("upbeat cinematic orchestral theme", "[Instrumental]\nHello world");
    const auto ids = tok.encode(prompt);

    h3::Safetensors ref(ref_p);
    const auto& r_tv = ref.at("tok_ids");
    const auto* rp = reinterpret_cast<const std::int32_t*>(r_tv.data);
    std::vector<std::int32_t> expected(rp, rp + r_tv.shape.at(0));
    check::require(ids == expected, "Music3 prompt token IDs diverged from ComfyUI golden");
    std::printf("music3_prompt: clean/lyrics/blake2b/tokenizer_json (21/21 tokens) passed\n");
  });
}
