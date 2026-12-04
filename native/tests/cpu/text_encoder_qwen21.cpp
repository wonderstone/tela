#include "check.h"
#include "core/hadamard.h"
#include "models/text/config.h"
#include "models/text/embeddings.h"
#include "models/text/tokenizer.h"
#include "models/text/tokens.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <vector>

namespace {

std::filesystem::path tokenizer_dir() {
  return std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "assets/qwen2-tokenizer";
}

}  // namespace

int main() {
  return check::run("text_encoder_qwen21", [] {
    using namespace h3;
    using namespace h3::text_encoder;

    // 1. Config checks
    const Config c8 = qwen3_vl_8b();
    const Config c32 = qwen3_vl_32b();
    check::require(c8.hidden == 4096 && c8.layers == 36 && c8.q_heads == 32 && c8.kv_heads == 8 &&
                       c8.head_dim == 128 && c8.ffn == 12288 && c8.qkv_rows() == 6144,
                   "qwen3_vl_8b config mismatch");
    check::require(c32.hidden == 5120 && c32.layers == 50 && c32.q_heads == 64 && c32.kv_heads == 8 &&
                       c32.ffn == 25600 && c32.qkv_rows() == 10240,
                   "qwen3_vl_32b config mismatch");

    // 2. Per-row ConvRot-256 I8 Embeddings for 8B (hidden=4096)
    {
      constexpr int vocab = 3;
      constexpr int H = 4096;
      std::vector<float> orig_row(H);
      for (int i = 0; i < H; ++i) orig_row[i] = std::cos(float(i) * 0.031f) * 0.8f;
      std::vector<float> rot_row = orig_row;
      convrot_h256(rot_row.data(), H);
      float peak = 0.f;
      for (float v : rot_row) peak = std::max(peak, std::fabs(v));
      const float scale_row1 = peak / 127.f;

      std::vector<std::int8_t> codes(std::size_t(vocab) * H, 0);
      for (int i = 0; i < H; ++i)
        codes[H + i] = static_cast<std::int8_t>(std::clamp(int(std::lrintf(rot_row[i] / scale_row1)), -127, 127));
      std::vector<float> scales = {0.01f, scale_row1, 0.02f};

      TensorView wv{Dtype::i8, {vocab, H}, reinterpret_cast<const std::byte*>(codes.data()), codes.size()};
      TensorView sv{Dtype::f32, {vocab, 1}, reinterpret_cast<const std::byte*>(scales.data()),
                    scales.size() * sizeof(float)};
      Embeddings emb(wv, &sv, H, /*convrot_h256=*/true);
      check::require(emb.hidden_size() == H && emb.is_per_row_scale() && emb.is_convrot_h256(),
                     "Embeddings metadata flags mismatch");

      std::vector<__nv_bfloat16> out;
      emb.append(1, out);
      check::require(out.size() == H, "append output size mismatch");
      float max_err = 0.f;
      for (int i = 0; i < H; ++i) max_err = std::max(max_err, std::fabs(__bfloat162float(out[i]) - orig_row[i]));
      check::require(max_err < 0.02f, "ConvRot H256 per-row embedding un-rotation error too high: " + std::to_string(max_err));

      // Reject mismatched scale row count and non-finite per-row scale
      TensorView bad_sv = sv;
      bad_sv.shape = {vocab - 1, 1};
      bad_sv.bytes = std::size_t(vocab - 1) * sizeof(float);
      check::require(!check::error_of([&] { (void)Embeddings(wv, &bad_sv, H, true); }).empty(),
                     "mismatched per-row scale accepted");
      scales[2] = std::numeric_limits<float>::infinity();
      check::require(!check::error_of([&] { (void)Embeddings(wv, &sv, H, true); }).empty(),
                     "non-finite per-row scale accepted");
    }

    // 3. Qwen-Image-2.1 prompt template & image_slots
    const Tokenizer tok(tokenizer_dir());
    {
      const Qwen21Tokens t2i = present_qwen21(tok, "a red apple on a wooden table");
      check::require(t2i.system_prefix_len > 0, "system_prefix_len must be > 0");
      check::require(t2i.tokens.ids[0] == im_start, "must start with <|im_start|>");
      check::require(t2i.tokens.ids[t2i.system_prefix_len] == im_start,
                     "user turn must start with second <|im_start|>");
      check::require(t2i.vision_spans.empty() && t2i.image_slots.empty(), "T2I must have no vision spans");

      const Picture p1{nullptr, 64, 64, {}};   // 2x2 = 4 merged vision tokens
      const Picture p2{nullptr, 128, 64, {}};  // 4x2 = 8 merged vision tokens
      const Picture refs[2] = {p1, p2};
      const Qwen21Tokens edit = present_qwen21(tok, "change background", refs);
      check::require(edit.vision_spans.size() == 2 && edit.image_slots.size() == 2, "expected 2 vision spans");
      check::require(edit.vision_spans[0].count == 4 && edit.vision_spans[1].count == 8, "vision token counts mismatch");
      check::require(edit.tokens.ids[edit.vision_spans[0].start - 1] == vision_start, "missing vision_start for img 1");
      check::require(edit.tokens.ids[edit.vision_spans[0].start] == image_pad, "missing image_pad for img 1");
      check::require(edit.tokens.ids[edit.vision_spans[0].start + 4] == vision_end, "missing vision_end for img 1");
      check::require(edit.image_slots[0] > 0 && edit.image_slots[1] > edit.image_slots[0], "image_slots order invalid");

      // >8 refs must fail closed
      std::vector<Picture> too_many(9, p1);
      check::require(!check::error_of([&] { (void)present_qwen21(tok, "hi", too_many); }).empty(),
                     ">8 reference images were not rejected");

      std::printf("text_encoder_qwen21: t2i=%zu rows (sys=%d), edit=%zu rows (slots=%d,%d) ok\n",
                  t2i.tokens.ids.size(), t2i.system_prefix_len, edit.tokens.ids.size(),
                  edit.image_slots[0], edit.image_slots[1]);
    }
  });
}
