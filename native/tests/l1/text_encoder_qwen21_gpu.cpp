#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "models/text/config.h"
#include "models/text/encoder.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::filesystem::path find_qwen3vl_8b() {
  if (const std::string env = h3::os::env_var("TELA_QWEN3VL_8B"); !env.empty()) return env;
  const std::filesystem::path win_default =
      R"(D:\ComfyUI_Official\resources\models\text_encoders\qwen3vl_8b_int8_convrot.safetensors)";
  std::error_code ec;
  if (std::filesystem::is_regular_file(win_default, ec)) return win_default;
  return {};
}

std::filesystem::path tokenizer_dir() {
  return std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "assets/qwen2-tokenizer";
}

void dump_encoded(const std::filesystem::path& dir, const std::string& prefix,
                  const h3::text_encoder::Qwen21Encoded& enc) {
  std::filesystem::create_directories(dir);
  {
    std::ofstream f(dir / (prefix + "_ids.bin"), std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char*>(enc.token_ids.data()),
            std::streamsize(enc.token_ids.size() * sizeof(std::int32_t)));
  }
  {
    std::ofstream f(dir / (prefix + "_states_f32.bin"), std::ios::binary | std::ios::trunc);
    std::vector<float> tmp(enc.states.size());
    for (std::size_t i = 0; i < enc.states.size(); ++i) tmp[i] = __bfloat162float(enc.states[i]);
    f.write(reinterpret_cast<const char*>(tmp.data()), std::streamsize(tmp.size() * sizeof(float)));
  }
  {
    std::ofstream f(dir / (prefix + "_meta.txt"), std::ios::trunc);
    f << "rows=" << enc.rows << "\n";
    f << "hidden=" << enc.hidden << "\n";
    f << "system_prefix_len=" << enc.system_prefix_len << "\n";
    f << "slots=";
    for (std::size_t i = 0; i < enc.image_slots.size(); ++i) {
      if (i) f << ",";
      f << enc.image_slots[i];
    }
    f << "\n";
  }
}

}  // namespace

int main() {
  return check::run("text_encoder_qwen21_gpu", [] {
    using namespace h3;
    using namespace h3::text_encoder;

    const auto ckpt = find_qwen3vl_8b();
    if (ckpt.empty()) {
      std::printf("text_encoder_qwen21_gpu: SKIP (qwen3vl_8b_int8_convrot.safetensors not found)\n");
      std::exit(77);
    }

    auto enc = open(ckpt, tokenizer_dir(), WeightPrecision::int8);
    const Config& cfg = model_config(*enc);
    check::require(cfg == qwen3_vl_8b(), "detected config != qwen3_vl_8b()");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const std::string prompt = "a red apple on a wooden table";

    // Case 1: Pure text (0 refs)
    const Qwen21Encoded t2i = encode_qwen21(*enc, prompt, {}, stream, /*keep_vision=*/false);
    check::require(t2i.hidden == 4096 && t2i.rows > 0 && t2i.states.size() == std::size_t(t2i.rows) * 4096,
                   "T2I output shape mismatch");
    double l2_t2i = 0.0;
    for (const __nv_bfloat16 v : t2i.states) {
      const float f = __bfloat162float(v);
      check::require(std::isfinite(f), "non-finite T2I hidden state");
      l2_t2i += double(f) * f;
    }
    check::require(l2_t2i > 1.0, "T2I hidden states unexpectedly near zero");

    // Case 2: Single deterministic 64x64 RGB reference image
    std::vector<std::uint8_t> rgb(64 * 64 * 3);
    for (int y = 0; y < 64; ++y) {
      for (int x = 0; x < 64; ++x) {
        const std::size_t idx = (std::size_t(y) * 64 + x) * 3;
        rgb[idx + 0] = static_cast<std::uint8_t>((x * 4) & 255);
        rgb[idx + 1] = static_cast<std::uint8_t>((y * 4) & 255);
        rgb[idx + 2] = static_cast<std::uint8_t>(((x + y) * 2) & 255);
      }
    }
    const Picture ref{rgb.data(), 64, 64, {}};
    const Picture refs[1] = {ref};
    const Qwen21Encoded edit = encode_qwen21(*enc, prompt, refs, stream, /*keep_vision=*/false);
    check::require(edit.hidden == 4096 && edit.rows > 0 && edit.image_slots.size() == 1,
                   "Edit output shape/slots mismatch");
    double l2_edit = 0.0;
    for (const __nv_bfloat16 v : edit.states) {
      const float f = __bfloat162float(v);
      check::require(std::isfinite(f), "non-finite edit hidden state");
      l2_edit += double(f) * f;
    }
    check::require(l2_edit > 1.0, "edit hidden states unexpectedly near zero");

    const std::string dump_dir = os::env_var("TELA_QWEN21_DUMP_DIR");
    if (!dump_dir.empty()) {
      dump_encoded(dump_dir, "t2i", t2i);
      dump_encoded(dump_dir, "edit", edit);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("text_encoder_qwen21_gpu: PASS (t2i=%dx%d rms=%.4f, edit=%dx%d slot=%d rms=%.4f)\n",
                t2i.rows, t2i.hidden, std::sqrt(l2_t2i / double(t2i.states.size())),
                edit.rows, edit.hidden, edit.image_slots[0], std::sqrt(l2_edit / double(edit.states.size())));
  });
}
