#include "check.h"
#include "core/gguf.h"
#include "core/hadamard.h"
#include "core/safetensors.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

void push_u32(std::vector<std::uint8_t>& b, std::uint32_t v) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
  b.insert(b.end(), p, p + 4);
}
void push_u64(std::vector<std::uint8_t>& b, std::uint64_t v) {
  const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
  b.insert(b.end(), p, p + 8);
}
void push_str(std::vector<std::uint8_t>& b, std::string_view s) {
  push_u64(b, s.size());
  b.insert(b.end(), reinterpret_cast<const std::uint8_t*>(s.data()),
           reinterpret_cast<const std::uint8_t*>(s.data()) + s.size());
}

std::uint16_t f32_to_fp16(float f) {
  std::uint32_t x = 0;
  std::memcpy(&x, &f, 4);
  const std::uint32_t sign = (x >> 16) & 0x8000u;
  int exp = int((x >> 23) & 0xFFu) - 127 + 15;
  std::uint32_t mant = x & 0x007FFFFFu;
  if (exp <= 0) return std::uint16_t(sign);
  if (exp >= 31) return std::uint16_t(sign | 0x7C00u);
  return std::uint16_t(sign | (std::uint32_t(exp) << 10) | (mant >> 13));
}

struct SynthTensor {
  std::string name;
  std::vector<std::uint64_t> ggml_dims;
  std::uint32_t type;
  std::vector<std::uint8_t> data;
};

void write_synth_gguf(const std::filesystem::path& path, const std::string& arch,
                      const std::vector<SynthTensor>& tensors) {
  std::vector<std::uint8_t> buf;
  push_u32(buf, 0x46554747u);  // GGUF
  push_u32(buf, 3u);           // v3
  push_u64(buf, tensors.size());
  push_u64(buf, 2u);  // general.architecture + general.alignment

  push_str(buf, "general.architecture");
  push_u32(buf, 8u);  // string
  push_str(buf, arch);

  push_str(buf, "general.alignment");
  push_u32(buf, 4u);  // uint32
  push_u32(buf, 32u);

  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    push_str(buf, t.name);
    push_u32(buf, std::uint32_t(t.ggml_dims.size()));
    for (std::uint64_t d : t.ggml_dims) push_u64(buf, d);
    push_u32(buf, t.type);
    push_u64(buf, offset);
    offset += ((t.data.size() + 31u) / 32u) * 32u;
  }
  while (buf.size() % 32 != 0) buf.push_back(0);
  for (const auto& t : tensors) {
    buf.insert(buf.end(), t.data.begin(), t.data.end());
    while (buf.size() % 32 != 0) buf.push_back(0);
  }
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(reinterpret_cast<const char*>(buf.data()), std::streamsize(buf.size()));
}

}  // namespace

int main() {
  return check::run("core_gguf", [] {
    using namespace h3;
    using namespace h3::gguf;

    // 1. Verify H256 orthogonality & self-inverse: H256(H256(x)) == x
    {
      std::vector<float> orig(512), tmp(512);
      for (int i = 0; i < 512; ++i) orig[i] = std::sin(float(i) * 0.17f) * 2.5f - 0.3f;
      tmp = orig;
      convrot_h256(tmp.data(), tmp.size());
      double norm_orig = 0.0, norm_rot = 0.0;
      for (int i = 0; i < 512; ++i) {
        norm_orig += double(orig[i]) * orig[i];
        norm_rot += double(tmp[i]) * tmp[i];
      }
      check::require(std::fabs(norm_orig - norm_rot) < 1e-3, "H256 did not preserve L2 norm");
      convrot_h256(tmp.data(), tmp.size());
      float max_diff = 0.f;
      for (int i = 0; i < 512; ++i) max_diff = std::max(max_diff, std::fabs(tmp[i] - orig[i]));
      check::require(max_diff < 1e-5f, "H256 is not self-inverse");
    }

    // 2. Verify Q8_0, Q4_K, Q6_K dequantization on synthetic blocks
    {
      // Q8_0: 32 elements, d=0.25, qs[i] = i - 16
      std::vector<std::uint8_t> q8(34, 0);
      const std::uint16_t d16 = f32_to_fp16(0.25f);
      std::memcpy(q8.data(), &d16, 2);
      for (int i = 0; i < 32; ++i) q8[2 + i] = static_cast<std::uint8_t>(std::int8_t(i - 16));
      std::vector<float> out(32);
      dequantize_to_f32(std::uint32_t(TensorType::q8_0), reinterpret_cast<const std::byte*>(q8.data()), 32, out.data());
      for (int i = 0; i < 32; ++i)
        check::require(std::fabs(out[i] - 0.25f * float(i - 16)) < 1e-4f, "Q8_0 dequant mismatch");

      // Q4_K: 256 elements, d=0.5, dmin=0.25, scales all 1 (sc=1, m=1 for j<4), qs all 0x53 (lo=3, hi=5)
      std::vector<std::uint8_t> q4k(144, 0);
      const std::uint16_t d_q4 = f32_to_fp16(0.5f), dm_q4 = f32_to_fp16(0.25f);
      std::memcpy(q4k.data(), &d_q4, 2);
      std::memcpy(q4k.data() + 2, &dm_q4, 2);
      for (int i = 0; i < 8; ++i) q4k[4 + i] = 1u;
      std::memset(q4k.data() + 16, 0x53, 128);
      std::vector<float> out4(256);
      dequantize_to_f32(std::uint32_t(TensorType::q4_k), reinterpret_cast<const std::byte*>(q4k.data()), 256, out4.data());
      // First 32: 0.5*1*3 - 0.25*1 = 1.25; next 32: 0.5*1*5 - 0.25*1 = 2.25
      check::require(std::fabs(out4[0] - 1.25f) < 1e-4f, "Q4_K low nibble mismatch");
      check::require(std::fabs(out4[32] - 2.25f) < 1e-4f, "Q4_K high nibble mismatch");

      // Q6_K: 256 elements, d=0.5, scales all 2, ql all 0x21 (q1=1-32=-31, q3=2-32=-30), qh=0
      std::vector<std::uint8_t> q6k(210, 0);
      std::memset(q6k.data(), 0x21, 128);
      std::memset(q6k.data() + 192, 2, 16);
      const std::uint16_t d_q6 = f32_to_fp16(0.5f);
      std::memcpy(q6k.data() + 208, &d_q6, 2);
      std::vector<float> out6(256);
      dequantize_to_f32(std::uint32_t(TensorType::q6_k), reinterpret_cast<const std::byte*>(q6k.data()), 256, out6.data());
      check::require(std::fabs(out6[0] - (0.5f * 2.f * (-31.f))) < 1e-4f, "Q6_K q1 mismatch");
      check::require(std::fabs(out6[64] - (0.5f * 2.f * (-30.f))) < 1e-4f, "Q6_K q3 mismatch");
    }

    // 3. Synthetic GGUF v3 round-trip + arch validation + ConvRot safetensors cache unpack
    const auto tmp_dir = std::filesystem::temp_directory_path() / "tela_test_core_gguf";
    std::filesystem::create_directories(tmp_dir);
    const auto p_v21 = tmp_dir / "synth_qwen21.gguf";
    const auto p_v1x = tmp_dir / "synth_qwen1x.gguf";
    const auto p_cache = tmp_dir / "synth_qwen21_convrot.safetensors";
    std::error_code ec;
    std::filesystem::remove(p_cache, ec);

    // Build a [2, 256] Q8_0 weight (ggml_dims = {256, 2}) + [256] F32 norm
    std::vector<std::uint8_t> w_q8(2 * 8 * 34, 0);
    std::vector<float> w_expected(512);
    for (int r = 0; r < 2; ++r) {
      for (int b = 0; b < 8; ++b) {
        const float d = (r == 0 ? 0.02f : 0.03f);
        const std::uint16_t dh = f32_to_fp16(d);
        std::uint8_t* blk = w_q8.data() + (r * 8 + b) * 34;
        std::memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) {
          const std::int8_t q = static_cast<std::int8_t>(((r * 17 + b * 11 + i * 5) % 101) - 50);
          blk[2 + i] = static_cast<std::uint8_t>(q);
          w_expected[r * 256 + b * 32 + i] = d * float(q);
        }
      }
    }
    std::vector<std::uint8_t> norm_f32(256 * 4);
    for (int i = 0; i < 256; ++i) {
      const float v = 1.0f + 0.001f * float(i);
      std::memcpy(norm_f32.data() + i * 4, &v, 4);
    }

    write_synth_gguf(p_v21, "qwen_image_2.1",
                     {
                         {"transformer_blocks.0.img_mlp.gate_up.weight", {256, 2}, std::uint32_t(TensorType::q8_0), w_q8},
                         {"txt_in.text_norm.weight", {256}, std::uint32_t(TensorType::f32), norm_f32},
                     });
    write_synth_gguf(p_v1x, "qwen_image",
                     {
                         {"transformer_blocks.0.attn.add_q_proj.weight", {256, 2}, std::uint32_t(TensorType::q8_0), w_q8},
                     });

    {
      const GgufFile f21(p_v21);
      check::require(f21.version() == 3, "version mismatch");
      check::require(detect_qwen_image_arch(f21) == QwenImageArch::qwen_image_2_1, "failed to detect Qwen 2.1");
      require_qwen_image_2_1(f21);
      const auto got_w = f21.read_f32("transformer_blocks.0.img_mlp.gate_up.weight");
      check::require(got_w.size() == 512, "read_f32 size mismatch");
      for (int i = 0; i < 512; ++i)
        check::require(std::fabs(got_w[i] - w_expected[i]) < 1e-3f, "GGUF Q8_0 roundtrip mismatch");

      const GgufFile f1x(p_v1x);
      check::require(detect_qwen_image_arch(f1x) == QwenImageArch::qwen_image_1x, "failed to detect Qwen 1.x");
      check::require(!check::error_of([&] { require_qwen_image_2_1(f1x); }).empty(), "Qwen 1.x was not rejected");
    }

    // Unpack to ConvRot safetensors cache and verify numerical fidelity + cache hit
    const UnpackCacheResult r1 = unpack_to_convrot_safetensors(p_v21, p_cache, true);
    check::require(!r1.cache_hit && r1.convrot_int8_tensors == 1 && r1.bf16_tensors == 1, "first unpack stats mismatch");
    {
      const Safetensors st(p_cache);
      const TensorView& wv = st.at("transformer_blocks.0.img_mlp.gate_up.weight");
      const TensorView& sv = st.at("transformer_blocks.0.img_mlp.gate_up.weight_scale");
      const TensorView& qv = st.at("transformer_blocks.0.img_mlp.gate_up.comfy_quant");
      check::require(wv.dtype == Dtype::i8 && wv.shape.size() == 2 && wv.shape[0] == 2 && wv.shape[1] == 256,
                     "unpacked I8 shape mismatch");
      check::require(sv.dtype == Dtype::f32 && sv.shape.size() == 2 && sv.shape[0] == 2 && sv.shape[1] == 1,
                     "unpacked scale shape mismatch");
      check::require(qv.dtype == Dtype::u8 && qv.bytes > 10, "unpacked comfy_quant missing");

      const auto* q_ptr = reinterpret_cast<const std::int8_t*>(wv.data);
      const auto* s_ptr = reinterpret_cast<const float*>(sv.data);
      float max_err = 0.f;
      for (int r = 0; r < 2; ++r) {
        std::vector<float> row(256);
        for (int c = 0; c < 256; ++c) row[c] = float(q_ptr[r * 256 + c]) * s_ptr[r];
        convrot_h256(row.data(), 256);
        for (int c = 0; c < 256; ++c)
          max_err = std::max(max_err, std::fabs(row[c] - w_expected[r * 256 + c]));
      }
      check::require(max_err < 0.03f, "ConvRot H256 roundtrip error too large: " + std::to_string(max_err));
    }
    const UnpackCacheResult r2 = unpack_to_convrot_safetensors(p_v21, p_cache, true);
    check::require(r2.cache_hit, "expected cache hit on second unpack");

    // 4. Optional read-only header check on existing Win3090 Qwen 1.x GGUF if present
    const std::filesystem::path win_1x =
        R"(D:\ComfyUI_Official\resources\models\diffusion_models\Qwen\Qwen-Rapid-NSFW-v23_Q6_K.gguf)";
    if (std::filesystem::is_regular_file(win_1x, ec)) {
      const GgufFile real_1x(win_1x);
      check::require(detect_qwen_image_arch(real_1x) == QwenImageArch::qwen_image_1x,
                     "real Qwen-Rapid-NSFW-v23_Q6_K.gguf should be detected as 1.x");
      check::require(!check::error_of([&] { require_qwen_image_2_1(real_1x); }).empty(),
                     "real 1.x GGUF was not rejected by require_qwen_image_2_1");
      std::printf("core_gguf: verified real 1.x GGUF header rejection (%zu tensors)\n", real_1x.tensors().size());
    }

    // 5. Security/bounds tests: overflow dimensions and unaligned quantized inner dim must fail closed
    {
      const auto p_ovf = tmp_dir / "bad_overflow.gguf";
      write_synth_gguf(p_ovf, "qwen_image_2.1",
                       {{"bad.weight", {1ULL << 32, 1ULL << 32}, std::uint32_t(TensorType::f32), {}}});
      check::require(!check::error_of([&] { (void)GgufFile(p_ovf); }).empty(),
                     "overflow tensor dimensions were not rejected");

      const auto p_unaligned = tmp_dir / "bad_q8_unaligned.gguf";
      write_synth_gguf(p_unaligned, "qwen_image_2.1",
                       {{"bad.q8", {16ULL, 2ULL}, std::uint32_t(TensorType::q8_0), {}}});
      check::require(!check::error_of([&] { (void)GgufFile(p_unaligned); }).empty(),
                     "unaligned Q8_0 inner dim was not rejected");
    }

    // 6. Q5_K round-trip dequant check (synthetic 256-elem block)
    {
      std::vector<std::uint8_t> blk(176, 0);
      const std::uint16_t d = f32_to_fp16(0.5f), dm = f32_to_fp16(0.25f);
      std::memcpy(blk.data(), &d, 2);
      std::memcpy(blk.data() + 2, &dm, 2);
      // scales[0..3] = 2 (d1=1.0), scales[4..7] = 1 (dm1=0.25)
      blk[4] = 2; blk[5] = 2; blk[6] = 2; blk[7] = 2;
      blk[8] = 1; blk[9] = 1; blk[10] = 1; blk[11] = 1;
      blk[16] = 0x01;       // qh[0] bit0 = 1 -> element 0 gets +16
      blk[48] = 0x23;       // qs[0] low=3 (elem 0 -> 19), high=2 (elem 32 -> 2)
      const auto p_q5 = tmp_dir / "q5k_test.gguf";
      write_synth_gguf(p_q5, "ltxv", {{"blk.q5k.weight", {256ULL, 1ULL}, std::uint32_t(TensorType::q5_k), blk}});
      const GgufFile f_q5(p_q5);
      const auto got = f_q5.read_f32("blk.q5k.weight");
      check::require(got.size() == 256, "Q5_K decoded size mismatch");
      check::require(std::fabs(got[0] - (1.0f * 19.0f - 0.25f)) < 1e-4f, "Q5_K elem 0 mismatch");
      check::require(std::fabs(got[32] - (1.0f * 2.0f - 0.25f)) < 1e-4f, "Q5_K elem 32 mismatch");
    }

    std::filesystem::remove_all(tmp_dir, ec);
    std::printf("core_gguf: H256, Q8_0/Q4_K/Q5_K/Q6_K, arch gate, bounds checks, and ConvRot safetensors cache all passed\n");
  });
}
