#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/acestep/qwen3_lm.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace {

std::vector<std::int32_t> read_i32(const h3::Safetensors& sf, std::string_view name) {
  const auto& v = sf.at(name);
  check::require(v.dtype == h3::Dtype::i32, "expected i32 tensor");
  std::vector<std::int32_t> out(v.bytes / sizeof(std::int32_t));
  std::memcpy(out.data(), v.data, v.bytes);
  return out;
}

struct Stats {
  float max_abs = 0.0f;
  double mean_abs = 0.0;
  double cosine = 0.0;
};

Stats compare(const std::vector<float>& a, const std::vector<float>& b) {
  Stats s;
  double sum_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double da = a[i], db = b[i];
    s.max_abs = std::max(s.max_abs, static_cast<float>(std::abs(da - db)));
    sum_abs += std::abs(da - db);
    dot += da * db;
    na += da * da;
    nb += db * db;
  }
  s.mean_abs = sum_abs / static_cast<double>(a.size());
  s.cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
  return s;
}

int argmax(const std::vector<float>& v) {
  return static_cast<int>(std::max_element(v.begin(), v.end()) - v.begin());
}

}  // namespace

int main() {
  return check::run("acestep_qwen3", [] {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
      throw check::Skip{"no CUDA device available"};
    }
    const std::filesystem::path emb_dir(R"(D:\ACE-Step\checkpoints\Qwen3-Embedding-0.6B)");
    const std::filesystem::path lm_dir(R"(D:\ACE-Step\checkpoints\acestep-5Hz-lm-0.6B)");
    const std::filesystem::path ref_path(R"(E:\TelaBuild\tmp\qwen3_golden\qwen3_ref.safetensors)");
    const std::filesystem::path ref_bf16_path(R"(E:\TelaBuild\tmp\qwen3_golden\qwen3_ref_bf16.safetensors)");
    if (!std::filesystem::exists(emb_dir) || !std::filesystem::exists(lm_dir) ||
        !std::filesystem::exists(ref_path) || !std::filesystem::exists(ref_bf16_path)) {
      throw check::Skip{"missing Qwen3 checkpoints or goldens"};
    }

    const h3::Safetensors ref(ref_path);
    const h3::Safetensors ref_bf16(ref_bf16_path);
    const auto emb_ids = read_i32(ref, "emb_ids");
    const auto emb_ref_f32 = h3::read_as<float>(ref, "emb_out");
    const auto emb_ref_bf16 = h3::read_as<float>(ref_bf16, "emb_out_bf16");
    const auto lyr_ids = read_i32(ref, "lyr_ids");
    const auto lyr_ref = h3::read_as<float>(ref, "lyr_emb");
    const auto lm_ids = read_i32(ref, "lm_ids");
    const auto logits0_f32 = h3::read_as<float>(ref, "lm_logits0");
    const auto logits1_f32 = h3::read_as<float>(ref, "lm_logits1");
    const auto logits0_bf16 = h3::read_as<float>(ref_bf16, "lm_logits0_bf16");
    const auto logits1_bf16 = h3::read_as<float>(ref_bf16, "lm_logits1_bf16");
    const auto next0_ref = read_i32(ref, "lm_next0");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    {
      h3::acestep::Qwen3Model emb;
      emb.load(emb_dir, 512, 1, /*allocate_kv_cache=*/false, stream);
      const auto got_lyr = emb.lookup_embeddings_f32(lyr_ids, stream);
      const auto got_emb = emb.encode_last_hidden_f32(emb_ids, stream);
      const auto s_lyr = compare(got_lyr, lyr_ref);
      const auto s_f32 = compare(got_emb, emb_ref_f32);
      const auto s_bf16 = compare(got_emb, emb_ref_bf16);
      std::printf("Qwen3-Embedding-0.6B: lyric max=%.2e; hidden vs f32(mean=%.4f max=%.3f cos=%.6f) vs bf16(mean=%.4f max=%.3f cos=%.6f)\n",
                  s_lyr.max_abs, s_f32.mean_abs, s_f32.max_abs, s_f32.cosine,
                  s_bf16.mean_abs, s_bf16.max_abs, s_bf16.cosine);
      check::require(s_lyr.max_abs < 1e-5f, "lyric embed_tokens mismatch");
      check::require(s_bf16.cosine > 0.9995 && s_bf16.mean_abs < 0.06, "Qwen3-Embedding hidden mismatch vs BF16");
      emb.release();
    }

    {
      h3::acestep::Qwen3Model lm;
      lm.load(lm_dir, 512, 2, /*allocate_kv_cache=*/true, stream);
      std::vector<float> logits0, logits1;
      lm.prefill_logits(0, lm_ids, logits0, stream);
      const int top0 = argmax(logits0);
      const int want0 = next0_ref[0];
      check::require(top0 == want0, "LM step0 argmax mismatch");

      lm.step_logits(0, top0, logits1, stream);
      const int top1 = argmax(logits1);
      const int want1 = argmax(logits1_f32);
      check::require(top1 == want1, "LM step1 argmax mismatch");

      const auto s0_bf16 = compare(logits0, logits0_bf16);
      const auto s1_bf16 = compare(logits1, logits1_bf16);
      std::printf("acestep-5Hz-lm-0.6B: top0=%d top1=%d | vs bf16 step0(mean=%.4f max=%.3f cos=%.6f) step1(mean=%.4f max=%.3f cos=%.6f)\n",
                  top0, top1, s0_bf16.mean_abs, s0_bf16.max_abs, s0_bf16.cosine,
                  s1_bf16.mean_abs, s1_bf16.max_abs, s1_bf16.cosine);
      check::require(s0_bf16.cosine > 0.9995 && s0_bf16.mean_abs < 0.12, "LM step0 logits mismatch vs BF16");
      check::require(s1_bf16.cosine > 0.9995 && s1_bf16.mean_abs < 0.12, "LM step1 logits mismatch vs BF16");

      lm.reset_kv(0);
      lm.reset_kv(1);
      std::vector<float> lc, lu, lcfg_c, lcfg_u;
      lm.prefill_logits(0, lm_ids, lc, stream);
      lm.prefill_logits(1, lm_ids, lu, stream);
      lm.step_logits_cfg(0, 1, top0, lcfg_c, lcfg_u, stream);
      check::require(argmax(lcfg_c) == want1 && argmax(lcfg_u) == want1, "CFG step argmax mismatch");
      lm.release();
    }

    // 3. Verify 4B LM (G=4 GQA group, 36 layers, sharded safetensors)
    const std::filesystem::path lm4_dir(R"(D:\ACE-Step\checkpoints\acestep-5Hz-lm-4B)");
    const std::filesystem::path ref4_path(R"(E:\TelaBuild\tmp\qwen3_golden\qwen3_ref_4b.safetensors)");
    if (std::filesystem::exists(lm4_dir) && std::filesystem::exists(ref4_path)) {
      const h3::Safetensors r4(ref4_path);
      const auto l4_0_ref = h3::read_as<float>(r4, "lm4_logits0_bf16");
      const auto l4_1_ref = h3::read_as<float>(r4, "lm4_logits1_bf16");
      h3::acestep::Qwen3Model lm4;
      lm4.load(lm4_dir, 512, 1, /*allocate_kv_cache=*/true, stream);
      std::vector<float> l4_0, l4_1;
      lm4.prefill_logits(0, lm_ids, l4_0, stream);
      const int t4_0 = argmax(l4_0);
      check::require(t4_0 == argmax(l4_0_ref), "4B step0 argmax mismatch");
      lm4.step_logits(0, t4_0, l4_1, stream);
      const int t4_1 = argmax(l4_1);
      check::require(t4_1 == argmax(l4_1_ref), "4B step1 argmax mismatch");
      const auto s4_0 = compare(l4_0, l4_0_ref);
      const auto s4_1 = compare(l4_1, l4_1_ref);
      std::printf("acestep-5Hz-lm-4B (G=4): top0=%d top1=%d | step0(mean=%.4f cos=%.6f) step1(mean=%.4f cos=%.6f)\n",
                  t4_0, t4_1, s4_0.mean_abs, s4_0.cosine, s4_1.mean_abs, s4_1.cosine);
      check::require(s4_0.cosine > 0.9995 && s4_1.cosine > 0.9995, "4B logits cosine mismatch");
      lm4.release();
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("acestep_qwen3 ok\n");
  });
}
