#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/music3/ar_lm.h"
#include "models/music3/config.h"
#include "models/music3/dav.h"
#include "models/music3/dit.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

double cosine_sim(const float* a, const float* b, std::size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  return dot / (std::sqrt(std::max(na, 1e-24)) * std::sqrt(std::max(nb, 1e-24)));
}

double max_abs_diff(const float* a, const float* b, std::size_t n) {
  double mx = 0.0;
  for (std::size_t i = 0; i < n; ++i) mx = std::max(mx, std::abs(double(a[i]) - double(b[i])));
  return mx;
}

std::vector<float> read_f32_rowmajor(const h3::Safetensors& sf, const char* name) {
  return h3::read_as<float>(sf, name);
}

}  // namespace

int main() {
  return check::run("music3_parity", [] {
    int devs = 0; if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};

    const std::filesystem::path te_p(
        R"(D:\ComfyUI_windows_portable_music3\ComfyUI\models\text_encoders\minimax_music3_text_encoder_pruned_int8_convrot.safetensors)");
    const std::filesystem::path dit_p(
        R"(D:\ComfyUI_windows_portable_music3\ComfyUI\models\diffusion_models\minimax_music3_dit_int8_convrot.safetensors)");
    const std::filesystem::path dav_p(
        R"(D:\ComfyUI_windows_portable_music3\ComfyUI\models\vae\minimax_music3_dav.safetensors)");
    const std::filesystem::path ref_p(R"(E:\TelaBuild\tmp\music3_golden\music3_ref.safetensors)");
    if (!std::filesystem::exists(te_p) || !std::filesystem::exists(dit_p) ||
        !std::filesystem::exists(dav_p) || !std::filesystem::exists(ref_p)) {
      throw check::Skip{"missing Music3 checkpoints or music3_ref.safetensors"};
    }

    CUDA_CHECK(cudaSetDevice(0));
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const h3::Safetensors ref(ref_p);

    // 1. DAV Vocoder parity (shape [1, 16384, 2] in ref vs planar [2, 16384] in DAV)
    {
      h3::music3::Music3DavModel dav;
      dav.load(dav_p, stream);
      const auto lat_in = read_f32_rowmajor(ref, "dav_lat_in");
      const auto wav_ref_rl = read_f32_rowmajor(ref, "dav_wav_out");
      float* d_lat = nullptr;
      CUDA_CHECK(cudaMalloc(&d_lat, lat_in.size() * sizeof(float)));
      CUDA_CHECK(cudaMemcpyAsync(d_lat, lat_in.data(), lat_in.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
      const auto got_planar = dav.decode_chunk_planar(d_lat, 32, stream);
      CUDA_CHECK(cudaFree(d_lat));

      std::vector<float> ref_planar(got_planar.size());
      constexpr int kSamples = 16384;
      for (int s = 0; s < kSamples; ++s) {
        ref_planar[s] = wav_ref_rl[s * 2 + 0];
        ref_planar[kSamples + s] = wav_ref_rl[s * 2 + 1];
      }
      const double cos = cosine_sim(got_planar.data(), ref_planar.data(), got_planar.size());
      const double mad = max_abs_diff(got_planar.data(), ref_planar.data(), got_planar.size());
      std::printf("music3 dav parity: cos=%.6f max_abs=%.6e\n", cos, mad);
      check::require(cos > 0.99999 && mad < 2e-4, "DAV vocoder parity failed");
    }

    // 2. DiT & ConditionEncoder parity
    {
      h3::music3::Music3DitModel dit;
      dit.load(dit_p, stream);

      const auto gen_fh = read_f32_rowmajor(ref, "gen_frame_hiddens");
      int got_l = 0;
      const auto cond_got = dit.parity_align_condition(gen_fh.data(), 25, got_l, stream);
      const auto cond_ref = read_f32_rowmajor(ref, "cond_aligned");
      check::require(got_l == 86 && cond_got.size() == cond_ref.size(), "cond_aligned length mismatch");
      const double cond_cos = cosine_sim(cond_got.data(), cond_ref.data(), cond_ref.size());
      std::printf("music3 cond_encoder parity: cos=%.6f\n", cond_cos);
      check::require(cond_cos > 0.9999, "ConditionEncoder parity failed");

      const auto x0 = read_f32_rowmajor(ref, "dit_x0");
      const auto v0_ref = read_f32_rowmajor(ref, "dit_v0");
      const auto v0_got = dit.parity_forward_single(x0.data(), cond_ref.data(), 86, 0.25f, stream);
      const double v0_cos = cosine_sim(v0_got.data(), v0_ref.data(), v0_ref.size());
      std::printf("music3 dit single step parity: cos=%.6f\n", v0_cos);
      check::require(v0_cos > 0.999, "DiT single forward parity failed");

      const auto lat4_ref = read_f32_rowmajor(ref, "dit_lat_4step");
      const auto lat4_got = dit.parity_euler_4step(x0.data(), cond_ref.data(), 86, 4, 1.7f, stream);
      const double lat4_cos = cosine_sim(lat4_got.data(), lat4_ref.data(), lat4_ref.size());
      std::printf("music3 dit 4-step CFG=1.7 parity: cos=%.6f\n", lat4_cos);
      check::require(lat4_cos > 0.999, "DiT 4-step Euler parity failed");
    }

    // 3. Global AR LM + RVQDepthDecoder parity
    {
      h3::music3::Music3ArModel ar;
      ar.load(te_p, 512, stream);

      const auto& tok_tv = ref.at("tok_ids");
      const auto* tp = reinterpret_cast<const std::int32_t*>(tok_tv.data);
      std::vector<std::int32_t> cond_ids(tp, tp + tok_tv.shape.at(0));
      std::vector<std::int32_t> uncond_ids = cond_ids;
      for (std::size_t i = 1; i + 2 < uncond_ids.size(); ++i) uncond_ids[i] = h3::music3::kAudioCfg;

      std::vector<float> pf_h, pf_logits;
      ar.parity_prefill(cond_ids, uncond_ids, pf_h, pf_logits, stream);
      const auto pf_h_ref = read_f32_rowmajor(ref, "ar_prefill_hidden");
      const auto pf_l_ref = read_f32_rowmajor(ref, "ar_prefill_c0_logits");
      const double pf_h_cos = cosine_sim(pf_h.data(), pf_h_ref.data(), pf_h_ref.size());
      const double pf_l_cos = cosine_sim(pf_logits.data(), pf_l_ref.data(), pf_l_ref.size());
      std::printf("music3 ar prefill: hidden cos=%.6f logits cos=%.6f\n", pf_h_cos, pf_l_cos);
      check::require(pf_h_cos > 0.999 && pf_l_cos > 0.999, "AR prefill parity failed");

      const std::int32_t fixed_codes[8] = {100, 10, 20, 30, 40, 50, 60, 70};
      std::vector<float> dep_l1, dep_parts;
      ar.parity_depth_fixed(fixed_codes, dep_l1, dep_parts, stream);
      const auto dep_l1_ref = read_f32_rowmajor(ref, "depth_step1_logits");
      const auto dep_p_ref = read_f32_rowmajor(ref, "depth_parts");
      const double dl1_cos = cosine_sim(dep_l1.data(), dep_l1_ref.data(), dep_l1_ref.size());
      const double dp_cos = cosine_sim(dep_parts.data(), dep_p_ref.data(), dep_p_ref.size());
      std::printf("music3 rvq depth: step1_logits cos=%.6f parts cos=%.6f\n", dl1_cos, dp_cos);
      check::require(dl1_cos > 0.999 && dp_cos > 0.999, "RVQ depth parity failed");

      std::vector<float> s1_h, s1_logits;
      ar.parity_step_fixed(fixed_codes, s1_h, s1_logits, stream);
      const auto s1_h_ref = read_f32_rowmajor(ref, "ar_step1_hidden");
      const auto s1_l_ref = read_f32_rowmajor(ref, "ar_step1_c0_logits");
      const double s1_h_cos = cosine_sim(s1_h.data(), s1_h_ref.data(), s1_h_ref.size());
      const double s1_l_cos = cosine_sim(s1_logits.data(), s1_l_ref.data(), s1_l_ref.size());
      std::printf("music3 ar step1: hidden cos=%.6f logits cos=%.6f\n", s1_h_cos, s1_l_cos);
      check::require(s1_h_cos > 0.999 && s1_l_cos > 0.999, "AR step1 parity failed");
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("music3_parity: ALL STAGES (DAV, CondEnc, DiT, AR Prefill, RVQ Depth, AR Step) PASSED\n");
  });
}
