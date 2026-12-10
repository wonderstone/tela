// L0 GPU parity test for Steppe H3 video upscaler against steppe_h3_video_259M_4step.safetensors
// (and optional PyTorch reference fixture from STEPPE_PARITY_REF).
#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/steppe/steppe_h3.h"

#include <cuda_runtime.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace h3;
using namespace h3::steppe;
using check::require;

namespace {

struct Metrics {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  double cosine = 0.0;
};

Metrics compare_arrays(const float* got, const float* ref, std::size_t n) {
  double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0, max_a = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double g = got[i], r = ref[i];
    require(std::isfinite(g) && std::isfinite(r), "non-finite value in Steppe parity comparison");
    const double d = g - r;
    max_a = std::max(max_a, std::abs(d));
    err2 += d * d;
    dot += g * r;
    ng += g * g;
    nr += r * r;
  }
  return {max_a, std::sqrt(err2 / nr), dot / std::sqrt(ng * nr)};
}

}  // namespace

int main() {
  return check::run("steppe_h3_parity", [] {
    const fs::path model_path = check::model("latent_upscale_models/steppe_h3_video_259M_4step.safetensors");
    const SteppeH3Info info = read_h3_video_info(model_path);
    require(info.config.width == 768 && info.config.depth == 16 && info.config.guided,
            "unexpected steppe_h3_video_259M_4step metadata");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const std::string ref_env = os::env_var("STEPPE_PARITY_REF");
    if (!ref_env.empty() && fs::exists(ref_env)) {
      const Safetensors ref(ref_env);
      const TensorView& src_tv = ref.at("source");
      require(src_tv.shape.size() == 5 && src_tv.shape[0] == 1 && src_tv.shape[1] == 24,
              "STEPPE_PARITY_REF source must be [1, 24, T, H, W]");
      const int t_s = int(src_tv.shape[2]), h_s = int(src_tv.shape[3]), w_s = int(src_tv.shape[4]);
      const std::vector<float> src = read_as<float>(ref, "source");

      struct ModeCase {
        const char* tag;
        bool spatial;
        bool temporal;
      };
      const ModeCase cases[] = {{"st", true, true}, {"sp", true, false}, {"tm", false, true}};
      for (const ModeCase& mc : cases) {
        const std::string want_key = std::string("want_") + mc.tag;
        if (!ref.has(want_key)) continue;
        const std::vector<float> noise = read_as<float>(ref, std::string("noise_") + mc.tag);
        const std::vector<float> want = read_as<float>(ref, want_key);
        SteppeH3Params p;
        p.spatial = mc.spatial;
        p.temporal = mc.temporal;
        p.hff = 0.95f;
        p.guidance = 1.0f;
        const SteppeH3Output got = upscale_h3_video(model_path, src, t_s, h_s, w_s, p, stream, noise);
        require(got.video.size() == want.size(), std::string(mc.tag) + ": output size mismatch");
        const Metrics m = compare_arrays(got.video.data(), want.data(), want.size());
        std::cout << "  " << mc.tag << ": rel_l2=" << m.rel_l2 << " max_abs=" << m.max_abs
                  << " cosine=" << m.cosine << " (" << got.elapsed_ms << " ms)\n";
        require(m.rel_l2 < 0.02 && m.cosine > 0.9995,
                std::string(mc.tag) + ": PyTorch BF16 parity failed (rel_l2=" + std::to_string(m.rel_l2) + ")");
      }
    } else {
      // Self-contained GPU smoke + determinism check across all 3 modes.
      const int t_s = 7, h_s = 6, w_s = 8;
      std::vector<float> src(std::size_t(24) * t_s * h_s * w_s);
      for (std::size_t i = 0; i < src.size(); ++i) src[i] = 0.1f * std::sin(float(i) * 0.017f);

      for (auto [sp, tm, exp_t, exp_h, exp_w] :
           {std::tuple{true, true, 12, 12, 16}, std::tuple{true, false, 7, 12, 16}, std::tuple{false, true, 12, 6, 8}}) {
        SteppeH3Params p;
        p.spatial = sp;
        p.temporal = tm;
        p.hff = -1.0f;
        p.seed = 42;
        const SteppeH3Output out = upscale_h3_video(model_path, src, t_s, h_s, w_s, p, stream);
        require(out.t_out == exp_t && out.h_out == exp_h && out.w_out == exp_w, "unexpected output shape");
        for (float v : out.video) require(std::isfinite(v), "non-finite output value");
      }
      // Determinism check
      SteppeH3Params p;
      p.spatial = true;
      p.temporal = true;
      p.seed = 1234;
      const SteppeH3Output a = upscale_h3_video(model_path, src, t_s, h_s, w_s, p, stream);
      const SteppeH3Output b = upscale_h3_video(model_path, src, t_s, h_s, w_s, p, stream);
      const Metrics m = compare_arrays(a.video.data(), b.video.data(), a.video.size());
      require(m.max_abs < 1e-6, "same seed must be deterministic");
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
