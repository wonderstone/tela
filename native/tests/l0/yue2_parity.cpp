#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/yue2/mot_model.h"
#include "models/yue2/vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <cstring>
#include <vector>

namespace fs = std::filesystem;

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

std::vector<std::int32_t> read_i32_vec(const h3::Safetensors& sf, const char* name) {
  const auto& tv = sf.at(name);
  if (tv.dtype != h3::Dtype::i32 || tv.data == nullptr) throw std::runtime_error("expected i32 tensor");
  std::vector<std::int32_t> out(tv.bytes / sizeof(std::int32_t));
  std::memcpy(out.data(), tv.data, tv.bytes);
  return out;
}

int argmax_idx(const std::vector<float>& v) {
  return static_cast<int>(std::distance(v.begin(), std::max_element(v.begin(), v.end())));
}

}  // namespace

int main() {
  return check::run("yue2_parity", [] {
    int devs = 0;
    if (cudaGetDeviceCount(&devs) != cudaSuccess || devs <= 0) throw check::Skip{"no CUDA GPU"};

    const fs::path sf_path = R"(E:\TelaBuild\tmp\yue2_golden\yue2_ref.safetensors)";
    const fs::path model_dir = R"(\\wsl.localhost\Ubuntu\opt\yue2\instr-models\YuE2-3B)";
    const fs::path vae_dir = R"(\\wsl.localhost\Ubuntu\opt\yue2\instr-models\YuE2-Vae)";
    if (!fs::exists(sf_path) || !fs::exists(model_dir / "model.safetensors") ||
        !fs::exists(vae_dir / "model.safetensors")) {
      throw check::Skip{"YuE2 models or yue2_ref.safetensors missing"};
    }

    const h3::Safetensors sf(sf_path);
    using namespace h3::yue2;

    // 1. Test YuE2-Vae full & tiled decode
    {
      YuE2VaeDecoder vae;
      vae.load(vae_dir);
      const std::vector<float> z32_ct = h3::read_as<float>(sf, "vae_z32_164t");
      const std::vector<float> a32_ref = h3::read_as<float>(sf, "vae_a32_f32");
      // Transpose [64, 32] -> [32, 64]
      std::vector<float> z32_td(z32_ct.size());
      for (int t = 0; t < 32; ++t) {
        for (int c = 0; c < 64; ++c) z32_td[t * 64 + c] = z32_ct[c * 32 + t];
      }
      const std::vector<float> a32_got = vae.decode_full_planar(z32_td, 32);
      if (a32_got.size() != a32_ref.size()) throw std::runtime_error("vae a32 size mismatch");
      const double cos32 = cosine_sim(a32_got.data(), a32_ref.data(), a32_ref.size());
      const double max32 = max_abs_diff(a32_got.data(), a32_ref.data(), a32_ref.size());
      std::printf("  VAE full [1,64,32]: cos=%.6f max_abs=%.3e\n", cos32, max32);
      if (cos32 < 0.99999) throw std::runtime_error("VAE full cosine too low");

      const std::vector<float> z48_ct = h3::read_as<float>(sf, "vae_z48_164t");
      const std::vector<float> a48_ref = h3::read_as<float>(sf, "vae_a48_tiled_f32");
      std::vector<float> z48_td(z48_ct.size());
      for (int t = 0; t < 48; ++t) {
        for (int c = 0; c < 64; ++c) z48_td[t * 64 + c] = z48_ct[c * 48 + t];
      }
      const std::vector<float> a48_got = vae.decode_tiled_planar(z48_td, 48, 20, 16);
      if (a48_got.size() != a48_ref.size()) throw std::runtime_error("vae a48 size mismatch");
      const double cos48 = cosine_sim(a48_got.data(), a48_ref.data(), a48_ref.size());
      const double max48 = max_abs_diff(a48_got.data(), a48_ref.data(), a48_ref.size());
      std::printf("  VAE tiled [1,64,48]: cos=%.6f max_abs=%.3e\n", cos48, max48);
      if (cos48 < 0.99999) throw std::runtime_error("VAE tiled cosine too low");
    }

    // 2. Test YuE2-3B AR prefill, AR step, CachedNAR velocity, and 4-step midpoint ODE
    {
      YuE2MotModel mot;
      mot.load(model_dir, 1024);

      const std::vector<std::int32_t> ar_ids = read_i32_vec(sf, "ar_ids");
      const std::vector<float> logits0_ref = h3::read_as<float>(sf, "ar_logits0_f32");
      const std::vector<std::int32_t> next_tok = read_i32_vec(sf, "ar_next_tok");
      const std::vector<float> logits1_ref = h3::read_as<float>(sf, "ar_logits1_f32");

      std::vector<float> logits0_got, logits1_got;
      mot.prefill_ar_logits(0, ar_ids, logits0_got);
      const double cos0 = cosine_sim(logits0_got.data(), logits0_ref.data(), logits0_ref.size());
      std::printf("  AR prefill logits0: cos=%.6f got_top=%d ref_top=%d\n",
                  cos0, argmax_idx(logits0_got), argmax_idx(logits0_ref));
      if (cos0 < 0.999) throw std::runtime_error("AR prefill logits cosine too low");

      mot.step_ar_logits(0, next_tok[0], logits1_got);
      const double cos1 = cosine_sim(logits1_got.data(), logits1_ref.data(), logits1_ref.size());
      std::printf("  AR step1 logits1:   cos=%.6f got_top=%d ref_top=%d\n",
                  cos1, argmax_idx(logits1_got), argmax_idx(logits1_ref));
      if (cos1 < 0.999) throw std::runtime_error("AR step1 logits cosine too low");

      const std::vector<std::int32_t> nar_ar = read_i32_vec(sf, "nar_ar_tokens");
      const std::vector<float> nar_noise = h3::read_as<float>(sf, "nar_noise_f32");
      const std::vector<float> vel0_ref = h3::read_as<float>(sf, "nar_vel0_f32");
      const std::vector<float> sol4_ref = h3::read_as<float>(sf, "nar_solve4_f32");

      mot.nar_prefill_ar(nar_ar, 16);
      std::vector<float> vel0_got;
      mot.nar_velocity_f32(nar_noise, 0.0f, vel0_got);
      const double cos_v0 = cosine_sim(vel0_got.data(), vel0_ref.data(), vel0_ref.size());
      const double max_v0 = max_abs_diff(vel0_got.data(), vel0_ref.data(), vel0_ref.size());
      std::printf("  NAR velocity t=0:   cos=%.6f max_abs=%.3e\n", cos_v0, max_v0);
      if (cos_v0 < 0.999) throw std::runtime_error("NAR velocity cosine too low");

      const std::vector<float> sol4_got = mot.nar_solve_chunk(nar_ar, nar_noise, 4);
      const double cos_s4 = cosine_sim(sol4_got.data(), sol4_ref.data(), sol4_ref.size());
      const double max_s4 = max_abs_diff(sol4_got.data(), sol4_ref.data(), sol4_ref.size());
      std::printf("  NAR 4-step solve:   cos=%.6f max_abs=%.3e\n", cos_s4, max_s4);
      if (cos_s4 < 0.999) throw std::runtime_error("NAR 4-step solve cosine too low");
    }

  });
}
