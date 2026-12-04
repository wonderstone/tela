#include "check.h"
#include "core/check.h"
#include "core/os.h"
#include "models/vae/qwen21/qwen21_vae.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

std::filesystem::path find_qwen21_vae() {
  if (const std::string env = h3::os::env_var("TELA_QWEN21_VAE"); !env.empty()) return env;
  const std::filesystem::path win_default =
      R"(D:\ComfyUI_Official\resources\models\vae\qwen_image_2.1_vae_bf16.safetensors)";
  std::error_code ec;
  if (std::filesystem::is_regular_file(win_default, ec)) return win_default;
  return {};
}

}  // namespace

int main() {
  return check::run("qwen21_vae_gpu", [] {
    using namespace h3;
    using namespace h3::qwen21_vae;

    const auto ckpt = find_qwen21_vae();
    if (ckpt.empty()) {
      std::printf("qwen21_vae_gpu: SKIP (qwen_image_2.1_vae_bf16.safetensors not found)\n");
      std::exit(77);
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto vae = open(ckpt);
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Case 1: 256x256 deterministic pattern (for fast exact parity vs ComfyUI & sd.cpp)
    constexpr int H = 256, W = 256;
    std::vector<float> rgba(std::size_t(H) * W * 4);
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const std::size_t i = (std::size_t(y) * W + x) * 4;
        rgba[i + 0] = std::sin(float(x) * 0.05f) * 0.8f;
        rgba[i + 1] = std::cos(float(y) * 0.04f) * 0.8f;
        rgba[i + 2] = std::sin(float(x + y) * 0.03f) * 0.7f;
        rgba[i + 3] = 1.0f;
      }
    }

    const auto te0 = std::chrono::steady_clock::now();
    const std::vector<float> lat = encode_rgba(*vae, rgba.data(), H, W, stream, /*normalize=*/false);
    const double enc_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
    check::require(lat.size() == std::size_t(H / 16) * (W / 16) * latent_channels, "latent size mismatch");
    for (float v : lat) check::require(std::isfinite(v), "non-finite encoded latent");

    const auto td0 = std::chrono::steady_clock::now();
    const std::vector<float> rec = decode_rgba(*vae, lat.data(), H / 16, W / 16, stream, /*denormalize=*/false);
    const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    check::require(rec.size() == rgba.size(), "decoded RGBA size mismatch");

    double mse = 0.0;
    for (std::size_t i = 0; i < std::size_t(H) * W; ++i) {
      for (int c = 0; c < 3; ++c) {
        const float a = std::clamp((rgba[i * 4 + c] + 1.0f) * 0.5f, 0.0f, 1.0f);
        const float b = std::clamp((rec[i * 4 + c] + 1.0f) * 0.5f, 0.0f, 1.0f);
        const double d = double(a) - double(b);
        mse += d * d;
      }
    }
    mse /= double(std::size_t(H) * W * 3);
    const double psnr = (mse > 0.0) ? (-10.0 * std::log10(mse)) : 99.0;
    check::require(psnr > 25.0, "roundtrip PSNR unexpectedly low: " + std::to_string(psnr));

    // Case 2: Untiled 1024x1024 full-frame decode timing benchmark
    std::vector<float> lat1024(std::size_t(64) * 64 * latent_channels, 0.0f);
    for (std::size_t i = 0; i < lat1024.size(); ++i) lat1024[i] = lat[i % lat.size()];
    const auto t1024 = std::chrono::steady_clock::now();
    const std::vector<float> dec1024 = decode_rgba(*vae, lat1024.data(), 64, 64, stream, /*denormalize=*/false);
    const double dec1024_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1024).count();
    check::require(dec1024.size() == std::size_t(1024) * 1024 * 4, "1024x1024 decode size mismatch");
    for (std::size_t i = 0; i < dec1024.size(); i += 1021) check::require(std::isfinite(dec1024[i]), "non-finite 1024 decode");

    const std::string dump_dir = os::env_var("TELA_QWEN21_VAE_DUMP_DIR");
    if (!dump_dir.empty()) {
      std::filesystem::create_directories(dump_dir);
      auto dump = [&](const std::string& fn, const std::vector<float>& v) {
        std::ofstream f(std::filesystem::path(dump_dir) / fn, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
      };
      dump("in_rgba_256.bin", rgba);
      dump("lat_16x16.bin", lat);
      dump("rec_rgba_256.bin", rec);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("qwen21_vae_gpu: PASS (load=%.2fs, enc256=%.3fs, dec256=%.3fs, roundtrip_psnr=%.2fdB, dec1024_untiled=%.3fs)\n",
                load_s, enc_s, dec_s, psnr, dec1024_s);
  });
}
