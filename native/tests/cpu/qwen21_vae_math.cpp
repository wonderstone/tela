#include "check.h"
#include "models/vae/qwen21/qwen21_vae.h"

#include <cmath>
#include <cstdio>
#include <vector>

int main() {
  return check::run("qwen21_vae_math", [] {
    using namespace h3::qwen21_vae;

    // 1. Verify latent normalization/denormalization round-trip
    std::vector<float> lat(4 * latent_channels);
    for (std::size_t i = 0; i < lat.size(); ++i) lat[i] = std::sin(float(i) * 0.23f) * 3.0f;
    const std::vector<float> orig = lat;
    normalize_latents(lat.data(), 4);
    denormalize_latents(lat.data(), 4);
    float max_err = 0.f;
    for (std::size_t i = 0; i < lat.size(); ++i) max_err = std::max(max_err, std::fabs(lat[i] - orig[i]));
    check::require(max_err < 1e-5f, "latent norm/denorm roundtrip error too large");

    // 2. Verify RGBA [-1, 1] -> RGB u8 conversion & clamping
    const float rgba[8] = {-1.2f, 0.0f, 1.2f, 1.0f, -0.5f, 0.5f, 1.0f, 0.0f};
    const auto rgb = rgba_f32_to_rgb_u8(rgba, 1, 2);
    check::require(rgb.size() == 6, "rgb size mismatch");
    check::require(rgb[0] == 0 && rgb[1] == 128 && rgb[2] == 255, "first pixel mismatch");
    check::require(rgb[3] == 64 && rgb[4] == 191 && rgb[5] == 255, "second pixel mismatch");

    std::printf("qwen21_vae_math: norm/denorm roundtrip + RGBA->RGB u8 passed\n");
  });
}
