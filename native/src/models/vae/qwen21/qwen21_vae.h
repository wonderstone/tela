#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::qwen21_vae {

inline constexpr int downscale = 16;
inline constexpr int latent_channels = 64;
inline constexpr int image_channels = 4;  // RGBA
inline constexpr int enc_dim = 96;
inline constexpr int dec_dim = 144;

inline constexpr std::array<float, latent_channels> latents_mean = {
    0.5126f,  0.7721f, -0.0631f,  1.3506f, -0.7855f, -2.1025f, -0.3458f,  1.3722f,
    1.8873f, -1.7177f, -0.6510f,  0.2732f,  0.7562f, -0.6163f, -1.0277f,  3.8363f,
    2.0210f,  0.0472f,  0.9320f,  2.0087f,  2.4954f, -0.1391f, -1.4249f,  1.8464f,
   -0.5236f,  1.2826f,  3.7046f, -1.3035f,  2.7286f, -1.4518f, -1.9036f, -1.9955f,
   -0.0342f, -1.0265f, -0.7636f,  3.0555f,  0.0746f, -3.0751f, -0.1076f,  1.7376f,
   -1.0914f, -1.9435f, -0.2784f, -1.3680f,  0.4809f, -0.4433f,  0.3764f,  0.5729f,
   -2.0595f,  1.0960f, -1.3260f, -2.0211f, -5.0179f,  0.5275f,  4.0162f,  1.8505f,
    0.3026f,  1.9373f,  1.4937f,  0.2632f,  0.5547f, -1.7121f, -0.1562f,  0.0304f,
};

inline constexpr std::array<float, latent_channels> latents_std = {
    3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
    3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
    3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
    3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
    3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
    3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
    3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
    3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
};

struct Vae;
struct Close {
  void operator()(Vae* vae) const;
};

// Load qwen_image_2.1_vae_bf16.safetensors (238 BF16 tensors, ~0.68 GB) onto GPU.
std::unique_ptr<Vae, Close> open(const std::filesystem::path& checkpoint);

// Encode single RGBA image [H, W, 4] in [-1, 1] -> latent [H/16, W/16, 64] (mu).
// H and W must be positive multiples of 16. If normalize=true, returns (mu - mean) / std.
std::vector<float> encode_rgba(Vae& vae, const float* rgba_hwc, int height, int width,
                               cudaStream_t stream, bool normalize = false);

// Convenience helper: convert RGB uint8 [H, W, 3] to RGBA float [-1, 1] (opaque alpha = 1.0) and encode.
std::vector<float> encode_rgb_u8(Vae& vae, const std::uint8_t* rgb_hwc, int height, int width,
                                 cudaStream_t stream, bool normalize = false);

// Full-frame untiled decode (never spatially tiled, preventing LI-32 193px stripe artifacts):
// latent [latent_h, latent_w, 64] -> RGBA [latent_h*16, latent_w*16, 4] in [-1, 1].
// If denormalize=true, applies z * std + mean before conv2.
std::vector<float> decode_rgba(Vae& vae, const float* latent_hwc, int latent_h, int latent_w,
                               cudaStream_t stream, bool denormalize = false);

// CPU helpers for latent normalization / denormalization (NHWC [pixels, 64]).
void normalize_latents(float* latent_hwc, std::size_t pixels);
void denormalize_latents(float* latent_hwc, std::size_t pixels);

// Convert RGBA float [-1, 1] [H, W, 4] to RGB uint8 [H, W, 3] (clamped to [0, 255]).
std::vector<std::uint8_t> rgba_f32_to_rgb_u8(const float* rgba_hwc, int height, int width);

}
