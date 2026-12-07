#include "check.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "models/audio_codec/oobleck.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <vector>

int main() {
  return check::run("audio_codec_oobleck", [] {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
      throw check::Skip{"no CUDA device available"};
    }
    const std::filesystem::path vae_dir(R"(D:\ACE-Step\checkpoints\vae)");
    const std::filesystem::path ref_path(R"(E:\TelaBuild\tmp\oobleck_golden\oobleck_ref.safetensors)");
    if (!std::filesystem::exists(vae_dir) || !std::filesystem::exists(ref_path)) {
      throw check::Skip{"missing VAE checkpoint or oobleck_ref.safetensors golden"};
    }

    const h3::Safetensors ref(ref_path);
    const auto wav = h3::read_as<float>(ref, "wav");
    const auto lat_ref = h3::read_as<float>(ref, "lat_f32");
    const auto rec_ref = h3::read_as<float>(ref, "rec_f32");

    const auto wav_view = ref.at("wav");
    const int samples = static_cast<int>(wav_view.shape[1]);
    const auto lat_view = ref.at("lat_f32");
    const int lat_c = static_cast<int>(lat_view.shape[0]);
    const int lat_t = static_cast<int>(lat_view.shape[1]);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    h3::audio_codec::AutoencoderOobleck vae;
    vae.load(vae_dir, stream);

    int got_frames = 0;
    const auto got_lat = vae.encode(wav.data(), 2, samples, /*sample_posterior=*/false, 0, &got_frames, stream);
    check::require(got_frames == lat_t, "encoded frame count mismatch");

    float max_lat_diff = 0.0f;
    for (std::size_t i = 0; i < got_lat.size(); ++i) {
      max_lat_diff = std::max(max_lat_diff, std::abs(got_lat[i] - lat_ref[i]));
    }

    int got_samples = 0;
    const auto got_rec = vae.decode(lat_ref.data(), lat_c, lat_t, &got_samples, stream);
    check::require(got_samples == samples, "decoded sample count mismatch");

    float max_rec_diff = 0.0f;
    for (std::size_t i = 0; i < got_rec.size(); ++i) {
      max_rec_diff = std::max(max_rec_diff, std::abs(got_rec[i] - rec_ref[i]));
    }

    // Test overlap-discard tiling against direct decode with overlap >= receptive field (~7 latent frames).
    const int long_frames = lat_t * 3;  // 48 frames (3 tiles with chunk=36, overlap=12)
    std::vector<float> long_lat(std::size_t(lat_c) * long_frames);
    for (int c = 0; c < lat_c; ++c) {
      for (int rep = 0; rep < 3; ++rep) {
        std::copy_n(lat_ref.data() + std::size_t(c) * lat_t, lat_t,
                    long_lat.data() + std::size_t(c) * long_frames + rep * lat_t);
      }
    }
    int direct_long_s = 0, tiled_long_s = 0;
    const auto direct_long = vae.decode(long_lat.data(), lat_c, long_frames, &direct_long_s, stream, /*chunk_frames=*/512, /*overlap=*/64);
    const auto tiled_long = vae.decode(long_lat.data(), lat_c, long_frames, &tiled_long_s, stream, /*chunk_frames=*/36, /*overlap=*/12);
    check::require(direct_long_s == long_frames * 1920 && tiled_long_s == direct_long_s, "tiled decode sample count mismatch");
    float max_tile_diff = 0.0f;
    for (std::size_t i = 0; i < tiled_long.size(); ++i) {
      max_tile_diff = std::max(max_tile_diff, std::abs(tiled_long[i] - direct_long[i]));
    }

    std::printf("audio_codec_oobleck: enc max_abs=%.3e, dec max_abs=%.3e, tile_vs_direct max_abs=%.3e\n",
                max_lat_diff, max_rec_diff, max_tile_diff);
    check::require(max_lat_diff < 1e-3f, "Oobleck encode max_abs >= 1e-3");
    check::require(max_rec_diff < 5e-4f, "Oobleck decode max_abs >= 5e-4");
    check::require(max_tile_diff < 1e-3f, "Oobleck tiled decode differs too much from direct decode");

    vae.release();
    CUDA_CHECK(cudaStreamDestroy(stream));
  });
}
