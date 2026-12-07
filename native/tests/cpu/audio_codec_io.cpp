#include "check.h"
#include "models/audio_codec/audio_io.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <numbers>
#include <vector>

int main() {
  return check::run("audio_codec_io", [] {
    using namespace h3::audio_codec;
    const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path() / "tela_audio_codec_io_test";
    std::filesystem::create_directories(tmp_dir);

    constexpr int sr = 44100;
    constexpr int frames = 4410;
    AudioBuffer mono;
    mono.channels = 1;
    mono.frames = frames;
    mono.sample_rate = sr;
    mono.planar.resize(frames);
    for (int t = 0; t < frames; ++t) {
      mono.planar[t] = 0.5f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * float(t) / float(sr));
    }

    const AudioBuffer st48 = normalize_stereo_48k(mono);
    check::require(st48.channels == 2 && st48.sample_rate == 48000, "unexpected stereo 48k metadata");
    check::require(st48.frames == 4800, "unexpected resampled frame count");
    for (int t = 0; t < st48.frames; ++t) {
      check::require(std::abs(st48.planar[t] - st48.planar[st48.frames + t]) < 1e-6f, "stereo dup mismatch");
    }

    const auto wav16_path = tmp_dir / "test16.wav";
    const auto wav32_path = tmp_dir / "test32.wav";
    write_audio(wav16_path, st48, /*float32_wav=*/false);
    write_audio(wav32_path, st48, /*float32_wav=*/true);

    const AudioBuffer r16 = read_audio(wav16_path);
    const AudioBuffer r32 = read_audio(wav32_path);
    check::require(r16.channels == 2 && r16.frames == st48.frames && r16.sample_rate == 48000, "wav16 shape mismatch");
    check::require(r32.channels == 2 && r32.frames == st48.frames && r32.sample_rate == 48000, "wav32 shape mismatch");

    float max_err16 = 0.0f, max_err32 = 0.0f;
    for (std::size_t i = 0; i < st48.planar.size(); ++i) {
      max_err16 = std::max(max_err16, std::abs(r16.planar[i] - st48.planar[i]));
      max_err32 = std::max(max_err32, std::abs(r32.planar[i] - st48.planar[i]));
    }
    check::require(max_err32 < 1e-6f, "wav32 roundtrip error too high");
    check::require(max_err16 < 1e-4f, "wav16 roundtrip error too high");

    // Verify MP3/FLAC ffmpeg roundtrip if present.
    const auto flac_path = tmp_dir / "test.flac";
    write_audio(flac_path, st48);
    const AudioBuffer rflac = read_audio(flac_path);
    check::require(rflac.channels == 2 && rflac.frames == st48.frames && rflac.sample_rate == 48000, "flac shape mismatch");

    std::filesystem::remove_all(tmp_dir);
    std::printf("audio_codec_io: wav16 max_err=%.2e wav32 max_err=%.2e flac ok\n", max_err16, max_err32);
  });
}
