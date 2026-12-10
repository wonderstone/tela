#pragma once

#include "h3/engine.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace h3::engine {

struct Clip {
  std::vector<std::uint8_t> frames;
  int count = 0, width = 0, height = 0;
  std::vector<float> audio;
  int audio_samples = 0, audio_rate = 0;
};
struct Picture {
  std::vector<std::uint8_t> rgb;
  int width = 0, height = 0;
};
struct Pcm {
  std::vector<float> samples;
  int count = 0, rate = 0;
};

Clip read_clip(const std::filesystem::path& video, int max_frames = 0, bool from_tail = false);
Picture read_picture(const std::filesystem::path& image);

Pcm read_pcm(const std::filesystem::path& file);

void write_clip(const h3_outputs& outputs, const std::filesystem::path& mp4, double fps = 24.0);

void write_image(const h3_outputs& outputs, const std::filesystem::path& image);

}
