#pragma once

#include <filesystem>
#include <vector>

namespace h3::audio_codec {

struct AudioBuffer {
  std::vector<float> planar;  // [channels, frames], row-major by channel
  int channels = 0;
  int frames = 0;
  int sample_rate = 0;
};

AudioBuffer resample_audio(const AudioBuffer& in, int dst_rate, int dst_channels = 0);
AudioBuffer normalize_stereo_48k(const AudioBuffer& in);

AudioBuffer read_audio(const std::filesystem::path& path,
                       const std::vector<std::filesystem::path>& allowed_roots = {});
void write_audio(const std::filesystem::path& path, const AudioBuffer& audio,
                 bool float32_wav = false, int mp3_kbps = 320);

}  // namespace h3::audio_codec
