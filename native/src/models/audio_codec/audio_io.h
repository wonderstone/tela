#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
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

AudioBuffer read_audio(const std::filesystem::path& path);
void write_audio(const std::filesystem::path& path, const AudioBuffer& audio,
                 bool float32_wav = false, int mp3_kbps = 320);

// ---- bounded reads of untrusted files (served requests) ----

// Every bound is required (a zero field throws): the file size before any read, the stream format before any PCM
// allocation, the decoded f32 PCM bytes (native WAV and the ffmpeg pipe alike).
struct ReadLimits {
  std::uintmax_t max_file_bytes = 0;
  std::size_t max_decoded_bytes = 0;
  int min_rate = 0, max_rate = 0;
  int max_channels = 0;
};

// The self-contained container of a file's first bytes: "wav", "flac", "ogg", "mp3", or "" for anything else
// (playlists, concat lists, raw streams). Only these four ever reach ffmpeg, and always as an explicit -f.
inline std::string sniff_container(std::string_view head) {
  if (head.size() >= 12 && head.substr(0, 4) == "RIFF" && head.substr(8, 4) == "WAVE") return "wav";
  if (head.size() >= 4 && head.substr(0, 4) == "fLaC") return "flac";
  if (head.size() >= 4 && head.substr(0, 4) == "OggS") return "ogg";
  if (head.size() >= 3 && head.substr(0, 3) == "ID3") return "mp3";
  if (head.size() >= 2 && std::uint8_t(head[0]) == 0xFF && (std::uint8_t(head[1]) & 0xE0) == 0xE0) return "mp3";
  return "";
}

// Throws std::invalid_argument (a client error) when a stream's format is outside limits.
inline void check_stream(int channels, int sample_rate, const ReadLimits& limits) {
  if (channels < 1 || channels > limits.max_channels)
    throw std::invalid_argument("audio_io: " + std::to_string(channels) + " channels, must be in [1, " +
                                std::to_string(limits.max_channels) + "]");
  if (sample_rate < limits.min_rate || sample_rate > limits.max_rate)
    throw std::invalid_argument("audio_io: sample rate " + std::to_string(sample_rate) + " Hz, must be in [" +
                                std::to_string(limits.min_rate) + ", " + std::to_string(limits.max_rate) + "]");
}

// ffprobe / ffmpeg argv for a verified container: the demuxer is forced with -f and only the file protocol may open,
// so neither playlist / concat demuxers nor network or pipe protocols can pull in another resource.
inline std::vector<std::string> ffprobe_argv(const std::filesystem::path& path, const std::string& format) {
  return {"ffprobe", "-v", "error", "-protocol_whitelist", "file", "-f", format, "-select_streams", "a:0",
          "-show_entries", "stream=channels,sample_rate", "-of", "default=noprint_wrappers=1",
          "file:" + std::filesystem::absolute(path).string()};
}
inline std::vector<std::string> ffmpeg_decode_argv(const std::filesystem::path& path, const std::string& format,
                                                   int channels, int sample_rate) {
  return {"ffmpeg", "-v", "error", "-nostdin", "-protocol_whitelist", "file", "-f", format,
          "-i", "file:" + std::filesystem::absolute(path).string(), "-map", "0:a:0", "-f", "f32le",
          "-ac", std::to_string(channels), "-ar", std::to_string(sample_rate), "pipe:1"};
}

// read_audio for untrusted input: the container comes from the magic bytes (never the extension) and must be one
// sniff_container names; WAV decodes natively, the rest through ffmpeg with ffmpeg_decode_argv. Limit violations and
// unknown containers throw std::invalid_argument before any decode work starts.
AudioBuffer read_audio(const std::filesystem::path& path, const ReadLimits& limits);

}  // namespace h3::audio_codec
