#include "models/audio_codec/audio_io.h"

#include "core/math.h"
#include "core/os.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numbers>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::audio_codec {

namespace {

std::string ascii_lower(std::string s) {
  for (char& c : s) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  return s;
}

std::uint16_t read_u16_le(const std::uint8_t* p) {
  return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t read_u32_le(const std::uint8_t* p) {
  return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) | (static_cast<std::uint32_t>(p[3]) << 24);
}

void write_u16_le(std::ostream& out, std::uint16_t v) {
  const std::uint8_t b[2] = {std::uint8_t(v & 0xFFu), std::uint8_t((v >> 8) & 0xFFu)};
  out.write(reinterpret_cast<const char*>(b), 2);
}

void write_u32_le(std::ostream& out, std::uint32_t v) {
  const std::uint8_t b[4] = {
      std::uint8_t(v & 0xFFu),
      std::uint8_t((v >> 8) & 0xFFu),
      std::uint8_t((v >> 16) & 0xFFu),
      std::uint8_t((v >> 24) & 0xFFu),
  };
  out.write(reinterpret_cast<const char*>(b), 4);
}

AudioBuffer read_wav_native(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("audio_io: cannot open " + path.string());
  const std::streamsize fsize = in.tellg();
  if (fsize < 44) throw std::runtime_error("audio_io: wav file too short: " + path.string());
  in.seekg(0);
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(fsize));
  if (!in.read(reinterpret_cast<char*>(buf.data()), fsize)) {
    throw std::runtime_error("audio_io: failed reading " + path.string());
  }

  if (std::memcmp(buf.data(), "RIFF", 4) != 0 || std::memcmp(buf.data() + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("audio_io: not a RIFF/WAVE file: " + path.string());
  }

  bool has_fmt = false;
  std::uint16_t format_tag = 0;
  std::uint16_t channels = 0;
  std::uint32_t sample_rate = 0;
  std::uint16_t bits_per_sample = 0;
  const std::uint8_t* data_ptr = nullptr;
  std::size_t data_bytes = 0;

  std::size_t pos = 12;
  while (pos + 8 <= buf.size()) {
    const std::uint8_t* hdr = buf.data() + pos;
    const std::uint32_t csize = read_u32_le(hdr + 4);
    const std::size_t payload = pos + 8;
    const std::size_t avail = (payload <= buf.size()) ? (buf.size() - payload) : 0;
    const std::size_t len = std::min<std::size_t>(csize, avail);
    if (std::memcmp(hdr, "fmt ", 4) == 0 && len >= 16) {
      format_tag = read_u16_le(buf.data() + payload);
      channels = read_u16_le(buf.data() + payload + 2);
      sample_rate = read_u32_le(buf.data() + payload + 4);
      bits_per_sample = read_u16_le(buf.data() + payload + 14);
      if (format_tag == 0xFFFEu && len >= 40) {
        format_tag = read_u16_le(buf.data() + payload + 24);
      }
      has_fmt = true;
    } else if (std::memcmp(hdr, "data", 4) == 0) {
      data_ptr = buf.data() + payload;
      data_bytes = len;
    }
    pos = payload + csize + (csize & 1u);
  }

  if (!has_fmt || !data_ptr || channels == 0 || sample_rate == 0) {
    throw std::runtime_error("audio_io: malformed wav chunks in " + path.string());
  }
  const int bytes_per_sample = bits_per_sample / 8;
  const std::size_t frame_bytes = std::size_t(channels) * bytes_per_sample;
  if (bytes_per_sample == 0 || frame_bytes == 0) {
    throw std::runtime_error("audio_io: invalid wav sample width in " + path.string());
  }

  const int frames = static_cast<int>(data_bytes / frame_bytes);
  AudioBuffer out;
  out.channels = channels;
  out.frames = frames;
  out.sample_rate = static_cast<int>(sample_rate);
  out.planar.resize(std::size_t(channels) * frames);

  if (format_tag == 1 && bits_per_sample == 16) {
    for (int t = 0; t < frames; ++t) {
      for (int c = 0; c < channels; ++c) {
        const std::uint8_t* s = data_ptr + (std::size_t(t) * channels + c) * 2;
        const std::int16_t v = static_cast<std::int16_t>(read_u16_le(s));
        out.planar[std::size_t(c) * frames + t] = static_cast<float>(v) / 32768.0f;
      }
    }
  } else if (format_tag == 1 && bits_per_sample == 24) {
    for (int t = 0; t < frames; ++t) {
      for (int c = 0; c < channels; ++c) {
        const std::uint8_t* s = data_ptr + (std::size_t(t) * channels + c) * 3;
        std::int32_t v = static_cast<std::int32_t>(s[0]) |
                         (static_cast<std::int32_t>(s[1]) << 8) |
                         (static_cast<std::int32_t>(s[2]) << 16);
        if (v & 0x800000) v |= ~0xFFFFFF;
        out.planar[std::size_t(c) * frames + t] = static_cast<float>(v) / 8388608.0f;
      }
    }
  } else if (format_tag == 1 && bits_per_sample == 32) {
    for (int t = 0; t < frames; ++t) {
      for (int c = 0; c < channels; ++c) {
        const std::uint8_t* s = data_ptr + (std::size_t(t) * channels + c) * 4;
        const std::int32_t v = static_cast<std::int32_t>(read_u32_le(s));
        out.planar[std::size_t(c) * frames + t] = static_cast<float>(static_cast<double>(v) / 2147483648.0);
      }
    }
  } else if (format_tag == 3 && bits_per_sample == 32) {
    for (int t = 0; t < frames; ++t) {
      for (int c = 0; c < channels; ++c) {
        const std::uint8_t* s = data_ptr + (std::size_t(t) * channels + c) * 4;
        float v = 0.0f;
        std::memcpy(&v, s, 4);
        out.planar[std::size_t(c) * frames + t] = v;
      }
    }
  } else {
    throw std::runtime_error("audio_io: unsupported wav format_tag=" + std::to_string(format_tag) +
                             " bits=" + std::to_string(bits_per_sample));
  }
  return out;
}

void write_wav_native(const std::filesystem::path& path, const AudioBuffer& audio, bool float32_wav) {
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("audio_io: cannot open for write: " + path.string());
  const std::uint16_t format_tag = float32_wav ? 3 : 1;
  const std::uint16_t bits = float32_wav ? 32 : 16;
  const std::uint16_t channels = static_cast<std::uint16_t>(audio.channels);
  const std::uint32_t sr = static_cast<std::uint32_t>(audio.sample_rate);
  const std::uint16_t block_align = static_cast<std::uint16_t>(channels * (bits / 8));
  const std::uint32_t byte_rate = sr * block_align;
  const std::uint32_t data_bytes = static_cast<std::uint32_t>(std::size_t(audio.frames) * block_align);

  out.write("RIFF", 4);
  write_u32_le(out, 36 + data_bytes);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  write_u32_le(out, 16);
  write_u16_le(out, format_tag);
  write_u16_le(out, channels);
  write_u32_le(out, sr);
  write_u32_le(out, byte_rate);
  write_u16_le(out, block_align);
  write_u16_le(out, bits);
  out.write("data", 4);
  write_u32_le(out, data_bytes);

  if (float32_wav) {
    std::vector<float> inter(std::size_t(audio.frames) * audio.channels);
    for (int t = 0; t < audio.frames; ++t) {
      for (int c = 0; c < audio.channels; ++c) {
        inter[std::size_t(t) * audio.channels + c] = audio.planar[std::size_t(c) * audio.frames + t];
      }
    }
    out.write(reinterpret_cast<const char*>(inter.data()), static_cast<std::streamsize>(data_bytes));
  } else {
    std::vector<std::int16_t> inter(std::size_t(audio.frames) * audio.channels);
    for (int t = 0; t < audio.frames; ++t) {
      for (int c = 0; c < audio.channels; ++c) {
        const float clamped = std::clamp(audio.planar[std::size_t(c) * audio.frames + t], -1.0f, 1.0f);
        const long scaled = std::lround(double(clamped) * 32767.0);
        inter[std::size_t(t) * audio.channels + c] =
            static_cast<std::int16_t>(std::clamp<long>(scaled, -32768L, 32767L));
      }
    }
    out.write(reinterpret_cast<const char*>(inter.data()), static_cast<std::streamsize>(data_bytes));
  }
  if (!out) throw std::runtime_error("audio_io: failed writing " + path.string());
}

}  // namespace

AudioBuffer resample_audio(const AudioBuffer& in, int dst_rate, int dst_channels) {
  if (in.channels <= 0 || in.frames <= 0 || in.sample_rate <= 0) {
    throw std::invalid_argument("audio_io: invalid input audio buffer");
  }
  if (dst_rate <= 0) throw std::invalid_argument("audio_io: invalid target sample rate");
  const int target_c = (dst_channels > 0) ? dst_channels : in.channels;

  // Channel normalization first.
  std::vector<float> ch_buf(std::size_t(target_c) * in.frames, 0.0f);
  if (target_c == 1 && in.channels > 1) {
    const float inv = 1.0f / static_cast<float>(in.channels);
    for (int t = 0; t < in.frames; ++t) {
      double s = 0.0;
      for (int c = 0; c < in.channels; ++c) s += in.planar[std::size_t(c) * in.frames + t];
      ch_buf[t] = static_cast<float>(s * inv);
    }
  } else {
    for (int c = 0; c < target_c; ++c) {
      const int src_c = std::min(c, in.channels - 1);
      std::copy_n(in.planar.data() + std::size_t(src_c) * in.frames, in.frames,
                  ch_buf.data() + std::size_t(c) * in.frames);
    }
  }

  if (in.sample_rate == dst_rate) {
    return AudioBuffer{std::move(ch_buf), target_c, in.frames, dst_rate};
  }

  const int g = std::gcd(in.sample_rate, dst_rate);
  const int orig = in.sample_rate / g;
  const int neu = dst_rate / g;
  constexpr float lowpass_width = 6.f;
  constexpr float rolloff = 0.99f;
  const float base = float(std::min(orig, neu) * double(rolloff));
  const int width = int(std::ceil(double(lowpass_width) * orig / (double(std::min(orig, neu)) * rolloff)));
  const int taps = 2 * width + orig;
  constexpr float pi = std::numbers::pi_v<float>;

  std::vector<float> rows(std::size_t(neu) * taps);
  for (int i = 0; i < neu; ++i) {
    for (int j = 0; j < taps; ++j) {
      float t = float(-i) / float(neu) + float(j - width) / float(orig);
      t = std::clamp(t * base, -lowpass_width, lowpass_width);
      const float window = std::pow(std::cos(t * pi / lowpass_width / 2.f), 2.f);
      t *= pi;
      const float sinc = (t == 0.f) ? 1.f : std::sin(t) / t;
      rows[std::size_t(i) * taps + j] = sinc * (window * (base / float(orig)));
    }
  }

  AudioBuffer out;
  out.channels = target_c;
  out.sample_rate = dst_rate;
  out.frames = int(div_up(std::int64_t(neu) * in.frames, orig));
  out.planar.resize(std::size_t(target_c) * out.frames);
  for (int c = 0; c < target_c; ++c) {
    for (int o = 0; o < out.frames; ++o) {
      const int group = o / neu;
      const float* row = &rows[std::size_t(o % neu) * taps];
      double sum = 0.0;
      for (int j = 0; j < taps; ++j) {
        const std::int64_t at = std::int64_t(group) * orig + j - width;
        if (at >= 0 && at < in.frames) sum += double(row[j]) * ch_buf[std::size_t(c) * in.frames + at];
      }
      out.planar[std::size_t(c) * out.frames + o] = static_cast<float>(sum);
    }
  }
  return out;
}

AudioBuffer normalize_stereo_48k(const AudioBuffer& in) {
  AudioBuffer out = resample_audio(in, 48000, 2);
  for (float& s : out.planar) s = std::clamp(s, -1.0f, 1.0f);
  return out;
}

AudioBuffer read_audio(const std::filesystem::path& path,
                       const std::vector<std::filesystem::path>& allowed_roots) {
  constexpr std::size_t kMaxAudioFileBytes = std::size_t(512) << 20;
  constexpr std::size_t kMaxDecodedPcmBytes = std::size_t(256) << 20;
  // Handle-bound read inside allowed_roots so decoders never reopen user pathnames (#2).
  const std::vector<std::byte> raw = os::read_regular_file_bounded(path, kMaxAudioFileBytes, allowed_roots);
  const std::string ext = ascii_lower(path.extension().string());
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
  const std::string uniq = std::to_string(os::process_id()) + "_" +
                           std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
  const std::filesystem::path staged = tmp_dir / ("tela_aud_in_" + uniq + (ext.empty() ? ".bin" : ext));
  os::write_exclusive_file_in_roots(staged, {tmp_dir}, raw.data(), raw.size());
  struct StagedGuard {
    std::filesystem::path p;
    ~StagedGuard() {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  } guard{staged};

  if (ext == ".wav") {
    return read_wav_native(staged);
  }

  // Probe native channels & sample rate via ffprobe, then decode raw f32le via ffmpeg with strict bounds (#3).
  os::Process probe(
      {"ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels,sample_rate",
       "-of", "default=noprint_wrappers=1", staged.string()},
      false, true, false);
  const auto probe_bytes = probe.read_all_bounded(16u << 10, 30000);
  if (probe.finish(10000) != 0) {
    throw std::runtime_error("audio_io: ffprobe failed on " + path.string());
  }
  const std::string probe_str(reinterpret_cast<const char*>(probe_bytes.data()), probe_bytes.size());
  int channels = 0;
  int sample_rate = 0;
  {
    std::istringstream iss(probe_str);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.starts_with("channels=")) channels = std::atoi(line.c_str() + 9);
      else if (line.starts_with("sample_rate=")) sample_rate = std::atoi(line.c_str() + 12);
    }
    if (channels <= 0 || channels > 8 || sample_rate <= 0 || sample_rate > 192000) {
      throw std::runtime_error("audio_io: invalid ffprobe output '" + probe_str + "' for " + path.string());
    }
  }

  os::Process dec(
      {"ffmpeg", "-v", "error", "-i", staged.string(), "-f", "f32le", "-ac", std::to_string(channels),
       "-ar", std::to_string(sample_rate), "pipe:1"},
      false, true, false);
  const auto pcm_bytes = dec.read_all_bounded(kMaxDecodedPcmBytes, 60000);
  if (dec.finish(10000) != 0) {
    throw std::runtime_error("audio_io: ffmpeg failed decoding " + path.string());
  }
  const std::size_t frame_bytes = std::size_t(channels) * sizeof(float);
  const int frames = static_cast<int>(pcm_bytes.size() / frame_bytes);
  AudioBuffer out;
  out.channels = channels;
  out.frames = frames;
  out.sample_rate = sample_rate;
  out.planar.resize(std::size_t(channels) * frames);
  const float* inter = reinterpret_cast<const float*>(pcm_bytes.data());
  for (int t = 0; t < frames; ++t) {
    for (int c = 0; c < channels; ++c) {
      out.planar[std::size_t(c) * frames + t] = inter[std::size_t(t) * channels + c];
    }
  }
  return out;
}

void write_audio(const std::filesystem::path& path, const AudioBuffer& audio,
                 bool float32_wav, int mp3_kbps) {
  if (audio.channels <= 0 || audio.frames <= 0 || audio.sample_rate <= 0 ||
      audio.planar.size() != std::size_t(audio.channels) * audio.frames) {
    throw std::invalid_argument("audio_io: invalid AudioBuffer passed to write_audio");
  }
  const std::string ext = ascii_lower(path.extension().string());
  if (ext == ".wav") {
    write_wav_native(path, audio, float32_wav);
    return;
  }

  std::vector<float> inter(std::size_t(audio.frames) * audio.channels);
  for (int t = 0; t < audio.frames; ++t) {
    for (int c = 0; c < audio.channels; ++c) {
      inter[std::size_t(t) * audio.channels + c] =
          std::clamp(audio.planar[std::size_t(c) * audio.frames + t], -1.0f, 1.0f);
    }
  }

  std::vector<std::string> args = {
      "ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", std::to_string(audio.sample_rate),
      "-ac", std::to_string(audio.channels), "-i", "-"};
  if (ext == ".mp3") {
    args.insert(args.end(), {"-c:a", "libmp3lame", "-b:a", std::to_string(mp3_kbps) + "k"});
  } else if (ext == ".flac") {
    args.insert(args.end(), {"-c:a", "flac"});
  } else if (ext == ".ogg" || ext == ".opus") {
    args.insert(args.end(), {"-c:a", "libopus", "-b:a", "192k"});
  } else if (ext == ".m4a" || ext == ".aac") {
    args.insert(args.end(), {"-c:a", "aac", "-b:a", "256k"});
  } else {
    throw std::invalid_argument("audio_io: unsupported output extension '" + ext + "'");
  }
  args.push_back(path.string());

  const int rc = os::run_subprocess_stdin(args, inter.data(), inter.size() * sizeof(float));
  if (rc != 0) throw std::runtime_error("audio_io: ffmpeg failed writing " + path.string());
}

}  // namespace h3::audio_codec
