#include "engine/media.h"

#include "core/os.h"
#include "core/parse.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

namespace h3::engine {

namespace {

namespace fs = std::filesystem;
using Args = std::vector<std::string>;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("media: " + what); }

std::vector<std::uint8_t> capture(const Args& args) {
  os::Process process(args, false, true);
  std::vector<std::uint8_t> out = process.read_all();
  const int rc = process.finish();
  if (rc != 0) fail(args.at(0) + " failed (status " + std::to_string(rc) + ")");
  return out;
}

Args ffmpeg(const fs::path& input, const Args& output_options) {
  Args args = {"ffmpeg", "-v", "error", "-nostdin", "-i", input.string()};
  args.insert(args.end(), output_options.begin(), output_options.end());
  args.push_back("-");
  return args;
}

std::pair<int, int> probe_size(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  const auto text = capture({"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", file.string()});
  int w = 0, h = 0;
  if (std::sscanf(std::string(text.begin(), text.end()).c_str(), "%d,%d", &w, &h) != 2 || w <= 0 || h <= 0) fail(file.string() + " has no video or picture stream");
  return {w, h};
}

std::string probe(const fs::path& file, const char* stream, const char* entry) {
  const auto text = capture({"ffprobe", "-v", "error", "-select_streams", stream, "-show_entries", std::string("stream=") + entry, "-of", "csv=p=0", file.string()});
  return std::string(text.begin(), text.end());
}

bool has_sound(const fs::path& file) {
  return !probe(file, "a:0", "codec_type").empty();
}

std::vector<float> read_stereo_pcm(const fs::path& file) {
  const auto bytes = capture(ffmpeg(file, {"-vn", "-ac", "2", "-f", "f32le"}));
  std::vector<float> pcm(bytes.size() / sizeof(float));
  std::memcpy(pcm.data(), bytes.data(), pcm.size() * sizeof(float));
  if (pcm.size() % 2) pcm.pop_back();
  return pcm;
}

std::vector<float> read_stereo(const fs::path& file, int* rate) {
  *rate = std::atoi(probe(file, "a:0", "sample_rate").c_str());
  if (*rate <= 0) fail(file.string() + " has no audio sample rate");
  return read_stereo_pcm(file);
}

std::vector<int> pick_frames(int source_frames, double fps) {
  const double base = 1 / fps, step = 1 / 24.0;
  std::vector<int> picked;
  int current = 0;
  double clock = step;
  for (;;) {
    if (clock < step) {
      if (++current >= source_frames) break;
      clock += base;
    }
    if (clock < step) continue;
    clock -= step;
    picked.push_back(current);
  }
  return picked;
}

std::vector<std::uint8_t> read_rgb(const fs::path& file, int width, int height, int* count, int max_source_frames = 0) {
  Args opts = {"-f", "rawvideo", "-pix_fmt", "rgb24"};
  if (max_source_frames > 0) opts.insert(opts.end(), {"-frames:v", std::to_string(max_source_frames)});
  std::vector<std::uint8_t> rgb = capture(ffmpeg(file, opts));
  const std::size_t frame = std::size_t(width) * height * 3;
  if (rgb.empty() || rgb.size() % frame) fail(file.string() + ": ffmpeg gave " + std::to_string(rgb.size()) + " bytes, not whole " + std::to_string(width) + "x" + std::to_string(height) + " frames");
  *count = int(rgb.size() / frame);
  return rgb;
}

struct ClipProbe {
  int width = 0, height = 0;
  double fps = 0;
  bool has_audio = false;
  int audio_rate = 0;
};

ClipProbe probe_clip(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  const auto raw = capture({"ffprobe", "-v", "error", "-show_entries",
                            "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,sample_rate", "-of",
                            "default=noprint_wrappers=1", file.string()});
  ClipProbe p;
  std::string section;
  bool got_video = false, got_audio = false;
  double avg_fps = 0, r_fps = 0;
  auto parse_rate = [](const std::string& v) -> double {
    int num = 0, den = 0;
    return (std::sscanf(v.c_str(), "%d/%d", &num, &den) == 2 && num > 0 && den > 0) ? double(num) / den : 0.0;
  };
  std::istringstream in(std::string(raw.begin(), raw.end()));
  for (std::string line; std::getline(in, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) continue;
    const std::string key = line.substr(0, eq), val = line.substr(eq + 1);
    if (key == "codec_type") {
      section = val;
      if (val == "video" && !got_video) got_video = true;
      else if (val == "audio" && !got_audio) { got_audio = true; p.has_audio = true; }
      else section.clear();
    } else if (section == "video") {
      if (key == "width") p.width = std::atoi(val.c_str());
      else if (key == "height") p.height = std::atoi(val.c_str());
      else if (key == "avg_frame_rate" && avg_fps <= 0) avg_fps = parse_rate(val);
      else if (key == "r_frame_rate" && r_fps <= 0) r_fps = parse_rate(val);
    } else if (section == "audio") {
      if (key == "sample_rate") p.audio_rate = std::atoi(val.c_str());
    }
  }
  if (!got_video || p.width <= 0 || p.height <= 0) fail(file.string() + " has no video or picture stream");
  p.fps = avg_fps > 0 ? avg_fps : r_fps;
  if (p.fps <= 0) fail(file.string() + " has no frame rate");
  if (p.has_audio && p.audio_rate <= 0) fail(file.string() + " has no audio sample rate");
  return p;
}

}

Clip read_clip(const fs::path& video, int max_frames, bool from_tail) {
  const ClipProbe info = probe_clip(video);
  Clip clip;
  clip.width = info.width;
  clip.height = info.height;

  std::future<std::vector<float>> audio_fut;
  if (info.has_audio) {
    audio_fut = std::async(std::launch::async, [&] { return read_stereo_pcm(video); });
  }
  const int src_limit = (!from_tail && max_frames > 0) ? int(std::ceil(max_frames * info.fps / 24.0)) + 2 : 0;
  int source_frames = 0;
  std::vector<std::uint8_t> source = read_rgb(video, clip.width, clip.height, &source_frames, src_limit);
  std::vector<int> picked = pick_frames(source_frames, info.fps);
  if (max_frames > 0 && int(picked.size()) > max_frames) {
    if (from_tail) picked.erase(picked.begin(), picked.end() - max_frames);
    else picked.resize(static_cast<std::size_t>(max_frames));
  }
  bool is_identity = int(picked.size()) == source_frames;
  for (int k = 0; is_identity && k < source_frames; ++k)
    if (picked[k] != k) is_identity = false;
  if (is_identity) {
    clip.frames = std::move(source);
    clip.count = source_frames;
  } else {
    const std::size_t frame_bytes = std::size_t(clip.width) * clip.height * 3;
    clip.frames.reserve(picked.size() * frame_bytes);
    for (const int i : picked) {
      clip.frames.insert(clip.frames.end(), source.begin() + std::size_t(i) * frame_bytes,
                         source.begin() + std::size_t(i + 1) * frame_bytes);
      ++clip.count;
    }
  }
  if (info.has_audio) {
    clip.audio = audio_fut.get();
    clip.audio_rate = info.audio_rate;
    clip.audio_samples = int(clip.audio.size() / 2);
  }
  return clip;
}

Picture read_picture(const fs::path& image) {
  Picture picture;
  std::tie(picture.width, picture.height) = probe_size(image);
  int count = 0;
  picture.rgb = read_rgb(image, picture.width, picture.height, &count);
  if (count != 1) fail(image.string() + " is not one picture");
  return picture;
}

Pcm read_pcm(const fs::path& file) {
  if (!fs::exists(file)) fail("no such file " + file.string());
  if (!has_sound(file)) fail(file.string() + " has no audio");
  Pcm pcm;
  pcm.samples = read_stereo(file, &pcm.rate);
  pcm.count = int(pcm.samples.size() / 2);
  return pcm;
}

void write_clip(const h3_outputs& out, const fs::path& mp4, double fps) {
  if (out.frame_count <= 0 || out.width % 2 || out.height % 2) fail("the frames must be a positive, even size to encode as h264");
  if (!(fps > 0.0) || !std::isfinite(fps)) fail("the clip fps must be positive and finite");
  char fps_buf[32];
  std::snprintf(fps_buf, sizeof(fps_buf), "%.6g", fps);

  const fs::path sound = fs::path(mp4).concat(".f32");
  const bool is_sound = out.audio_samples > 0;
  Args args = {"ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", std::to_string(out.width) + "x" + std::to_string(out.height), "-r", fps_buf, "-i", "-"};
  if (is_sound) {
    const std::size_t audio_bytes = std::size_t(out.audio_samples) * 2 * sizeof(float);
    std::ofstream file(sound, std::ios::binary);
    if (!file || !file.write(reinterpret_cast<const char*>(out.audio), static_cast<std::streamsize>(audio_bytes))) {
      file.close();
      fs::remove(sound);
      fail("cannot write " + sound.string());
    }
    args.insert(args.end(), {"-f", "f32le", "-ar", std::to_string(out.audio_rate), "-ac", "2", "-i", sound.string(), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"});
  }
  args.insert(args.end(), {"-c:v", "libx264", "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4.string()});

  try {
    const int rc = os::run_subprocess_stdin(args, out.frames, std::size_t(out.frame_count) * out.width * out.height * 3);
    if (rc != 0) fail("ffmpeg failed (status " + std::to_string(rc) + ")");
  } catch (...) {
    if (is_sound) fs::remove(sound);
    throw;
  }
  if (is_sound) fs::remove(sound);
}

void write_image(const h3_outputs& out, const fs::path& image) {
  if (!out.frames || out.frame_count < 1 || out.width <= 0 || out.height <= 0)
    fail("no image frame to write");
  const std::string ext = parse::ascii_lower(image.extension().string());
  Args args = {"ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", std::to_string(out.width) + "x" + std::to_string(out.height),
               "-i", "-", "-frames:v", "1"};
  if (ext == ".png") {
    args.insert(args.end(), {"-c:v", "png"});
  } else if (ext == ".jpg" || ext == ".jpeg") {
    args.insert(args.end(), {"-q:v", "2"});
  } else if (ext == ".webp") {
    args.insert(args.end(), {"-c:v", "libwebp", "-quality", "95"});
  } else {
    fail("unsupported image extension '" + ext + "' (wanted .png, .jpg, .jpeg, or .webp)");
  }
  args.push_back(image.string());

  const int rc = os::run_subprocess_stdin(args, out.frames, std::size_t(out.width) * out.height * 3);
  if (rc != 0) fail("ffmpeg failed (status " + std::to_string(rc) + ")");
}

}
