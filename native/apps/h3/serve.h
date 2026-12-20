#pragma once

#include "core/parse.h"
#include "engine/media.h"
#include "longcat_serve.h"
#include "qwen21_serve.h"
#include "acestep_serve.h"
#include "music3_serve.h"
#include "yue2_serve.h"
#include "ltx23_serve.h"
#include "qwen3_tts_serve.h"
#include "h3/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace h3::cli {

using parse::ascii_lower;

struct ServeConfig {
  std::string host = "127.0.0.1";
  int port = 8765, device = 0;
  std::vector<std::string> engine_options;
  Qwen21ServeConfig qwen21;
  LongCatServeConfig longcat;
  Qwen3TtsServeConfig qwen3tts;
  AceStepServeConfig acestep;
  Music3ServeConfig music3;
  YuE2ServeConfig yue2;
  Ltx23ServeConfig ltx23;
};

struct HttpRequest {
  std::string method, path, body;
  std::size_t content_length = 0;
  bool has_content_length = false;
};

struct RenderJob {
  std::vector<std::string> refs, options;
  std::string prompt, prompt_neg, size, audio, sampler, out;
  std::string first_frame, last_frame, cond_video, cond_audio;
  float cfg = 0.0f;
  int width = 0, height = 0, frames = 0;
  int cond_frames = 0, cond_frame_idx = 0;
  bool cond_tail = false;
  std::uint64_t seed = 0;
};

struct SizeSpec { bool is_wh = false; double mp = 0; std::string mp_text; int w = 0, h = 0; };
struct SheetRef { std::filesystem::path path; double mp = 0; };
enum class RefKind : std::uint8_t { image, video, audio };
struct ParsedRef { RefKind kind = RefKind::image; std::filesystem::path path; double mp = 0; std::string guide_mp_text; };

struct OwnedOutput {
  std::vector<std::uint8_t> frames;
  std::vector<float> audio;
  h3_outputs meta{};
  double fps = 24.0;
  h3_outputs view() const {
    h3_outputs v = meta;
    v.frames = frames.empty() ? nullptr : frames.data();
    v.audio = audio.empty() ? nullptr : audio.data();
    v.audio_samples = int(audio.size() / 2);
    return v;
  }
};

inline std::uint64_t random_seed() {
  std::random_device rd;
  return (std::uint64_t(rd()) << 32) ^ std::uint64_t(rd());
}

inline bool is_audio_mode_word(std::string_view value) {
  const std::string l = ascii_lower(value);
  return l == "forced" || l == "generate" || l == "none";
}

template <class T>
inline bool read_integer(std::string_view text, T& out) {
  if (text.empty()) return false;
  std::string_view digits = text;
  if constexpr (std::is_signed_v<T>) if (digits.front() == '-') digits.remove_prefix(1);
  if (digits.empty() || !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; })) return false;
  const auto [stop, ec] = std::from_chars(text.data(), text.data() + text.size(), out);
  return ec == std::errc{} && stop == text.data() + text.size();
}

inline std::optional<SizeSpec> parse_size(std::string_view text) {
  if (text.size() > 2 && ascii_lower(text.substr(text.size() - 2)) == "mp") {
    const std::string_view num = text.substr(0, text.size() - 2);
    std::string_view s = (!num.empty() && num.front() == '-') ? num.substr(1) : num;
    bool has_digit = false, has_dot = false;
    for (char c : s) {
      if (c >= '0' && c <= '9') has_digit = true;
      else if (c == '.' && !has_dot) has_dot = true;
      else return std::nullopt;
    }
    double val = 0;
    const auto [stop, ec] = std::from_chars(num.data(), num.data() + num.size(), val);
    if (!has_digit || ec != std::errc{} || stop != num.data() + num.size() || !std::isfinite(val)) return std::nullopt;
    return SizeSpec{false, val, std::string(num), 0, 0};
  }
  const std::size_t x = text.find_first_of("xX");
  if (x != std::string_view::npos && text.find_first_of("xX", x + 1) == std::string_view::npos) {
    int w = 0, h = 0;
    if (read_integer(text.substr(0, x), w) && read_integer(text.substr(x + 1), h)) return SizeSpec{true, 0, {}, w, h};
  }
  return std::nullopt;
}

inline bool has_ext(std::string_view ext, std::initializer_list<std::string_view> list) {
  return std::find(list.begin(), list.end(), ext) != list.end();
}

inline ParsedRef parse_ref_spec(const std::string& spec) {
  std::string path_str = spec;
  std::optional<SizeSpec> size;
  if (const std::size_t colon = spec.rfind(':'); colon != std::string::npos) {
    if ((size = parse_size(std::string_view(spec).substr(colon + 1)))) path_str = spec.substr(0, colon);
  }
  if (path_str.empty()) throw std::runtime_error("--ref is missing a file path in '" + spec + "'");
  const std::filesystem::path path(path_str);
  const std::string ext = ascii_lower(path.extension().string());

  if (has_ext(ext, {".png", ".jpg", ".jpeg", ".webp", ".bmp"})) {
    double mp = 0;
    if (size) {
      if (!size->is_wh) {
        if (size->mp <= 0) throw std::runtime_error("--ref image size must be positive, got '" + spec + "'");
        mp = size->mp;
      } else {
        if (size->w <= 0 || size->h <= 0 || size->w % 32 || size->h % 32)
          throw std::runtime_error("--ref image dimensions must be positive multiples of 32, got '" + spec + "'");
        mp = double(size->w) * size->h / (1024.0 * 1024.0);
      }
    }
    return {RefKind::image, path, mp, {}};
  }
  if (has_ext(ext, {".mp4", ".mov", ".mkv", ".webm", ".avi"})) {
    if (size && size->is_wh) throw std::runtime_error("--ref video size must be <float>mp, got '" + spec + "'");
    if (size && size->mp <= 0) throw std::runtime_error("--ref video size must be positive, got '" + spec + "'");
    return {RefKind::video, path, 0, size ? size->mp_text : std::string{}};
  }
  if (has_ext(ext, {".wav", ".mp3", ".flac", ".ogg", ".m4a"})) {
    if (size) throw std::runtime_error("--ref audio does not take a :<size> suffix, got '" + spec + "'");
    return {RefKind::audio, path, 0, {}};
  }
  throw std::runtime_error(
      "unsupported --ref extension '" + ext + "' for '" + path_str +
      "' (supported: images .png .jpg .jpeg .webp .bmp; video .mp4 .mov .mkv .webm .avi; audio .wav .mp3 .flac .ogg .m4a)");
}

inline void apply_size_spec(const std::string& value, int& width, int& height, std::vector<std::string>& options,
                            const char* label = "--size") {
  const std::optional<SizeSpec> sz = parse_size(value);
  if (!sz) throw std::runtime_error(std::string(label) + " must be <float>mp or <int>x<int>, got '" + value + "'");
  if (!sz->is_wh) {
    if (sz->mp <= 0) throw std::runtime_error(std::string(label) + " megapixels must be positive, got '" + value + "'");
    width = height = 0;
    options.push_back("megapixels=" + sz->mp_text);
  } else {
    if (sz->w <= 0 || sz->h <= 0 || sz->w % 32 || sz->h % 32)
      throw std::runtime_error(std::string(label) + " dimensions must be positive multiples of 32, got '" + value + "'");
    width = sz->w, height = sz->h;
  }
}

inline std::string resolve_prompt_text(const std::string& value) {
  constexpr std::size_t k_max_prompt_bytes = 1u << 20;
  auto read_file = [&](const std::filesystem::path& file) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(file, ec))
      throw std::runtime_error("cannot read " + file.string() + " (not a regular file)");
    if (const auto sz = std::filesystem::file_size(file, ec); !ec && sz > k_max_prompt_bytes)
      throw std::runtime_error("prompt file exceeds 1 MiB limit: " + file.string());
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + file.string());
    std::string text(k_max_prompt_bytes + 1, '\0');
    in.read(text.data(), static_cast<std::streamsize>(text.size()));
    const auto got = static_cast<std::size_t>(in.gcount());
    if (got > k_max_prompt_bytes) throw std::runtime_error("prompt file exceeds 1 MiB limit: " + file.string());
    text.resize(got);
    const auto end = text.find_last_not_of(" \t\r\n");
    if (end == std::string::npos) text.clear();
    else text.erase(end + 1);
    return text;
  };
  if (!value.empty() && value.front() == '@') {
    if (value.size() == 1) throw std::runtime_error("--prompt '@' is missing a file path");
    return read_file(std::filesystem::path(value.substr(1)));
  }
  std::error_code ec;
  return std::filesystem::is_regular_file(std::filesystem::path(value), ec) ? read_file(std::filesystem::path(value)) : value;
}

inline bool is_image_output_ext(const std::filesystem::path& path) {
  return has_ext(ascii_lower(path.extension().string()), {".png", ".jpg", ".jpeg", ".webp"});
}

inline void write_output_media(const h3_outputs& outputs, const std::filesystem::path& path, double fps = 24.0) {
  if (is_image_output_ext(path)) engine::write_image(outputs, path);
  else engine::write_clip(outputs, path, fps);
}

inline h3_inputs build_inputs(const engine::Clip& clip, const std::vector<h3_picture>& sheet_views,
                              const std::string& prompt, bool has_external_audio, const engine::Pcm& sound,
                              int width, int height, int frames, std::uint64_t seed,
                              const std::string& prompt_neg = {}, float cfg_scale = 0.0f,
                              const engine::Picture* first_frame = nullptr,
                              const engine::Picture* last_frame = nullptr,
                              const engine::Clip* cond_video = nullptr, int cond_frame_idx = 0,
                              const engine::Pcm* cond_audio = nullptr) {
  h3_inputs in{};
  if (!clip.frames.empty() && clip.count > 0) {
    in.guide = clip.frames.data(), in.guide_frames = clip.count, in.guide_width = clip.width, in.guide_height = clip.height, in.guide_fps = 24.f;
  }
  if (!sheet_views.empty()) {
    in.sheet = sheet_views[0].rgb, in.sheet_width = sheet_views[0].width, in.sheet_height = sheet_views[0].height;
    in.sheets = sheet_views.data(), in.sheet_count = int(sheet_views.size());
  }
  in.prompt = prompt.c_str(), in.prompt_neg = prompt_neg.empty() ? nullptr : prompt_neg.c_str(), in.cfg_scale = cfg_scale;
  const std::vector<float>& pcm = has_external_audio ? sound.samples : clip.audio;
  in.audio = pcm.empty() ? nullptr : pcm.data(), in.audio_samples = int(pcm.size() / 2);
  in.audio_rate = has_external_audio ? sound.rate : clip.audio_rate, in.audio_channels = 2;
  in.width = width, in.height = height, in.frames = frames, in.seed = seed;
  if (first_frame && !first_frame->rgb.empty() && first_frame->width > 0 && first_frame->height > 0) {
    in.first_frame = first_frame->rgb.data();
    in.first_frame_width = first_frame->width;
    in.first_frame_height = first_frame->height;
  }
  if (last_frame && !last_frame->rgb.empty() && last_frame->width > 0 && last_frame->height > 0) {
    in.last_frame = last_frame->rgb.data();
    in.last_frame_width = last_frame->width;
    in.last_frame_height = last_frame->height;
  }
  if (cond_video && !cond_video->frames.empty() && cond_video->count > 0) {
    in.cond_video = cond_video->frames.data();
    in.cond_frames = cond_video->count;
    in.cond_width = cond_video->width;
    in.cond_height = cond_video->height;
    in.cond_fps = 24.f;
    in.cond_frame_idx = cond_frame_idx;
  }
  if (cond_audio && !cond_audio->samples.empty() && cond_audio->count > 0) {
    in.cond_audio = cond_audio->samples.data();
    in.cond_audio_samples = cond_audio->count;
    in.cond_audio_rate = cond_audio->rate;
    in.cond_audio_channels = 2;
  }
  return in;
}

inline OwnedOutput copy_output(const h3_outputs& out, double fps = 24.0) {
  OwnedOutput owned;
  const std::size_t fbytes = std::size_t(out.frame_count) * out.width * out.height * 3;
  if (out.frames && fbytes > 0) owned.frames.assign(out.frames, out.frames + fbytes);
  if (out.audio && out.audio_samples > 0) owned.audio.assign(out.audio, out.audio + std::size_t(out.audio_samples) * 2);
  owned.meta = out;
  owned.fps = fps;
  return owned;
}

inline std::pair<std::string, int> parse_listen_addr(std::string_view spec) {
  if (spec.empty()) throw std::runtime_error("--listen is empty");
  std::string host = "127.0.0.1";
  std::string_view port_sv = spec;
  if (const std::size_t colon = spec.rfind(':'); colon != std::string_view::npos) {
    if (const std::string_view h = spec.substr(0, colon); !h.empty()) host = std::string(h);
    port_sv = spec.substr(colon + 1);
  }
  int port = 0;
  if (port_sv.empty() || !read_integer(port_sv, port) || port <= 0 || port > 65535)
    throw std::runtime_error("--listen port must be in 1..65535, got '" + std::string(spec) + "'");
  return {host, port};
}

inline HttpRequest parse_http_request(std::string_view raw) {
  const std::size_t hdr_end = raw.find("\r\n\r\n");
  if (hdr_end == std::string_view::npos) throw std::runtime_error("incomplete HTTP headers");
  const std::string_view head = raw.substr(0, hdr_end);
  const std::size_t line_end = head.find("\r\n");
  const std::string_view req_line = line_end == std::string_view::npos ? head : head.substr(0, line_end);
  const std::size_t sp1 = req_line.find(' ');
  const std::size_t sp2 = sp1 == std::string_view::npos ? std::string_view::npos : req_line.find(' ', sp1 + 1);
  if (sp1 == std::string_view::npos || sp2 == std::string_view::npos || sp1 == 0 || sp2 == sp1 + 1)
    throw std::runtime_error("malformed HTTP request line");

  HttpRequest req;
  req.method = std::string(req_line.substr(0, sp1));
  std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  if (const std::size_t q = target.find('?'); q != std::string_view::npos) target = target.substr(0, q);
  req.path = std::string(target);

  for (std::size_t pos = line_end == std::string_view::npos ? head.size() : line_end + 2; pos < head.size();) {
    const std::size_t next = head.find("\r\n", pos);
    const std::string_view line = next == std::string_view::npos ? head.substr(pos) : head.substr(pos, next - pos);
    pos = next == std::string_view::npos ? head.size() : next + 2;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) continue;
    const std::string name = ascii_lower(line.substr(0, colon));
    std::string_view val = line.substr(colon + 1);
    while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
    while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) val.remove_suffix(1);
    if (name == "transfer-encoding") throw std::runtime_error("Transfer-Encoding is not supported; send Content-Length");
    if (name == "content-length") {
      if (req.has_content_length) throw std::runtime_error("duplicate Content-Length header");
      if (!read_integer(val, req.content_length)) throw std::runtime_error("invalid Content-Length header");
      req.has_content_length = true;
    }
  }
  req.body = std::string(raw.substr(hdr_end + 4));
  return req;
}

namespace detail {

struct JsonReader {
  const nlohmann::json& j;

  const nlohmann::json* field(const char* key) const {
    const auto it = j.find(key);
    return (it == j.end() || it->is_null()) ? nullptr : &*it;
  }
  std::string req_str(const char* key, const char* desc) const {
    const auto* v = field(key);
    if (!v || !v->is_string() || v->get_ref<const std::string&>().empty())
      throw std::runtime_error(std::string("render payload requires non-empty '") + key + "' " + desc);
    return v->get<std::string>();
  }
  std::optional<std::string> opt_str(const char* key, const char* desc) const {
    const auto* v = field(key);
    if (!v) return std::nullopt;
    if (!v->is_string()) throw std::runtime_error(std::string("'") + key + "' must be " + desc);
    return v->get<std::string>();
  }
  std::optional<int> opt_int(const char* key, int min_v, int max_v) const {
    const auto* v = field(key);
    if (!v) return std::nullopt;
    if (!v->is_number_integer()) throw std::runtime_error(std::string("'") + key + "' must be an integer");
    const bool bad = v->is_number_unsigned()
                         ? (v->get<std::uint64_t>() < static_cast<std::uint64_t>(std::max(0, min_v)) ||
                            v->get<std::uint64_t>() > static_cast<std::uint64_t>(max_v))
                         : (v->get<std::int64_t>() < min_v || v->get<std::int64_t>() > max_v);
    if (bad)
      throw std::runtime_error(std::string("'") + key + "' must be in [" + std::to_string(min_v) + ", " + std::to_string(max_v) + "]");
    return v->is_number_unsigned() ? static_cast<int>(v->get<std::uint64_t>()) : static_cast<int>(v->get<std::int64_t>());
  }
  void read_str_array(const char* key, std::vector<std::string>& dst) const {
    const auto* v = field(key);
    if (!v) return;
    if (!v->is_array()) throw std::runtime_error(std::string("'") + key + "' must be an array of strings");
    for (const auto& item : *v) {
      if (!item.is_string() || item.get_ref<const std::string&>().empty())
        throw std::runtime_error(std::string("each entry in '") + key + "' must be a non-empty string");
      dst.push_back(item.get<std::string>());
    }
  }
  void fwd_str(const char* key, const char* desc, std::vector<std::string>& opts) const {
    if (const auto s = opt_str(key, desc); s && !s->empty()) opts.push_back(std::string(key) + "=" + *s);
  }
  void fwd_num(const char* key, std::vector<std::string>& opts) const {
    if (const auto* v = field(key)) {
      if (!v->is_number() || !std::isfinite(v->get<double>()))
        throw std::runtime_error(std::string("'") + key + "' must be a finite number");
      opts.push_back(std::string(key) + "=" + v->dump());
    }
  }
  void fwd_toggle(const char* key, std::vector<std::string>& opts) const {
    if (const auto* v = field(key)) {
      if (v->is_boolean()) opts.push_back(std::string(key) + (v->get<bool>() ? "=on" : "=off"));
      else if (v->is_string() && !v->get<std::string>().empty()) opts.push_back(std::string(key) + "=" + v->get<std::string>());
      else throw std::runtime_error(std::string("'") + key + "' must be a boolean or toggle string");
    }
  }
  void fwd_num_or_str(const char* key, std::vector<std::string>& opts) const {
    if (const auto* v = field(key)) {
      if (v->is_null()) opts.push_back(std::string(key) + "=null");
      else if (v->is_boolean()) throw std::runtime_error(std::string("'") + key + "' must be a number or string");
      else if (v->is_number()) {
        if (!std::isfinite(v->get<double>())) throw std::runtime_error(std::string("'") + key + "' must be finite");
        opts.push_back(std::string(key) + "=" + v->dump());
      } else if (v->is_string() && !v->get<std::string>().empty()) {
        opts.push_back(std::string(key) + "=" + v->get<std::string>());
      } else {
        throw std::runtime_error(std::string("'") + key + "' must be a finite number or non-empty string");
      }
    }
  }
};

inline void parse_media_fields(const JsonReader& r, RenderJob& job) {
  r.read_str_array("refs", job.refs);
  r.fwd_str("dwd_adapter", "a path string", job.options);
  r.fwd_toggle("dwd_decode", job.options);
  r.fwd_str("latent_upscaler", "a path string", job.options);
  r.fwd_toggle("latent_upscaler_chunking", job.options);
  r.fwd_str("latent_upscaler_precision", "one of \"auto\", \"fp16\", \"bf16\", or \"fp32\"", job.options);
  r.fwd_str("image_vae", "\"auto\", \"off\", or a path string", job.options);
  if (auto s = r.opt_str("size", "a string (e.g. \"0.92mp\" or \"736x1312\")")) job.size = std::move(*s);
  if (auto v = r.opt_int("width", 0, INT_MAX)) job.width = *v;
  if (auto v = r.opt_int("height", 0, INT_MAX)) job.height = *v;
  if (auto v = r.opt_int("frames", 0, INT_MAX)) job.frames = *v;
  if (auto s = r.opt_str("audio", "a string (forced|generate|none)")) {
    if (!s->empty() && !is_audio_mode_word(*s))
      throw std::runtime_error("'audio' must be forced, generate, or none, got '" + *s + "'");
    job.audio = std::move(*s);
  }
  r.fwd_str("ref_mask", "a path string", job.options);
  r.fwd_str("vram_budget", "a string (e.g. \"8gb\", \"auto\")", job.options);
  if (auto v = r.opt_int("window_frames", 0, INT_MAX)) job.options.push_back("window_frames=" + std::to_string(*v));
  if (auto v = r.opt_int("window_overlap", 0, INT_MAX)) job.options.push_back("window_overlap=" + std::to_string(*v));
  r.fwd_str("window_rope", "\"local\" or \"global\"", job.options);
  r.fwd_str("window_blend", "\"auto\", \"average\", or \"pin\"", job.options);
  if (auto s = r.opt_str("first_frame", "a path string")) job.first_frame = std::move(*s);
  if (auto s = r.opt_str("last_frame", "a path string")) job.last_frame = std::move(*s);
  if (auto s = r.opt_str("cond_video", "a path string")) job.cond_video = std::move(*s);
  if (auto v = r.opt_int("cond_frames", 0, INT_MAX)) job.cond_frames = *v;
  if (auto v = r.opt_int("cond_frame_idx", -9999, 9999)) job.cond_frame_idx = *v;
  if (const auto* v = r.field("cond_tail")) {
    if (!v->is_boolean()) throw std::runtime_error("'cond_tail' must be a boolean");
    job.cond_tail = v->get<bool>();
  }
  if (auto s = r.opt_str("cond_audio", "a path string")) job.cond_audio = std::move(*s);
  if (job.cond_frames > 0 && job.cond_video.empty())
    throw std::runtime_error("'cond_frames' requires non-empty 'cond_video'");
  if (job.cond_tail && job.cond_video.empty())
    throw std::runtime_error("'cond_tail' requires non-empty 'cond_video'");
  if (job.cond_tail && job.cond_frames <= 0)
    throw std::runtime_error("'cond_tail' requires positive 'cond_frames'");
}

}

inline RenderJob parse_render_json(std::string_view json_body) {
  nlohmann::json j;
  try { j = nlohmann::json::parse(json_body); }
  catch (const std::exception& e) { throw std::runtime_error(std::string("invalid JSON: ") + e.what()); }
  if (!j.is_object()) throw std::runtime_error("render payload must be a JSON object");

  const detail::JsonReader r{j};
  RenderJob job;
  job.prompt = r.req_str("prompt", "string");
  job.out = r.req_str("out", "path");
  if (auto s = r.opt_str("prompt_neg", "a string")) job.prompt_neg = std::move(*s);
  if (const auto* v = r.field("cfg")) {
    if (!v->is_number() || !std::isfinite(v->get<double>()) || v->get<double>() < 0.0)
      throw std::runtime_error("'cfg' must be a finite number >= 0");
    job.cfg = static_cast<float>(v->get<double>());
  }
  if (auto s = r.opt_str("sampler", "a non-empty string (lcm|euler|piflow)")) {
    const std::string low = ascii_lower(*s);
    if (low != "lcm" && low != "euler" && low != "piflow")
      throw std::runtime_error("'sampler' must be one of lcm, euler, or piflow, got '" + low + "'");
    job.sampler = low, job.options.push_back("sampler=" + job.sampler);
  }
  if (auto v = r.opt_int("steps", 1, INT_MAX)) job.options.push_back("steps=" + std::to_string(*v));
  r.fwd_str("scheduler", "\"native_flow\", \"beta\", or \"beta57\"", job.options);
  r.fwd_num("denoise", job.options);
  if (auto v = r.opt_int("extend_steps", 1, INT_MAX)) job.options.push_back("extend_steps=" + std::to_string(*v));
  r.fwd_num("extend_start", job.options);
  r.fwd_num("extend_end", job.options);
  r.fwd_str("extend_spacing", "\"linear\", \"cosine\", or \"sine\"", job.options);
  if (auto v = r.opt_int("stage2_steps", 0, INT_MAX)) job.options.push_back("stage2_steps=" + std::to_string(*v));
  r.fwd_num("stage2_denoise", job.options);
  r.fwd_str("stage2_sampler", "\"lcm\", \"euler\", or \"piflow\"", job.options);
  r.fwd_str("stage2_scheduler", "\"native_flow\", \"beta\", or \"beta57\"", job.options);
  r.fwd_str("stage2_size", "a string (e.g. \"2.0mp\" or \"1920x1088\")", job.options);
  if (auto v = r.opt_int("stage2_width", 0, INT_MAX)) job.options.push_back("stage2_width=" + std::to_string(*v));
  if (auto v = r.opt_int("stage2_height", 0, INT_MAX)) job.options.push_back("stage2_height=" + std::to_string(*v));
  r.fwd_num("stage2_megapixels", job.options);
  if (const auto* v = r.field("stage2_seed")) {
    if (v->is_number_unsigned()) job.options.push_back("stage2_seed=" + std::to_string(v->get<std::uint64_t>()));
    else if (v->is_number_integer() && v->get<std::int64_t>() == -1)
      job.options.push_back("stage2_seed=" + std::to_string(random_seed()));
    else if (v->is_number_integer() && v->get<std::int64_t>() >= 0)
      job.options.push_back("stage2_seed=" + std::to_string(static_cast<std::uint64_t>(v->get<std::int64_t>())));
    else throw std::runtime_error("'stage2_seed' must be >= 0 or -1 (random)");
  }
  r.fwd_str("stage2_shift", "\"video/audio\"", job.options);
  r.fwd_num("stage2_cfg", job.options);
  r.fwd_num("stage2_spark_warmup", job.options);
  r.fwd_num("stage2_cooldown_s", job.options);
  r.fwd_str("stage2_knots", "a comma-separated sigma list", job.options);
  r.fwd_toggle("steppe_upscale", job.options);
  r.fwd_toggle("steppe_spatial", job.options);
  r.fwd_toggle("steppe_temporal", job.options);
  r.fwd_str("steppe_model", "a path string", job.options);
  if (auto v = r.opt_int("steppe_steps", 0, INT_MAX)) job.options.push_back("steppe_steps=" + std::to_string(*v));
  r.fwd_num_or_str("steppe_hff", job.options);
  r.fwd_num("steppe_guidance", job.options);
  r.fwd_num_or_str("steppe_negative_hff", job.options);
  r.fwd_num_or_str("steppe_shift", job.options);
  r.fwd_num_or_str("steppe_noise_scale", job.options);
  if (const auto* v = r.field("steppe_seed")) {
    if (v->is_string()) job.options.push_back("steppe_seed=" + v->get<std::string>());
    else if (v->is_number_unsigned()) job.options.push_back("steppe_seed=" + std::to_string(v->get<std::uint64_t>()));
    else if (v->is_number_integer() && v->get<std::int64_t>() == -1) job.options.push_back("steppe_seed=auto");
    else if (v->is_number_integer() && v->get<std::int64_t>() >= 0) job.options.push_back("steppe_seed=" + std::to_string(v->get<std::int64_t>()));
    else throw std::runtime_error("'steppe_seed' must be >= 0, -1, or a string");
  }
  if (auto v = r.opt_int("steppe_temporal_window", 0, INT_MAX)) job.options.push_back("steppe_temporal_window=" + std::to_string(*v));
  if (auto v = r.opt_int("steppe_temporal_context", 1, INT_MAX)) job.options.push_back("steppe_temporal_context=" + std::to_string(*v));
  r.fwd_num("fps", job.options);
  if (const auto* v = r.field("seed")) {
    if (v->is_number_unsigned()) job.seed = v->get<std::uint64_t>();
    else if (v->is_number_integer() && v->get<std::int64_t>() == -1) job.seed = random_seed();
    else if (v->is_number_integer() && v->get<std::int64_t>() >= 0) job.seed = static_cast<std::uint64_t>(v->get<std::int64_t>());
    else throw std::runtime_error("'seed' must be >= 0 or -1 (random)");
  }
  detail::parse_media_fields(r, job);

  std::vector<std::string> extra;
  r.read_str_array("options", extra);
  for (std::string& opt : extra) {
    std::string key = ascii_lower(std::string_view(opt).substr(0, opt.find('=')));
    std::replace(key.begin(), key.end(), '-', '_');
    if (key == "reset" || key == "device") throw std::runtime_error("'options' cannot set '" + key + "' per request");
    job.options.push_back(std::move(opt));
  }
  return job;
}

int run_serve(const ServeConfig& cfg);

}
