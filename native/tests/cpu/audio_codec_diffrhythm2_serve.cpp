// The DiffRhythm 2 service contract without a GPU: /generate request parsing (fail-closed with no lyrics frontend),
// allow-root containment, the duration cap and block trim, the conditioning-file reader, the DiT / vocoder handoff,
// the -1 dBFS ceiling through the base64 WAV reply, and the resident -> yielded -> lazily reloaded lifecycle that
// /health and /yield expose, including a yield that waits for the song in flight.
#include "check.h"
#include "diffrhythm2_service.h"
#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace dr2 = h3::cli::dr2;
using nlohmann::json;

namespace {

void expect_reject(const json& body, const dr2::Limits& lim, const std::string& needle, const std::string& label) {
  const std::string err = check::error_of([&] { dr2::parse_request(body, lim); });
  check::require(!err.empty(), label + ": expected a rejection");
  check::require(err.find(needle) != std::string::npos, label + ": expected '" + needle + "' in '" + err + "'");
}

json base_body(const fs::path& out) {
  json style = json::array();
  for (int i = 0; i < 512; ++i) style.push_back(0.01 * i);
  return {{"token_ids", {500, 12, 34, 512}}, {"style_emb", style}, {"output_path", out.string()}, {"seed", 7}};
}

void check_parse(const fs::path& tmp) {
  dr2::Limits lim;
  const fs::path out = tmp / "song.wav";
  const dr2::Request r = dr2::parse_request(base_body(out), lim);
  check::require(r.token_ids.size() == 4 && r.token_ids[0] == 500 && r.style.size() == 512, "conditioning arrays");
  check::require(r.steps == 16 && r.cfg == 2.0 && r.seed == 7, "defaults: steps 16, cfg 2.0, the given seed");
  check::require(r.max_frames == 1050, "default duration 210 s -> 1050 latent frames");
  check::require(r.batched_cfg && r.fake_stereo && !r.base64 && r.peak_dbfs == -1.0, "default switches");
  check::require(r.out.filename() == "song.wav", "output path kept");

  json alias = base_body(out);
  alias["cfg_strength"] = 3.5;
  alias["duration"] = 30.5;
  alias["steps"] = 32;
  const dr2::Request a = dr2::parse_request(alias, lim);
  check::require(a.cfg == 3.5 && a.max_frames == 152 && a.steps == 32, "cfg_strength / duration aliases");

  json b64 = base_body(out);
  b64.erase("output_path");
  b64["response_format"] = "base64";
  b64["max_frames"] = 100;
  const dr2::Request b = dr2::parse_request(b64, lim);
  check::require(b.base64 && b.out.empty() && b.max_frames == 100, "base64 reply needs no output path");

  json random_seed = base_body(out);
  random_seed["seed"] = -1;
  dr2::parse_request(random_seed, lim);

  json lyrics_only = {{"lyrics", "[verse]\nhello"}, {"style_text", "pop"}, {"output_path", out.string()}};
  expect_reject(lyrics_only, lim, "OpenMuQ/MuQ-MuLan-large", "lyrics without text_encoder");
  json no_style = base_body(out);
  no_style.erase("style_emb");
  expect_reject(no_style, lim, "'style_emb' is required", "missing style");
  json bad_id = base_body(out);
  bad_id["token_ids"] = {1, 1001};
  expect_reject(bad_id, lim, "outside [0, 1000]", "token id past the table");
  json short_style = base_body(out);
  short_style["style_emb"] = {0.1, 0.2};
  expect_reject(short_style, lim, "array of 512 numbers", "style length");
  json one_step = base_body(out);
  one_step["steps"] = 1;
  expect_reject(one_step, lim, "'steps' must be in [2, 200]", "steps below 2");
  json both_len = base_body(out);
  both_len["duration_s"] = 30;
  both_len["max_frames"] = 150;
  expect_reject(both_len, lim, "not both", "duration and max_frames");
  json too_short = base_body(out);
  too_short["duration_s"] = 2.0;
  expect_reject(too_short, lim, "one vocoder chunk", "shorter than a vocoder chunk");
  json too_long = base_body(out);
  too_long["duration_s"] = 601;
  expect_reject(too_long, lim, "'duration_s' must be in", "past max duration");
  json no_out = base_body(out);
  no_out.erase("output_path");
  expect_reject(no_out, lim, "'output_path' (or 'out') is required", "no output");
  json bad_ext = base_body(out);
  bad_ext["output_path"] = (tmp / "song.txt").string();
  expect_reject(bad_ext, lim, "must end in .wav", "output extension");
  json traversal = base_body(out);
  traversal["output_path"] = (tmp / ".." / "song.wav").string();
  expect_reject(traversal, lim, "parent traversal", "output '..'");
  json mixed = base_body(out);
  mixed["cond_path"] = (tmp / "cond.safetensors").string();
  expect_reject(mixed, lim, "send one or the other", "cond_path with arrays");
  json cond_ext = {{"cond_path", (tmp / "cond.json").string()}, {"output_path", out.string()}};
  expect_reject(cond_ext, lim, "must end in .safetensors", "cond_path extension");
  json cond_ok = {{"cond_path", (tmp / "cond.safetensors").string()}, {"output_path", out.string()}};
  check::require(!dr2::parse_request(cond_ok, lim).cond_path.empty(), "cond_path accepted");
  expect_reject(json::array(), lim, "JSON object", "non-object body");

  dr2::Limits rooted;
  rooted.allowed_roots = {(tmp / "allowed").string()};
  fs::create_directories(tmp / "allowed");
  json outside = base_body(out);
  expect_reject(outside, rooted, "outside the allowed roots", "output outside the roots");
  json inside = base_body(tmp / "allowed" / "x.wav");
  dr2::parse_request(inside, rooted);
}

void expect_error(auto&& call, const std::string& needle, const std::string& label) {
  const std::string err = check::error_of(call);
  check::require(!err.empty(), label + ": expected an error");
  check::require(err.find(needle) != std::string::npos, label + ": expected '" + needle + "' in '" + err + "'");
}

json cond_body(const fs::path& cond, const fs::path& out) {
  return {{"cond_path", cond.string()}, {"output_path", out.string()}};
}

// Blocker 1: native component containment, no backslash-as-separator on POSIX, no dangling or escaping links.
void check_paths(const fs::path& tmp) {
  const fs::path root = tmp / "root", outside = tmp / "outside";
  fs::create_directories(root / "sub");
  fs::create_directories(outside);
  dr2::Limits lim;
  lim.allowed_roots = {root.string()};
  check::require(dr2::parse_request(base_body(root / "sub" / "a.wav"), lim).out.filename() == "a.wav",
                 "an output under the root is accepted");
  expect_reject(base_body(tmp / "root2" / "a.wav"), lim, "outside the allowed roots", "sibling sharing the prefix");
  expect_reject(base_body(tmp / "a.wav"), lim, "outside the allowed roots", "output in the root's parent");
#ifndef _WIN32
  // A POSIX name may hold a literal backslash: "root\evil.wav" is a sibling of root, not a child.
  expect_reject(base_body(tmp / "root\\evil.wav"), lim, "outside the allowed roots", "backslash sibling output");
  { std::ofstream(tmp / "root\\c.safetensors") << "x"; }
  expect_reject(cond_body(tmp / "root\\c.safetensors", root / "a.wav"), lim, "outside the allowed roots",
                "backslash sibling cond_path");
#endif
  std::error_code ec;
  fs::create_symlink(outside / "absent.wav", root / "dangling.wav", ec);
  if (ec) return;  // creating links needs a privilege on some Windows hosts
  expect_reject(base_body(root / "dangling.wav"), lim, "link, reparse point", "dangling output link to outside");
  fs::create_directory_symlink(outside, root / "dirlink");
  expect_reject(base_body(root / "dirlink" / "a.wav"), lim, "outside the allowed roots", "linked folder to outside");
  fs::create_directory_symlink(outside / "missing", root / "deadlink");
  expect_reject(base_body(root / "deadlink" / "a.wav"), lim, "link, reparse point", "dangling folder link");
  { std::ofstream(outside / "c.safetensors") << "x"; }
  fs::create_symlink(outside / "c.safetensors", root / "c.safetensors");
  expect_reject(cond_body(root / "c.safetensors", root / "a.wav"), lim, "outside the allowed roots",
                "cond_path link to outside");
  { std::ofstream(root / "sub" / "real.wav") << "x"; }
  fs::create_symlink(root / "sub" / "real.wav", root / "alias.wav");
  check::require(dr2::parse_request(base_body(root / "alias.wav"), lim).out.filename() == "real.wav",
                 "a link resolving inside the root is accepted as its target");
  // A link planted after parsing is caught by the re-check the backend runs before opening.
  const dr2::Request late = dr2::parse_request(base_body(root / "late" / "a.wav"), lim);
  fs::create_directory_symlink(outside, root / "late");
  expect_error([&] { dr2::detail::confine(late.out, "'output_path'", lim.allowed_roots); }, "outside the allowed roots",
               "link planted between parse and write");
}

// Blocker 2: the configured cap is validated, and the DiT's block round-up is trimmed before decoding.
void check_duration(const fs::path& tmp) {
  for (const double bad : {0.0, -1.0, 600.5, 1e300, std::numeric_limits<double>::infinity(),
                           std::numeric_limits<double>::quiet_NaN()})
    expect_error([&] { dr2::check_max_duration(bad); }, "max duration must be in", "max duration " +
                 std::to_string(bad));
  dr2::check_max_duration(600.0);
  dr2::Limits huge;
  huge.max_duration_s = 1e300;
  expect_reject(base_body(tmp / "x.wav"), huge, "max duration must be in", "a 1e300 s cap never reaches int()");

  dr2::Limits lim;
  lim.max_duration_s = 4.2;
  const dr2::Request r = dr2::parse_request(base_body(tmp / "x.wav"), lim);
  check::require(r.max_frames == 21, "a 4.2 s cap accepts 21 latent frames");
  constexpr int mel = 64;
  std::vector<float> latent(static_cast<std::size_t>(30 * mel));  // three 10-frame blocks, as the DiT samples
  for (std::size_t i = 0; i < latent.size(); ++i) latent[i] = float(i);
  const int frames = dr2::fit_latent(latent, mel, r.max_frames);
  check::require(frames == 21 && latent.size() == static_cast<std::size_t>(21 * mel), "trimmed to 21 frames");
  check::require(latent[static_cast<std::size_t>(20 * mel)] == float(20 * mel) && latent.back() == float(21 * mel - 1),
                 "trim keeps the frame-major prefix");
  std::vector<float> early(static_cast<std::size_t>(10 * mel));
  check::require(dr2::fit_latent(early, mel, 21) == 10 && early.size() == static_cast<std::size_t>(10 * mel),
                 "an early end is left as is");
  std::vector<float> ragged(static_cast<std::size_t>(mel + 1));
  expect_error([&] { dr2::fit_latent(ragged, mel, 21); }, "whole number of frames", "ragged latent");
}

// Blocker 3: raw lyrics / style fields are refused when mixed with valid arrays or a cond_path (and fail closed alone
// when no text_encoder is configured).
void check_raw_fields(const fs::path& tmp) {
  dr2::Limits lim;
  const fs::path out = tmp / "song.wav";
  for (const char* key : {"lyrics", "lyric", "style", "caption", "description", "style_text", "style_prompt", "prompt"}) {
    json with_arrays = base_body(out);
    with_arrays[key] = "x";
    expect_reject(with_arrays, lim, "cannot be combined", std::string("arrays + ") + key);
    json with_cond = cond_body(tmp / "cond.safetensors", out);
    with_cond[key] = "x";
    expect_reject(with_cond, lim, "cannot be combined", std::string("cond_path + ") + key);
  }
  for (const char* key : {"style_audio", "style_audio_path"}) {
    json with_arrays = base_body(out);
    with_arrays[key] = "x";
    expect_reject(with_arrays, lim, "audio style reference", std::string("arrays + ") + key);
    json with_cond = cond_body(tmp / "cond.safetensors", out);
    with_cond[key] = "x";
    expect_reject(with_cond, lim, "audio style reference", std::string("cond_path + ") + key);
  }
}

// Blocker 4: -1.0 dBFS is the highest ceiling a caller may ask for.
void check_peak_ceiling(const fs::path& tmp) {
  dr2::Limits lim;
  for (const double ok : {-1.0, -6.0, -24.0}) {
    json body = base_body(tmp / "x.wav");
    body["peak_dbfs"] = ok;
    check::require(dr2::parse_request(body, lim).peak_dbfs == ok, "peak_dbfs " + std::to_string(ok) + " accepted");
  }
  for (const double bad : {-0.99, -0.5, 0.0}) {
    json body = base_body(tmp / "x.wav");
    body["peak_dbfs"] = bad;
    expect_reject(body, lim, "'peak_dbfs' must be in", "peak_dbfs " + std::to_string(bad) + " above the ceiling");
  }
}

struct Entry {
  std::string name, dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

template <class T>
std::vector<std::uint8_t> raw(const std::vector<T>& v) {
  std::vector<std::uint8_t> out(v.size() * sizeof(T));
  if (!out.empty()) std::memcpy(out.data(), v.data(), out.size());
  return out;
}

// A safetensors file whose data section starts with `pad` filler bytes, so tensor offsets can be odd.
void write_st(const fs::path& path, const std::vector<Entry>& entries, std::size_t pad) {
  json header = json::object();
  std::vector<std::uint8_t> data(pad, 0);
  for (const Entry& e : entries) {
    header[e.name] = {{"dtype", e.dtype}, {"shape", e.shape}, {"data_offsets", {data.size(), data.size() + e.bytes.size()}}};
    data.insert(data.end(), e.bytes.begin(), e.bytes.end());
  }
  const std::string text = header.dump();
  const std::uint64_t n = text.size();
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(text.data(), static_cast<std::streamsize>(text.size()));
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

// Blocker 5: conditioning file cap, dtype / count before allocation, alignment-free reads; inline FP32 range.
void check_cond(const fs::path& tmp) {
  dr2::Limits lim;
  lim.max_tokens = 8;
  std::vector<std::int32_t> ids;
  std::vector<float> style;
  const auto read = [&](const fs::path& p) { dr2::read_cond(p, lim, ids, style); };
  const std::vector<std::int32_t> text = {500, 12, 34, 512};
  const Entry text_i32{"text_ids", "I32", {4}, raw(text)};
  std::vector<float> f32(512);
  for (std::size_t i = 0; i < f32.size(); ++i) f32[i] = 0.001f * float(i);

  write_st(tmp / "f32.safetensors", {text_i32, {"style", "F32", {1, 512}, raw(f32)}}, 1);
  read(tmp / "f32.safetensors");
  check::require(ids == text && style == f32, "F32 conditioning at an odd data offset");

  std::vector<std::uint16_t> h(512, 0x3C00);
  h[1] = 0xC000;
  h[2] = 0x3800;
  h[3] = 0x0001;
  write_st(tmp / "f16.safetensors",
           {{"text_ids", "I64", {4}, raw(std::vector<std::int64_t>{500, 12, 34, 512})}, {"style", "F16", {512}, raw(h)}},
           1);
  read(tmp / "f16.safetensors");
  check::require(ids == text && style[0] == 1.0f && style[1] == -2.0f && style[2] == 0.5f &&
                     style[3] == std::ldexp(1.0f, -24),
                 "I64 ids and F16 style (normal and subnormal) at odd offsets");
  std::vector<std::uint16_t> bf(512, 0x3F80);
  bf[1] = 0xC000;
  bf[2] = 0x3F00;
  write_st(tmp / "bf16.safetensors", {text_i32, {"style", "BF16", {512}, raw(bf)}}, 3);
  read(tmp / "bf16.safetensors");
  check::require(style[0] == 1.0f && style[1] == -2.0f && style[2] == 0.5f, "BF16 style at an odd offset");

  const auto rejects = [&](const char* file, const std::vector<Entry>& entries, const std::string& needle) {
    write_st(tmp / file, entries, 0);
    expect_error([&] { read(tmp / file); }, needle, file);
  };
  rejects("i32_style.safetensors", {text_i32, {"style", "I32", {512}, raw(std::vector<std::int32_t>(512))}},
          "must be F32/F16/BF16");
  rejects("long_style.safetensors", {text_i32, {"style", "F32", {513}, raw(std::vector<float>(513))}},
          "holds more than 512 elements");
  rejects("short_style.safetensors", {text_i32, {"style", "F32", {511}, raw(std::vector<float>(511))}},
          "must hold 512 floats");
  rejects("huge_style.safetensors", {text_i32, {"style", "F32", {std::int64_t(1) << 40}, raw(f32)}},
          "holds more than 512 elements");  // the claimed size is refused before any allocation
  rejects("long_text.safetensors", {{"text_ids", "I32", {9}, raw(std::vector<std::int32_t>(9))},
                                    {"style", "F32", {512}, raw(f32)}},
          "holds more than 8 elements");
  rejects("huge_text.safetensors", {{"text_ids", "I32", {std::int64_t(1) << 62}, raw(text)},
                                    {"style", "F32", {512}, raw(f32)}},
          "holds more than 8 elements");
  rejects("f64_text.safetensors", {{"text_ids", "F64", {4}, raw(std::vector<double>(4))},
                                   {"style", "F32", {512}, raw(f32)}},
          "must be I32/I64");
  rejects("short_bytes.safetensors", {text_i32, {"style", "F32", {512}, raw(std::vector<float>(511))}},
          "data_offsets do not match");
  rejects("negative_dim.safetensors", {text_i32, {"style", "F32", {-1}, raw(f32)}}, "negative or non-integer");
  rejects("no_style.safetensors", {text_i32}, "must hold 'text_ids' and 'style'");
  std::vector<float> nan_style = f32;
  nan_style[7] = std::numeric_limits<float>::quiet_NaN();
  rejects("nan_style.safetensors", {text_i32, {"style", "F32", {512}, raw(nan_style)}}, "non-finite");

  const fs::path big = tmp / "big.safetensors";
  { std::ofstream(big, std::ios::binary) << "x"; }
  fs::resize_file(big, dr2::k_max_cond_bytes + 1);
  expect_error([&] { read(big); }, "larger than the 64 MiB", "conditioning file over 64 MiB");
  fs::remove(big);
  fs::create_directories(tmp / "folder.safetensors");
  expect_error([&] { read(tmp / "folder.safetensors"); }, "not a regular file", "folder as cond_path");
  {
    std::ofstream f(tmp / "long_header.safetensors", std::ios::binary);
    const std::uint64_t n = std::uint64_t(1) << 21;
    f.write(reinterpret_cast<const char*>(&n), 8);
    f << "{}";
  }
  expect_error([&] { read(tmp / "long_header.safetensors"); }, "header past the file", "header length past the file");

  // Inline style values are range-checked before narrowing double -> float.
  json past_fp32 = base_body(tmp / "x.wav");
  past_fp32["style_emb"][3] = 1e39;
  expect_reject(past_fp32, dr2::Limits{}, "finite FP32", "style value past FLT_MAX");
  past_fp32["style_emb"][3] = -1e300;
  expect_reject(past_fp32, dr2::Limits{}, "finite FP32", "style value past -FLT_MAX");
  json near_max = base_body(tmp / "x.wav");
  near_max["style_emb"][3] = 3.0e38;
  check::require(std::isfinite(dr2::parse_request(near_max, dr2::Limits{}).style[3]), "3e38 is a finite FP32");
}

// Blocker 6: a DiT / vocoder width mismatch fails at startup, and the decode handoff is size-checked.
void check_channels() {
  dr2::check_channels(64, 64);
  expect_error([] { dr2::check_channels(64, 128); }, "does not match", "mel_dim 64 vs in_channels 128");
  expect_error([] { dr2::check_channels(0, 0); }, "does not match", "zero width");
  const std::vector<float> latent(static_cast<std::size_t>(20 * 64));
  dr2::check_handoff(latent, 20, 64);
  expect_error([&] { dr2::check_handoff(latent, 20, 128); }, "not 20 frames x 128", "vocoder wider than the latent");
  expect_error([&] { dr2::check_handoff(latent, 21, 64); }, "not 21 frames x 64", "more frames than the latent");
}

void check_reply(const fs::path& tmp) {
  check::require(dr2::base64({}).empty(), "base64 of nothing");
  const auto b64 = [](const std::string& s) { return dr2::base64(std::vector<std::uint8_t>(s.begin(), s.end())); };
  check::require(b64("f") == "Zg==" && b64("fo") == "Zm8=" && b64("foo") == "Zm9v" && b64("foobar") == "Zm9vYmFy",
                 "RFC 4648 base64 vectors");

  constexpr int sr = 48000, frames = 4800;
  std::vector<float> hot(std::size_t(frames) * 2);
  for (int t = 0; t < frames; ++t) {
    const float s = 1.4f * std::sin(2.0f * std::numbers::pi_v<float> * 220.0f * float(t) / float(sr));
    hot[std::size_t(t) * 2] = s;
    hot[std::size_t(t) * 2 + 1] = 0.8f * s;
  }
  const h3::cli::PeakStats st = h3::cli::limit_peak(hot, dr2::k_default_peak_dbfs);
  check::require(st.limited && st.peak_out_dbfs <= -1.0, "a +2.9 dBFS song is pulled under -1 dBFS");

  const std::vector<std::uint8_t> wav = dr2::wav_bytes(hot, 2, sr, false);
  check::require(wav.size() == 44 + hot.size() * 2, "16-bit WAV size");
  const fs::path path = tmp / "reply.wav";
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(wav.data()), std::streamsize(wav.size()));
  }
  const h3::audio_codec::AudioBuffer back = h3::audio_codec::read_audio(path);
  check::require(back.channels == 2 && back.sample_rate == sr && back.frames == frames, "WAV header round trip");
  float peak = 0.0f;
  for (const float s : back.planar) peak = std::max(peak, std::fabs(s));
  const double pcm16_dbfs = 20.0 * std::log10(double(std::lround(double(peak) * 32768.0)) / 32768.0);
  check::require(pcm16_dbfs <= -1.0, "the 16-bit reply peak stays at or under -1.0 dBFS");
  check::require(std::fabs(back.planar[std::size_t(frames) + 100] - hot[200 + 1]) < 1.0f / 16000.0f,
                 "right channel sample survives the interleave");
  const std::vector<std::uint8_t> f32 = dr2::wav_bytes(hot, 2, sr, true);
  check::require(f32.size() == 44 + hot.size() * 4 && f32[20] == 3, "float WAV is format 3");
}

class FakeBackend final : public dr2::Backend {
 public:
  std::atomic<int> loads{0}, releases{0}, renders{0};
  std::atomic<bool> fail_load{false}, fail_render{false}, hold{false}, entered{false};
  dr2::Service* service = nullptr;
  std::atomic<bool> saw_busy{false};

  void load() override {
    if (fail_load) throw std::runtime_error("weights missing");
    ++loads;
  }
  void release() override { ++releases; }
  dr2::Clip render(const dr2::Request&) override {
    saw_busy = service && service->phase() == dr2::Phase::busy && service->health()["busy"].get<bool>();
    entered = true;
    while (hold) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (fail_render) throw std::runtime_error("sampler blew up");
    ++renders;
    dr2::Clip clip;
    clip.interleaved.assign(96000, 0.25f);
    return clip;
  }
};

void check_lifecycle() {
  FakeBackend be;
  dr2::Service svc(be);
  be.service = &svc;
  dr2::Request req;
  json h = svc.health();
  check::require(h["state"] == "unloaded" && !h["resident"].get<bool>() && h["renders"] == 0, "starts unloaded");

  svc.load();
  check::require(svc.phase() == dr2::Phase::ready && be.loads == 1, "load -> ready");
  check::require(svc.load() == 0.0 && be.loads == 1, "a second load is a no-op");
  dr2::Service::Result r = svc.render(req);
  check::require(r.load_ms == 0.0 && be.renders == 1 && be.saw_busy, "hot render, busy while it runs");
  check::require(svc.phase() == dr2::Phase::ready && svc.health()["renders"] == 1, "ready after the render");

  check::require(svc.yield("peer :18650") && be.releases == 1, "yield frees a resident model");
  h = svc.health();
  check::require(h["state"] == "unloaded" && h["yields"] == 1 && h["last_yield_reason"] == "peer :18650",
                 "health after yield");
  check::require(!svc.yield("again") && be.releases == 2, "yield when unloaded still succeeds");

  svc.render(req);
  check::require(be.loads == 2 && be.renders == 2 && svc.phase() == dr2::Phase::ready,
                 "lazy reload on the next render");

  be.fail_render = true;
  check::require(!check::error_of([&] { svc.render(req); }).empty(), "render failure propagates");
  h = svc.health();
  check::require(svc.phase() == dr2::Phase::ready && h["failures"] == 1 && h["last_error"] == "sampler blew up",
                 "a failed render leaves the model resident and notes the error");
  be.fail_render = false;

  svc.yield("lease");
  be.fail_load = true;
  check::require(!check::error_of([&] { svc.render(req); }).empty(), "load failure propagates");
  check::require(svc.phase() == dr2::Phase::unloaded && svc.health()["last_error"] == "weights missing",
                 "a failed load leaves the service unloaded");
  be.fail_load = false;

  // A yield that arrives mid-song waits for it, then frees the GPU.
  be.hold = true;
  be.entered = false;
  auto song = std::async(std::launch::async, [&] { return svc.render(req); });
  while (!be.entered) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  check::require(svc.health()["busy"].get<bool>(), "health answers during a song");
  auto yielded = std::async(std::launch::async, [&] { return svc.yield("peer :18690"); });
  check::require(yielded.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout,
                 "yield waits for the song in flight");
  be.hold = false;
  song.get();
  check::require(yielded.get() && svc.phase() == dr2::Phase::unloaded, "the waiting yield frees after the song");
}

}  // namespace

int main() {
  return check::run("audio_codec_diffrhythm2_serve", [] {
    const fs::path tmp = fs::temp_directory_path() / "tela_diffrhythm2_serve_test";
    fs::remove_all(tmp);  // a stale run's links would make the link cases skip
    fs::create_directories(tmp);
    check_parse(tmp);
    check_paths(tmp);
    check_duration(tmp);
    check_raw_fields(tmp);
    check_peak_ceiling(tmp);
    check_cond(tmp);
    check_channels();
    check_reply(tmp);
    check_lifecycle();
    fs::remove_all(tmp);
  });
}
