// The :18690 SoulX-Singer service contract without a GPU: /convert request parsing and validation, the allow-root path
// policy (symlinks, dangling outputs, inputs as outputs, write-time re-checks), the bounded audio reader (file size,
// container magic, format and decoded-byte budgets, the ffmpeg demuxer / protocol argv, the resampler budget, the
// decode gate), the 300 s target cap, base64 / 16-bit WAV bytes, the hard -1 dBFS output ceiling, the /health + /yield
// residency state machine and peer port lists.
#include "check.h"
#include "core/os.h"
#include "h3/soulxsinger_svc.h"
#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"
#include "soulxsinger_http.h"
#include "soulxsinger_serve.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace soulx = h3::cli::soulx;
using nlohmann::json;
using check::require;

bool throws(auto&& call) { return !check::error_of(call).empty(); }

// The HTTP status serve.cpp sends for what call throws (200 when it returns).
int status_of(auto&& call) {
  try {
    call();
  } catch (const std::exception& e) {
    return soulx::error_status(e);
  }
  return 200;
}

bool throws_containing(auto&& call, const std::string& needle) {
  return check::error_of(call).find(needle) != std::string::npos;
}

// A PCM16 RIFF/WAVE file with any channel count and rate (data of frames silent frames).
std::string wav_header_file(int channels, int rate, int frames) {
  const std::uint32_t data = std::uint32_t(frames) * std::uint32_t(channels) * 2u;
  std::string out;
  auto u32 = [&](std::uint32_t v) {
    for (int i = 0; i < 4; ++i) out += char((v >> (8 * i)) & 0xFFu);
  };
  auto u16 = [&](std::uint32_t v) {
    out += char(v & 0xFFu);
    out += char((v >> 8) & 0xFFu);
  };
  out += "RIFF";
  u32(36 + data);
  out += "WAVEfmt ";
  u32(16);
  u16(1);
  u16(std::uint32_t(channels));
  u32(std::uint32_t(rate));
  u32(std::uint32_t(rate) * std::uint32_t(channels) * 2u);
  u16(std::uint32_t(channels) * 2u);
  u16(16);
  out += "data";
  u32(data);
  out.append(static_cast<std::size_t>(data), '\0');
  return out;
}

void put(const fs::path& path, const std::string& bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out.write(bytes.data(), std::streamsize(bytes.size()));
  require(bool(out), "cannot write " + path.string());
}

std::string slurp(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// A fresh scratch tree under the temp dir, removed on exit.
struct Scratch {
  fs::path dir;
  Scratch() {
    std::random_device rd;
    dir = fs::temp_directory_path() / ("tela_svc_test_" + std::to_string(rd()) + std::to_string(rd()));
    fs::create_directories(dir);
    dir = fs::canonical(dir);
  }
  ~Scratch() {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;
};

// A symlink, or false where the OS refuses (Windows without the privilege): those checks are then skipped.
bool try_symlink(const fs::path& target, const fs::path& link, bool dir = false) {
  std::error_code ec;
  if (dir) fs::create_directory_symlink(target, link, ec);
  else fs::create_symlink(target, link, ec);
  if (ec)
    std::printf("  (symlink %s not created: %s; its checks skipped)\n", link.string().c_str(), ec.message().c_str());
  return !ec;
}

std::vector<float> sine(int frames, float amplitude) {
  std::vector<float> s(static_cast<std::size_t>(frames));
  for (int t = 0; t < frames; ++t)
    s[static_cast<std::size_t>(t)] =
        amplitude * std::sin(2.0f * std::numbers::pi_v<float> * 220.0f * float(t) / float(soulx::k_sample_rate));
  return s;
}

// The int16 sample peak of a mono 16-bit WAV written by wav_pcm16.
int pcm16_peak(const std::string& wav) {
  require(wav.size() >= 44 && wav.compare(0, 4, "RIFF") == 0 && wav.compare(8, 4, "WAVE") == 0, "RIFF/WAVE header");
  int peak = 0;
  for (std::size_t i = 44; i + 1 < wav.size(); i += 2) {
    const auto v = std::int16_t(std::uint16_t(std::uint8_t(wav[i])) | (std::uint16_t(std::uint8_t(wav[i + 1])) << 8));
    peak = std::max(peak, std::abs(int(v)));
  }
  return peak;
}

void base64_and_wav() {
  for (const std::string s : {"", "f", "fo", "foo", "foob", "fooba", "foobar"})
    require(soulx::base64_decode(soulx::base64_encode(s)) == s, "base64 round trip of '" + s + "'");
  require(soulx::base64_encode("foobar") == "Zm9vYmFy" && soulx::base64_encode("fo") == "Zm8=", "RFC 4648 vectors");
  require(soulx::base64_decode("Zm9v\nYmE=") == "fooba", "whitespace skipped, padding accepted");
  require(throws([] { soulx::base64_decode("Zm9v!"); }), "a non-alphabet character throws");
  require(throws([] { soulx::base64_decode("Z"); }), "a truncated quantum throws");

  const std::string wav = soulx::wav_pcm16(std::vector<float>{0.0f, 0.5f, -1.5f}, soulx::k_sample_rate);
  require(wav.size() == 44 + 6, "44-byte header + 2 bytes per sample");
  require(soulx::sniff_audio_ext(wav) == ".wav", "wav sniffed");
  require(soulx::sniff_audio_ext("fLaC....") == ".flac" && soulx::sniff_audio_ext("ID3....") == ".mp3" &&
              soulx::sniff_audio_ext("hello") == "",
          "container sniffing");
  require(pcm16_peak(wav) == 32767, "out-of-range samples clamp to full scale");
}

void limiter() {
  std::vector<float> hot = sine(soulx::k_sample_rate / 2, 1.5f);
  const h3::cli::PeakStats st = h3::cli::limit_peak(hot);
  require(st.limited && st.peak_in_dbfs > 3.0, "a +3.5 dBFS vocal must be limited");
  require(st.peak_out_dbfs <= -1.0 && st.peak_out_dbfs > -1.05, "peak lands just under -1 dBFS");
  float peak = 0.0f;
  for (const float s : hot) peak = std::max(peak, std::fabs(s));
  require(peak <= 0.89125f, "linear peak at or under 0.89125");
  const int q = pcm16_peak(soulx::wav_pcm16(hot, soulx::k_sample_rate));
  require(20.0 * std::log10(double(q) / 32768.0) <= -1.0, "the 16-bit WAV peak stays at or under -1.0 dBFS");

  std::vector<float> quiet = sine(2400, 0.25f);
  const std::vector<float> before = quiet;
  const h3::cli::PeakStats qs = h3::cli::limit_peak(quiet);
  require(!qs.limited && quiet == before && qs.gain_db == 0.0, "a -12 dBFS vocal passes untouched");
  std::vector<float> custom = sine(2400, 1.0f);
  require(h3::cli::limit_peak(custom, -3.0).peak_out_dbfs <= -3.0, "a per-request ceiling is honoured");
}

void requests() {
  const std::string wav_b64 = soulx::base64_encode(soulx::wav_pcm16(sine(4800, 0.3f), soulx::k_sample_rate));
  const json base = {{"prompt_wav_base64", wav_b64}, {"target_wav_base64", wav_b64}};

  const soulx::Job d = soulx::parse_job(base, {});
  require(d.prompt_path.empty() && d.target_path.empty() && soulx::sniff_audio_ext(d.prompt_bytes) == ".wav" &&
              soulx::sniff_audio_ext(d.target_bytes) == ".wav",
          "base64 inputs decoded without any allow-root");
  require(d.pitch_shift == 0 && d.auto_shift && d.steps == 32 && d.cfg == 3.0f && d.seed == 0, "defaults");
  require(d.output_path.empty() && d.return_base64, "no output_path: the WAV comes back as base64");
  require(d.ceiling_dbfs == -1.0 && soulx::uses_auto_shift(d), "-1 dBFS ceiling, auto shift on");

  json full = base;
  full.update({{"pitch_shift", -3}, {"auto_shift", false}, {"steps", 16}, {"cfg", 2.5}, {"seed", 7}});
  const soulx::Job f = soulx::parse_job(full, {});
  require(f.pitch_shift == -3 && !f.auto_shift && f.steps == 16 && f.cfg == 2.5f && f.seed == 7, "explicit fields");
  require(!soulx::uses_auto_shift(f), "explicit shift, auto off");
  full["auto_shift"] = true;
  require(!soulx::uses_auto_shift(soulx::parse_job(full, {})), "a nonzero pitch_shift wins over auto_shift");

  auto bad = [&](json j, const char* why, std::vector<std::string> roots = {}) {
    require(throws([&] { soulx::parse_job(j, roots); }), std::string("must reject: ") + why);
  };
  auto with = [&](const char* key, json v) {
    json j = base;
    j[key] = std::move(v);
    return j;
  };
  bad(json::array(), "a non-object body");
  bad({{"target_wav_base64", wav_b64}}, "a missing prompt");
  bad(with("prompt_wav_path", "/abs/p.wav"), "both a prompt path and base64");
  bad(with("prompt_wav_path", 12), "a non-string path");
  bad({{"prompt_wav_base64", soulx::base64_encode("not audio")}, {"target_wav_base64", wav_b64}}, "non-audio base64");
  bad({{"prompt_wav_base64", soulx::base64_encode("#EXTM3U\nhttp://x/a.mp3\n")}, {"target_wav_base64", wav_b64}},
      "an m3u playlist as base64");
  bad(with("pitch_shift", 37), "pitch_shift > 36");
  bad(with("pitch_shift", 1.5), "a fractional pitch_shift");
  bad(with("steps", 0), "steps 0");
  bad(with("steps", 201), "steps > 200");
  bad(with("cfg", -0.5), "a negative cfg");
  bad(with("auto_shift", "yes"), "a non-boolean auto_shift");
  bad(with("seed", -2), "seed -2");
  require(soulx::parse_job(with("seed", -1), {}).steps == 32, "seed -1 draws a random seed");

  // Blocker 5: the -1 dBFS ceiling is hard; callers may only ask for a lower one.
  bad(with("peak_dbfs", 1.0), "a ceiling above 0 dBFS");
  bad(with("peak_dbfs", 0.0), "a 0 dBFS ceiling");
  bad(with("peak_dbfs", -0.5), "a -0.5 dBFS ceiling");
  bad(with("peak_dbfs", -0.99), "a ceiling just above -1 dBFS");
  bad(with("peak_dbfs", -25.0), "a ceiling below the limiter's -24 dBFS floor");
  require(soulx::parse_job(with("peak_dbfs", -3.0), {}).ceiling_dbfs == -3.0, "a -3 dBFS ceiling is accepted");
  require(soulx::parse_job(with("peak_dbfs", -1.0), {}).ceiling_dbfs == -1.0, "exactly -1 dBFS is accepted");
  require(soulx::parse_job(with("peak_dbfs", -24.0), {}).ceiling_dbfs == -24.0, "the -24 dBFS floor is accepted");
  std::vector<float> loud = sine(2400, 1.0f);
  const double ceiling = soulx::parse_job(with("peak_dbfs", -3.0), {}).ceiling_dbfs;
  require(h3::cli::limit_peak(loud, ceiling).peak_out_dbfs <= -3.0, "the accepted -3 dBFS ceiling is applied");
}

// Blocker 1: path-based requests need a root; inputs and outputs are confined by resolved file identity.
void allow_roots() {
  const Scratch s;
  const fs::path root = s.dir / "root", outside = s.dir / "outside";
  const std::string wav = soulx::wav_pcm16(sine(4800, 0.3f), soulx::k_sample_rate);
  put(root / "in" / "prompt.wav", wav);
  put(root / "in" / "target.flac", wav);  // the container comes from the bytes, not the name
  put(outside / "secret.wav", wav);
  const std::vector<std::string> roots = {root.string()};
  const std::string prompt = (root / "in" / "prompt.wav").string(), target = (root / "in" / "target.flac").string();
  const json paths = {{"prompt_wav_path", prompt}, {"target_wav_path", target}};
  auto rejects = [&](const json& j, const std::vector<std::string>& r, const std::string& needle, const char* why) {
    require(throws_containing([&] { soulx::parse_job(j, r); }, needle), std::string("must reject: ") + why);
    require(status_of([&] { soulx::parse_job(j, r); }) == 400, std::string("HTTP 400 for: ") + why);
  };
  auto with = [&](const char* key, const std::string& v) {
    json j = paths;
    j[key] = v;
    return j;
  };

  // No roots: every path form is refused, base64 in and out still works.
  rejects(paths, {}, "allow-root", "an input path without a configured root");
  const std::string b64 = soulx::base64_encode(wav);
  rejects({{"prompt_wav_base64", b64}, {"target_wav_base64", b64}, {"output_path", (root / "o.wav").string()}}, {},
          "allow-root", "an output path without a configured root");
  require(soulx::parse_job({{"prompt_wav_base64", b64}, {"target_wav_base64", b64}}, {}).return_base64,
          "base64 in / base64 out needs no root");

  // Inside a root: resolved to the real file.
  const soulx::Job ok = soulx::parse_job(paths, roots);
  require(ok.prompt_path == fs::canonical(prompt) && ok.target_path == fs::canonical(target), "inputs resolved");

  rejects(with("prompt_wav_path", (outside / "secret.wav").string()), roots, "outside the allowed roots",
          "an input outside the root");
  rejects(with("prompt_wav_path", (root / "in" / "missing.wav").string()), roots, "not a readable file",
          "a missing input");
  rejects(with("prompt_wav_path", (root / "in").string()), roots, "not a readable file", "a directory input");
  rejects(with("prompt_wav_path", "in/prompt.wav"), roots, "absolute", "a relative input");
  rejects(with("prompt_wav_path", "//server/share/p.wav"), roots, "UNC", "a UNC input");
  rejects(with("prompt_wav_path", (root / "in" / ".." / ".." / "outside" / "secret.wav").string()), roots, "..",
          "an input with '..'");
  // A sibling whose name merely extends the root's ("root2") is not inside it.
  put(s.dir / "root2" / "p.wav", wav);
  rejects(with("prompt_wav_path", (s.dir / "root2" / "p.wav").string()), roots, "outside the allowed roots",
          "a sibling directory sharing the root's prefix");

  if (try_symlink(outside / "secret.wav", root / "in" / "link.wav"))
    rejects(with("prompt_wav_path", (root / "in" / "link.wav").string()), roots, "outside the allowed roots",
            "an input symlink resolving outside the root");
  if (try_symlink(outside, root / "escape", true)) {
    rejects(with("target_wav_path", (root / "escape" / "secret.wav").string()), roots, "outside the allowed roots",
            "an input through a directory symlink leaving the root");
    rejects(with("output_path", (root / "escape" / "o.wav").string()), roots, "outside the allowed roots",
            "an output through a directory symlink leaving the root");
    rejects(with("output_path", (root / "escape" / "new" / "deeper" / "o.wav").string()), roots,
            "outside the allowed roots", "a to-be-created output under a symlink leaving the root");
  }
  if (try_symlink(outside / "created.wav", root / "dangling.wav"))
    rejects(with("output_path", (root / "dangling.wav").string()), roots, "not a regular file",
            "a dangling output symlink");
  if (try_symlink(root / "in" / "prompt.wav", root / "inside_link.wav"))
    rejects(with("output_path", (root / "inside_link.wav").string()), roots, "not a regular file",
            "an output symlink, even to a file inside the root");

  // Outputs.
  const soulx::Job o = soulx::parse_job(with("output_path", (root / "song" / "new" / "out.wav").string()), roots);
  require(o.output_path == fs::canonical(root) / "song" / "new" / "out.wav" && !o.return_base64,
          "an output in a not-yet-existing directory under the root");
  rejects(with("output_path", (outside / "o.wav").string()), roots, "outside the allowed roots", "an output outside");
  rejects(with("output_path", (root / "song.mp3").string()), roots, ".wav", "a non-.wav output");
  rejects(with("output_path", "\\\\server\\share\\o.wav"), roots, "UNC", "a UNC output");
  rejects(with("output_path", (root / "in").string() + "/"), roots, ".wav", "a directory output");
  rejects(with("output_path", prompt), roots, "same file as an input", "output_path == prompt_wav_path");
  {
    std::error_code ec;
    fs::create_hard_link(root / "in" / "prompt.wav", root / "in" / "hard.wav", ec);
    if (!ec)
      rejects(with("output_path", (root / "in" / "hard.wav").string()), roots, "same file as an input",
              "an output hard-linked to an input");
  }

  // write_output: re-checked at write time, written through a sibling temp + rename.
  const fs::path written = soulx::write_output(o.output_path, "RIFFdata", roots, {ok.prompt_path, ok.target_path});
  require(slurp(written) == "RIFFdata" && written == o.output_path, "write_output writes the checked path");
  put(root / "song" / "keep.wav", "old");
  soulx::write_output(fs::canonical(root) / "song" / "keep.wav", "new", roots, {});
  require(slurp(root / "song" / "keep.wav") == "new", "an existing regular output is replaced");
  require(throws_containing([&] { soulx::write_output(ok.prompt_path, "x", roots, {ok.prompt_path}); },
                            "same file as an input"),
          "write_output refuses to replace an input");
  require(throws_containing([&] { soulx::write_output(o.output_path, "x", {}, {}); }, "allow-root"),
          "write_output needs a root");
  const soulx::Job later = soulx::parse_job(with("output_path", (root / "swap" / "out.wav").string()), roots);
  fs::create_directories(root / "swap");
  if (try_symlink(outside / "planted.wav", root / "swap" / "out.wav")) {
    require(throws_containing([&] { soulx::write_output(later.output_path, "x", roots, {}); }, "not a regular file"),
            "a symlink planted at the output after parse is refused");
    require(!fs::exists(outside / "planted.wav"), "nothing written through the planted symlink");
    fs::remove(root / "swap" / "out.wav");
  }
  fs::remove_all(root / "swap");
  if (try_symlink(outside, root / "swap", true)) {
    require(throws_containing([&] { soulx::write_output(later.output_path, "x", roots, {}); },
                              "outside the allowed roots"),
            "an output directory swapped for an escaping symlink after parse is refused");
    require(!fs::exists(outside / "out.wav"), "nothing written outside the root");
  }
  for (const auto& e : fs::directory_iterator(fs::canonical(root) / "song"))
    require(e.path().filename().string().rfind(".tela_svc_", 0) != 0, "no temp file left behind");
}

// Blocker 2: only self-contained containers reach ffmpeg, with a forced demuxer and the file protocol only.
void ffmpeg_policy() {
  require(h3::audio_codec::sniff_container("fLaC\0\0\0\x22") == "flac" &&
              h3::audio_codec::sniff_container("OggS\0\x02") == "ogg" &&
              h3::audio_codec::sniff_container("ID3\x04\0") == "mp3" &&
              h3::audio_codec::sniff_container("\xFF\xFB\x90\x64") == "mp3",
          "the four containers sniffed");
  for (const char* other :
       {"#EXTM3U\n#EXTINF:1,x\nfile:///etc/passwd\n", "ffconcat version 1.0\nfile /etc/passwd\n",
        "[playlist]\nFile1=http://x\n", "<?xml version=\"1.0\"?><smil>", "hls,http://x", "RIFF0000AVI "})
    require(h3::audio_codec::sniff_container(other).empty(), std::string("refused container: ") + other);

  const fs::path file = fs::temp_directory_path() / "a.flac";
  for (const auto& argv : {h3::audio_codec::ffprobe_argv(file, "flac"),
                           h3::audio_codec::ffmpeg_decode_argv(file, "flac", 2, 44100)}) {
    auto at = [&](const std::string& v) { return std::find(argv.begin(), argv.end(), v) - argv.begin(); };
    const auto n = std::ptrdiff_t(argv.size());
    require(at("-protocol_whitelist") + 1 < n && argv[std::size_t(at("-protocol_whitelist") + 1)] == "file",
            "-protocol_whitelist file");
    require(at("-f") + 1 < n && argv[std::size_t(at("-f") + 1)] == "flac", "an explicit -f flac demuxer");
    const std::string input = "file:" + fs::absolute(file).string();
    require(at(input) < n, "the input is a file: URL");
    require(at("-protocol_whitelist") < at(input) && at("-f") < at(input), "input options precede the input");
  }

  const Scratch s;
  const h3::audio_codec::ReadLimits limits = soulx::audio_limits();
  auto refuses_before_ffmpeg = [&](const char* name, const std::string& bytes) {
    put(s.dir / name, bytes);
    const std::string err = check::error_of([&] { h3::audio_codec::read_audio(s.dir / name, limits); });
    require(err.find("not a WAV, FLAC, OGG or MP3") != std::string::npos,
            std::string(name) + " refused before ffprobe / ffmpeg: " + err);
  };
  refuses_before_ffmpeg("list.mp3", "#EXTM3U\n/etc/passwd\n");
  refuses_before_ffmpeg("list.flac", "ffconcat version 1.0\nfile '/etc/passwd'\n");
  refuses_before_ffmpeg("list.wav", "[playlist]\nFile1=/etc/passwd\n");
  refuses_before_ffmpeg("short.ogg", "Og");
}

// Blocker 3: budgets checked before the read buffer, the PCM, the sinc kernel; at most two decodes at once.
void audio_budgets() {
  const h3::audio_codec::ReadLimits limits = soulx::audio_limits();
  require(limits.max_file_bytes == (std::uintmax_t(128) << 20) &&
              limits.max_decoded_bytes == (std::size_t(256) << 20) && limits.min_rate == 8000 && limits.max_rate == 192000 && limits.max_channels == 8,
          "128 MiB file, 256 MiB PCM, 8-192 kHz, 1-8 channels");

  const Scratch s;
  auto read = [&](const char* name) { return h3::audio_codec::read_audio(s.dir / name, limits); };
  put(s.dir / "ok.wav", wav_header_file(2, 44100, 4410));
  const h3::audio_codec::AudioBuffer a = read("ok.wav");
  require(a.channels == 2 && a.sample_rate == 44100 && a.frames == 4410, "a stereo 44.1 kHz WAV decodes");

  put(s.dir / "low.wav", wav_header_file(1, 4000, 400));
  put(s.dir / "high.wav", wav_header_file(1, 384000, 400));
  put(s.dir / "wide.wav", wav_header_file(9, 48000, 400));
  require(status_of([&] { read("low.wav"); }) == 400 && throws_containing([&] { read("low.wav"); }, "sample rate"),
          "4 kHz refused");
  require(throws_containing([&] { read("high.wav"); }, "sample rate"), "384 kHz refused");
  require(throws_containing([&] { read("wide.wav"); }, "channels"), "9 channels refused");

  // Over the 128 MiB file cap (sparse where the filesystem allows): refused from its size alone.
  put(s.dir / "huge.wav", wav_header_file(1, 48000, 16));
  fs::resize_file(s.dir / "huge.wav", (std::uintmax_t(128) << 20) + 1);
  require(status_of([&] { read("huge.wav"); }) == 400 && throws_containing([&] { read("huge.wav"); }, "byte limit"),
          "a file above 128 MiB refused before reading");
  put(s.dir / "huge.flac", "fLaC");
  fs::resize_file(s.dir / "huge.flac", (std::uintmax_t(128) << 20) + 1);
  require(throws_containing([&] { read("huge.flac"); }, "byte limit"), "a compressed file above 128 MiB refused");

  // The decoded-byte budget (a small one here: 2 channels x 4410 frames x 4 bytes is above 30000).
  h3::audio_codec::ReadLimits tight = limits;
  tight.max_decoded_bytes = 30000;
  require(throws_containing([&] { h3::audio_codec::read_audio(s.dir / "ok.wav", tight); }, "decoded PCM"),
          "decoded PCM above the budget refused");
  h3::audio_codec::ReadLimits unset;
  require(throws([&] { h3::audio_codec::read_audio(s.dir / "ok.wav", unset); }), "unset limits fail closed");

  // The sinc kernel budget: every standard rate fits, a coprime rate does not (and resample throws before allocating).
  for (const int rate : {8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000})
    require(h3::soulxsinger::resample_fits(rate, soulx::k_sample_rate) && h3::soulxsinger::resample_fits(rate, 16000),
            "standard rate " + std::to_string(rate) + " fits the resampler budget");
  require(!h3::soulxsinger::resample_fits(44101, soulx::k_sample_rate), "44101 Hz exceeds the kernel budget");
  require(!h3::soulxsinger::resample_fits(191999, soulx::k_sample_rate), "191999 Hz exceeds the kernel budget");
  const std::vector<float> pcm(64, 0.0f);
  require(status_of([&] { h3::soulxsinger::resample(pcm, 44101, soulx::k_sample_rate); }) == 400,
          "resample refuses an over-budget kernel as a request error");

#ifndef _WIN32
  // The bounded subprocess read stops at its limit instead of buffering the whole stream.
  h3::os::Process yes({"/bin/sh", "-c", "head -c 4000000 /dev/zero"}, false, true, false);
  const std::vector<std::uint8_t> got = yes.read_all(1000);
  require(got.size() > 1000 && got.size() <= 1000 + 65536, "read_all(limit) stops just past its limit");
#endif

  // At most k_max_decodes decodes at once.
  require(soulx::k_max_decodes == 2, "two concurrent decodes");
  soulx::DecodeGate gate(soulx::k_max_decodes);
  {
    const soulx::DecodeSlot a1(gate);
    const soulx::DecodeSlot a2(gate);
    require(gate.active() == 2 && !gate.try_acquire(), "a third decode waits");
  }
  require(gate.active() == 0 && gate.try_acquire(), "slots free on scope exit");
  gate.release();
}

// Blocker 4: the admitted target length agrees with the engine's 300 s F0 limit.
void target_cap() {
  require(soulx::k_max_target_seconds == h3::soulxsinger::Svc::k_max_f0_seconds, "HTTP cap == engine F0 limit");
  require(h3::cli::SoulXSingerServeConfig{}.max_target_seconds == 300.0, "the served default is 300 s");
  const int sr = soulx::k_sample_rate;
  require(status_of([&] { soulx::check_clip(305LL * sr, sr, soulx::k_max_target_seconds, "target audio"); }) == 400,
          "a 305 s target is rejected with HTTP 400");
  require(status_of([&] { soulx::check_clip(300LL * sr + 1, sr, soulx::k_max_target_seconds, "target audio"); }) == 400,
          "one sample over 300 s is rejected");
  require(soulx::check_clip(300LL * sr, sr, soulx::k_max_target_seconds, "target audio") == 300.0,
          "exactly 300 s is accepted");
  require(soulx::check_clip(120LL * 44100, 44100, soulx::k_max_target_seconds, "target audio") == 120.0,
          "a 120 s 44.1 kHz target is accepted");
  require(status_of([&] { soulx::check_clip(sr / 10, sr, 30.0, "prompt audio"); }) == 400,
          "a 0.1 s prompt is rejected");
  require(status_of([] { throw std::runtime_error("cuda"); }) == 500, "engine failures stay 500");
}

void residency() {
  soulx::Residency r;
  require(r.phase() == soulx::Phase::unloaded && r.needs_load() && !r.ready(), "starts unloaded");
  r.yielded();
  require(r.yields() == 0 && r.phase() == soulx::Phase::yielded, "a yield before any load counts nothing");
  r.begin_load();
  require(r.phase() == soulx::Phase::loading && r.needs_load(), "loading");
  r.loaded(1500.0, std::size_t(3280) << 20);
  require(r.ready() && !r.needs_load() && r.loads() == 1 && r.last_load_ms() == 1500.0, "ready after a load");
  r.rendered();
  r.yielded();
  require(r.phase() == soulx::Phase::yielded && r.needs_load() && r.weights_bytes() == 0 && r.yields() == 1,
          "/yield releases and marks a lazy reload");
  r.begin_load();
  r.load_failed("out of memory");
  require(r.phase() == soulx::Phase::failed && r.needs_load() && r.error() == "out of memory", "a failed load");
  r.begin_load();
  r.loaded(900.0, std::size_t(1900) << 20);
  require(r.ready() && r.loads() == 2 && r.error().empty() && r.renders() == 1, "a retry clears the error");

  soulx::HealthView v;
  v.uptime_s = 12.5;
  v.dtype = "bf16";
  v.peers = {18650, 18660};
  const json h = soulx::health_json(r, v);
  require(h["ok"] == true && h["model"] == "soulxsinger-svc" && h["port"] == 18690, "identity fields");
  require(h["state"] == "ready" && h["loaded"] == true && h["dtype"] == "bf16", "state fields");
  require(h["uptime_s"] == 12.5 && h["loads"] == 2 && h["yields"] == 1 && h["renders"] == 1, "counters");
  require(std::abs(h["resident_weights_mib"].get<double>() - 1900.0) < 1e-9, "resident weights in MiB");
  require(h["last_error"].is_null() && h["peer_yields"].size() == 2 && h["peak_dbfs"] == -1.0, "error, peers, ceiling");
}

void peers() {
  const std::vector<int> d = soulx::parse_peer_ports("default", soulx::k_port);
  require(d.size() == 9 && d.front() == 18620 && d.back() == 18710, "the nine sibling ports");
  require(std::find(d.begin(), d.end(), 18690) == d.end(), "never yields itself");
  require(soulx::parse_peer_ports("default", 18650).size() == 8, "self excluded from the defaults");
  const std::vector<int> l = soulx::parse_peer_ports("18650, 127.0.0.1:18660,18650,localhost:18690", soulx::k_port);
  require(l == std::vector<int>({18650, 18660}), "deduplicated, loopback hosts, self dropped");
  require(soulx::parse_peer_ports("", soulx::k_port).empty() && soulx::parse_peer_ports("none", 1).empty(), "none");
  require(throws([] { soulx::parse_peer_ports("10.0.0.2:18650", soulx::k_port); }), "a remote host is rejected");
  require(throws([] { soulx::parse_peer_ports("18a50", soulx::k_port); }), "a non-number is rejected");
  require(throws([] { soulx::parse_peer_ports("70000", soulx::k_port); }), "an out-of-range port is rejected");
}

}  // namespace

int main() {
  return check::run("soulxsinger_serve", [] {
    base64_and_wav();
    limiter();
    requests();
    allow_roots();
    ffmpeg_policy();
    audio_budgets();
    target_cap();
    residency();
    peers();
  });
}
