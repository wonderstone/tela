// The DiffRhythm 2 service contract without a GPU: /generate request parsing (fail-closed with no lyrics frontend),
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
#include <filesystem>
#include <fstream>
#include <future>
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
  expect_reject(lyrics_only, lim, "no lyrics/style frontend", "lyrics without token_ids");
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
    fs::create_directories(tmp);
    check_parse(tmp);
    check_reply(tmp);
    check_lifecycle();
    fs::remove_all(tmp);
  });
}
