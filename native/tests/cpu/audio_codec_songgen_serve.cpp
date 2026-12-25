// The SongGeneration service contract without a GPU: /generate request parsing (conditions file or vocal + bgm codes,
// fail-closed on lyrics / description text with no frontend), the -1 dBFS hard ceiling (request bound and the shared
// limiter over the outputs through the base64 WAV reply), allow-root confinement of every destination including both
// separate stems and symlinks, and the resident -> yielded -> lazily reloaded lifecycle that
// /health and /yield expose, including a yield that waits for the song in flight.
#include "check.h"
#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"
#include "songgen_service.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <numbers>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
namespace sg = h3::cli::sg;
using nlohmann::json;

namespace {

void expect_reject(const json& body, const sg::Limits& lim, const std::string& needle, const std::string& label) {
  const std::string err = check::error_of([&] { sg::parse_request(body, lim); });
  check::require(!err.empty(), label + ": expected a rejection");
  check::require(err.find(needle) != std::string::npos, label + ": expected '" + needle + "' in '" + err + "'");
}

json cond_body(const fs::path& tmp) {
  return {{"conditions_path", (tmp / "cond.safetensors").string()}, {"output_path", (tmp / "song.wav").string()},
          {"seed", 7}};
}

json codes_body(const fs::path& tmp, int frames) {
  json vocal = json::array(), bgm = json::array();
  for (int i = 0; i < frames; ++i) {
    vocal.push_back(i % 16384);
    bgm.push_back((3 * i) % 16384);
  }
  return {{"vocal_codes", vocal}, {"bgm_codes", bgm}, {"output_path", (tmp / "codes.wav").string()}, {"seed", 3}};
}

void check_parse(const fs::path& tmp) {
  sg::Limits lim;
  lim.allowed_roots = {tmp.string()};
  const sg::Request r = sg::parse_request(cond_body(tmp), lim);
  check::require(r.source == sg::Source::conditions && r.conditions.filename() == "cond.safetensors",
                 "conditions source");
  check::require(r.frames == 150 * 25 && r.steps == 10 && r.cfg == 1.5 && r.flow_cfg == 1.5 && r.seed == 7,
                 "defaults: 150 s, 10 steps, cfg 1.5 / 1.5, the given seed");
  check::require(r.mode == sg::Mode::mixed && !r.base64 && r.peak_dbfs == -1.0 && !r.return_codes,
                 "default switches");
  check::require(!r.temperature && !r.top_k && !r.top_p, "no sampling overrides by default");

  json tuned = cond_body(tmp);
  tuned["duration_s"] = 30.5;
  tuned["cfg_scale"] = 2.0;
  tuned["steps"] = 20;
  tuned["output_mode"] = "separate";
  tuned["temperature"] = 0.8;
  tuned["top_k"] = 30;
  tuned["guidance_scale"] = 2.5;
  const sg::Request t = sg::parse_request(tuned, lim);
  check::require(t.frames == 763 && t.cfg == 2.0 && t.steps == 20 && t.mode == sg::Mode::separate,
                 "duration / cfg / steps / mode");
  check::require(t.temperature && *t.temperature == 0.8 && t.top_k && *t.top_k == 30 && t.flow_cfg == 2.5,
                 "sampling overrides and the flow guidance alias");

  const sg::Request c = sg::parse_request(codes_body(tmp, 500), lim);
  check::require(c.source == sg::Source::codes && c.frames == 500 && c.vocal.size() == 500 && c.bgm[2] == 6,
                 "codes source");

  json b64 = cond_body(tmp);
  b64.erase("output_path");
  b64["response_format"] = "base64";
  b64["output"] = "vocal";
  const sg::Request b = sg::parse_request(b64, lim);
  check::require(b.base64 && b.out.empty() && b.mode == sg::Mode::vocal, "base64 reply needs no output path");

  json random_seed = cond_body(tmp);
  random_seed["seed"] = -1;
  sg::parse_request(random_seed, lim);

  // Natural-language text requests: style/caption/description, optional lyrics, instrumental, duration_s, output_mode.
  json text_req = {{"style", "upbeat synthpop, female vocal, 120 bpm"},
                   {"lyrics", "[intro-short] ; [verse] hello world ; [outro-short]"},
                   {"duration_s", 20.0},
                   {"output_mode", "mixed"},
                   {"steps", 12},
                   {"seed", 42},
                   {"output_path", (tmp / "text.wav").string()}};
  const sg::Request tr = sg::parse_request(text_req, lim);
  check::require(tr.source == sg::Source::text && tr.style == "upbeat synthpop, female vocal, 120 bpm" &&
                     tr.lyrics == "[intro-short] ; [verse] hello world ; [outro-short]" && !tr.instrumental &&
                     tr.frames == 500 && tr.steps == 12 && tr.seed == 42 && tr.mode == sg::Mode::mixed,
                 "natural-language text request");

  json inst_req = {{"caption", "warm ambient piano, soft strings"},
                   {"instrumental", true},
                   {"duration_s", 15.0},
                   {"response_format", "base64"}};
  const sg::Request ir = sg::parse_request(inst_req, lim);
  check::require(ir.source == sg::Source::text && ir.style == "warm ambient piano, soft strings" && ir.lyrics.empty() &&
                     ir.instrumental && ir.frames == 375 && ir.mode == sg::Mode::mixed && ir.base64,
                 "instrumental caption request");

  // Missing tokenizer fails closed with explicit error instead of synthesizing fake codes.
  sg::Limits no_tok = lim;
  no_tok.text_frontend_ready = false;
  no_tok.text_frontend_error = "missing vocab.json + merges.txt or tokenizer.json";
  expect_reject(text_req, no_tok, "vocab.json", "text rejected when tokenizer missing");

  // Contradictions and unsupported prompt-audio fail closed.
  json inst_with_lyrics = inst_req;
  inst_with_lyrics["lyrics"] = "[verse] singing";
  expect_reject(inst_with_lyrics, lim, "'instrumental': true cannot be combined with non-empty", "instrumental + lyrics");
  json bgm_with_lyrics = {{"style", "cinematic strings"},
                          {"lyrics", "[verse] singing"},
                          {"output_mode", "bgm"},
                          {"response_format", "base64"}};
  expect_reject(bgm_with_lyrics, lim, "\"bgm\" cannot be combined with non-empty", "bgm + lyrics");
  json inst_vocal = inst_req;
  inst_vocal["output_mode"] = "vocal";
  expect_reject(inst_vocal, lim, "output_mode", "instrumental + vocal mode");
  json blank_text = {{"style", "   "}, {"response_format", "base64"}};
  expect_reject(blank_text, lim, "non-empty", "blank style");
  json dup_style = {{"style", "pop"}, {"caption", "rock"}, {"response_format", "base64"}};
  expect_reject(dup_style, lim, "not both", "duplicate style aliases");
  json lyrics_and_cond = cond_body(tmp);
  lyrics_and_cond["lyrics"] = "[verse] hi";
  expect_reject(lyrics_and_cond, lim, "only one source", "lyrics + conditions");
  json prompt_audio = cond_body(tmp);
  prompt_audio["prompt_audio_path"] = (tmp / "ref.wav").string();
  expect_reject(prompt_audio, lim, "prompt-audio encoder", "prompt audio");

  expect_reject(json{{"output_path", (tmp / "x.wav").string()}}, lim, "provide natural-language", "no source");
  json both = cond_body(tmp);
  both["vocal_codes"] = {1, 2};
  both["bgm_codes"] = {1, 2};
  expect_reject(both, lim, "only one source", "conditions and codes");
  json half = codes_body(tmp, 10);
  half.erase("bgm_codes");
  expect_reject(half, lim, "'bgm_codes' is required", "vocal without bgm");
  json uneven = codes_body(tmp, 10);
  uneven["bgm_codes"] = {1, 2, 3};
  expect_reject(uneven, lim, "same number of frames", "uneven codes");
  json big_code = codes_body(tmp, 10);
  big_code["vocal_codes"][3] = 16384;
  expect_reject(big_code, lim, "outside [0, 16384)", "code past the codebook");
  json neg_code = codes_body(tmp, 10);
  neg_code["bgm_codes"][0] = -1;
  expect_reject(neg_code, lim, "outside [0, 16384)", "negative code");
  expect_reject(codes_body(tmp, 150 * 25 + 1), lim, "more than 3750", "codes past the max duration");
  json codes_cfg = codes_body(tmp, 10);
  codes_cfg["cfg_scale"] = 1.5;
  expect_reject(codes_cfg, lim, "steers the LM", "LM cfg with codes");
  json codes_dur = codes_body(tmp, 10);
  codes_dur["duration_s"] = 10;
  expect_reject(codes_dur, lim, "follows the codes", "duration with codes");

  json too_long = cond_body(tmp);
  too_long["duration_s"] = 151;
  expect_reject(too_long, lim, "'duration_s' must be in", "past max duration");
  json too_short = cond_body(tmp);
  too_short["duration"] = 0.5;
  expect_reject(too_short, lim, "'duration' must be in", "under one second");
  json zero_steps = cond_body(tmp);
  zero_steps["steps"] = 0;
  expect_reject(zero_steps, lim, "'steps' must be in [1, 64]", "steps below 1");
  json many_steps = cond_body(tmp);
  many_steps["steps"] = 65;
  expect_reject(many_steps, lim, "'steps' must be in [1, 64]", "steps past the timestep table");
  json low_cfg = cond_body(tmp);
  low_cfg["cfg_scale"] = 0.5;
  expect_reject(low_cfg, lim, "'cfg_scale' must be in", "cfg below 1");
  json bad_mode = cond_body(tmp);
  bad_mode["output_mode"] = "karaoke";
  expect_reject(bad_mode, lim, "\"separate\"", "unknown output mode");
  json no_out = cond_body(tmp);
  no_out.erase("output_path");
  expect_reject(no_out, lim, "'output_path' (or 'out') is required", "no output");
  json bad_ext = cond_body(tmp);
  bad_ext["output_path"] = (tmp / "song.txt").string();
  expect_reject(bad_ext, lim, "must end in .wav", "output extension");
  json traversal = cond_body(tmp);
  traversal["output_path"] = (tmp / ".." / "song.wav").string();
  expect_reject(traversal, lim, "parent traversal", "output '..'");
  json cond_ext = cond_body(tmp);
  cond_ext["conditions_path"] = (tmp / "cond.pt").string();
  expect_reject(cond_ext, lim, "must end in .safetensors", "conditions extension");
  expect_reject(json::array(), lim, "JSON object", "non-object body");

  const fs::path out = tmp / "song.wav";
  check::require(sg::stem_path(out, sg::Mode::separate, "vocal").filename() == "song_vocal.wav" &&
                     sg::stem_path(out, sg::Mode::separate, "bgm").filename() == "song_bgm.wav" &&
                     sg::stem_path(out, sg::Mode::separate, "mixed") == out &&
                     sg::stem_path(out, sg::Mode::vocal, "vocal") == out,
                 "separate output file names");
}

// -1.0 dBFS is a hard ceiling: stricter values pass, anything louder is an HTTP 400.
void check_peak_ceiling(const fs::path& tmp) {
  sg::Limits lim;
  lim.allowed_roots = {tmp.string()};
  check::require(sg::parse_request(cond_body(tmp), lim).peak_dbfs == -1.0, "default ceiling -1.0 dBFS");
  const auto with_peak = [&](double db) {
    json b = cond_body(tmp);
    b["peak_dbfs"] = db;
    return b;
  };
  check::require(sg::parse_request(with_peak(-1.0), lim).peak_dbfs == -1.0, "exact -1.0 boundary accepted");
  check::require(sg::parse_request(with_peak(-3.0), lim).peak_dbfs == -3.0, "stricter -3.0 accepted");
  check::require(sg::parse_request(with_peak(-24.0), lim).peak_dbfs == -24.0, "-24.0 floor accepted");
  for (const double loud : {-0.5, 0.0, 0.5}) {
    json b = with_peak(loud);
    const std::string err = check::error_of([&] { sg::parse_request(b, lim); });
    check::require(err.find("'peak_dbfs' must be in") != std::string::npos,
                   "ceiling " + std::to_string(loud) + " dBFS rejected: " + err);
    bool bad_request = false;
    try {
      sg::parse_request(b, lim);
    } catch (const std::invalid_argument&) {
      bad_request = true;  // HTTP 400
    }
    check::require(bad_request, "a loud ceiling is std::invalid_argument (HTTP 400)");
  }
  expect_reject(with_peak(-25.0), lim, "'peak_dbfs' must be in", "ceiling under -24 dBFS");
}

bool exists_or_link(const fs::path& p) {
  std::error_code ec;
  return fs::exists(fs::symlink_status(p, ec));
}

// Every destination stays inside a configured root: no roots means no paths, roots match by whole canonical
// components, and both separate stems are confined before any GPU work or the main file's write.
void check_roots(const fs::path& tmp) {
  const fs::path allowed = tmp / "allowed", outside = tmp / "outside";
  fs::create_directories(allowed / "sub");
  fs::create_directories(outside);
  fs::create_directories(tmp / "allowed_evil");
  sg::Limits rooted;
  rooted.allowed_roots = {allowed.string()};
  const fs::path allowed_c = fs::canonical(allowed);

  // No roots: path requests fail; codes + base64 still work.
  sg::Limits open;
  expect_reject(cond_body(allowed), open, "--songgen-allow-root", "conditions with no roots");
  json out_no_root = codes_body(allowed, 10);
  expect_reject(out_no_root, open, "--songgen-allow-root", "output path with no roots");
  json b64_codes = codes_body(allowed, 10);
  b64_codes.erase("output_path");
  b64_codes["response_format"] = "base64";
  const sg::Request b = sg::parse_request(b64_codes, open);
  check::require(b.base64 && b.out.empty() && b.out_vocal.empty(), "codes + base64 need no roots");

  expect_reject(cond_body(tmp), rooted, "outside the allowed roots", "conditions outside the roots");
  json sibling = {{"conditions_path", (allowed / "c.safetensors").string()},
                  {"output_path", (tmp / "allowed_evil" / "x.wav").string()}};
  expect_reject(sibling, rooted, "outside the allowed roots", "a sibling sharing the root's string prefix");
  json at_root = {{"conditions_path", (allowed / "c.safetensors").string()}, {"output_path", allowed.string()}};
  expect_reject(at_root, rooted, "must end in", "the root itself is not a file");

  json inside = {{"conditions_path", (allowed / "c.safetensors").string()},
                 {"output_path", (allowed / "x.wav").string()}};
  const sg::Request in = sg::parse_request(inside, rooted);
  check::require(in.out == allowed_c / "x.wav" && in.out_vocal.empty() && in.out_bgm.empty() &&
                     sg::output_for(in, "mixed") == in.out,
                 "contained mixed output");

  // Ordinary contained stems are accepted and confined next to the main file.
  json sep = inside;
  sep["output_path"] = (allowed / "song.wav").string();
  sep["output_mode"] = "separate";
  const sg::Request s = sg::parse_request(sep, rooted);
  check::require(s.out == allowed_c / "song.wav" && s.out_vocal == allowed_c / "song_vocal.wav" &&
                     s.out_bgm == allowed_c / "song_bgm.wav",
                 "separate stems derived and confined beside the main file");
  check::require(sg::output_for(s, "mixed") == s.out && sg::output_for(s, "vocal") == s.out_vocal &&
                     sg::output_for(s, "bgm") == s.out_bgm,
                 "output_for routes each stem to its confined path");

  // Symlinks: an out-of-root stem link (dangling or existing) fails the request before even the main file exists.
  std::error_code ec;
  fs::create_symlink(outside / "evil_vocal.wav", allowed / "trap_vocal.wav", ec);
  if (ec) {
    std::fprintf(stderr, "audio_codec_songgen_serve: symlinks unavailable (%s); symlink cases skipped\n",
                 ec.message().c_str());
    return;
  }
  json trap = sep;
  trap["output_path"] = (allowed / "trap.wav").string();
  expect_reject(trap, rooted, "vocal stem is outside the allowed roots", "dangling out-of-root vocal stem link");
  check::require(!exists_or_link(allowed / "trap.wav") && !fs::exists(outside / "evil_vocal.wav"),
                 "nothing written: neither the main file nor the link target");

  { std::ofstream(outside / "real_bgm.wav") << "x"; }
  fs::create_symlink(outside / "real_bgm.wav", allowed / "trap2_bgm.wav");
  json trap2 = sep;
  trap2["output_path"] = (allowed / "trap2.wav").string();
  expect_reject(trap2, rooted, "bgm stem is outside the allowed roots", "existing out-of-root bgm stem link");
  check::require(!exists_or_link(allowed / "trap2.wav"), "main file not written for a bad bgm stem");

  fs::create_symlink(outside / "main.wav", allowed / "linked.wav");
  json main_link = inside;
  main_link["output_path"] = (allowed / "linked.wav").string();
  expect_reject(main_link, rooted, "outside the allowed roots", "dangling out-of-root main output link");

  fs::create_directory_symlink(outside / "nodir", allowed / "dlink");
  json via_dir = inside;
  via_dir["output_path"] = (allowed / "dlink" / "x.wav").string();
  expect_reject(via_dir, rooted, "dangling symbolic link", "dangling directory link above the output");

  fs::create_directory_symlink(allowed, tmp / "root_link");
  json via_root_link = inside;
  via_root_link["output_path"] = (tmp / "root_link" / "ok.wav").string();
  check::require(sg::parse_request(via_root_link, rooted).out == allowed_c / "ok.wav",
                 "a link resolving into the root is accepted at its canonical path");

  // A stem link that stays inside the root is an ordinary contained stem.
  fs::create_symlink(allowed / "sub" / "kept_vocal.wav", allowed / "inner_vocal.wav");
  json inner = sep;
  inner["output_path"] = (allowed / "inner.wav").string();
  const sg::Request ir = sg::parse_request(inner, rooted);
  check::require(ir.out_vocal == allowed_c / "sub" / "kept_vocal.wav" && ir.out_bgm == allowed_c / "inner_bgm.wav",
                 "an in-root stem link resolves to its in-root target");

  // Regression: an in-root main symlink aliasing its own vocal stem must be rejected (HTTP 400).
  fs::create_symlink(allowed / "alias_vocal.wav", allowed / "alias.wav");
  json aliased = sep;
  aliased["output_path"] = (allowed / "alias.wav").string();
  expect_reject(aliased, rooted, "three distinct files", "aliased separate mix and vocal stem");
}

std::vector<float> sine(int frames, float amplitude, float hz) {
  std::vector<float> planar(static_cast<std::size_t>(frames) * 2);
  for (int t = 0; t < frames; ++t) {
    const float s = amplitude * std::sin(2.0f * std::numbers::pi_v<float> * hz * float(t) / float(sg::k_sample_rate));
    planar[std::size_t(t)] = s;
    planar[std::size_t(frames) + std::size_t(t)] = 0.8f * s;
  }
  return planar;
}

float peak_of(const std::vector<float>& x) {
  float p = 0.0f;
  for (const float s : x) p = std::max(p, std::fabs(s));
  return p;
}

void check_reply(const fs::path& tmp) {
  check::require(sg::base64({}).empty(), "base64 of nothing");
  const auto b64 = [](const std::string& s) { return sg::base64(std::vector<std::uint8_t>(s.begin(), s.end())); };
  check::require(b64("f") == "Zg==" && b64("fo") == "Zm8=" && b64("foo") == "Zm9v" && b64("foobar") == "Zm9vYmFy",
                 "RFC 4648 base64 vectors");

  constexpr int frames = 4800;
  // The ceiling is 10^(-1/20) = 0.89125 linear; a +2.9 dBFS mix and a quieter stem share one gain.
  std::vector<sg::Stem> stems = {{"mixed", sine(frames, 1.4f, 220.0f)}, {"vocal", sine(frames, 0.7f, 330.0f)},
                                 {"bgm", sine(frames, 0.2f, 110.0f)}};
  const float vocal_before = peak_of(stems[1].planar), bgm_before = peak_of(stems[2].planar);
  const h3::cli::PeakStats st = sg::limit_stems(stems, sg::k_default_peak_dbfs);
  check::require(st.limited && st.peak_out_dbfs <= -1.0, "the loudest output is pulled under -1 dBFS");
  check::require(peak_of(stems[0].planar) <= 0.89125f, "mixed peak at or under 0.89125 linear");
  const float ratio_vocal = peak_of(stems[1].planar) / vocal_before, ratio_bgm = peak_of(stems[2].planar) / bgm_before;
  check::require(std::fabs(ratio_vocal - ratio_bgm) < 1e-5f && ratio_vocal < 0.7f,
                 "the stems take the mix's gain, keeping their balance");

  std::vector<sg::Stem> quiet = {{"mixed", sine(frames, 0.5f, 220.0f)}};
  const std::vector<float> before = quiet[0].planar;
  check::require(!sg::limit_stems(quiet, -1.0).limited && quiet[0].planar == before, "quiet audio is untouched");
  std::vector<sg::Stem> broken = {{"mixed", sine(frames, 0.5f, 220.0f)}};
  broken[0].planar[17] = std::nanf("");
  check::require(!check::error_of([&] { sg::limit_stems(broken, -1.0); }).empty(), "a NaN sample throws");

  const std::vector<std::uint8_t> wav = sg::wav_bytes(stems[0].planar, 2, sg::k_sample_rate, false);
  check::require(wav.size() == 44 + stems[0].planar.size() * 2, "16-bit WAV size");
  const fs::path path = tmp / "reply.wav";
  {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(wav.data()), std::streamsize(wav.size()));
  }
  const h3::audio_codec::AudioBuffer back = h3::audio_codec::read_audio(path);
  check::require(back.channels == 2 && back.sample_rate == sg::k_sample_rate && back.frames == frames,
                 "WAV header round trip");
  const double pcm16_dbfs = 20.0 * std::log10(double(std::lround(double(peak_of(back.planar)) * 32768.0)) / 32768.0);
  check::require(pcm16_dbfs <= -1.0, "the 16-bit reply peak stays at or under -1.0 dBFS");
  check::require(std::fabs(back.planar[std::size_t(frames) + 100] - stems[0].planar[std::size_t(frames) + 100]) <
                     1.0f / 16000.0f,
                 "planar right channel survives the interleave");
  const std::vector<std::uint8_t> f32 = sg::wav_bytes(stems[0].planar, 2, sg::k_sample_rate, true);
  check::require(f32.size() == 44 + stems[0].planar.size() * 4 && f32[20] == 3, "float WAV is format 3");
}

class FakeBackend final : public sg::Backend {
 public:
  std::atomic<int> loads{0}, releases{0}, renders{0};
  std::atomic<bool> fail_load{false}, fail_render{false}, hold{false}, entered{false};
  sg::Service* service = nullptr;
  std::atomic<bool> saw_busy{false};

  void load() override {
    if (fail_load) throw std::runtime_error("weights missing");
    ++loads;
  }
  void release() override { ++releases; }
  sg::Song render(const sg::Request&) override {
    saw_busy = service && service->phase() == sg::Phase::busy && service->health()["busy"].get<bool>();
    entered = true;
    while (hold) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (fail_render) throw std::runtime_error("flow decoder blew up");
    ++renders;
    sg::Song song;
    song.stems.push_back({"mixed", std::vector<float>(96000, 0.25f)});
    return song;
  }
};

void check_lifecycle() {
  FakeBackend be;
  sg::Service svc(be);
  be.service = &svc;
  sg::Request req;
  json h = svc.health();
  check::require(h["state"] == "unloaded" && !h["resident"].get<bool>() && h["renders"] == 0, "starts unloaded");

  svc.load();
  check::require(svc.phase() == sg::Phase::ready && be.loads == 1, "load -> ready");
  check::require(svc.load() == 0.0 && be.loads == 1, "a second load is a no-op");
  sg::Service::Result r = svc.render(req);
  check::require(r.load_ms == 0.0 && be.renders == 1 && be.saw_busy, "hot render, busy while it runs");
  check::require(svc.phase() == sg::Phase::ready && svc.health()["renders"] == 1, "ready after the render");

  check::require(svc.yield("peer :18650") && be.releases == 1, "yield frees a resident model");
  h = svc.health();
  check::require(h["state"] == "unloaded" && h["yields"] == 1 && h["last_yield_reason"] == "peer :18650",
                 "health after yield");
  check::require(!svc.yield("again") && be.releases == 2, "yield when unloaded still succeeds");

  svc.render(req);
  check::require(be.loads == 2 && be.renders == 2 && svc.phase() == sg::Phase::ready, "lazy reload on the next render");

  be.fail_render = true;
  check::require(!check::error_of([&] { svc.render(req); }).empty(), "render failure propagates");
  h = svc.health();
  check::require(svc.phase() == sg::Phase::ready && h["failures"] == 1 && h["last_error"] == "flow decoder blew up",
                 "a failed render leaves the model resident and notes the error");
  be.fail_render = false;

  svc.yield("lease");
  be.fail_load = true;
  check::require(!check::error_of([&] { svc.render(req); }).empty(), "load failure propagates");
  check::require(svc.phase() == sg::Phase::unloaded && svc.health()["last_error"] == "weights missing",
                 "a failed load leaves the service unloaded");
  be.fail_load = false;

  // A yield that arrives mid-song waits for it, then frees the GPU.
  be.hold = true;
  be.entered = false;
  auto song = std::async(std::launch::async, [&] { return svc.render(req); });
  while (!be.entered) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  check::require(svc.health()["busy"].get<bool>(), "health answers during a song");
  auto yielded = std::async(std::launch::async, [&] { return svc.yield("peer :18710"); });
  check::require(yielded.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout,
                 "yield waits for the song in flight");
  be.hold = false;
  song.get();
  check::require(yielded.get() && svc.phase() == sg::Phase::unloaded, "the waiting yield frees after the song");
  check::require(svc.health()["yields"] == 4, "every yield is counted");
}

}  // namespace

int main() {
  return check::run("audio_codec_songgen_serve", [] {
    const fs::path tmp = fs::temp_directory_path() / "tela_songgen_serve_test";
    fs::remove_all(tmp);  // a failed earlier run may have left its symlinks behind
    fs::create_directories(tmp);
    check_parse(tmp);
    check_peak_ceiling(tmp);
    check_roots(tmp);
    check_reply(tmp);
    check_lifecycle();
    fs::remove_all(tmp);
  });
}
