// The :18690 SoulX-Singer service contract without a GPU: /convert request parsing and validation, base64 / 16-bit WAV
// bytes, the -1 dBFS output ceiling, the /health + /yield residency state machine and peer port lists.
#include "check.h"
#include "peak_limit.h"
#include "soulxsinger_http.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <numbers>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace soulx = h3::cli::soulx;
using nlohmann::json;
using check::require;

bool throws(auto&& call) { return !check::error_of(call).empty(); }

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
  const json base = {{"prompt_wav_path", "E:/svc/prompt.wav"}, {"target_wav_path", "E:/svc/target.wav"}};

  const soulx::Job d = soulx::parse_job(base, {});
  require(d.prompt_path == "E:/svc/prompt.wav" && d.target_path == "E:/svc/target.wav", "paths kept");
  require(d.pitch_shift == 0 && d.auto_shift && d.steps == 32 && d.cfg == 3.0f && d.seed == 0, "defaults");
  require(d.output_path.empty() && d.return_base64, "no output_path: the WAV comes back as base64");
  require(d.ceiling_dbfs == -1.0 && soulx::uses_auto_shift(d), "-1 dBFS ceiling, auto shift on");

  json full = {{"prompt_wav_base64", wav_b64}, {"target_path", "/data/target.flac"}, {"pitch_shift", -3},
               {"auto_shift", false}, {"steps", 16}, {"cfg", 2.5}, {"seed", 7}};
  const soulx::Job f = soulx::parse_job(full, {});
  require(f.prompt_path.empty() && soulx::sniff_audio_ext(f.prompt_bytes) == ".wav", "base64 prompt decoded");
  require(f.target_path == "/data/target.flac" && f.pitch_shift == -3 && !f.auto_shift && f.steps == 16 &&
              f.cfg == 2.5f && f.seed == 7,
          "explicit fields");
  require(!soulx::uses_auto_shift(f), "explicit shift, auto off");
  full["auto_shift"] = true;
  require(!soulx::uses_auto_shift(soulx::parse_job(full, {})), "a nonzero pitch_shift wins over auto_shift");

  const fs::path root = fs::temp_directory_path() / "tela_svc_root";
  json out = base;
  out["output_path"] = (root / "song" / "out.wav").string();
  const soulx::Job o = soulx::parse_job(out, {root.string()});
  require(!o.output_path.empty() && !o.return_base64, "output_path given: no base64 unless asked");
  out["return_wav_base64"] = true;
  require(soulx::parse_job(out, {root.string()}).return_base64, "return_wav_base64 opt-in");

  auto bad = [&](json j, const char* why, std::vector<std::string> roots = {}) {
    require(throws([&] { soulx::parse_job(j, roots); }), std::string("must reject: ") + why);
  };
  auto with = [&](const char* key, json v) {
    json j = base;
    j[key] = std::move(v);
    return j;
  };
  bad(json::array(), "a non-object body");
  bad({{"target_wav_path", "t.wav"}}, "a missing prompt");
  bad(with("prompt_wav_base64", wav_b64), "both a prompt path and base64");
  bad(with("prompt_wav_path", 12), "a non-string path");
  bad(with("prompt_wav_path", "//server/share/p.wav"), "a UNC input");
  bad(with("prompt_wav_path", "C:/a/../b.wav"), "an input with '..'");
  bad({{"prompt_wav_base64", soulx::base64_encode("not audio")}, {"target_wav_path", "t.wav"}}, "non-audio base64");
  bad(with("pitch_shift", 37), "pitch_shift > 36");
  bad(with("pitch_shift", 1.5), "a fractional pitch_shift");
  bad(with("steps", 0), "steps 0");
  bad(with("steps", 201), "steps > 200");
  bad(with("cfg", -0.5), "a negative cfg");
  bad(with("auto_shift", "yes"), "a non-boolean auto_shift");
  bad(with("seed", -2), "seed -2");
  bad(with("peak_dbfs", 1.0), "a ceiling above 0 dBFS");
  bad(with("output_path", "C:/out/song.mp3"), "a non-.wav output");
  bad(with("output_path", "\\\\server\\share\\o.wav"), "a UNC output");
  bad(with("output_path", (fs::temp_directory_path() / "elsewhere" / "o.wav").string()), "an output outside the roots",
      {root.string()});
  require(soulx::parse_job(with("seed", -1), {}).steps == 32, "seed -1 draws a random seed");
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
    residency();
    peers();
  });
}
