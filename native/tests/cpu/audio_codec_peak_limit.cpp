// The served-audio peak ceiling: a hot signal is pulled to -1 dBFS (and stays there through the 16-bit WAV writer), a
// quiet one is untouched, and a non-finite sample fails loudly.
#include "check.h"
#include "models/audio_codec/audio_io.h"
#include "peak_limit.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <numbers>
#include <vector>

int main() {
  return check::run("audio_codec_peak_limit", [] {
    using namespace h3;
    constexpr int sr = 48000, frames = 4800;
    std::vector<float> hot(std::size_t(frames) * 2);
    for (int t = 0; t < frames; ++t) {
      const float s = 1.3f * std::sin(2.0f * std::numbers::pi_v<float> * 440.0f * float(t) / float(sr));
      hot[std::size_t(t) * 2] = s;
      hot[std::size_t(t) * 2 + 1] = -s;
    }
    const cli::PeakStats st = cli::limit_peak(hot);
    check::require(st.limited, "a +2.3 dBFS signal must be limited");
    check::require(st.peak_out_dbfs <= -1.0 && st.peak_out_dbfs > -1.05, "peak must land just under -1 dBFS");

    audio_codec::AudioBuffer audio;
    audio.channels = 2, audio.frames = frames, audio.sample_rate = sr;
    audio.planar.resize(hot.size());
    for (int t = 0; t < frames; ++t) {
      audio.planar[std::size_t(t)] = hot[std::size_t(t) * 2];
      audio.planar[std::size_t(frames + t)] = hot[std::size_t(t) * 2 + 1];
    }
    const auto path = std::filesystem::temp_directory_path() / "tela_peak_limit_test.wav";
    audio_codec::write_audio(path, audio, false);
    const audio_codec::AudioBuffer back = audio_codec::read_audio(path);
    float peak = 0.0f;
    for (const float s : back.planar) peak = std::max(peak, std::fabs(s));
    // volumedetect's reference is 32768: max_volume = 20 log10(peak_int16 / 32768).
    const double pcm16_dbfs = 20.0 * std::log10(double(std::lround(double(peak) * 32768.0)) / 32768.0);
    check::require(pcm16_dbfs <= -1.0, "the 16-bit WAV peak must stay at or under -1.0 dBFS");
    std::filesystem::remove(path);

    std::vector<float> quiet = {0.5f, -0.25f, 0.1f, 0.0f};
    const cli::PeakStats q = cli::limit_peak(quiet);
    check::require(!q.limited && quiet[0] == 0.5f && q.gain_db == 0.0, "a -6 dBFS signal must pass untouched");

    std::vector<float> broken = {0.1f, std::numeric_limits<float>::quiet_NaN()};
    check::require(!check::error_of([&] { cli::limit_peak(broken); }).empty(), "a NaN sample must throw");
  });
}
