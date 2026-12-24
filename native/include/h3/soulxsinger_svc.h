// SoulX-Singer zero-shot singing voice conversion (SoulXSingerSVC.infer of soulxsinger/models/soulxsinger_svc.py), no
// G2P / ASR / note transcription: 24 kHz prompt (target timbre) + 24 kHz source vocal ->
//   F0: RMVPE at 16 kHz (or caller-supplied 50 Hz tracks), linearly interpolated onto the 24 kHz / hop 480 grid
//   content: frozen Whisper-base encoder on the torchaudio-resampled 16 kHz audio, padded / cut to the F0 frames
//   features = content + Embedding(361, 512)(f0_to_coarse(F0), source shifted by 5 bins per semitone)
//   prompt mel: 24 kHz log-mel 1920 / 480, 128 Slaney mels to 12 kHz, (log - (-4.92)) / sqrt(8.14)
//   mel = Dit::sample(prompt mel, features, N(0, 1)), audio = Vocoder::decode(mel), cut / zero-padded to the source.
// Sources of 30 s or more are split at long unvoiced runs into 15-30 s segments (build_vocal_segments) whose
// conversions, each run with one segment of left overlap, are stitched back without crossfade.
#pragma once

#include "h3/soulxsinger_dit.h"
#include "h3/soulxsinger_rmvpe.h"
#include "h3/soulxsinger_vocoder.h"
#include "h3/soulxsinger_whisper.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace h3::soulxsinger {

// svc/config.json (config.yaml audio / infer / model.encoder).
struct SvcConfig {
  int sample_rate = 24000;
  int hop = 480;
  int n_fft = 1920;
  int mels = 128;
  float mel_mean = -4.92f;
  float mel_var = 8.14f;
  int f0_bins = 361;
  int f0_dim = 512;
  int steps = 32;
  float cfg = 3.0f;
};

struct SvcOptions {
  int steps = 0;           // 0: config steps
  float cfg = -1.0f;       // < 0: config cfg
  int pitch_shift = 0;     // semitones applied to the source F0 bins
  bool auto_shift = false; // with pitch_shift 0: round(12 log2(median prompt F0 / median source F0))
  std::uint64_t seed = 0;
};

struct SvcResult {
  std::vector<float> audio;  // 24 kHz, the source's length
  int pitch_shift = 0;
};

// One infer_segment call.
struct SvcSegment {
  std::span<const float> prompt_mel;      // [P, mels]
  std::span<const float> prompt_content;  // Whisper rows of the prompt [rows, f0_dim]
  std::span<const float> prompt_f0;       // 50 Hz, cut (or zero-padded) to P
  std::span<const float> target;          // 24 kHz PCM
  std::span<const float> target_f0;       // [G] 50 Hz: G frames are generated
  int pitch_shift = 0;
  int steps = 32;
  float cfg = 3.0f;
  std::span<const float> noise;  // [G, mels]; empty draws N(0, 1) from seed
  std::uint64_t seed = 0;
};

class Svc {
 public:
  static constexpr std::size_t k_max_samples = 24000ull * 600;
  // F0Extractor max_duration: F0 (and so every converted segment) stops here, so a longer target would come back with
  // a silent tail. Callers must not admit targets above it.
  static constexpr double k_max_f0_seconds = 300.0;

  Svc();
  ~Svc();
  Svc(const Svc&) = delete;
  Svc& operator=(const Svc&) = delete;
  Svc(Svc&&) noexcept;
  Svc& operator=(Svc&&) noexcept;

  // A converted model directory holding svc/, dit/, vocoder/, whisper/ and rmvpe/ (tools/convert_soulxsinger_weights.py).
  // storage applies to the DiT only; the Vocos vocoder, RMVPE, Whisper and the mel front end are always FP32.
  void load(const std::filesystem::path& dir, Storage storage = Storage::f32);
  void release();

  bool loaded() const noexcept;
  const SvcConfig& config() const noexcept;
  std::size_t weights_bytes() const noexcept;

  Rmvpe& rmvpe();
  Whisper& whisper();
  Dit& dit();
  Vocoder& vocoder();

  // MelSpectrogramEncoder: pcm [N] at 24 kHz -> normalized log-mel [N / hop, mels].
  std::vector<float> mel(std::span<const float> pcm);

  // F0Extractor.process on 24 kHz PCM (resampled to 16 kHz here, by librosa there) -> F0 [ceil(N / hop)] in Hz.
  std::vector<float> f0(std::span<const float> pcm);

  // WhisperEncoder.encode(pcm, sr = 24000) -> [rows, f0_dim].
  std::vector<float> content(std::span<const float> pcm);

  // content_feat + f0_encoder(f0_course) of infer_segment -> [P + G, f0_dim].
  std::vector<float> features(const SvcSegment& seg);

  // infer_segment -> audio of seg.target's length.
  std::vector<float> segment(const SvcSegment& seg);

  // infer: empty F0 spans are extracted with f0().
  SvcResult convert(std::span<const float> prompt, std::span<const float> target, const SvcOptions& options,
                    std::span<const float> prompt_f0 = {}, std::span<const float> target_f0 = {});

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// SoulXSingerSVC.f0_to_coarse: 0 where f0 <= 0, else round(60 log2(f0 / 32.70) + 1) clamped to [1, bins - 1], voiced
// bins then shifted by shift and clamped again.
std::vector<int> f0_coarse(std::span<const float> f0, int bins, int shift);

// The auto pitch shift of infer: round(12 log2(lower median voiced prompt F0 / lower median voiced target F0)), 0
// when either has no voiced frame.
int auto_shift(std::span<const float> prompt_f0, std::span<const float> target_f0);

// torchaudio.functional.resample (sinc_interp_hann, lowpass_filter_width 6, rolloff 0.99). Rate pairs whose kernel
// exceeds the work budget below (e.g. a coprime 44101 Hz source) throw std::invalid_argument before any allocation.
std::vector<float> resample(std::span<const float> pcm, int from_hz, int to_hz);

// The sinc kernel a rate pair needs: taps per output sample and the phases x taps kernel size (0 / 0 when equal).
struct ResampleCost {
  int taps = 0;
  std::size_t kernel_floats = 0;
};
ResampleCost resample_cost(int from_hz, int to_hz);
// Every standard rate from 8 to 192 kHz into 16 / 24 kHz needs <= 237 taps and <= 51520 kernel floats.
constexpr int k_max_resample_taps = 1024;
constexpr std::size_t k_max_resample_kernel = std::size_t(1) << 20;
bool resample_fits(int from_hz, int to_hz);

// F0Extractor.interpolate_f0: f0 at from_hz / from_hop for a clip of `samples` at from_hz -> linear interpolation
// (0 outside the track) onto ceil(int(seconds * to_hz) / to_hop) frames at to_hz / to_hop, capped at max_seconds.
std::vector<float> interpolate_f0(std::span<const float> f0, std::size_t samples, int from_hz, int from_hop,
                                  int to_hz, int to_hop, double max_seconds);

// build_vocal_segments: (overlap_start, overlap_end) and (start, end) seconds of each kept segment.
struct VocalSegments {
  std::vector<std::pair<double, double>> overlap;
  std::vector<std::pair<double, double>> segments;
};
VocalSegments vocal_segments(std::span<const float> f0, int rate, int uv_frames, double min_seconds,
                             double max_seconds, int overlaps = 1, bool ignore_silent = true);

}  // namespace h3::soulxsinger
