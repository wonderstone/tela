#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace h3::music3 {

// Architecture constants matching MiniMax Music 3 checkpoint contract.
inline constexpr int kArVocabFull = 200000;
inline constexpr int kArHidden = 4096;
inline constexpr int kArLayers = 36;
inline constexpr int kArQHeads = 32;
inline constexpr int kArKvHeads = 8;
inline constexpr int kArHeadDim = 128;
inline constexpr int kArInter = 12288;
inline constexpr float kArRmsEps = 1e-6f;
inline constexpr double kArRopeTheta = 1000000.0;
inline constexpr int kMaxPromptTokens = 5000;
inline constexpr int kMaxAudioFrames = 9000;
inline constexpr double kArFrameRate = 25.0;
inline constexpr float kDefaultArCfgScale = 1.5f;
inline constexpr int kDefaultArTopK = 50;

inline constexpr int kDepthLayers = 4;
inline constexpr int kDepthHeads = 16;
inline constexpr int kDepthHeadDim = 256;
inline constexpr int kDepthInter = 6144;
inline constexpr int kDepthPosMax = 16;
inline constexpr int kNumCodebooks = 8;
inline constexpr int kAudioVocab = 1024;
inline constexpr int kC0Vocab = 16384;

inline constexpr int kImStart = 151644;
inline constexpr int kImEnd = 151645;
inline constexpr int kAudioCfg = 151654;
inline constexpr int kAudioStart = 151669;
inline constexpr int kAudioEnd = 151670;
inline constexpr int kCaptionStart = 151671;
inline constexpr int kCaptionEnd = 151672;
inline constexpr int kLyricsStart = 151673;
inline constexpr int kLyricsEnd = 151674;
inline constexpr int kAudioCodeOffset = 151675;

inline constexpr int kCondOutDim = 2048;
inline constexpr int kDitInChannels = 128;
inline constexpr int kDitConcatChannels = 2 * kDitInChannels + kCondOutDim;  // 2304
inline constexpr int kDitLayers = 36;
inline constexpr int kDitHeads = 32;
inline constexpr int kDitHeadDim = 64;
inline constexpr int kDitInnerDim = kDitHeads * kDitHeadDim;  // 2048
inline constexpr int kDitRotaryDim = 32;
inline constexpr int kDitFourierDim = 256;
inline constexpr int kDitInter = 8192;
inline constexpr float kDitLnEps = 1e-5f;

inline constexpr int kDitChunkFrames = 200;
inline constexpr int kDitChunkHop = 100;
inline constexpr int kOverlapLatentLength = 172;
inline constexpr int kCropLeftLatent = 86;
inline constexpr int kCropRightLatent = 344 - 86;  // 258
inline constexpr int kDefaultSteps = 30;
inline constexpr float kDefaultDitCfgScale = 1.7f;

inline constexpr int kSampleRate = 44100;
inline constexpr int kLatentHop = 512;

// Text prompt preparation matching MiniMax Music 3 ComfyUI/Diffusers contract.
std::string clean_caption(std::string_view caption);
std::string normalize_lyrics(std::string_view lyrics);
std::string build_prompt(std::string_view caption, std::string_view lyrics);

// Deterministic frame count helper: max(1, int(frames * 44100 / 24000 * 960 / 512)).
int latent_length_for_frames(int audio_frames);

// ComfyUI-compatible Blake2b-64 seed derivation for Music 3 AR stage.
std::uint64_t derive_music3_seed(std::uint64_t seed, std::string_view tag);

struct ModelPaths {
  std::filesystem::path text_encoder;  // minimax_music3_text_encoder_pruned_int8_convrot.safetensors
  std::filesystem::path dit;           // minimax_music3_dit_int8_convrot.safetensors
  std::filesystem::path vocoder;       // minimax_music3_dav.safetensors
  int device = 0;
  int max_ar_seq = 6144;
  bool preload_all = true;
};

}  // namespace h3::music3
