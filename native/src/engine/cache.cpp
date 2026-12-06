#include "engine/cache.h"

#include "core/log.h"
#include "core/perf.h"
#include "engine/codecs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <exception>
#include <future>
#include <stdexcept>
#include <string>
#include <thread>

namespace h3::engine {
namespace {

using Clock = std::chrono::steady_clock;
using Digest = std::array<std::uint8_t, 32>;

class Sha256 {
 public:
  template <class T>
  Sha256& update(const T& v) { return update(&v, sizeof(v)); }

  Sha256& update(const std::string& s) { return update(s.size()).update(s.data(), s.size()); }

  Sha256& update(const void* data, std::size_t bytes) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    total_ += bytes;
    if (len_ > 0) {
      const std::size_t take = std::min(bytes, 64 - len_);
      std::memcpy(buf_ + len_, p, take);
      len_ += take, p += take, bytes -= take;
      if (len_ == 64) compress(buf_), len_ = 0;
    }
    while (bytes >= 64) compress(p), p += 64, bytes -= 64;
    if (bytes > 0) std::memcpy(buf_, p, bytes), len_ = bytes;
    return *this;
  }

  Digest finish() {
    const std::uint64_t bits = total_ * 8;
    buf_[len_++] = 0x80;
    if (len_ > 56) {
      std::memset(buf_ + len_, 0, 64 - len_);
      compress(buf_);
      len_ = 0;
    }
    std::memset(buf_ + len_, 0, 56 - len_);
    for (int i = 0; i < 8; ++i) buf_[56 + i] = static_cast<std::uint8_t>(bits >> (56 - 8 * i));
    compress(buf_);
    Digest out;
    for (int i = 0; i < 8; ++i)
      for (int b = 0; b < 4; ++b) out[i * 4 + b] = static_cast<std::uint8_t>(h_[i] >> (24 - 8 * b));
    return out;
  }

 private:
  void compress(const std::uint8_t block[64]) {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (std::uint32_t(block[i * 4]) << 24) | (std::uint32_t(block[i * 4 + 1]) << 16) |
             (std::uint32_t(block[i * 4 + 2]) << 8) | std::uint32_t(block[i * 4 + 3]);
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t s1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
      const std::uint32_t t1 = h + s1 + ((e & f) ^ (~e & g)) + k[i] + w[i];
      const std::uint32_t s0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
      const std::uint32_t t2 = s0 + ((a & b) ^ (a & c) ^ (b & c));
      h = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
    }
    h_[0] += a, h_[1] += b, h_[2] += c, h_[3] += d, h_[4] += e, h_[5] += f, h_[6] += g, h_[7] += h;
  }

  std::uint32_t h_[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                         0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::uint8_t buf_[64]{};
  std::size_t len_ = 0;
  std::uint64_t total_ = 0;
};

void hash_bulk(Sha256& out, const void* data, std::size_t bytes) {
  if (bytes < (std::size_t(4) << 20)) { out.update(data, bytes); return; }
  constexpr int k_threads = 8;
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::array<Digest, k_threads> parts{};
  const std::size_t stride = (bytes + k_threads - 1) / k_threads;
  {
    std::vector<std::jthread> pool;
    pool.reserve(k_threads);
    for (int t = 0; t < k_threads; ++t) {
      const std::size_t off = std::min(bytes, std::size_t(t) * stride);
      const std::size_t len = std::min(stride, bytes - off);
      pool.emplace_back([&, t, off, len] { Sha256 h; h.update(p + off, len); parts[t] = h.finish(); });
    }
  }
  out.update(bytes);
  for (const Digest& d : parts) out.update(d);
}

std::size_t picture_bytes(int width, int height) { return std::size_t(width) * height * 3; }

}

std::array<Cache::Digest, Cache::piece_count> Cache::compute_piece_digests(
    const h3_inputs& in, const Geometry& g, const std::vector<h3_picture>& pics) const {
  std::array<Digest, piece_count> wanted{};
  Sha256 sh, gd, sd;
  sh.update(identity_).update(pics.size());
  for (std::size_t i = 0; i < pics.size(); ++i) {
    sh.update(g.sheets[i].width).update(g.sheets[i].height).update(g.sheets[i].vision_width).update(g.sheets[i].vision_height)
      .update(pics[i].width).update(pics[i].height);
    hash_bulk(sh, pics[i].rgb, picture_bytes(pics[i].width, pics[i].height));
  }
  wanted[sheet] = sh.finish();

  const std::size_t guide_rgb_bytes =
      (g.guide_frames > 0 && in.guide) ? std::size_t(g.guide_frames) * picture_bytes(in.guide_width, in.guide_height) : 0;
  gd.update(identity_).update(g.guide_frames).update(g.guide_feed_width).update(g.guide_feed_height)
    .update(g.guide_width).update(g.guide_height).update(in.guide_width).update(in.guide_height);
  if (guide_rgb_bytes > 0) hash_bulk(gd, in.guide, guide_rgb_bytes);
  wanted[guide] = gd.finish();

  const std::size_t audio_bytes =
      (in.audio && g.sound_cut > 0) ? std::size_t(g.sound_cut) * std::max(0, in.audio_channels) * sizeof(float) : 0;
  sd.update(identity_).update(g.audio_t).update(g.reference_t).update(g.reference_offset).update(g.sound_cut)
    .update(in.audio_rate).update(in.audio_channels);
  if (audio_bytes > 0) hash_bulk(sd, in.audio, audio_bytes);
  wanted[sound] = sd.finish();

  Sha256 cvd, cad;
  cvd.update(identity_).update(g.width).update(g.height).update(g.frames);
  const bool has_ff = in.first_frame != nullptr && in.first_frame_width > 0 && in.first_frame_height > 0;
  cvd.update(has_ff).update(in.first_frame_width).update(in.first_frame_height);
  if (has_ff) hash_bulk(cvd, in.first_frame, picture_bytes(in.first_frame_width, in.first_frame_height));
  const bool has_lf = in.last_frame != nullptr && in.last_frame_width > 0 && in.last_frame_height > 0;
  cvd.update(has_lf).update(in.last_frame_width).update(in.last_frame_height);
  if (has_lf) hash_bulk(cvd, in.last_frame, picture_bytes(in.last_frame_width, in.last_frame_height));
  const bool has_cv = g.cond_video_frames > 0 && in.cond_video != nullptr;
  cvd.update(has_cv).update(g.cond_video_frames).update(g.cond_video_frame_idx).update(in.cond_width).update(in.cond_height);
  if (has_cv) hash_bulk(cvd, in.cond_video, std::size_t(g.cond_video_frames) * picture_bytes(in.cond_width, in.cond_height));
  wanted[cond_video] = cvd.finish();

  const std::size_t ca_bytes =
      (in.cond_audio && g.cond_audio_cut > 0) ? std::size_t(g.cond_audio_cut) * std::max(0, in.cond_audio_channels) * sizeof(float) : 0;
  cad.update(identity_).update(g.audio_t).update(g.cond_audio_t).update(g.cond_audio_cut)
     .update(in.cond_audio_rate).update(in.cond_audio_channels);
  if (ca_bytes > 0) hash_bulk(cad, in.cond_audio, ca_bytes);
  wanted[cond_audio] = cad.finish();

  const std::uint8_t has_soundtrack = (in.audio != nullptr && g.sound_cut > 0) ? 1 : 0;
  Sha256 pr;
  pr.update(identity_).update(std::string(in.prompt)).update(has_soundtrack).update(g.width).update(g.height).update(g.frames)
    .update(wanted[sheet]).update(wanted[guide])
    .update(has_ff).update(in.first_frame_width).update(in.first_frame_height);
  if (has_ff) hash_bulk(pr, in.first_frame, picture_bytes(in.first_frame_width, in.first_frame_height));
  pr.update(has_lf).update(in.last_frame_width).update(in.last_frame_height);
  if (has_lf) hash_bulk(pr, in.last_frame, picture_bytes(in.last_frame_width, in.last_frame_height));
  wanted[prompt] = pr.finish();
  return wanted;
}

std::array<double, Cache::piece_count> Cache::load_or_encode_pieces(
    const h3_inputs& in, const Geometry& g, const std::array<bool, piece_count>& need_piece,
    const std::array<bool, piece_count>& cached, const std::array<Digest, piece_count>& wanted,
    bool is_bypass, bool run_overlap) {
  auto commit_piece = [&](int piece) {
    if (is_bypass) keys_[piece].reset();
    else keys_[piece] = wanted[piece];
  };

  std::array<double, piece_count> piece_ms{};
  auto encode_piece = [&](int piece) {
    const auto t0 = Clock::now();
    switch (piece) {
      case prompt:
        if (!encoders_.prompt) throw std::runtime_error("cache: prompt encoder is not bound");
        encoded_.prompt = encoders_.prompt(in, g);
        break;
      case sheet:
        if (!need_piece[sheet]) { encoded_.sheets.clear(); encoded_.sheet = {}; }
        else {
          if (!encoders_.sheets) throw std::runtime_error("cache: sheet encoder is not bound");
          encoded_.sheets = encoders_.sheets(in, g);
        }
        break;
      case guide:
        if (!need_piece[guide]) { encoded_.guide = {}; }
        else {
          if (!encoders_.guide) throw std::runtime_error("cache: guide encoder is not bound");
          encoded_.guide = encoders_.guide(in, g);
        }
        break;
      case sound:
        if (!need_piece[sound]) { encoded_.sound = {}; }
        else {
          if (!encoders_.sound) throw std::runtime_error("cache: sound encoder is not bound");
          encoded_.sound = encoders_.sound(in, g);
        }
        break;
      case cond_video:
        if (!need_piece[cond_video]) {
          encoded_.first_frame.reset();
          encoded_.cond_video.reset();
          encoded_.last_frame.reset();
        } else {
          if (!encoders_.cond_video) throw std::runtime_error("cache: cond_video encoder is not bound");
          CondVideoEncoded cv = encoders_.cond_video(in, g);
          encoded_.first_frame = std::move(cv.first_frame);
          encoded_.cond_video = std::move(cv.cond_video);
          encoded_.last_frame = std::move(cv.last_frame);
        }
        break;
      case cond_audio:
        if (!need_piece[cond_audio]) {
          encoded_.cond_audio.clear();
          encoded_.cond_audio_t = 0;
        } else {
          if (!encoders_.cond_audio) throw std::runtime_error("cache: cond_audio encoder is not bound");
          CondAudioEncoded ca = encoders_.cond_audio(in, g);
          encoded_.cond_audio = std::move(ca.latent);
          encoded_.cond_audio_t = ca.t;
        }
        break;
    }
    piece_ms[piece] = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    commit_piece(piece);
  };

  if (!run_overlap) {
    for (int piece = 0; piece < piece_count; ++piece)
      if (!cached[piece]) encode_piece(piece);
    return piece_ms;
  }

  perf::state().overlap_encode = true;
  if (!encoders_.prompt) throw std::runtime_error("cache: prompt encoder is not bound");
  int dev = 0;
  const bool has_dev = (cudaGetDevice(&dev) == cudaSuccess);
  struct OverlapGuard {
    OverlapGuard() { set_encode_overlap(true); }
    ~OverlapGuard() { set_encode_overlap(false); }
  } guard;

  double prompt_dur_ms = 0.0;
  auto prompt_fut = std::async(std::launch::async, [&] {
    if (has_dev) cudaSetDevice(dev);
    const auto t0 = Clock::now();
    Prompt res = encoders_.prompt(in, g);
    prompt_dur_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return res;
  });

  std::exception_ptr vae_err;
  try {
    for (int piece : {sheet, guide, sound, cond_video, cond_audio}) if (!cached[piece]) encode_piece(piece);
  } catch (...) {
    vae_err = std::current_exception();
  }

  try {
    encoded_.prompt = prompt_fut.get();
    piece_ms[prompt] = prompt_dur_ms;
    commit_piece(prompt);
  } catch (...) {
    if (vae_err) std::rethrow_exception(vae_err);
    throw;
  }
  if (vae_err) std::rethrow_exception(vae_err);
  return piece_ms;
}

Cache::Result Cache::refresh(const h3_inputs& in, const Geometry& g, bool is_bypass) {
  const std::vector<h3_picture> pics = input_sheets(in);
  if (!in.prompt) throw std::runtime_error("cache: the prompt is required");
  if (g.guide_frames > 0 && !in.guide) throw std::runtime_error("cache: guide pixels are NULL with positive guide_frames");
  if (g.cond_video_frames > 0 && !in.cond_video) throw std::runtime_error("cache: cond_video pixels are NULL with positive cond_video_frames");
  if (pics.size() != g.sheets.size()) throw std::runtime_error("cache: sheet count does not match geometry");
  for (std::size_t i = 0; i < pics.size(); ++i)
    if (!pics[i].rgb || pics[i].width <= 0 || pics[i].height <= 0)
      throw std::runtime_error("cache: every input sheet needs RGB pixels and positive size");

  std::array<bool, piece_count> cached{};
  std::array<Digest, piece_count> wanted{};
  if (!is_bypass) {
    wanted = compute_piece_digests(in, g, pics);
    for (int p = 0; p < piece_count; ++p) cached[p] = keys_[p] && *keys_[p] == wanted[p];
  }

  const bool has_sheets = !pics.empty();
  const bool has_guide = g.guide_frames > 0 && in.guide != nullptr;
  const bool has_sound = in.audio != nullptr && g.sound_cut > 0;
  const bool has_cond_video = (in.first_frame != nullptr && in.first_frame_width > 0 && in.first_frame_height > 0) ||
                              (in.last_frame != nullptr && in.last_frame_width > 0 && in.last_frame_height > 0) ||
                              (g.cond_video_frames > 0 && in.cond_video != nullptr);
  const bool has_cond_audio = in.cond_audio != nullptr && g.cond_audio_t > 0;
  const std::array<bool, piece_count> need_piece = {true, has_sheets, has_guide, has_sound, has_cond_video, has_cond_audio};
  const bool miss_prompt = !cached[prompt];
  const bool miss_sheet = has_sheets && !cached[sheet];
  const bool miss_guide = has_guide && !cached[guide];
  const bool miss_sound = has_sound && !cached[sound];
  const bool miss_cond_video = has_cond_video && !cached[cond_video];
  const bool miss_cond_audio = has_cond_audio && !cached[cond_audio];
  if ((miss_prompt || miss_sheet || miss_guide || miss_sound || miss_cond_video || miss_cond_audio) && encoders_.prepare)
    encoders_.prepare(in, g, miss_prompt, miss_sheet, miss_guide, miss_sound, miss_cond_video, miss_cond_audio);

  const bool run_overlap =
      encoders_.prepare && miss_prompt && (miss_sheet || miss_guide || miss_sound || miss_cond_video || miss_cond_audio) &&
      should_overlap_encode();
  const auto piece_ms = load_or_encode_pieces(in, g, need_piece, cached, wanted, is_bypass, run_overlap);

  const std::array<const char*, piece_count> names = {"prompt", "sheet", "guide", "sound", "cond_video", "cond_audio"};
  std::string line;
  bool is_hit = true;
  for (int piece = 0; piece < piece_count; ++piece) {
    is_hit = is_hit && cached[piece];
    line += std::string(piece ? " " : "") + names[piece] + "=" + (cached[piece] ? "hit" : "miss");
  }
  if (run_overlap) line += " overlap=on";
  log("cache", line);
  return {encoded_, is_hit, piece_ms[prompt], piece_ms[sheet], piece_ms[guide], piece_ms[sound], piece_ms[cond_video],
          piece_ms[cond_audio]};
}

}
