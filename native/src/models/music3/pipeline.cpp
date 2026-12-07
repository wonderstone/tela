#include "models/music3/pipeline.h"

#include "core/check.h"

#include <cctype>
#include <chrono>
#include <stdexcept>
#include <string>

namespace h3::music3 {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

bool same_path_ci(const std::filesystem::path& a, const std::filesystem::path& b) {
  if (a.empty() && b.empty()) return true;
  if (a.empty() != b.empty()) return false;
#ifdef _WIN32
  std::string sa = a.lexically_normal().string();
  std::string sb = b.lexically_normal().string();
  for (char& c : sa) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  for (char& c : sb) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return sa == sb;
#else
  return a.lexically_normal() == b.lexically_normal();
#endif
}

std::filesystem::path canonical_req_file(const std::filesystem::path& p, const char* label) {
  if (p.empty()) throw std::runtime_error(std::string("music3: missing ") + label + " checkpoint path");
  std::error_code ec;
  if (!std::filesystem::exists(p, ec)) {
    throw std::runtime_error(std::string("music3: ") + label + " checkpoint not found: " + p.string());
  }
  return std::filesystem::weakly_canonical(p, ec);
}

double used_vram_mb(int dev) {
  CUDA_CHECK(cudaSetDevice(dev));
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0);
}

}  // namespace

Music3Pipeline::~Music3Pipeline() {
  unload();
  if (stream_ != nullptr) {
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

void Music3Pipeline::ensure_stream() {
  CUDA_CHECK(cudaSetDevice(cfg_.device));
  if (stream_ == nullptr) CUDA_CHECK(cudaStreamCreate(&stream_));
}

void Music3Pipeline::configure(const ModelPaths& paths) {
  ModelPaths next = paths;
  next.text_encoder = canonical_req_file(paths.text_encoder, "text_encoder");
  next.dit = canonical_req_file(paths.dit, "dit");
  next.vocoder = canonical_req_file(paths.vocoder, "vocoder");

  if (configured_ && cfg_.device == next.device) {
    if (!same_path_ci(cfg_.text_encoder, next.text_encoder) || cfg_.max_ar_seq != next.max_ar_seq) ar_.release();
    if (!same_path_ci(cfg_.dit, next.dit)) dit_.release();
    if (!same_path_ci(cfg_.vocoder, next.vocoder)) dav_.release();
  } else {
    unload();
  }
  cfg_ = std::move(next);
  configured_ = true;
}

void Music3Pipeline::unload() {
  ar_.release();
  dit_.release();
  dav_.release();
}

void Music3Pipeline::ensure_ar() {
  if (!ar_.loaded()) ar_.load(cfg_.text_encoder, cfg_.max_ar_seq, stream_);
}

void Music3Pipeline::ensure_dit() {
  if (!dit_.loaded()) dit_.load(cfg_.dit, stream_);
}

void Music3Pipeline::ensure_dav() {
  if (!dav_.loaded()) dav_.load(cfg_.vocoder, stream_);
}

void Music3Pipeline::preload() {
  if (!configured_) throw std::runtime_error("music3: pipeline not configured");
  ensure_stream();
  // Load DiT + DAV + AR sequentially (~11.4 GB weights + KV/scratch fits resident on 24 GB)
  ensure_dav();
  ensure_dit();
  ensure_ar();
}

Music3Result Music3Pipeline::generate(const Music3Request& req) {
  if (!configured_) throw std::runtime_error("music3: pipeline not configured");
  if (req.caption.empty()) throw std::invalid_argument("music3: caption is required");
  ensure_stream();

  const auto t0 = Clock::now();
  ensure_ar();
  ensure_dit();
  ensure_dav();

  double peak_mb = used_vram_mb(cfg_.device);

  const std::string lyrics = req.lyrics.empty() ? std::string("[Instrumental]") : req.lyrics;
  const auto ar_res = ar_.generate(req.caption, lyrics, req.max_duration, req.seed,
                                   req.ar_cfg_scale, req.ar_top_k, stream_);
  peak_mb = std::max(peak_mb, used_vram_mb(cfg_.device));

  const auto lat_res = dit_.generate_latents(ar_res.d_frame_hiddens, ar_res.num_frames,
                                             req.steps, req.cfg_scale, req.seed, stream_);
  peak_mb = std::max(peak_mb, used_vram_mb(cfg_.device));

  const auto tv0 = Clock::now();
  auto audio = dav_.decode_chunks(lat_res.chunks_planar, lat_res.chunk_lens, stream_);
  const double vocoder_ms = ms_since(tv0);
  peak_mb = std::max(peak_mb, used_vram_mb(cfg_.device));

  Music3Result out;
  out.audio = std::move(audio);
  out.ar_frames = ar_res.num_frames;
  out.dit_chunks = static_cast<int>(lat_res.chunk_lens.size());
  out.duration_seconds = static_cast<double>(out.audio.frames) / static_cast<double>(kSampleRate);
  out.tokenize_ms = ar_res.tokenize_ms;
  out.prefill_ms = ar_res.prefill_ms;
  out.ar_decode_ms = ar_res.decode_ms;
  out.cond_ms = lat_res.cond_ms;
  out.dit_ms = lat_res.dit_ms;
  out.vocoder_ms = vocoder_ms;
  out.total_ms = ms_since(t0);
  out.peak_vram_mb = peak_mb;
  return out;
}

}  // namespace h3::music3
