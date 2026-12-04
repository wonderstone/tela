#include "longcat_serve.h"

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "models/longcat/longcat_dit.h"
#include "models/longcat/longcat_lora.h"
#include "models/vae/longcat/wan_vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace h3::cli {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::pair<double, double> query_vram_mb(int device) {
  CUDA_CHECK(cudaSetDevice(device));
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  constexpr double mb = 1024.0 * 1024.0;
  return {double(free_b) / mb, double(total_b) / mb};
}

bool is_path_allowed(const fs::path& p, const std::vector<fs::path>& roots) {
  if (roots.empty()) return true;
  std::error_code ec;
  const fs::path norm = fs::weakly_canonical(p, ec);
  if (ec) return false;
  for (const fs::path& r : roots) {
    const fs::path nr = fs::weakly_canonical(r, ec);
    if (ec) continue;
    auto it_r = nr.begin();
    auto it_p = norm.begin();
    bool match = true;
    for (; it_r != nr.end(); ++it_r, ++it_p) {
      if (it_p == norm.end() || *it_p != *it_r) { match = false; break; }
    }
    if (match) return true;
  }
  return false;
}

std::vector<std::uint8_t> resize_rgb_bilinear(const std::uint8_t* src, int sw, int sh, int dw, int dh) {
  if (sw == dw && sh == dh) return std::vector<std::uint8_t>(src, src + std::size_t(sw) * sh * 3);
  std::vector<std::uint8_t> dst(std::size_t(dw) * dh * 3);
  for (int y = 0; y < dh; ++y) {
    const float sy = (y + 0.5f) * float(sh) / float(dh) - 0.5f;
    const int y0 = std::clamp(int(std::floor(sy)), 0, sh - 1);
    const int y1 = std::clamp(y0 + 1, 0, sh - 1);
    const float wy = std::clamp(sy - float(y0), 0.f, 1.f);
    for (int x = 0; x < dw; ++x) {
      const float sx = (x + 0.5f) * float(sw) / float(dw) - 0.5f;
      const int x0 = std::clamp(int(std::floor(sx)), 0, sw - 1);
      const int x1 = std::clamp(x0 + 1, 0, sw - 1);
      const float wx = std::clamp(sx - float(x0), 0.f, 1.f);
      for (int c = 0; c < 3; ++c) {
        const float v00 = src[(std::size_t(y0) * sw + x0) * 3 + c];
        const float v01 = src[(std::size_t(y0) * sw + x1) * 3 + c];
        const float v10 = src[(std::size_t(y1) * sw + x0) * 3 + c];
        const float v11 = src[(std::size_t(y1) * sw + x1) * 3 + c];
        const float v = (v00 * (1.f - wx) + v01 * wx) * (1.f - wy) + (v10 * (1.f - wx) + v11 * wx) * wy;
        dst[(std::size_t(y) * dw + x) * 3 + c] = static_cast<std::uint8_t>(std::clamp(int(std::lround(v)), 0, 255));
      }
    }
  }
  return dst;
}

void write_mp4_ffmpeg(const std::vector<std::uint8_t>& rgb, int frames, int w, int h, int fps,
                      const fs::path& audio_wav, const fs::path& out_mp4) {
  if (frames <= 0 || w <= 0 || h <= 0 || (w % 2) != 0 || (h % 2) != 0)
    throw std::runtime_error("invalid video dimensions for h264 encoding");
  if (out_mp4.has_parent_path()) fs::create_directories(out_mp4.parent_path());

  std::vector<std::string> args = {
      "ffmpeg", "-v", "error", "-y",
      "-f", "rawvideo", "-pix_fmt", "rgb24",
      "-s", std::to_string(w) + "x" + std::to_string(h),
      "-r", std::to_string(fps),
      "-i", "-",
  };
  if (!audio_wav.empty()) {
    args.insert(args.end(), {
        "-i", audio_wav.string(),
        "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-c:a", "aac", "-shortest",
    });
  } else {
    args.insert(args.end(), {"-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18"});
  }
  args.insert(args.end(), {"-movflags", "+faststart", out_mp4.string()});

  const int rc = os::run_subprocess_stdin(args, rgb.data(), std::size_t(frames) * w * h * 3);
  if (rc != 0) throw std::runtime_error("ffmpeg failed with exit code " + std::to_string(rc));
}

}  // namespace

struct LongCatServer {
  LongCatServeConfig cfg;
  int device = 0;
  cudaStream_t stream = nullptr;
  std::mutex mu;
  longcat::LongCatDiT dit;
  longcat_vae::WanVAE vae;
  longcat::LoRAWeightSet lora_a;
  longcat::LoRAWeightSet lora_b;
  std::string loaded_key;

  ~LongCatServer() {
    dit.unload();
    vae.unload();
    if (stream) cudaStreamDestroy(stream);
  }

  void ensure_loaded(const fs::path& model_dir, const fs::path& vae_path,
                     const fs::path& lora_a_p, const fs::path& lora_b_p, bool fold_lora) {
    const std::string key = model_dir.string() + "|" + vae_path.string() + "|" +
                            lora_a_p.string() + "|" + lora_b_p.string() + "|" + (fold_lora ? "1" : "0");
    if (dit.loaded && vae.loaded && loaded_key == key) return;

    CUDA_CHECK(cudaSetDevice(device));
    dit.unload();
    vae.unload();
    lora_a = longcat::LoRAWeightSet{};
    lora_b = longcat::LoRAWeightSet{};

    vae.load(vae_path, stream);
    longcat::LoadOptions lopts;
    if (fold_lora && !lora_a_p.empty() && lora_b_p.empty()) {
      lopts.fold_lora_path = lora_a_p;
      lopts.fold_lora_scale = 1.0f;
      lopts.fuse_ffn = true;
    } else {
      lopts.fuse_ffn = lora_a_p.empty() && lora_b_p.empty();
    }
    dit.load(model_dir, lopts, stream);
    if (!fold_lora && !lora_a_p.empty()) lora_a = longcat::load_lora_bf16(lora_a_p, stream);
    if (!lora_b_p.empty()) lora_b = longcat::load_lora_bf16(lora_b_p, stream);
    loaded_key = key;
  }
};

void LongCatServerDeleter::operator()(LongCatServer* p) const { delete p; }

std::unique_ptr<LongCatServer, LongCatServerDeleter> create_longcat_server(const LongCatServeConfig& cfg, int device) {
  auto srv = std::unique_ptr<LongCatServer, LongCatServerDeleter>(new LongCatServer());
  srv->cfg = cfg;
  srv->device = device;
  CUDA_CHECK(cudaSetDevice(device));
  CUDA_CHECK(cudaStreamCreate(&srv->stream));
  if (!cfg.model_dir.empty() && !cfg.vae_path.empty()) {
    srv->ensure_loaded(cfg.model_dir, cfg.vae_path, cfg.lora_a_path, cfg.lora_b_path, cfg.fold_lora);
  }
  return srv;
}

nlohmann::json longcat_health(LongCatServer& srv, int device, const std::string& gpu_name) {
  std::lock_guard<std::mutex> lk(srv.mu);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {
      {"ok", true},
      {"mode", "longcat"},
      {"gpu", gpu_name},
      {"loaded", srv.dit.loaded && srv.vae.loaded},
      {"is_v16", srv.cfg.is_v16},
      {"vram_used_mb", total_mb - free_mb},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
  };
}

nlohmann::json longcat_unload(LongCatServer& srv, int device) {
  std::lock_guard<std::mutex> lk(srv.mu);
  CUDA_CHECK(cudaSetDevice(device));
  srv.dit.unload();
  srv.vae.unload();
  srv.lora_a = longcat::LoRAWeightSet{};
  srv.lora_b = longcat::LoRAWeightSet{};
  srv.loaded_key.clear();
  CUDA_CHECK(cudaDeviceSynchronize());
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {{"ok", true}, {"unloaded", true}, {"vram_used_mb", total_mb - free_mb}, {"vram_free_mb", free_mb}};
}

nlohmann::json longcat_generate(LongCatServer& srv, const std::string& body_json, int device) {
  const auto j = nlohmann::json::parse(body_json);
  const fs::path cond_path = j.at("cond_path").get<std::string>();
  const fs::path out_mp4 = j.at("output").get<std::string>();
  const fs::path ref_image = j.value("ref_image", "");
  const fs::path audio_wav = j.value("audio_wav", "");
  const fs::path model_dir = j.contains("model_dir") ? fs::path(j["model_dir"].get<std::string>()) : srv.cfg.model_dir;
  const fs::path vae_path = j.contains("vae_path") ? fs::path(j["vae_path"].get<std::string>()) : srv.cfg.vae_path;
  const fs::path lora_a_p = j.contains("lora_a") ? fs::path(j["lora_a"].get<std::string>()) : srv.cfg.lora_a_path;
  const fs::path lora_b_p = j.contains("lora_b") ? fs::path(j["lora_b"].get<std::string>()) : srv.cfg.lora_b_path;

  for (const fs::path& p : {cond_path, out_mp4, ref_image, audio_wav, model_dir, vae_path, lora_a_p, lora_b_p}) {
    if (!p.empty() && !is_path_allowed(p, srv.cfg.allowed_roots))
      throw std::invalid_argument("path outside allowed_roots: " + p.string());
  }

  const int width = j.value("width", 480);
  const int height = j.value("height", 832);
  const int seg_frames = j.value("frames", 93);
  const int trim_frames = j.value("trim_frames", 0);
  const int fps = j.value("fps", 25);
  const int steps = j.value("steps", srv.cfg.is_v16 ? 4 : 8);
  const int mix_steps = j.value("mix_steps", 4);
  const float mix_alpha = j.value("mix_alpha", 1.0f);
  const float shift = j.value("shift", 7.0f);
  const std::uint64_t seed = j.value("seed", std::uint64_t(20261113));
  const bool fold_lora = j.value("fold_lora", srv.cfg.fold_lora);
  const bool is_v16 = j.value("is_v16", srv.cfg.is_v16);
  const std::string attn_str = j.value("attn_mode", std::string("int8_f16"));
  const int num_segments = std::max(1, j.value("num_segments", 1));
  const int num_cond_frames = j.value("num_cond_frames", 13);  // 13 frames -> 4 cond latents for avc continuation
  const bool profile = j.value("profile", false);

  if ((seg_frames - 1) % 4 != 0) throw std::invalid_argument("frames must be 1 + 4k");
  if (num_segments > 1 && (num_cond_frames - 1) % 4 != 0)
    throw std::invalid_argument("num_cond_frames must be 1 + 4k (e.g. 13)");

  std::lock_guard<std::mutex> lk(srv.mu);
  CUDA_CHECK(cudaSetDevice(device));
  const auto t0 = Clock::now();

  srv.ensure_loaded(model_dir, vae_path, lora_a_p, lora_b_p, fold_lora);
  const double load_ms = ms_since(t0);

  Safetensors cond_sf(cond_path);
  const auto text_host = read_as<__nv_bfloat16>(cond_sf, "text_emb");
  const auto audio_host = read_as<__nv_bfloat16>(cond_sf, "audio_emb");
  const int total_audio_frames = static_cast<int>(cond_sf.at("audio_emb").shape[0]);

  __nv_bfloat16* text_dev = nullptr;
  std::int32_t* mask_dev = nullptr;
  CUDA_CHECK(cudaMalloc(&text_dev, text_host.size() * 2));
  CUDA_CHECK(cudaMemcpyAsync(text_dev, text_host.data(), text_host.size() * 2, cudaMemcpyHostToDevice, srv.stream));
  if (cond_sf.has("text_mask")) {
    const TensorView& mv = cond_sf.at("text_mask");
    CUDA_CHECK(cudaMalloc(&mask_dev, mv.bytes));
    CUDA_CHECK(cudaMemcpyAsync(mask_dev, mv.data, mv.bytes, cudaMemcpyHostToDevice, srv.stream));
  }

  const int T_lat = 1 + (seg_frames - 1) / 4;
  const int H_lat = height / 8;
  const int W_lat = width / 8;
  const std::size_t lat_elems = std::size_t(16) * T_lat * H_lat * W_lat;
  const std::size_t frame_rgb_bytes = std::size_t(width) * height * 3;
  const std::size_t audio_frame_elems = 5 * 5 * 1280;

  float* latents_dev = nullptr;
  __nv_bfloat16* seg_audio_dev = nullptr;
  CUDA_CHECK(cudaMalloc(&latents_dev, lat_elems * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&seg_audio_dev, std::size_t(seg_frames) * audio_frame_elems * 2));

  std::vector<std::uint8_t> all_rgb;
  std::vector<std::uint8_t> prev_tail_rgb;
  double total_dit_ms = 0.0, total_decode_ms = 0.0, total_encode_ms = 0.0;
  longcat::ProfileStats last_prof;

  try {
    for (int seg = 0; seg < num_segments; ++seg) {
      // 1. Slice segment audio embeddings
      const int aud_start = (seg == 0) ? 0 : seg * (seg_frames - num_cond_frames);
      std::vector<__nv_bfloat16> seg_aud_host(std::size_t(seg_frames) * audio_frame_elems);
      for (int f = 0; f < seg_frames; ++f) {
        const int src_f = std::min(aud_start + f, total_audio_frames - 1);
        std::memcpy(seg_aud_host.data() + std::size_t(f) * audio_frame_elems,
                    audio_host.data() + std::size_t(src_f) * audio_frame_elems,
                    audio_frame_elems * 2);
      }
      CUDA_CHECK(cudaMemcpyAsync(seg_audio_dev, seg_aud_host.data(), seg_aud_host.size() * 2, cudaMemcpyHostToDevice, srv.stream));

      // 2. Init noise
      if (seg == 0 && cond_sf.has("init_noise")) {
        const auto& ntv = cond_sf.at("init_noise");
        if (ntv.shape.size() != 4 || ntv.shape[0] != 16 || ntv.shape[1] < T_lat ||
            ntv.shape[2] != H_lat || ntv.shape[3] != W_lat) {
          throw std::invalid_argument("init_noise shape mismatch; expected [16, >=T_lat, H_lat, W_lat]");
        }
        const std::size_t T_init = static_cast<std::size_t>(ntv.shape[1]);
        const auto nh = read_as<float>(cond_sf, "init_noise");
        const std::size_t hw_b = std::size_t(H_lat) * W_lat * sizeof(float);
        CUDA_CHECK(cudaMemcpy2DAsync(latents_dev, std::size_t(T_lat) * hw_b,
                                     nh.data(), T_init * hw_b,
                                     std::size_t(T_lat) * hw_b, 16,
                                     cudaMemcpyHostToDevice, srv.stream));
        CUDA_CHECK(cudaStreamSynchronize(srv.stream));
      } else {
        std::mt19937_64 rng(seed + static_cast<std::uint64_t>(seg));
        std::normal_distribution<float> dist(0.f, 1.f);
        std::vector<float> nh(lat_elems);
        for (float& v : nh) v = dist(rng);
        CUDA_CHECK(cudaMemcpyAsync(latents_dev, nh.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice, srv.stream));
        CUDA_CHECK(cudaStreamSynchronize(srv.stream));
      }

      // 3. Encode cond frames: seg 0 uses ref_image (1 frame -> 1 cond latent), seg > 0 uses last 13 decoded frames (4 cond latents)
      int num_cond_latents = 0;
      const auto enc_t0 = Clock::now();
      if (seg == 0 && !ref_image.empty()) {
        const engine::Picture pic = engine::read_picture(ref_image);
        const auto resized = resize_rgb_bilinear(pic.rgb.data(), pic.width, pic.height, width, height);
        float* c_lat = nullptr;
        CUDA_CHECK(cudaMalloc(&c_lat, std::size_t(16) * H_lat * W_lat * sizeof(float)));
        srv.vae.encode_rgb_u8(resized.data(), 1, height, width, c_lat, srv.stream);
        const std::size_t hw_b = std::size_t(H_lat) * W_lat * sizeof(float);
        CUDA_CHECK(cudaMemcpy2DAsync(latents_dev, std::size_t(T_lat) * hw_b, c_lat, hw_b, hw_b, 16, cudaMemcpyDeviceToDevice, srv.stream));
        CUDA_CHECK(cudaStreamSynchronize(srv.stream));
        cudaFree(c_lat);
        num_cond_latents = 1;
      } else if (seg > 0 && !prev_tail_rgb.empty()) {
        const int c_lat_t = 1 + (num_cond_frames - 1) / 4;  // 4 for 13 frames
        float* c_lat = nullptr;
        CUDA_CHECK(cudaMalloc(&c_lat, std::size_t(16) * c_lat_t * H_lat * W_lat * sizeof(float)));
        srv.vae.encode_rgb_u8(prev_tail_rgb.data(), num_cond_frames, height, width, c_lat, srv.stream);
        const std::size_t row_b = std::size_t(c_lat_t) * H_lat * W_lat * sizeof(float);
        const std::size_t dst_pitch = std::size_t(T_lat) * H_lat * W_lat * sizeof(float);
        CUDA_CHECK(cudaMemcpy2DAsync(latents_dev, dst_pitch, c_lat, row_b, row_b, 16, cudaMemcpyDeviceToDevice, srv.stream));
        CUDA_CHECK(cudaStreamSynchronize(srv.stream));
        cudaFree(c_lat);
        num_cond_latents = c_lat_t;
      }
      total_encode_ms += ms_since(enc_t0);

      // 4. Sample DiT
      longcat::SampleRequest sreq;
      sreq.T_lat = T_lat;
      sreq.H_lat = H_lat;
      sreq.W_lat = W_lat;
      sreq.num_cond_latents = num_cond_latents;
      sreq.steps = steps;
      sreq.use_distill = true;
      sreq.is_v16 = is_v16;
      sreq.shift = shift;
      sreq.attn_mode = (attn_str == "bf16") ? longcat::AttnMode::bf16
                       : (attn_str == "int8") ? longcat::AttnMode::int8
                                              : longcat::AttnMode::int8_f16;
      sreq.lora_a = srv.lora_a.empty() ? nullptr : &srv.lora_a;
      sreq.lora_b = srv.lora_b.empty() ? nullptr : &srv.lora_b;
      sreq.mix_steps = mix_steps;
      sreq.mix_alpha = mix_alpha;
      sreq.profile = profile;

      last_prof = srv.dit.sample(latents_dev, text_dev, mask_dev, seg_audio_dev, seg_frames, sreq, srv.stream);
      total_dit_ms += last_prof.total_dit_ms;

      // 5. Decode co-resident Wan 3D VAE
      srv.dit.scratch_arena.release();
      const auto dec_t0 = Clock::now();
      const int max_dec = (num_segments == 1 && trim_frames > 0) ? trim_frames : 0;
      const auto seg_rgb = srv.vae.decode_to_rgb_u8(latents_dev, T_lat, H_lat, W_lat, srv.stream, max_dec);
      total_decode_ms += ms_since(dec_t0);

      // Save tail frames for next avc continuation segment
      if (seg + 1 < num_segments) {
        const std::size_t tail_off = std::size_t(seg_frames - num_cond_frames) * frame_rgb_bytes;
        prev_tail_rgb.assign(seg_rgb.begin() + static_cast<std::ptrdiff_t>(tail_off), seg_rgb.end());
      }
      const int skip_f = (seg == 0) ? 0 : num_cond_frames;
      all_rgb.insert(all_rgb.end(),
                     seg_rgb.begin() + static_cast<std::ptrdiff_t>(std::size_t(skip_f) * frame_rgb_bytes),
                     seg_rgb.end());
    }

    const int total_gen_frames = static_cast<int>(all_rgb.size() / frame_rgb_bytes);
    const int out_frames = (trim_frames > 0 && trim_frames < total_gen_frames) ? trim_frames : total_gen_frames;
    write_mp4_ffmpeg(all_rgb, out_frames, width, height, fps, audio_wav, out_mp4);

    cudaFree(text_dev);
    if (mask_dev) cudaFree(mask_dev);
    cudaFree(latents_dev);
    cudaFree(seg_audio_dev);

    const auto [free_mb, total_mb] = query_vram_mb(device);
    return {
        {"ok", true},
        {"output", out_mp4.string()},
        {"width", width},
        {"height", height},
        {"segments", num_segments},
        {"frames_generated", total_gen_frames},
        {"frames_delivered", out_frames},
        {"steps", steps},
        {"is_v16", is_v16},
        {"load_ms", load_ms},
        {"encode_ms", total_encode_ms},
        {"dit_total_ms", total_dit_ms},
        {"decode_ms", total_decode_ms},
        {"wall_ms", ms_since(t0)},
        {"vram_used_mb", total_mb - free_mb},
    };
  } catch (...) {
    cudaFree(text_dev);
    if (mask_dev) cudaFree(mask_dev);
    cudaFree(latents_dev);
    cudaFree(seg_audio_dev);
    throw;
  }
}

}  // namespace h3::cli
