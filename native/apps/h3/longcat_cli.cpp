#include "longcat_cli.h"

#include "core/check.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "models/longcat/longcat_dit.h"
#include "models/longcat/longcat_lora.h"
#include "models/vae/longcat/wan_vae.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace h3::cli {
namespace {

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
        const float v0 = v00 * (1.f - wx) + v01 * wx;
        const float v1 = v10 * (1.f - wx) + v11 * wx;
        const float v = v0 * (1.f - wy) + v1 * wy;
        dst[(std::size_t(y) * dw + x) * 3 + c] = static_cast<std::uint8_t>(std::clamp(int(std::lround(v)), 0, 255));
      }
    }
  }
  return dst;
}

void write_mp4_via_ffmpeg(const std::vector<std::uint8_t>& rgb, int frames, int w, int h, int fps,
                          const fs::path& audio_wav, const fs::path& out_mp4) {
  if (out_mp4.has_parent_path()) fs::create_directories(out_mp4.parent_path());
  const fs::path raw_path = out_mp4.string() + ".raw.rgb24";
  {
    std::ofstream f(raw_path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write raw rgb file: " + raw_path.string());
    const std::size_t bytes = std::size_t(frames) * w * h * 3;
    f.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(bytes));
    if (!f) throw std::runtime_error("failed writing raw rgb frames");
  }

  std::string cmd = "ffmpeg -y -f rawvideo -pix_fmt rgb24 -s " + std::to_string(w) + "x" + std::to_string(h) +
                    " -r " + std::to_string(fps) + " -i \"" + raw_path.string() + "\"";
  if (!audio_wav.empty()) {
    cmd += " -i \"" + audio_wav.string() + "\" -c:v libx264 -pix_fmt yuv420p -crf 18 -c:a aac -shortest";
  } else {
    cmd += " -c:v libx264 -pix_fmt yuv420p -crf 18";
  }
  cmd += " \"" + out_mp4.string() + "\"";
  const int rc = std::system(cmd.c_str());
  std::error_code ec;
  fs::remove(raw_path, ec);
  if (rc != 0) throw std::runtime_error("ffmpeg failed with exit code " + std::to_string(rc));
}

}  // namespace

int run_longcat(const std::vector<std::string>& args) {
  fs::path model_dir, vae_path, lora_path, lora_b_path, cond_path, ref_image, audio_wav, out_mp4, out_latents, metrics_json;
  int width = 480, height = 832, frames = 93, trim_frames = 0, fps = 25, steps = 8, mix_steps = 4;
  float shift = 7.0f, mix_alpha = 1.0f;
  std::uint64_t seed = 20261113;
  bool fold_lora = false, is_v16 = false, profile = false;
  std::string attn_str = "int8_f16";

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= args.size()) throw std::runtime_error("missing value for " + a);
      return args[++i];
    };
    if (a == "--model-dir") model_dir = next();
    else if (a == "--vae") vae_path = next();
    else if (a == "--lora") lora_path = next();
    else if (a == "--lora-b") lora_b_path = next();
    else if (a == "--cond") cond_path = next();
    else if (a == "--ref-image") ref_image = next();
    else if (a == "--audio-wav") audio_wav = next();
    else if (a == "-o" || a == "--output") out_mp4 = next();
    else if (a == "--out-latents") out_latents = next();
    else if (a == "--metrics-json") metrics_json = next();
    else if (a == "--width") width = std::stoi(next());
    else if (a == "--height") height = std::stoi(next());
    else if (a == "--frames") frames = std::stoi(next());
    else if (a == "--trim-frames") trim_frames = std::stoi(next());
    else if (a == "--fps") fps = std::stoi(next());
    else if (a == "--steps") steps = std::stoi(next());
    else if (a == "--mix-steps") mix_steps = std::stoi(next());
    else if (a == "--mix-alpha") mix_alpha = std::stof(next());
    else if (a == "--shift") shift = std::stof(next());
    else if (a == "--seed") seed = std::stoull(next());
    else if (a == "--fold-lora") fold_lora = true;
    else if (a == "--v16") is_v16 = true;
    else if (a == "--profile") profile = true;
    else if (a == "--attn") attn_str = next();
    else throw std::runtime_error("longcat: unknown flag " + a);
  }

  if (model_dir.empty() || vae_path.empty() || cond_path.empty() || out_mp4.empty())
    throw std::runtime_error("usage: tela longcat --model-dir <dir> --vae <vae> --cond <cond.safetensors> [-o out.mp4] [--ref-image img.png] [--lora dmd.safetensors] [--fold-lora] [--audio-wav a.wav] [--steps 8] [--frames 93] [--trim-frames 75] [--width 480] [--height 832] [--seed 20261113] [--profile]");

  if ((frames - 1) % 4 != 0) throw std::runtime_error("longcat: --frames must be 1 + 4k (e.g. 93 or 77)");
  if (width % 16 != 0 || height % 16 != 0) throw std::runtime_error("longcat: width and height must be multiples of 16");

  const int T_lat = 1 + (frames - 1) / 4;
  const int H_lat = height / 8;
  const int W_lat = width / 8;

  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  const auto wall_t0 = std::chrono::steady_clock::now();

  // 1. Load conditioning safetensors (text_emb, text_mask, audio_emb, optional init_noise)
  Safetensors cond_sf(cond_path);
  const auto text_host = read_as<__nv_bfloat16>(cond_sf, "text_emb");
  const auto audio_host = read_as<__nv_bfloat16>(cond_sf, "audio_emb");
  const TensorView& av = cond_sf.at("audio_emb");
  const int T_vid = static_cast<int>(av.shape[0]);

  __nv_bfloat16* text_dev = nullptr;
  __nv_bfloat16* audio_dev = nullptr;
  std::int32_t* mask_dev = nullptr;
  CUDA_CHECK(cudaMalloc(&text_dev, text_host.size() * 2));
  CUDA_CHECK(cudaMemcpyAsync(text_dev, text_host.data(), text_host.size() * 2, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMalloc(&audio_dev, audio_host.size() * 2));
  CUDA_CHECK(cudaMemcpyAsync(audio_dev, audio_host.data(), audio_host.size() * 2, cudaMemcpyHostToDevice, stream));
  if (cond_sf.has("text_mask")) {
    const TensorView& mv = cond_sf.at("text_mask");
    const std::size_t n = mv.bytes / sizeof(std::int32_t);
    CUDA_CHECK(cudaMalloc(&mask_dev, n * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(mask_dev, mv.data, n * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  }

  // 2. Load Wan 3D VAE & encode reference image (if provided)
  const auto vae_load_t0 = std::chrono::steady_clock::now();
  longcat_vae::WanVAE vae;
  vae.load(vae_path, stream);
  const double vae_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vae_load_t0).count();

  const std::size_t lat_elems = std::size_t(16) * T_lat * H_lat * W_lat;
  float* latents_dev = nullptr;
  CUDA_CHECK(cudaMalloc(&latents_dev, lat_elems * sizeof(float)));

  // Initialize noise (either from cond.safetensors["init_noise"] for exact PyTorch seed parity, or mt19937 normal)
  if (cond_sf.has("init_noise")) {
    const auto noise_host = read_as<float>(cond_sf, "init_noise");
    if (noise_host.size() != lat_elems)
      throw std::runtime_error("longcat: init_noise size mismatch with [16, T_lat, H_lat, W_lat]");
    CUDA_CHECK(cudaMemcpyAsync(latents_dev, noise_host.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  } else {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> norm(0.f, 1.f);
    std::vector<float> noise_host(lat_elems);
    for (float& v : noise_host) v = norm(rng);
    CUDA_CHECK(cudaMemcpyAsync(latents_dev, noise_host.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  }

  double encode_ms = 0.0;
  int num_cond_latents = 0;
  if (!ref_image.empty()) {
    const auto enc_t0 = std::chrono::steady_clock::now();
    const engine::Picture pic = engine::read_picture(ref_image);
    const std::vector<std::uint8_t> resized = resize_rgb_bilinear(pic.rgb.data(), pic.width, pic.height, width, height);
    float* ref_lat_dev = nullptr;
    CUDA_CHECK(cudaMalloc(&ref_lat_dev, std::size_t(16) * H_lat * W_lat * sizeof(float)));
    vae.encode_rgb_u8(resized.data(), 1, height, width, ref_lat_dev, stream);
    // Copy ref_lat_dev [16, 1, H_lat, W_lat] into latents_dev[:, 0, :, :]
    const std::size_t hw_bytes = std::size_t(H_lat) * W_lat * sizeof(float);
    CUDA_CHECK(cudaMemcpy2DAsync(latents_dev, std::size_t(T_lat) * hw_bytes,
                                 ref_lat_dev, hw_bytes, hw_bytes, 16, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaFree(ref_lat_dev);
    num_cond_latents = 1;
    encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - enc_t0).count();
  }

  // 3. Load LongCat DiT + LoRA
  const auto dit_load_t0 = std::chrono::steady_clock::now();
  longcat::LongCatDiT dit;
  longcat::LoadOptions lopts;
  if (fold_lora && !lora_path.empty() && lora_b_path.empty()) {
    lopts.fold_lora_path = lora_path;
    lopts.fold_lora_scale = 1.0f;
    lopts.fuse_ffn = true;
  } else {
    lopts.fuse_ffn = lora_path.empty() && lora_b_path.empty();
  }
  dit.load(model_dir, lopts, stream);

  longcat::LoRAWeightSet lora_a, lora_b;
  if (!fold_lora && !lora_path.empty()) lora_a = longcat::load_lora_bf16(lora_path, stream);
  if (!lora_b_path.empty()) lora_b = longcat::load_lora_bf16(lora_b_path, stream);
  const double dit_load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dit_load_t0).count();

  // 4. Sample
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
  sreq.lora_a = lora_a.empty() ? nullptr : &lora_a;
  sreq.lora_b = lora_b.empty() ? nullptr : &lora_b;
  sreq.mix_steps = mix_steps;
  sreq.mix_alpha = mix_alpha;
  sreq.profile = profile;

  const longcat::ProfileStats prof = dit.sample(latents_dev, text_dev, mask_dev, audio_dev, T_vid, sreq, stream);

  if (!out_latents.empty()) {
    std::vector<float> lat_host(lat_elems);
    CUDA_CHECK(cudaMemcpy(lat_host.data(), latents_dev, lat_elems * sizeof(float), cudaMemcpyDeviceToHost));
    TensorView lv{Dtype::f32, {16, T_lat, H_lat, W_lat}, reinterpret_cast<const std::byte*>(lat_host.data()), lat_elems * 4};
    std::vector<std::pair<std::string, TensorView>> items{{"latents", lv}};
    write_safetensors(out_latents, items);
  }

  // 5. Decode via co-resident Wan 3D VAE (release DiT scratch arena first, keep DiT weights resident!)
  dit.scratch_arena.release();
  const auto dec_t0 = std::chrono::steady_clock::now();
  const std::vector<std::uint8_t> rgb = vae.decode_to_rgb_u8(latents_dev, T_lat, H_lat, W_lat, stream, trim_frames);
  const double decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - dec_t0).count();

  const int out_frames = (trim_frames > 0 && trim_frames < frames) ? trim_frames : frames;
  write_mp4_via_ffmpeg(rgb, out_frames, width, height, fps, audio_wav, out_mp4);

  const double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();

  nlohmann::json report = {
      {"status", "ok"},
      {"output", out_mp4.string()},
      {"width", width},
      {"height", height},
      {"frames_generated", frames},
      {"frames_delivered", out_frames},
      {"steps", steps},
      {"fold_lora", fold_lora},
      {"is_v16", is_v16},
      {"attn_mode", attn_str},
      {"vae_load_ms", vae_load_ms},
      {"dit_load_ms", dit_load_ms},
      {"encode_ms", encode_ms},
      {"dit_total_ms", prof.total_dit_ms},
      {"dit_per_step_ms", steps > 0 ? prof.total_dit_ms / steps : 0.0},
      {"self_attn_ms", prof.self_attn_ms},
      {"text_cross_ms", prof.text_cross_ms},
      {"audio_cross_ms", prof.audio_cross_ms},
      {"ffn_ms", prof.ffn_ms},
      {"other_ms", prof.other_ms},
      {"decode_ms", decode_ms},
      {"wall_ms", wall_ms},
      {"vram_used_mb", prof.vram_used_mb},
  };
  std::printf("%s\n", report.dump(2).c_str());
  if (!metrics_json.empty()) {
    std::ofstream mf(metrics_json, std::ios::trunc);
    mf << report.dump(2) << "\n";
  }

  cudaFree(text_dev);
  cudaFree(audio_dev);
  if (mask_dev) cudaFree(mask_dev);
  cudaFree(latents_dev);
  cudaStreamDestroy(stream);
  return 0;
}

}  // namespace h3::cli
