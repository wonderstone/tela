#include "models/ltx23/ltx23_pipeline.h"

#include "core/check.h"
#include "core/gguf.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::ltx23 {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

std::vector<std::uint8_t> capture_proc_bounded(const std::vector<std::string>& args, std::size_t max_bytes,
                                             int timeout_ms = 120000) {
  os::Process proc(args, false, true, false);
  std::vector<std::uint8_t> data = proc.read_all_bounded(max_bytes, timeout_ms);
  const int rc = proc.finish();
  if (rc != 0) throw std::runtime_error("ltx23 media: command failed (" + args.front() + ")");
  return data;
}

double probe_media_duration_s(const std::filesystem::path& path) {
  try {
    const std::vector<std::uint8_t> txt = capture_proc_bounded(
        {"ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1",
         path.string()},
        4096u, 30000);
    const std::string s(txt.begin(), txt.end());
    const double dur = std::strtod(s.c_str(), nullptr);
    return (std::isfinite(dur) && dur > 0.0) ? dur : 0.0;
  } catch (...) {
    return 0.0;
  }
}

struct ScopedStagedInput {
  std::filesystem::path path;
  ~ScopedStagedInput() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

ScopedStagedInput stage_authorized_input(const std::filesystem::path& src,
                                         const std::vector<std::filesystem::path>& allowed_read_roots,
                                         std::size_t max_bytes = std::size_t(512) << 20) {
  // Handle-bound read inside allowed_read_roots so ffmpeg/ffprobe never reopen user pathnames (#2).
  const std::vector<std::byte> raw = os::read_regular_file_bounded(src, max_bytes, allowed_read_roots);
  const std::filesystem::path tmp_dir = std::filesystem::temp_directory_path();
  std::random_device rd;
  const std::string ext = parse::ascii_lower(src.extension().string());
  const std::string safe_ext = (!ext.empty() && ext.size() <= 8) ? ext : ".bin";
  const std::filesystem::path staged =
      tmp_dir / ("ltx23_in_" + std::to_string(os::process_id()) + "_" + std::to_string(rd()) + safe_ext);
  os::write_exclusive_file_in_roots(staged, {tmp_dir}, raw.data(), raw.size());
  return ScopedStagedInput{staged};
}

std::vector<std::uint8_t> load_media_resized_rgb24(const std::filesystem::path& path, int target_w, int target_h,
                                                   float fps, int max_frames, bool from_tail, int crf,
                                                   int default_cap_frames = 481,
                                                   const std::vector<std::filesystem::path>& allowed_read_roots = {}) {
  const ScopedStagedInput staged = stage_authorized_input(path, allowed_read_roots);
  const int eff_cap = (max_frames > 0) ? max_frames : std::max(1, default_cap_frames);
  const std::string ext = parse::ascii_lower(path.extension().string());
  const bool is_img = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp");

  std::string vf = "scale=" + std::to_string(target_w) + ":" + std::to_string(target_h) + ":flags=lanczos";
  if (!is_img) {
    vf = "fps=" + std::to_string(fps) + "," + vf;
  }

  std::vector<std::string> args = {"ffmpeg", "-v", "error", "-nostdin"};
  if (!is_img && from_tail && max_frames > 0) {
    const double dur = probe_media_duration_s(staged.path);
    const double need_sec = (static_cast<double>(max_frames) / std::max(1.0f, fps)) + 4.0;
    if (dur > need_sec) {
      args.insert(args.end(), {"-ss", std::to_string(dur - need_sec)});
    }
  }
  args.insert(args.end(), {"-i", staged.path.string(), "-vf", vf});
  if (is_img) {
    args.insert(args.end(), {"-frames:v", "1"});
  } else if (!from_tail) {
    args.insert(args.end(), {"-frames:v", std::to_string(eff_cap)});
  } else {
    // Bounded tail safety window prevents multi-hour decoding even when duration probe is unavailable.
    const double tail_cap_sec = (static_cast<double>(eff_cap) / std::max(1.0f, fps)) + 8.0;
    args.insert(args.end(), {"-t", std::to_string(tail_cap_sec), "-frames:v", std::to_string(eff_cap * 4)});
  }
  args.insert(args.end(), {"-f", "rawvideo", "-pix_fmt", "rgb24", "-"});

  const std::size_t frame_bytes = std::size_t(target_w) * target_h * 3u;
  const std::size_t hard_cap_bytes = frame_bytes * static_cast<std::size_t>(is_img ? 1 : eff_cap * 4 + 16);
  std::vector<std::uint8_t> rgb = capture_proc_bounded(args, hard_cap_bytes);

  if (rgb.empty() || (rgb.size() % frame_bytes) != 0) {
    throw std::runtime_error("ltx23 media: invalid decoded frame bytes for " + path.string());
  }
  int n_frames = static_cast<int>(rgb.size() / frame_bytes);
  if (eff_cap > 0 && n_frames > eff_cap) {
    if (from_tail) {
      rgb.erase(rgb.begin(), rgb.end() - std::ptrdiff_t(eff_cap) * frame_bytes);
    } else {
      rgb.resize(std::size_t(eff_cap) * frame_bytes);
    }
    n_frames = eff_cap;
  }

  if (crf > 0) {
    // Optional H264 CRF compression preprocess matching ComfyUI LTXVPreprocess.
    std::random_device rd;
    const std::filesystem::path tmp_mp4 =
        std::filesystem::temp_directory_path() /
        ("ltx23_pre_" + std::to_string(os::process_id()) + "_" + std::to_string(rd()) + ".mp4");
    std::vector<std::string> enc_args = {
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", std::to_string(target_w) + "x" + std::to_string(target_h),
        "-r", std::to_string(fps), "-i", "-",
        "-c:v", "libx264", "-crf", std::to_string(crf), "-pix_fmt", "yuv420p", tmp_mp4.string()};
    const int rc = os::run_subprocess_stdin(enc_args, rgb.data(), rgb.size());
    if (rc == 0) {
      std::vector<std::uint8_t> redec = capture_proc_bounded(
          {"ffmpeg", "-v", "error", "-nostdin", "-i", tmp_mp4.string(), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"},
          rgb.size() + frame_bytes);
      std::error_code ec;
      std::filesystem::remove(tmp_mp4, ec);
      if (redec.size() == rgb.size()) rgb = std::move(redec);
    } else {
      std::error_code ec;
      std::filesystem::remove(tmp_mp4, ec);
    }
  }
  return rgb;
}

std::vector<float> load_mask_resized_f32(const std::filesystem::path& path, int h_lat, int w_lat,
                                         const std::vector<std::filesystem::path>& allowed_read_roots = {}) {
  const ScopedStagedInput staged = stage_authorized_input(path, allowed_read_roots, std::size_t(64) << 20);
  const std::vector<std::uint8_t> gray = capture_proc_bounded(
      {"ffmpeg", "-v", "error", "-nostdin", "-i", staged.path.string(),
       "-vf", "scale=" + std::to_string(w_lat) + ":" + std::to_string(h_lat) + ":flags=bilinear",
       "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "gray", "-"},
      std::size_t(h_lat) * w_lat + 64u);
  if (gray.size() != std::size_t(h_lat) * w_lat) {
    throw std::runtime_error("ltx23 media: mask resize byte count mismatch");
  }
  std::vector<float> out(gray.size());
  for (std::size_t i = 0; i < gray.size(); ++i) out[i] = static_cast<float>(gray[i]) / 255.0f;
  return out;
}

std::vector<float> sample_standard_normal(std::size_t n, std::uint64_t seed, std::uint64_t stream_tag) {
  std::vector<float> out(n);
  auto next_u32 = [](std::uint64_t s) -> std::uint32_t {
    s += 0x9E3779B97F4A7C15ull;
    s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ull;
    s = (s ^ (s >> 27)) * 0x94D049BB133111EBull;
    s ^= (s >> 31);
    return static_cast<std::uint32_t>(s >> 32);
  };
  constexpr float k_two_pi = 6.28318530717958647692f;
  for (std::size_t i = 0; i < n; i += 2) {
    const std::uint64_t key = seed ^ (stream_tag * 0x9E3779B97F4A7C15ull) ^ (i * 0xD2B74407B1CE6E93ull);
    const float u1 = std::max((static_cast<float>(next_u32(key)) + 0.5f) * (1.0f / 4294967296.0f), 1e-7f);
    const float u2 = (static_cast<float>(next_u32(key ^ 0xA5A5A5A55A5A5A5Aull)) + 0.5f) * (1.0f / 4294967296.0f);
    const float mag = std::sqrt(-2.0f * std::log(u1));
    out[i] = mag * std::cos(k_two_pi * u2);
    if (i + 1 < n) out[i + 1] = mag * std::sin(k_two_pi * u2);
  }
  return out;
}

std::vector<float> video_lat_to_tokens(const VideoLatent& lat) {
  const int vox = lat.t * lat.h * lat.w;
  std::vector<float> tok(lat.data.size());
  for (int v = 0; v < vox; ++v) {
    for (int c = 0; c < lat.channels; ++c) {
      tok[std::size_t(v) * lat.channels + c] = lat.data[std::size_t(c) * vox + v];
    }
  }
  return tok;
}

VideoLatent tokens_to_video_lat(const float* tokens, int t, int h, int w, int channels = 128) {
  VideoLatent lat;
  lat.channels = channels;
  lat.t = t;
  lat.h = h;
  lat.w = w;
  const int vox = t * h * w;
  lat.data.resize(std::size_t(channels) * vox);
  for (int v = 0; v < vox; ++v) {
    for (int c = 0; c < channels; ++c) {
      lat.data[std::size_t(c) * vox + v] = tokens[std::size_t(v) * channels + c];
    }
  }
  return lat;
}

std::vector<float> audio_lat_to_tokens(const AudioLatent& lat) {
  std::vector<float> tok(lat.data.size());
  for (int t = 0; t < lat.t; ++t) {
    for (int c = 0; c < lat.channels; ++c) {
      tok[std::size_t(t) * lat.channels + c] = lat.data[std::size_t(c) * lat.t + t];
    }
  }
  return tok;
}

AudioLatent tokens_to_audio_lat(const float* tokens, int t, int channels = 128) {
  AudioLatent lat;
  lat.channels = channels;
  lat.t = t;
  lat.data.resize(std::size_t(channels) * t);
  for (int tt = 0; tt < t; ++tt) {
    for (int c = 0; c < channels; ++c) {
      lat.data[std::size_t(c) * t + tt] = tokens[std::size_t(tt) * channels + c];
    }
  }
  return lat;
}

void build_audio_coords(int t_start_idx, int a_tok, int sample_rate, int hop_len, int downsample,
                        std::vector<double>& cs, std::vector<double>& ce) {
  const double hop_sec = static_cast<double>(hop_len) / static_cast<double>(sample_rate);
  cs.reserve(cs.size() + a_tok);
  ce.reserve(ce.size() + a_tok);
  for (int i = 0; i < a_tok; ++i) {
    const int idx = t_start_idx + i;
    const double s0 = (idx * downsample - (downsample - 1)) * hop_sec;
    const double s1 = (idx * downsample + 1) * hop_sec;
    cs.push_back(idx >= 0 ? std::max(0.0, s0) : s0);
    ce.push_back(idx >= 0 ? std::max(0.0, s1) : s1);
  }
}

void euler_combine_and_step(std::vector<float>& x, const std::vector<float>& v_cond,
                            const std::vector<float>& v_uncond, float cfg, const std::vector<float>& v_stg,
                            float stg_scale, const std::vector<float>& v_mod, float mod_scale, float sigma,
                            float sigma_next, const std::vector<float>& denoise_mask, int n_tokens, int channels,
                            float eta, std::uint64_t step_seed) {
  const float dt = sigma_next - sigma;
  for (int t = 0; t < n_tokens; ++t) {
    const float m = denoise_mask[static_cast<std::size_t>(t)];
    if (m <= 0.0f) continue;
    for (int c = 0; c < channels; ++c) {
      const std::size_t i = std::size_t(t) * channels + c;
      const float xi = x[i];
      const float x0_c = xi - sigma * v_cond[i];
      float den = x0_c;
      if (!v_uncond.empty() && cfg != 1.0f) {
        const float x0_u = xi - sigma * v_uncond[i];
        den += (cfg - 1.0f) * (x0_c - x0_u);
      }
      if (!v_stg.empty() && stg_scale != 0.0f) {
        const float x0_s = xi - sigma * v_stg[i];
        den += stg_scale * (x0_c - x0_s);
      }
      if (!v_mod.empty() && mod_scale > 1.0f) {
        const float x0_m = xi - sigma * v_mod[i];
        den += (mod_scale - 1.0f) * (x0_c - x0_m);
      }
      const float v_comb = (sigma > 0.0f) ? ((xi - den) / sigma) : v_cond[i];
      x[i] = xi + v_comb * dt * m;
    }
  }
  if (eta > 0.0f && sigma_next > 0.0f) {
    const std::vector<float> eps = sample_standard_normal(x.size(), step_seed, 0x777u);
    const float noise_scale = eta * std::sqrt(std::max(0.0f, sigma_next * sigma_next));
    for (int t = 0; t < n_tokens; ++t) {
      const float m = denoise_mask[static_cast<std::size_t>(t)];
      for (int c = 0; c < channels; ++c) {
        const std::size_t i = std::size_t(t) * channels + c;
        x[i] = x[i] + noise_scale * m * eps[i];
      }
    }
  }
}

bool loras_equal(const std::vector<LoraSpec>& a, const std::vector<LoraSpec>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (a[i].path != b[i].path || std::abs(a[i].strength - b[i].strength) > 1e-6f) return false;
  }
  return true;
}

}  // namespace

struct Ltx23Pipeline::Impl {
  PipelineLoadOptions opt;
  Ltx23ModelConfig cfg;
  Gemma3TextEncoder text_enc;
  VideoVae vae_v;
  AudioVaeVocoder vae_a;
  AvDitModel dit_m;
  std::unique_ptr<LatentUpsampler> up_spatial;
  std::unique_ptr<LatentUpsampler> up_temporal;

  std::unique_ptr<LoraHostStack> lora_host = std::make_unique<LoraHostStack>();
  std::unique_ptr<LoraDeviceStack> lora_dev = std::make_unique<LoraDeviceStack>();
  std::vector<LoraSpec> active_loras;

  void apply_loras(const std::vector<LoraSpec>& specs, cudaStream_t stream) {
    if (loras_equal(specs, active_loras)) return;
    std::vector<LoraSpec> next_specs = specs;  // Prepare key before commit so swap is strictly noexcept (#9).
    auto next_host = std::make_unique<LoraHostStack>();
    auto next_dev = std::make_unique<LoraDeviceStack>();
    if (!next_specs.empty()) {
      next_host->load(next_specs, cfg.dit.num_layers);
      dit_m.validate_lora_stack(*next_host);
      next_dev->upload(*next_host, stream);
    }
    lora_dev.swap(next_dev);
    lora_host.swap(next_host);
    active_loras.swap(next_specs);
  }

  // Injects inplace I2VA / FL2VA / Multi-Keyframe and prepares extra AddGuide tokens.
  void prepare_guides(const std::vector<GuideSpec>& guides, int t_lat, int h_lat, int w_lat, int pix_w, int pix_h,
                      float fps, float sigma0, std::vector<float>& base_v_tok, std::vector<float>& mask_v,
                      std::vector<float>& extra_v_tok, std::vector<double>& ex_cs_t, std::vector<double>& ex_cs_h,
                      std::vector<double>& ex_cs_w, std::vector<double>& ex_ce_t, std::vector<double>& ex_ce_h,
                      std::vector<double>& ex_ce_w, std::vector<float>& ex_mask_v, int& out_guide_start,
                      std::vector<float>& out_guide_log_w, cudaStream_t stream,
                      const std::vector<std::filesystem::path>& allowed_read_roots = {}) {
    const int default_ds = lora_host->reference_downscale_factor();
    const int base_vox = t_lat * h_lat * w_lat;
    const int pix_frames = 1 + 8 * (t_lat - 1);
    out_guide_start = base_vox;

    for (const GuideSpec& g : guides) {
      if (g.media_path.empty() || g.strength <= 0.0f) continue;
      if (g.inplace) {
        const int max_src = (g.max_frames > 0) ? g.max_frames : 1;
        const std::vector<std::uint8_t> rgb =
            load_media_resized_rgb24(g.media_path, pix_w, pix_h, fps, max_src, g.from_tail, g.crf, pix_frames,
                                     allowed_read_roots);
        const int raw_f = static_cast<int>(rgb.size() / (std::size_t(pix_w) * pix_h * 3u));
        // Trim video guide to valid T = 1 + 8*k pixel frames for causal VAE.
        const int enc_f = (raw_f <= 1) ? 1 : (1 + ((raw_f - 1) / 8) * 8);
        VideoLatent g_lat = vae_v.encode(rgb.data(), enc_f, pix_h, pix_w, stream);

        const int lat_t0 = compute_inplace_guide_start_latent(g.frame_idx, g.end_anchored, g.from_tail, g_lat.t,
                                                              pix_frames, t_lat);
        std::vector<float> sp_mask;
        if (!g.mask_path.empty()) sp_mask = load_mask_resized_f32(g.mask_path, h_lat, w_lat, allowed_read_roots);

        const int vox_g = g_lat.t * h_lat * w_lat;
        const std::vector<float> g_tok = video_lat_to_tokens(g_lat);
        for (int lt = 0; lt < g_lat.t; ++lt) {
          const int dst_lt = lat_t0 + lt;
          if (dst_lt < 0 || dst_lt >= t_lat) continue;
          for (int lh = 0; lh < h_lat; ++lh) {
            for (int lw = 0; lw < w_lat; ++lw) {
              const float mval = sp_mask.empty() ? 1.0f : sp_mask[std::size_t(lh) * w_lat + lw];
              const float w_str = std::clamp(g.strength * mval, 0.0f, 1.0f);
              const int src_v = (lt * h_lat + lh) * w_lat + lw;
              const int dst_v = (dst_lt * h_lat + lh) * w_lat + lw;
              const float target_m = 1.0f - w_str;
              mask_v[static_cast<std::size_t>(dst_v)] = std::min(mask_v[static_cast<std::size_t>(dst_v)], target_m);
              for (int c = 0; c < 128; ++c) {
                const float noise_val = base_v_tok[std::size_t(dst_v) * 128u + c];
                const float clean_val = g_tok[std::size_t(src_v) * 128u + c];
                // Rectified flow mix at starting sigma0: clean when m=0, clean*(1-sigma0)+noise*sigma0 when m=1.
                const float blended = clean_val * (1.0f - sigma0 * target_m) + noise_val * (sigma0 * target_m);
                base_v_tok[std::size_t(dst_v) * 128u + c] =
                    w_str * blended + (1.0f - w_str) * noise_val;
              }
            }
          }
        }
        (void)vox_g;
        continue;
      }

      // LTXVAddGuide: dilated spatial size w_g/h_g + optional causal throwaway frame + GuideAttentionMask.
      const int eff_ds = (g.downscale_factor > 0) ? g.downscale_factor : default_ds;
      const int g_pix_w = std::max(32, pix_w / eff_ds);
      const int g_pix_h = std::max(32, pix_h / eff_ds);
      std::vector<std::uint8_t> rgb = load_media_resized_rgb24(g.media_path, g_pix_w, g_pix_h, fps, g.max_frames,
                                                               g.from_tail, g.crf, pix_frames, allowed_read_roots);
      int raw_f = static_cast<int>(rgb.size() / (std::size_t(g_pix_w) * g_pix_h * 3u));
      const int norm_idx = normalize_frame_index(g.frame_idx, pix_frames);
      const bool use_causal_fix = (norm_idx != 0 && raw_f > 1);
      if (use_causal_fix) {
        // Prepend 1 copy of frame 0 matching ComfyUI LTXVAddGuide causal latent frame shift, then slice latent frame 0.
        const std::size_t fbytes = std::size_t(g_pix_w) * g_pix_h * 3u;
        std::vector<std::uint8_t> padded(fbytes + rgb.size());
        std::memcpy(padded.data(), rgb.data(), fbytes);
        std::memcpy(padded.data() + fbytes, rgb.data(), rgb.size());
        rgb = std::move(padded);
        raw_f += 1;
      }
      const int enc_f = (raw_f <= 1) ? 1 : (1 + ((raw_f - 1) / 8) * 8);
      VideoLatent g_lat = vae_v.encode(rgb.data(), enc_f, g_pix_h, g_pix_w, stream);
      int start_lat = 0;
      if (use_causal_fix && g_lat.t > 1) start_lat = 1;

      const int keep_t = g_lat.t - start_lat;
      const int g_vox = keep_t * g_lat.h * g_lat.w;
      const int span_pix = (start_lat == 0) ? (1 + (keep_t - 1) * 8) : (keep_t * 8);
      const int f_offset = compute_add_guide_frame_offset(g.frame_idx, g.end_anchored, pix_frames, span_pix);

      build_video_coords(keep_t, g_lat.h, g_lat.w, f_offset, eff_ds, fps, start_lat == 0, ex_cs_t, ex_cs_h, ex_cs_w,
                         ex_ce_t, ex_ce_h, ex_ce_w);
      std::vector<float> sp_mask;
      if (!g.mask_path.empty()) sp_mask = load_mask_resized_f32(g.mask_path, g_lat.h, g_lat.w, allowed_read_roots);

      const int in_vox = g_lat.t * g_lat.h * g_lat.w;
      for (int lt = start_lat; lt < g_lat.t; ++lt) {
        for (int lh = 0; lh < g_lat.h; ++lh) {
          for (int lw = 0; lw < g_lat.w; ++lw) {
            const float mval = sp_mask.empty() ? 1.0f : sp_mask[std::size_t(lh) * g_lat.w + lw];
            const float eff_str = std::clamp(g.strength * mval, 0.0f, 1.0f);
            ex_mask_v.push_back(1.0f - eff_str);
            out_guide_log_w.push_back((eff_str >= 0.9999f) ? 0.0f : std::log(std::max(eff_str, 1e-4f)));
            const int v = (lt * g_lat.h + lh) * g_lat.w + lw;
            for (int c = 0; c < 128; ++c) {
              extra_v_tok.push_back(g_lat.data[std::size_t(c) * in_vox + v]);
            }
          }
        }
      }
      (void)g_vox;
    }
  }

  void run_sampling_stage(std::vector<float>& v_lat_tok, int t_lat, int h_lat, int w_lat, float fps,
                          const std::vector<float>& v_mask_base, const std::vector<float>& extra_v_tok,
                          const std::vector<double>& ex_cs_t, const std::vector<double>& ex_cs_h,
                          const std::vector<double>& ex_cs_w, const std::vector<double>& ex_ce_t,
                          const std::vector<double>& ex_ce_h, const std::vector<double>& ex_ce_w,
                          const std::vector<float>& ex_mask_v, int guide_start,
                          const std::vector<float>& guide_log_w, std::vector<float>& a_lat_tok, int a_tok_base,
                          const std::vector<float>& a_mask_base, const std::vector<float>& ref_a_tok, int ref_a_len,
                          const EncodedPrompt& pos_ctx, const EncodedPrompt& neg_ctx,
                          const std::vector<float>& sigmas, const SamplerSpec& samp, int stage_idx,
                          const std::function<void(int, int, std::string_view)>& progress, cudaStream_t stream) {
    // Build combined video + guide sequence coords and audio + ref_audio sequence coords.
    std::vector<double> cs_t, cs_h, cs_w, ce_t, ce_h, ce_w;
    build_video_coords(t_lat, h_lat, w_lat, 0, 1, fps, true, cs_t, cs_h, cs_w, ce_t, ce_h, ce_w);
    const int base_v = static_cast<int>(cs_t.size());
    cs_t.insert(cs_t.end(), ex_cs_t.begin(), ex_cs_t.end());
    cs_h.insert(cs_h.end(), ex_cs_h.begin(), ex_cs_h.end());
    cs_w.insert(cs_w.end(), ex_cs_w.begin(), ex_cs_w.end());
    ce_t.insert(ce_t.end(), ex_ce_t.begin(), ex_ce_t.end());
    ce_h.insert(ce_h.end(), ex_ce_h.begin(), ex_ce_h.end());
    ce_w.insert(ce_w.end(), ex_ce_w.begin(), ex_ce_w.end());

    const int tot_v = static_cast<int>(cs_t.size());
    std::vector<double> v_coords_start(std::size_t(3) * tot_v);
    std::vector<double> v_coords_end(std::size_t(3) * tot_v);
    std::memcpy(v_coords_start.data(), cs_t.data(), std::size_t(tot_v) * sizeof(double));
    std::memcpy(v_coords_start.data() + tot_v, cs_h.data(), std::size_t(tot_v) * sizeof(double));
    std::memcpy(v_coords_start.data() + 2 * tot_v, cs_w.data(), std::size_t(tot_v) * sizeof(double));
    std::memcpy(v_coords_end.data(), ce_t.data(), std::size_t(tot_v) * sizeof(double));
    std::memcpy(v_coords_end.data() + tot_v, ce_h.data(), std::size_t(tot_v) * sizeof(double));
    std::memcpy(v_coords_end.data() + 2 * tot_v, ce_w.data(), std::size_t(tot_v) * sizeof(double));

    std::vector<float> cur_v(std::size_t(tot_v) * 128u);
    std::memcpy(cur_v.data(), v_lat_tok.data(), v_lat_tok.size() * sizeof(float));
    if (!extra_v_tok.empty()) {
      std::memcpy(cur_v.data() + std::size_t(base_v) * 128u, extra_v_tok.data(), extra_v_tok.size() * sizeof(float));
    }
    std::vector<float> tot_v_mask = v_mask_base;
    tot_v_mask.insert(tot_v_mask.end(), ex_mask_v.begin(), ex_mask_v.end());

    // Audio sequence: [ref_audio negative time tokens] followed by [target audio tokens]
    const int a_ds = cfg.audio_vae.ch_mult.size() > 1 ? 4 : 1;
    std::vector<double> a_cs, a_ce;
    if (ref_a_len > 0) {
      build_audio_coords(-ref_a_len, ref_a_len, cfg.audio_vae.sample_rate, cfg.audio_vae.hop_length, a_ds, a_cs, a_ce);
    }
    build_audio_coords(0, a_tok_base, cfg.audio_vae.sample_rate, cfg.audio_vae.hop_length, a_ds, a_cs, a_ce);
    const int tot_a = static_cast<int>(a_cs.size());
    std::vector<float> cur_a(std::size_t(tot_a) * 128u, 0.0f);
    std::vector<float> tot_a_mask(static_cast<std::size_t>(tot_a), 0.0f);
    if (ref_a_len > 0) {
      std::memcpy(cur_a.data(), ref_a_tok.data(), ref_a_tok.size() * sizeof(float));
    }
    std::memcpy(cur_a.data() + std::size_t(ref_a_len) * 128u, a_lat_tok.data(), a_lat_tok.size() * sizeof(float));
    std::memcpy(tot_a_mask.data() + ref_a_len, a_mask_base.data(), a_mask_base.size() * sizeof(float));

    const int n_steps = static_cast<int>(sigmas.size()) - 1;
    std::vector<float> t_v(static_cast<std::size_t>(tot_v));
    std::vector<float> t_a(static_cast<std::size_t>(tot_a));
    const LoraDeviceStack* l_ptr = lora_dev->empty() ? nullptr : lora_dev.get();

    for (int step = 0; step < n_steps; ++step) {
      const float sigma = sigmas[static_cast<std::size_t>(step)];
      const float sigma_next = sigmas[static_cast<std::size_t>(step + 1)];
      if (progress) progress(step, n_steps, stage_idx == 1 ? "dit_stage1" : "dit_stage2");

      for (int i = 0; i < tot_v; ++i) t_v[static_cast<std::size_t>(i)] = sigma * tot_v_mask[static_cast<std::size_t>(i)];
      for (int i = 0; i < tot_a; ++i) t_a[static_cast<std::size_t>(i)] = sigma * tot_a_mask[static_cast<std::size_t>(i)];

      auto make_inp = [&](const EncodedPrompt& ctx, bool a2v, std::span<const int> stg) -> DitForwardInput {
        DitForwardInput di;
        di.video_latents_f32 = cur_v.data();
        di.video_coords_start = v_coords_start.data();
        di.video_coords_end = v_coords_end.data();
        di.video_timesteps = t_v.data();
        di.v_tokens = tot_v;
        di.video_context_bf16 = ctx.video_context_bf16.data();
        di.v_context_len = ctx.seq_len;
        di.audio_latents_f32 = cur_a.data();
        di.audio_coords_start = a_cs.data();
        di.audio_coords_end = a_ce.data();
        di.audio_timesteps = t_a.data();
        di.a_tokens = tot_a;
        di.audio_context_bf16 = ctx.audio_context_bf16.data();
        di.a_context_len = ctx.seq_len;
        di.v_guide_start = guide_start;
        di.v_guide_log_weights = guide_log_w;
        di.run_a2v_cross_attn = a2v;
        di.skip_stg_blocks = stg;
        return di;
      };

      const DitForwardOutput cond = dit_m.forward(make_inp(pos_ctx, true, {}), l_ptr, stream);

      DitForwardOutput uncond, stg_out, mod_out;
      if (samp.video_cfg > 1.0f || samp.audio_cfg > 1.0f) {
        uncond = dit_m.forward(make_inp(neg_ctx, true, {}), l_ptr, stream);
      }
      if (samp.stg_scale > 0.0f && !samp.stg_blocks.empty()) {
        stg_out = dit_m.forward(make_inp(pos_ctx, true, samp.stg_blocks), l_ptr, stream);
      }
      if (samp.modality_scale > 1.0f) {
        mod_out = dit_m.forward(make_inp(pos_ctx, false, {}), l_ptr, stream);
      }

      euler_combine_and_step(cur_v, cond.video_vel_f32, uncond.video_vel_f32, samp.video_cfg, stg_out.video_vel_f32,
                             samp.stg_scale, mod_out.video_vel_f32, samp.modality_scale, sigma, sigma_next, tot_v_mask,
                             tot_v, 128, samp.eta, samp.seed + static_cast<std::uint64_t>(step * 17 + 1));
      euler_combine_and_step(cur_a, cond.audio_vel_f32, uncond.audio_vel_f32, samp.audio_cfg, stg_out.audio_vel_f32,
                             samp.stg_scale, mod_out.audio_vel_f32, samp.modality_scale, sigma, sigma_next, tot_a_mask,
                             tot_a, 128, samp.eta, samp.seed + static_cast<std::uint64_t>(step * 17 + 2));
    }
    if (progress) progress(n_steps, n_steps, stage_idx == 1 ? "dit_stage1" : "dit_stage2");

    std::memcpy(v_lat_tok.data(), cur_v.data(), v_lat_tok.size() * sizeof(float));
    std::memcpy(a_lat_tok.data(), cur_a.data() + std::size_t(ref_a_len) * 128u, a_lat_tok.size() * sizeof(float));
  }
};

Ltx23Pipeline::Ltx23Pipeline() = default;
Ltx23Pipeline::~Ltx23Pipeline() = default;

void Ltx23Pipeline::load(const PipelineLoadOptions& opt) {
  auto imp = std::make_unique<Impl>();
  imp->opt = opt;
  const std::filesystem::path& aux_path =
      opt.aux_safetensors_path.empty() ? opt.dit_path : opt.aux_safetensors_path;

  {
    Safetensors st_aux(aux_path);
    const auto& meta = st_aux.metadata();
    imp->cfg = meta.count("config") ? parse_ltx23_config_json(meta.at("config")) : default_ltx23_config();
  }

  imp->text_enc.load(opt.gemma_path, aux_path, opt.tokenizer_path, imp->cfg, opt.vram_budget_bytes);
  imp->vae_v.load(aux_path, imp->cfg.video_vae);
  imp->vae_a.load(aux_path, imp->cfg.audio_vae, imp->cfg.vocoder);
  if (!opt.spatial_upscaler_path.empty()) {
    imp->up_spatial = std::make_unique<LatentUpsampler>();
    imp->up_spatial->load(opt.spatial_upscaler_path, UpsamplerKind::spatial);
  }
  if (!opt.temporal_upscaler_path.empty()) {
    imp->up_temporal = std::make_unique<LatentUpsampler>();
    imp->up_temporal->load(opt.temporal_upscaler_path, UpsamplerKind::temporal);
  }
  imp->dit_m.load(opt.dit_path, imp->cfg, opt.precision, opt.vram_budget_bytes);
  impl_ = std::move(imp);
}

void Ltx23Pipeline::unload() {
  if (!impl_) return;
  impl_->lora_dev->clear();
  impl_->lora_host->clear();
  impl_->dit_m.release();
  impl_->text_enc.release_all();
  impl_->vae_v.release();
  impl_->vae_a.release();
  if (impl_->up_spatial) impl_->up_spatial->release();
  if (impl_->up_temporal) impl_->up_temporal->release();
  impl_.reset();
}

bool Ltx23Pipeline::is_loaded() const noexcept { return impl_ != nullptr; }

PipelineRuntimeStats Ltx23Pipeline::stats() const noexcept {
  PipelineRuntimeStats s;
  if (!impl_) return s;
  s.loaded = true;
  s.precision = impl_->dit_m.active_precision();
  s.resident_blocks = impl_->dit_m.resident_block_count();
  s.streamed_blocks = impl_->dit_m.streamed_block_count();
  s.resident_vram_bytes = impl_->dit_m.resident_vram_bytes();
  s.has_spatial_upscaler = (impl_->up_spatial != nullptr && impl_->up_spatial->is_loaded());
  s.has_temporal_upscaler = (impl_->up_temporal != nullptr && impl_->up_temporal->is_loaded());
  return s;
}

const Ltx23ModelConfig& Ltx23Pipeline::config() const {
  if (!impl_) throw std::runtime_error("ltx23 pipeline: not loaded");
  return impl_->cfg;
}

Gemma3TextEncoder& Ltx23Pipeline::text_encoder() { return impl_->text_enc; }
VideoVae& Ltx23Pipeline::video_vae() { return impl_->vae_v; }
AudioVaeVocoder& Ltx23Pipeline::audio_vae() { return impl_->vae_a; }
AvDitModel& Ltx23Pipeline::dit() { return impl_->dit_m; }
LatentUpsampler* Ltx23Pipeline::spatial_upsampler() { return impl_->up_spatial.get(); }
LatentUpsampler* Ltx23Pipeline::temporal_upsampler() { return impl_->up_temporal.get(); }

void Ltx23Pipeline::validate_request(const Ltx23GenerateRequest& req, const std::filesystem::path& output_path) {
  if (req.prompt.empty()) {
    throw std::invalid_argument("ltx23: prompt must be non-empty");
  }
  if (req.width < 64 || req.height < 64 || req.width > 4096 || req.height > 4096 || (req.width % 32) != 0 ||
      (req.height % 32) != 0 || static_cast<std::int64_t>(req.width) * req.height > 2304LL * 2304LL) {
    throw std::invalid_argument("ltx23: width/height must be in [64, 4096], multiples of 32, and <= 2304x2304 pixels");
  }
  if (req.frames < 1 || req.frames > 481 || ((req.frames - 1) % 8 != 0)) {
    throw std::invalid_argument("ltx23: frames must satisfy 1 <= frames <= 481 and (frames - 1) % 8 == 0");
  }
  if (!std::isfinite(req.fps) || req.fps < 1.0f || req.fps > 120.0f) {
    throw std::invalid_argument("ltx23: fps must be finite in [1.0, 120]");
  }
  if (req.sampler.steps < 1 || req.sampler.steps > 200 || !std::isfinite(req.sampler.video_cfg) ||
      req.sampler.video_cfg < 0.0f || !std::isfinite(req.sampler.audio_cfg) || req.sampler.audio_cfg < 0.0f ||
      !std::isfinite(req.sampler.stg_scale) || req.sampler.stg_scale < 0.0f ||
      !std::isfinite(req.sampler.modality_scale) || req.sampler.modality_scale < 0.0f ||
      !std::isfinite(req.sampler.eta) || req.sampler.eta < 0.0f) {
    throw std::invalid_argument("ltx23: invalid or non-finite sampler parameter");
  }
  if (!req.sampler.manual_sigmas.empty()) {
    const auto& ms = req.sampler.manual_sigmas;
    if (ms.size() < 2 || ms.size() > 201) {
      throw std::invalid_argument("ltx23: manual_sigmas requires [2, 201] entries (steps bounded <= 200)");
    }
    for (float s : ms) {
      if (!std::isfinite(s) || s < 0.0f) {
        throw std::invalid_argument("ltx23: manual_sigmas must be finite and non-negative");
      }
    }
    if (ms.front() <= 0.0f || std::abs(ms.back()) > 1e-6f) {
      throw std::invalid_argument("ltx23: manual_sigmas must start > 0 and terminate at 0.0");
    }
    for (std::size_t i = 0; i + 1 < ms.size(); ++i) {
      if (ms[i] < ms[i + 1]) {
        throw std::invalid_argument("ltx23: manual_sigmas must be non-increasing");
      }
    }
  }
  if (req.guides.size() > 32 || req.loras.size() > 16 || req.stage2_loras.size() > 16) {
    throw std::invalid_argument("ltx23: guides/loras count exceeds limit");
  }
  if (!req.ref_audio_path.empty() && req.ref_audio_strength > 0.0f && std::abs(req.ref_audio_strength - 1.0f) > 1e-4f) {
    throw std::invalid_argument("ltx23: ref_audio_strength only supports 0.0 (disabled) or 1.0 (ID-LoRA reference)");
  }
  if (!std::isfinite(req.cond_audio_strength) || req.cond_audio_strength < 0.0f || req.cond_audio_strength > 1.0f ||
      !std::isfinite(req.ref_audio_strength) || req.ref_audio_strength < 0.0f || req.ref_audio_strength > 1.0f) {
    throw std::invalid_argument("ltx23: audio conditioning strengths must be finite in [0, 1]");
  }
  for (const GuideSpec& g : req.guides) {
    if (!std::isfinite(g.strength) || g.strength < 0.0f || g.strength > 1.0f) {
      throw std::invalid_argument("ltx23: guide strength must be finite in [0, 1]");
    }
    if (g.max_frames < 0 || g.max_frames > 481 || g.crf < 0 || g.crf > 51 ||
        g.downscale_factor < 0 || g.downscale_factor > 4) {
      throw std::invalid_argument("ltx23: guide parameter out of range");
    }
    (void)normalize_frame_index(g.frame_idx, req.frames);
  }
  const bool do_sp_up_b = req.two_stage_upsample && req.upsample_spatial;
  const bool do_tm_up_b = req.two_stage_upsample && req.upsample_temporal;
  const int w1_b = do_sp_up_b ? (req.width / 2) : req.width;
  const int h1_b = do_sp_up_b ? (req.height / 2) : req.height;
  const int f1_b = (do_tm_up_b && req.frames > 1) ? (1 + (req.frames - 1) / 2) : req.frames;
  const std::int64_t base_v1_budget =
      static_cast<std::int64_t>((f1_b - 1) / 8 + 1) * (h1_b / 32) * (w1_b / 32);
  const std::int64_t base_v2_budget =
      static_cast<std::int64_t>((req.frames - 1) / 8 + 1) * (req.height / 32) * (req.width / 32);
  std::int64_t appended_v1_budget = 0;
  for (const GuideSpec& g : req.guides) {
    if (g.media_path.empty() || g.strength <= 0.0f || g.inplace) continue;
    const int ds = (g.downscale_factor > 0) ? g.downscale_factor : 1;
    const std::int64_t gh = std::max<std::int64_t>(1, (h1_b / ds) / 32);
    const std::int64_t gw = std::max<std::int64_t>(1, (w1_b / ds) / 32);
    // Explicit max_frames > 0 is honored directly by decode; max_frames == 0 defaults to Stage-1 target f1_b (#3).
    const int g_frames = (g.max_frames > 0) ? g.max_frames : f1_b;
    const std::int64_t gt = (g_frames - 1) / 8 + 1;
    appended_v1_budget += gt * gh * gw;
  }
  if (base_v1_budget <= 0 || base_v2_budget <= 0 || base_v1_budget + appended_v1_budget > 65536LL ||
      base_v2_budget > 65536LL) {
    throw std::invalid_argument("ltx23: stage latent token count (base + appended guides) exceeds 65536 budget");
  }
  const double audio_sec_budget = static_cast<double>(req.frames) / static_cast<double>(req.fps);
  if (audio_sec_budget > 60.0) {
    throw std::invalid_argument("ltx23: total output duration exceeds 60s sample budget");
  }
  const int a_tok_budget = audio_latent_frames_for_video(req.frames, req.fps);
  if (a_tok_budget > 4096) {
    throw std::invalid_argument("ltx23: audio latent token count exceeds 4096 budget");
  }
  if (req.two_stage_upsample) {
    if (!req.upsample_spatial && !req.upsample_temporal) {
      throw std::invalid_argument("ltx23: two_stage_upsample requires upsample_spatial and/or upsample_temporal");
    }
    if (req.upsample_spatial && ((req.width % 64) != 0 || (req.height % 64) != 0)) {
      throw std::invalid_argument("ltx23: two_stage spatial upsample requires target width/height divisible by 64");
    }
    if (req.upsample_temporal && (req.frames <= 1 || ((req.frames - 1) % 16 != 0))) {
      throw std::invalid_argument("ltx23: two_stage temporal upsample requires frames > 1 and (frames - 1) % 16 == 0");
    }
  }
  if (!output_path.empty()) {
    const std::string ext = parse::ascii_lower(output_path.extension().string());
    const bool is_img_out = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp");
    if (req.frames == 1 && !is_img_out) {
      throw std::invalid_argument("ltx23: single-frame outputs require .png/.jpg/.webp extension");
    }
    if (req.frames > 1 && ext != ".mp4") {
      throw std::invalid_argument("ltx23: multi-frame video outputs require .mp4 extension");
    }
  }
}

Ltx23Result Ltx23Pipeline::generate(const Ltx23GenerateRequest& req,
                                    std::function<void(int, int, std::string_view)> progress) {
  if (!impl_) throw std::runtime_error("ltx23 pipeline: not loaded");
  validate_request(req);

  const auto t_start = Clock::now();
  Ltx23Result out;
  out.fps = req.fps;

  if (req.two_stage_upsample && req.upsample_spatial && (!impl_->up_spatial || !impl_->up_spatial->is_loaded())) {
    throw std::runtime_error("ltx23: two_stage spatial upsample requested but no spatial upsampler is loaded");
  }
  if (req.two_stage_upsample && req.upsample_temporal && (!impl_->up_temporal || !impl_->up_temporal->is_loaded())) {
    throw std::runtime_error("ltx23: two_stage temporal upsample requested but no temporal upsampler is loaded");
  }
  const bool do_sp_up = req.two_stage_upsample && req.upsample_spatial;
  const bool do_tm_up = req.two_stage_upsample && req.upsample_temporal;
  const int w1 = do_sp_up ? (req.width / 2) : req.width;
  const int h1 = do_sp_up ? (req.height / 2) : req.height;
  const int f1 = (do_tm_up && req.frames > 1) ? (1 + (req.frames - 1) / 2) : req.frames;
  const float fps1 = (do_tm_up && req.frames > 1) ? (req.fps * 0.5f) : req.fps;

  const int t_lat1 = (f1 - 1) / 8 + 1;
  const int h_lat1 = h1 / 32;
  const int w_lat1 = w1 / 32;
  const int base_v1 = t_lat1 * h_lat1 * w_lat1;
  const int a_tok1 = audio_latent_frames_for_video(req.frames, req.fps, impl_->cfg.audio_vae.sample_rate,
                                                   impl_->cfg.audio_vae.hop_length, 4);

  cudaStream_t stream = nullptr;

  // 1. Encode prompts (uncond skipped when CFG == 1.0 across both video and audio).
  const auto t_enc0 = Clock::now();
  const EncodedPrompt pos_ctx = impl_->text_enc.encode(req.prompt, true, stream);
  EncodedPrompt neg_ctx;
  if (req.sampler.video_cfg > 1.0f || req.sampler.audio_cfg > 1.0f) {
    neg_ctx = impl_->text_enc.encode(req.negative_prompt, true, stream);
  } else {
    neg_ctx = pos_ctx;
  }
  out.timing.text_encode_ms = elapsed_ms(t_enc0);

  // 2. Apply Stage-1 LoRAs (hot-swapped zero-reload).
  impl_->apply_loras(req.loras, stream);

  // 3. Determine Stage-1 sigma schedule & initialize latents.
  std::vector<float> sigmas1 = req.sampler.manual_sigmas;
  if (sigmas1.empty()) {
    sigmas1 = req.sampler.distilled
                  ? distilled_stage1_sigmas()
                  : compute_ltxv_sigmas(req.sampler.steps, base_v1, req.sampler.max_shift, req.sampler.base_shift,
                                        req.sampler.stretch, req.sampler.terminal);
  }
  const float sigma0 = sigmas1.empty() ? 1.0f : sigmas1[0];

  std::vector<float> v_lat1_tok = sample_standard_normal(std::size_t(base_v1) * 128u, req.sampler.seed, 1u);
  std::vector<float> v_mask1(static_cast<std::size_t>(base_v1), 1.0f);
  std::vector<float> extra_v_tok, ex_mask_v, guide_log_w;
  std::vector<double> ex_cs_t, ex_cs_h, ex_cs_w, ex_ce_t, ex_ce_h, ex_ce_w;
  int guide_start = base_v1;
  std::vector<GuideSpec> stage1_guides = req.guides;
  if (do_tm_up && req.frames > 1) {
    for (GuideSpec& sg : stage1_guides) {
      sg.end_anchored = (sg.frame_idx < 0 || sg.end_anchored);
      sg.frame_idx = map_frame_index_to_stage1(sg.frame_idx, req.frames, f1);
    }
  }
  impl_->prepare_guides(stage1_guides, t_lat1, h_lat1, w_lat1, w1, h1, fps1, sigma0, v_lat1_tok, v_mask1,
                        extra_v_tok, ex_cs_t, ex_cs_h, ex_cs_w, ex_ce_t, ex_ce_h, ex_ce_w, ex_mask_v, guide_start,
                        guide_log_w, stream, req.allowed_read_roots);
  if (static_cast<std::int64_t>(base_v1) + static_cast<std::int64_t>(ex_cs_t.size()) > 65536LL) {
    throw std::invalid_argument("ltx23: combined target + appended guide tokens exceed 65536 budget");
  }

  std::vector<float> a_lat1_tok = sample_standard_normal(std::size_t(a_tok1) * 128u, req.sampler.seed, 2u);
  std::vector<float> a_mask1(static_cast<std::size_t>(a_tok1), 1.0f);
  if (!req.cond_audio_path.empty() && req.cond_audio_strength > 0.0f) {
    const audio_codec::AudioBuffer cond_buf = audio_codec::read_audio(req.cond_audio_path, req.allowed_read_roots);
    const AudioLatent a_cond = impl_->vae_a.encode(cond_buf, a_tok1, stream);
    const std::vector<float> cond_tok = audio_lat_to_tokens(a_cond);
    const float str = std::clamp(req.cond_audio_strength, 0.0f, 1.0f);
    const float target_m = 1.0f - str;
    for (int t = 0; t < a_tok1; ++t) {
      a_mask1[static_cast<std::size_t>(t)] = target_m;
      for (int c = 0; c < 128; ++c) {
        const std::size_t idx = std::size_t(t) * 128u + c;
        const float n_v = a_lat1_tok[idx];
        const float c_v = cond_tok[idx];
        const float b_v = c_v * (1.0f - sigma0 * target_m) + n_v * (sigma0 * target_m);
        a_lat1_tok[idx] = str * b_v + (1.0f - str) * n_v;
      }
    }
  }

  std::vector<float> ref_a_tok;
  int ref_a_len = 0;
  if (!req.ref_audio_path.empty() && req.ref_audio_strength > 0.0f) {
    const audio_codec::AudioBuffer ref_buf = audio_codec::read_audio(req.ref_audio_path, req.allowed_read_roots);
    // Match AudioVaeVocoder::encode exact 64-bit integer resampling + STFT + 2x causal downsample sizing BEFORE GPU alloc (#3).
    const std::int64_t sr_in = std::max(1, ref_buf.sample_rate);
    const std::int64_t sr_vae = impl_->cfg.audio_vae.sample_rate;
    const std::int64_t in_frames = std::max<std::int64_t>(0, ref_buf.frames);
    if (in_frames > (std::numeric_limits<std::int64_t>::max() - sr_in) / std::max<std::int64_t>(1, sr_vae)) {
      throw std::invalid_argument("ltx23: ref_audio frame count overflows 64-bit budget");
    }
    const std::int64_t samples_16k =
        (sr_in == sr_vae) ? in_frames : ((sr_vae * in_frames + sr_in - 1) / sr_in);
    const std::int64_t pad = impl_->cfg.audio_vae.n_fft / 2;
    std::int64_t h_est =
        (samples_16k + 2 * pad - impl_->cfg.audio_vae.n_fft) / impl_->cfg.audio_vae.hop_length + 1;
    for (int ds_lvl = 0; ds_lvl < 2; ++ds_lvl) {
      h_est = (h_est + 2 - 3) / 2 + 1;
    }
    if (static_cast<std::int64_t>(a_tok1) + std::max<std::int64_t>(0, h_est) > 4096LL) {
      throw std::invalid_argument("ltx23: combined target + ref_audio tokens exceed 4096 budget");
    }
    const AudioLatent a_ref = impl_->vae_a.encode(ref_buf, 0, stream);
    ref_a_len = a_ref.t;
    if (a_tok1 + ref_a_len > 4096) {
      throw std::invalid_argument("ltx23: combined target + ref_audio tokens exceed 4096 budget");
    }
    ref_a_tok = audio_lat_to_tokens(a_ref);
  }

  // 4. Run Stage-1 AV DiT denoising loop.
  const auto t_s1 = Clock::now();
  impl_->run_sampling_stage(v_lat1_tok, t_lat1, h_lat1, w_lat1, fps1, v_mask1, extra_v_tok, ex_cs_t, ex_cs_h,
                            ex_cs_w, ex_ce_t, ex_ce_h, ex_ce_w, ex_mask_v, guide_start, guide_log_w, a_lat1_tok, a_tok1,
                            a_mask1, ref_a_tok, ref_a_len, pos_ctx, neg_ctx, sigmas1, req.sampler, 1, progress, stream);
  out.timing.dit_stage1_ms = elapsed_ms(t_s1);

  VideoLatent final_v_lat = tokens_to_video_lat(v_lat1_tok.data(), t_lat1, h_lat1, w_lat1);
  AudioLatent final_a_lat = tokens_to_audio_lat(a_lat1_tok.data(), a_tok1);

  // 5. Optional Two-Stage Latent Upsampler + Stage-2 Distilled Refinement.
  if (do_sp_up || do_tm_up) {
    const auto t_up0 = Clock::now();
    if (do_sp_up) {
      final_v_lat = impl_->up_spatial->upsample(final_v_lat, impl_->vae_v.mean(), impl_->vae_v.std_dev(), stream);
    }
    if (do_tm_up) {
      final_v_lat = impl_->up_temporal->upsample(final_v_lat, impl_->vae_v.mean(), impl_->vae_v.std_dev(), stream);
    }
    out.timing.upsample_ms = elapsed_ms(t_up0);

    const auto t_s2 = Clock::now();
    if (req.has_stage2_loras) {
      impl_->apply_loras(req.stage2_loras, stream);
    }

    const int t2 = final_v_lat.t;
    const int h2 = final_v_lat.h;
    const int w2 = final_v_lat.w;
    const int base_v2 = t2 * h2 * w2;
    const std::vector<float> sigmas2 = distilled_stage2_sigmas();
    const float s2_sig0 = sigmas2[0];

    // Add initial rectified-flow noise for Stage-2 refinement: x = (1 - sigma0) * clean + sigma0 * noise.
    const std::vector<float> clean_v2 = video_lat_to_tokens(final_v_lat);
    const std::vector<float> noise_v2 = sample_standard_normal(clean_v2.size(), req.sampler.seed + 1001u, 3u);
    std::vector<float> cur_v2(clean_v2.size());
    for (std::size_t i = 0; i < cur_v2.size(); ++i) {
      cur_v2[i] = clean_v2[i] * (1.0f - s2_sig0) + noise_v2[i] * s2_sig0;
    }
    std::vector<float> v_mask2(static_cast<std::size_t>(base_v2), 1.0f);

    // Re-inject inplace guides at upscaled Stage-2 pixel resolution if provided.
    std::vector<GuideSpec> inplace_guides;
    for (const GuideSpec& g : req.guides) {
      if (g.inplace) inplace_guides.push_back(g);
    }
    std::vector<float> ex2_tok, ex2_mask, ex2_logw;
    std::vector<double> e2_ct, e2_ch, e2_cw, e2_et, e2_eh, e2_ew;
    int g2_start = base_v2;
    if (!inplace_guides.empty()) {
      impl_->prepare_guides(inplace_guides, t2, h2, w2, w2 * 32, h2 * 32, req.fps, s2_sig0, cur_v2, v_mask2,
                            ex2_tok, e2_ct, e2_ch, e2_cw, e2_et, e2_eh, e2_ew, ex2_mask, g2_start, ex2_logw, stream,
                            req.allowed_read_roots);
    }

    // Refine with CFG=1.0, no STG (distilled 3-step refine).
    SamplerSpec s2_samp = req.sampler;
    s2_samp.video_cfg = 1.0f;
    s2_samp.audio_cfg = 1.0f;
    s2_samp.stg_scale = 0.0f;
    s2_samp.modality_scale = 1.0f;

    std::vector<float> a_mask2 = a_mask1;
    std::vector<float> cur_a2 = audio_lat_to_tokens(final_a_lat);
    const std::vector<float> noise_a2 = sample_standard_normal(cur_a2.size(), req.sampler.seed + 1002u, 4u);
    for (int t = 0; t < a_tok1; ++t) {
      const float sig_t = s2_sig0 * a_mask2[static_cast<std::size_t>(t)];
      for (int c = 0; c < 128; ++c) {
        const std::size_t idx = std::size_t(t) * 128u + c;
        cur_a2[idx] = cur_a2[idx] * (1.0f - sig_t) + noise_a2[idx] * sig_t;
      }
    }

    impl_->run_sampling_stage(cur_v2, t2, h2, w2, req.fps, v_mask2, ex2_tok, e2_ct, e2_ch, e2_cw, e2_et, e2_eh, e2_ew,
                              ex2_mask, g2_start, ex2_logw, cur_a2, a_tok1, a_mask2, ref_a_tok, ref_a_len, pos_ctx,
                              neg_ctx, sigmas2, s2_samp, 2, progress, stream);
    final_v_lat = tokens_to_video_lat(cur_v2.data(), t2, h2, w2);
    final_a_lat = tokens_to_audio_lat(cur_a2.data(), a_tok1);
    out.timing.dit_stage2_ms = elapsed_ms(t_s2);
  }

  // 6. Decode Video VAE -> RGB24 and Audio VAE + VocoderWithBWE -> 48 kHz Stereo PCM.
  const auto t_vv = Clock::now();
  out.rgb24 = impl_->vae_v.decode(final_v_lat, stream);
  out.frames = 1 + 8 * (final_v_lat.t - 1);
  out.width = final_v_lat.w * 32;
  out.height = final_v_lat.h * 32;
  if (out.width != req.width || out.height != req.height || out.frames != req.frames) {
    throw std::runtime_error("ltx23: generated latent output dimensions disagree with request (" +
                             std::to_string(out.width) + "x" + std::to_string(out.height) + "@" +
                             std::to_string(out.frames) + " vs " + std::to_string(req.width) + "x" +
                             std::to_string(req.height) + "@" + std::to_string(req.frames) + ")");
  }
  out.timing.video_vae_ms = elapsed_ms(t_vv);

  if (req.generate_audio && final_a_lat.t > 0) {
    const auto t_va = Clock::now();
    out.audio = impl_->vae_a.decode(final_a_lat, stream);
    out.timing.audio_vae_vocoder_ms = elapsed_ms(t_va);
  }
  out.timing.total_ms = elapsed_ms(t_start);
  return out;
}

int normalize_frame_index(int frame_idx, int total_frames) {
  if (total_frames <= 0) throw std::invalid_argument("ltx23: total_frames must be positive");
  const int norm = (frame_idx < 0) ? (total_frames + frame_idx) : frame_idx;
  if (norm < 0 || norm >= total_frames) {
    throw std::invalid_argument("ltx23: frame_idx " + std::to_string(frame_idx) + " out of bounds for " +
                                std::to_string(total_frames) + " frames");
  }
  return norm;
}

int pixel_frame_to_causal_latent_index(int frame_idx, int total_frames) {
  const int norm = normalize_frame_index(frame_idx, total_frames);
  return (norm == 0) ? 0 : ((norm + 7) / 8);
}

int map_frame_index_to_stage1(int frame_idx, int full_frames, int stage1_frames) {
  const int norm = normalize_frame_index(frame_idx, full_frames);
  if (full_frames <= 1 || stage1_frames <= 1) return 0;
  return static_cast<int>(
      std::llround(static_cast<double>(norm) * static_cast<double>(stage1_frames - 1) / (full_frames - 1)));
}

int compute_inplace_guide_start_latent(int frame_idx, bool end_anchored, bool from_tail, int guide_lat_t,
                                       int total_pix_frames, int target_lat_t) {
  int lat_anchor = pixel_frame_to_causal_latent_index(frame_idx, total_pix_frames);
  const bool is_tail_end = (end_anchored || frame_idx < 0);
  if (from_tail && is_tail_end && guide_lat_t > 1) {
    lat_anchor -= (guide_lat_t - 1);
  }
  return std::clamp(lat_anchor, 0, std::max(0, target_lat_t - guide_lat_t));
}

int compute_add_guide_frame_offset(int frame_idx, bool end_anchored, int total_pix_frames, int span_pix) {
  const int norm_idx = normalize_frame_index(frame_idx, total_pix_frames);
  const bool is_tail_end = (end_anchored || frame_idx < 0);
  return is_tail_end ? std::max(0, norm_idx + 1 - span_pix) : norm_idx;
}

void build_video_coords(int t_lat, int h_lat, int w_lat, int t_offset_pix, int downscale_factor, float fps,
                        bool first_is_single_causal_frame, std::vector<double>& cs_t, std::vector<double>& cs_h,
                        std::vector<double>& cs_w, std::vector<double>& ce_t, std::vector<double>& ce_h,
                        std::vector<double>& ce_w) {
  const int vox = t_lat * h_lat * w_lat;
  const double step_s = static_cast<double>(32 * downscale_factor);
  const double inv_fps = 1.0 / static_cast<double>(fps);
  cs_t.reserve(cs_t.size() + vox);
  cs_h.reserve(cs_h.size() + vox);
  cs_w.reserve(cs_w.size() + vox);
  ce_t.reserve(ce_t.size() + vox);
  ce_h.reserve(ce_h.size() + vox);
  ce_w.reserve(ce_w.size() + vox);

  for (int lt = 0; lt < t_lat; ++lt) {
    int p0 = 0, p1 = 0;
    if (first_is_single_causal_frame) {
      p0 = (lt == 0) ? t_offset_pix : (t_offset_pix + 8 * lt - 7);
      p1 = (lt == 0) ? (t_offset_pix + 1) : (t_offset_pix + 8 * lt + 1);
    } else {
      p0 = t_offset_pix + 8 * lt;
      p1 = t_offset_pix + 8 * (lt + 1);
    }
    const double t0 = std::max(0.0, static_cast<double>(p0)) * inv_fps;
    const double t1 = std::max(t0, static_cast<double>(p1) * inv_fps);
    for (int lh = 0; lh < h_lat; ++lh) {
      const double h0 = lh * step_s;
      const double h1 = (lh + 1) * step_s;
      for (int lw = 0; lw < w_lat; ++lw) {
        const double w0 = lw * step_s;
        const double w1 = (lw + 1) * step_s;
        cs_t.push_back(t0);
        cs_h.push_back(h0);
        cs_w.push_back(w0);
        ce_t.push_back(t1);
        ce_h.push_back(h1);
        ce_w.push_back(w1);
      }
    }
  }
}

std::vector<float> conform_and_interleave_pcm(const audio_codec::AudioBuffer& audio, std::size_t target_audio_frames) {
  const int ch = std::max(1, audio.channels);
  std::vector<float> out(target_audio_frames * static_cast<std::size_t>(ch), 0.0f);
  if (audio.frames <= 0 || audio.planar.empty() || target_audio_frames == 0) return out;
  const std::size_t copy_frames = std::min(target_audio_frames, static_cast<std::size_t>(audio.frames));
  for (std::size_t t = 0; t < copy_frames; ++t) {
    for (int c = 0; c < ch; ++c) {
      out[t * static_cast<std::size_t>(ch) + c] =
          audio.planar[static_cast<std::size_t>(c) * audio.frames + t];
    }
  }
  return out;
}

void Ltx23Pipeline::write_result_media(const Ltx23Result& res, const std::filesystem::path& output_path,
                                       const std::filesystem::path& optional_wav_path,
                                       const std::vector<std::filesystem::path>& writable_roots) {
  static std::atomic<std::uint64_t> g_render_seq{1};
  const std::uint64_t seq = g_render_seq.fetch_add(1, std::memory_order_relaxed);
  const auto tick = static_cast<std::uint64_t>(Clock::now().time_since_epoch().count());
  const std::string uniq = std::to_string(os::process_id()) + "_" + std::to_string(seq) + "_" + std::to_string(tick);

  const std::filesystem::path abs_out = output_path.is_absolute() ? output_path : std::filesystem::absolute(output_path);
  const std::filesystem::path abs_wav =
      optional_wav_path.empty() ? std::filesystem::path()
                                : (optional_wav_path.is_absolute() ? optional_wav_path
                                                                   : std::filesystem::absolute(optional_wav_path));
  std::filesystem::path out_dir = abs_out.parent_path();
  std::filesystem::path wav_dir = abs_wav.parent_path();
  std::vector<std::filesystem::path> eff_roots = writable_roots;
  if (eff_roots.empty()) {
    eff_roots.push_back(out_dir.empty() ? std::filesystem::current_path() : out_dir);
    if (!wav_dir.empty()) eff_roots.push_back(wav_dir);
  }
  const std::filesystem::path safe_out_dir =
      os::ensure_dir_in_roots(out_dir.empty() ? std::filesystem::current_path() : out_dir, eff_roots);
  const std::filesystem::path resolved_out = safe_out_dir / abs_out.filename();
  std::filesystem::path resolved_wav;
  if (!abs_wav.empty()) {
    const std::filesystem::path safe_wav_dir =
        os::ensure_dir_in_roots(wav_dir.empty() ? std::filesystem::current_path() : wav_dir, eff_roots);
    resolved_wav = safe_wav_dir / abs_wav.filename();
  }

  std::error_code ec;
  if (std::filesystem::is_symlink(resolved_out, ec)) {
    throw std::runtime_error("ltx23: refusing to write output through symlink " + resolved_out.string());
  }
  if (!resolved_wav.empty() && std::filesystem::is_symlink(resolved_wav, ec)) {
    throw std::runtime_error("ltx23: refusing to write audio through symlink " + resolved_wav.string());
  }

  std::filesystem::path tmp_wav;
  const bool want_wav = !resolved_wav.empty() && !res.audio.planar.empty();
  if (want_wav) {
    tmp_wav = resolved_wav.parent_path() / (".tmp_" + uniq + "_" + resolved_wav.filename().string());
    if (std::filesystem::is_symlink(tmp_wav, ec)) {
      throw std::runtime_error("ltx23: temporary wav path is a symlink");
    }
  }

  if (res.frames == 1) {
    const std::filesystem::path tmp_img =
        resolved_out.parent_path() / (".tmp_" + uniq + "_" + resolved_out.filename().string());
    try {
      if (want_wav) {
        audio_codec::write_audio(tmp_wav, res.audio);
        os::verify_regular_file_in_roots(tmp_wav, eff_roots);
      }
      h3_outputs ho{};
      ho.frames = res.rgb24.data();
      ho.frame_count = 1;
      ho.width = res.width;
      ho.height = res.height;
      engine::write_image(ho, tmp_img);
      os::verify_regular_file_in_roots(tmp_img, eff_roots);
      if (want_wav) {
        os::publish_file_pair_in_roots(tmp_img, resolved_out, tmp_wav, resolved_wav, eff_roots);
      } else {
        os::publish_file_in_roots(tmp_img, resolved_out, eff_roots);
      }
    } catch (...) {
      std::filesystem::remove(tmp_img, ec);
      if (!tmp_wav.empty()) std::filesystem::remove(tmp_wav, ec);
      throw;
    }
    return;
  }

  const bool has_audio = (res.audio.frames > 0 && !res.audio.planar.empty());
  const std::filesystem::path tmp_pcm =
      resolved_out.parent_path() / (".tmp_" + uniq + "_a.f32");
  const std::filesystem::path tmp_mp4 =
      resolved_out.parent_path() / (".tmp_" + uniq + "_" + resolved_out.stem().string() + ".mp4");
  if (std::filesystem::is_symlink(tmp_pcm, ec) || std::filesystem::is_symlink(tmp_mp4, ec)) {
    throw std::runtime_error("ltx23: temporary media target is a symlink");
  }
  try {
    if (has_audio) {
      const std::size_t target_audio_frames = static_cast<std::size_t>(
          std::max<long long>(1LL, std::llround((static_cast<double>(res.frames) / std::max(1.0f, res.fps)) *
                                                std::max(1, res.audio.sample_rate))));
      const std::vector<float> interleaved_pcm = conform_and_interleave_pcm(res.audio, target_audio_frames);
      os::write_exclusive_file_in_roots(tmp_pcm, eff_roots, interleaved_pcm.data(),
                                        interleaved_pcm.size() * sizeof(float));
    }
    if (want_wav) {
      audio_codec::write_audio(tmp_wav, res.audio);
      os::verify_regular_file_in_roots(tmp_wav, eff_roots);
    }

    std::vector<std::string> args = {
        "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", std::to_string(res.width) + "x" + std::to_string(res.height),
        "-r", std::to_string(res.fps), "-i", "-"};
    if (has_audio) {
      args.insert(args.end(), {"-f", "f32le", "-ar", std::to_string(res.audio.sample_rate),
                               "-ac", std::to_string(res.audio.channels), "-i", tmp_pcm.string(),
                               "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"});
    }
    args.insert(args.end(), {"-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             tmp_mp4.string()});
    const int rc = os::run_subprocess_stdin(args, res.rgb24.data(), res.rgb24.size());
    if (has_audio) std::filesystem::remove(tmp_pcm, ec);
    if (rc != 0) throw std::runtime_error("ltx23: ffmpeg failed writing " + tmp_mp4.string());
    os::verify_regular_file_in_roots(tmp_mp4, eff_roots);

    const std::vector<std::uint8_t> cnt_bytes = capture_proc_bounded(
        {"ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=nb_frames", "-of",
         "default=noprint_wrappers=1:nokey=1", tmp_mp4.string()},
        1024u, 30000);
    const std::string cnt_str(cnt_bytes.begin(), cnt_bytes.end());
    char* end_p = nullptr;
    const long written_frames = std::strtol(cnt_str.c_str(), &end_p, 10);
    if (end_p == cnt_str.c_str() || written_frames != res.frames) {
      throw std::runtime_error("ltx23: muxed video frame count (" + cnt_str +
                               ") disagreed with generated frames (" + std::to_string(res.frames) + ")");
    }
    if (want_wav) {
      os::publish_file_pair_in_roots(tmp_mp4, resolved_out, tmp_wav, resolved_wav, eff_roots);
    } else {
      os::publish_file_in_roots(tmp_mp4, resolved_out, eff_roots);
    }
  } catch (...) {
    if (has_audio) std::filesystem::remove(tmp_pcm, ec);
    std::filesystem::remove(tmp_mp4, ec);
    if (!tmp_wav.empty()) std::filesystem::remove(tmp_wav, ec);
    throw;
  }
}

}  // namespace h3::ltx23
