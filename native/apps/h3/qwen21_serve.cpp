#include "qwen21_serve.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/parse.h"
#include "core/safetensors.h"
#include "engine/media.h"
#include "gpu/profile.h"
#include "models/qwen21/qwen21_dit.h"
#include "models/qwen21/qwen21_lora.h"
#include "models/text/encoder.h"
#include "models/vae/qwen21/qwen21_vae.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::cli {
namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

__nv_bfloat16 f32_to_bf16(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  const std::uint16_t h = static_cast<std::uint16_t>(bits >> 16);
  __nv_bfloat16 out;
  std::memcpy(&out, &h, sizeof(out));
  return out;
}

float bf16_to_f32(__nv_bfloat16 b) {
  std::uint16_t h = 0;
  std::memcpy(&h, &b, sizeof(h));
  const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
  float out = 0.f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

std::pair<double, double> query_vram_mb(int device) {
  CUDA_CHECK(cudaSetDevice(device));
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  constexpr double mb = 1024.0 * 1024.0;
  return {static_cast<double>(free_b) / mb, static_cast<double>(total_b) / mb};
}

// Bilinear RGB resize so any user reference image cleanly aligns to VAE's multiple-of-16 requirement.
engine::Picture resize_rgb_bilinear(const engine::Picture& src, int dst_w, int dst_h) {
  if (src.width == dst_w && src.height == dst_h) return src;
  engine::Picture out;
  out.width = dst_w;
  out.height = dst_h;
  out.rgb.resize(static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h) * 3);
  const float sx = static_cast<float>(src.width) / static_cast<float>(dst_w);
  const float sy = static_cast<float>(src.height) / static_cast<float>(dst_h);
  for (int y = 0; y < dst_h; ++y) {
    const float fy = std::clamp((static_cast<float>(y) + 0.5f) * sy - 0.5f, 0.f, static_cast<float>(src.height - 1));
    const int y0 = static_cast<int>(std::floor(fy));
    const int y1 = std::min(y0 + 1, src.height - 1);
    const float wy = fy - static_cast<float>(y0);
    for (int x = 0; x < dst_w; ++x) {
      const float fx = std::clamp((static_cast<float>(x) + 0.5f) * sx - 0.5f, 0.f, static_cast<float>(src.width - 1));
      const int x0 = static_cast<int>(std::floor(fx));
      const int x1 = std::min(x0 + 1, src.width - 1);
      const float wx = fx - static_cast<float>(x0);
      for (int c = 0; c < 3; ++c) {
        const float p00 = src.rgb[(static_cast<std::size_t>(y0) * src.width + x0) * 3 + c];
        const float p01 = src.rgb[(static_cast<std::size_t>(y0) * src.width + x1) * 3 + c];
        const float p10 = src.rgb[(static_cast<std::size_t>(y1) * src.width + x0) * 3 + c];
        const float p11 = src.rgb[(static_cast<std::size_t>(y1) * src.width + x1) * 3 + c];
        const float v = (p00 * (1.f - wx) + p01 * wx) * (1.f - wy) + (p10 * (1.f - wx) + p11 * wx) * wy;
        out.rgb[(static_cast<std::size_t>(y) * dst_w + x) * 3 + c] =
            static_cast<std::uint8_t>(std::clamp(std::lround(v), 0l, 255l));
      }
    }
  }
  return out;
}

std::pair<int, int> fit_ref_dimensions(int w, int h) {
  constexpr int max_side = 512;
  double scale = 1.0;
  if (std::max(w, h) > max_side) scale = static_cast<double>(max_side) / static_cast<double>(std::max(w, h));
  int nw = std::max(64, static_cast<int>(std::lround(w * scale / 16.0)) * 16);
  int nh = std::max(64, static_cast<int>(std::lround(h * scale / 16.0)) * 16);
  return {nw, nh};
}


Dtype dit_dtype(const std::filesystem::path& p) {
  const Safetensors st(p);
  const std::string pfx = st.has("img_in.weight") ? "" : "model.diffusion_model.";
  const std::string probe = pfx + "transformer_blocks.0.attn.to_q.weight";
  if (!st.has(probe)) {
    throw std::invalid_argument("qwen21 generate: checkpoint missing " + probe);
  }
  return st.at(probe).dtype;
}

std::filesystem::path validate_safe_path(const std::filesystem::path& raw,
                                         const std::vector<std::filesystem::path>& allowed_roots,
                                         bool must_exist, const char* label) {
  const std::string s = raw.string();
  if (s.empty() || s.find('\0') != std::string::npos) {
    throw std::invalid_argument(std::string("qwen21 generate: empty or invalid path for ") + label);
  }
  if (s.rfind("\\\\", 0) == 0 || s.rfind("//", 0) == 0) {
    throw std::invalid_argument(std::string("qwen21 generate: UNC path disallowed for ") + label);
  }
  if (s.size() > 2 && s.find(':', 2) != std::string::npos) {
    throw std::invalid_argument(std::string("qwen21 generate: ADS path disallowed for ") + label);
  }
  for (const auto& part : raw) {
    if (part == "..") {
      throw std::invalid_argument(std::string("qwen21 generate: '..' traversal disallowed for ") + label);
    }
  }
  std::error_code ec;
  const auto norm = std::filesystem::weakly_canonical(raw, ec);
  if (ec) {
    throw std::invalid_argument(std::string("qwen21 generate: cannot resolve path for ") + label);
  }
  if (must_exist && !std::filesystem::is_regular_file(norm, ec)) {
    throw std::invalid_argument(std::string("qwen21 generate: file does not exist for ") + label);
  }
  if (!allowed_roots.empty()) {
    auto norm_lower = norm.lexically_normal().string();
    std::transform(norm_lower.begin(), norm_lower.end(), norm_lower.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    bool ok = false;
    for (const auto& r : allowed_roots) {
      std::error_code rec;
      const auto r_norm = std::filesystem::weakly_canonical(r, rec);
      if (rec) continue;
      auto r_lower = r_norm.lexically_normal().string();
      std::transform(r_lower.begin(), r_lower.end(), r_lower.begin(),
                     [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
      while (!r_lower.empty() && (r_lower.back() == '\\' || r_lower.back() == '/')) r_lower.pop_back();
      if (norm_lower == r_lower ||
          (norm_lower.size() > r_lower.size() && norm_lower.compare(0, r_lower.size(), r_lower) == 0 &&
           (norm_lower[r_lower.size()] == '\\' || norm_lower[r_lower.size()] == '/'))) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      throw std::invalid_argument(std::string("qwen21 generate: path outside allowed_roots for ") + label);
    }
  }
  return norm;
}

std::string file_fingerprint(const std::filesystem::path& p) {
  std::error_code ec;
  const auto sz = std::filesystem::file_size(p, ec);
  const auto mt = std::filesystem::last_write_time(p, ec).time_since_epoch().count();
  return p.string() + "#" + std::to_string(sz) + "#" + std::to_string(mt);
}

}  // namespace

struct Qwen21Server {
  Qwen21ServeConfig cfg;
  int device = 0;
  cudaStream_t stream = nullptr;
  std::mutex mu;
  std::atomic<std::uint64_t> renders{0};

  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> te;
  std::unique_ptr<qwen21_vae::Vae, qwen21_vae::Close> vae;
  qwen21_dit::Qwen21DiT dit;
  qwen21_dit::LoraStack lora;

  std::filesystem::path loaded_dit_path;
  std::string loaded_lora_key;

  // Host-side cache of last TE encoding to avoid reloading TE on BF16 seed sweeps
  std::string last_te_key;
  text_encoder::Qwen21Encoded last_cond;
  text_encoder::Qwen21Encoded last_uncond;

  ~Qwen21Server() {
    dit.unload();
    lora.clear();
    vae.reset();
    te.reset();
    if (stream) cudaStreamDestroy(stream);
  }
};

void Qwen21ServerDeleter::operator()(Qwen21Server* p) const { delete p; }

std::unique_ptr<Qwen21Server, Qwen21ServerDeleter> create_qwen21_server(const Qwen21ServeConfig& cfg, int device) {
  CUDA_CHECK(cudaSetDevice(device));
  auto srv = std::unique_ptr<Qwen21Server, Qwen21ServerDeleter>(new Qwen21Server());
  srv->cfg = cfg;
  srv->device = device;
  CUDA_CHECK(cudaStreamCreate(&srv->stream));

  if (!cfg.vae_path.empty()) {
    srv->vae = qwen21_vae::open(cfg.vae_path);
  }
  if (!cfg.dit_path.empty()) {
    srv->dit.load(cfg.dit_path, srv->stream);
    srv->loaded_dit_path = cfg.dit_path;
    // If INT8 DiT (~7.26 GB), keep TE (~9.35 GB) resident too (~17.3 GB total on 24 GB GPU)!
    if (srv->dit.block_format == linear::Format::int8 && !cfg.te_path.empty() && !cfg.tok_dir.empty()) {
      srv->te = text_encoder::open(cfg.te_path, cfg.tok_dir);
    }
  }
  return srv;
}

nlohmann::json qwen21_health(Qwen21Server& srv, int device, const std::string& gpu_name) {
  std::lock_guard<std::mutex> lock(srv.mu);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {
      {"ok", true},
      {"ready", true},
      {"mode", "qwen21"},
      {"gpu", gpu_name},
      {"vram_free_mb", free_mb},
      {"vram_total_mb", total_mb},
      {"dit_loaded", srv.dit.loaded()},
      {"dit_path", srv.loaded_dit_path.string()},
      {"dit_format", srv.dit.loaded() ? (srv.dit.block_format == linear::Format::int8 ? "int8" : "bf16") : "none"},
      {"vae_loaded", srv.vae != nullptr},
      {"te_loaded", srv.te != nullptr},
      {"lora_branches", srv.lora.report.branch_count},
      {"lora_loaded_tensors", srv.lora.report.loaded_tensors},
      {"lora_total_tensors", srv.lora.report.total_tensors},
      {"renders", srv.renders.load(std::memory_order_relaxed)},
  };
}

nlohmann::json qwen21_unload(Qwen21Server& srv, int device) {
  std::lock_guard<std::mutex> lock(srv.mu);
  CUDA_CHECK(cudaSetDevice(device));
  srv.dit.unload();
  srv.loaded_dit_path.clear();
  srv.lora.clear();
  srv.loaded_lora_key.clear();
  srv.vae.reset();
  srv.te.reset();
  srv.last_te_key.clear();
  gpu::sync_download(srv.stream);
  const auto [free_mb, total_mb] = query_vram_mb(device);
  return {{"ok", true}, {"unloaded", true}, {"vram_free_mb", free_mb}, {"vram_total_mb", total_mb}};
}

namespace {

namespace cap = qwen21_dit::cap;
namespace fs = std::filesystem;
using Json = nlohmann::json;

void validate_dimensions(int width, int height) {
  if (width < 512 || width > 2048 || height < 512 || height > 2048 || (width % 32) != 0 || (height % 32) != 0) {
    throw std::invalid_argument("qwen21 generate: width/height must be 512..2048 multiples of 32");
  }
  if (width == 1536 && height == 1024) {
    throw std::invalid_argument("qwen21 generate: 1536x1024 is disallowed (LI-32)");
  }
}

int cap_integer(const Json& in, const char* key, int fallback) {
  if (!in.contains(key)) return fallback;
  const auto& v = in.at(key);
  if (!v.is_number_integer() || v < 0 || v > std::numeric_limits<int>::max())
    throw std::invalid_argument(std::string("cap_ti2i: expected nonnegative integer for ") + key);
  return v.get<int>();
}

cap::Options parse_cap(const Json& in) {
  cap::Options opt;
  const auto mode = in.at("mode").get<std::string>();
  if (mode == "flowedit_fresh") opt.mode = cap::Mode::flowedit_fresh;
  else if (mode == "unified_lambda") opt.mode = cap::Mode::unified_lambda;
  else if (mode == "code_only") opt.mode = cap::Mode::code_only;
  else throw std::invalid_argument("cap_ti2i: unsupported mode");
  opt.steps = cap_integer(in, "steps", opt.steps);
  opt.start_step = cap_integer(in, "start_step", opt.start_step);
  for (const auto* key : {"beta", "lam", "src_cfg", "tar_cfg"}) {
    if (in.contains(key) && !in.at(key).is_number())
      throw std::invalid_argument(std::string("cap_ti2i: expected number for ") + key);
  }
  opt.beta = in.value("beta", opt.beta);
  opt.lam = in.value("lam", opt.lam);
  opt.src_cfg = in.value("src_cfg", opt.src_cfg);
  opt.tar_cfg = in.value("tar_cfg", opt.tar_cfg);
  opt.is_local = in.value("is_local", opt.is_local);
  if (in.contains("seed") && !in.at("seed").is_number_unsigned())
    throw std::invalid_argument("cap_ti2i: seed must be an unsigned integer");
  opt.seed = in.value("seed", opt.seed);
  opt.validate();
  return opt;
}

struct CapImages {
  fs::path draft_path, output_path;
  engine::Picture src, draft;
  std::vector<float> mask, face;
  bool all_white = false;
};

CapImages read_cap_images(const Json& req, const Qwen21ServeConfig& cfg, bool local) {
  const auto& in = req.at("inputs");
  auto input = [&](const char* key) {
    return validate_safe_path(in.at(key).get<std::string>(), cfg.allowed_roots, true, key);
  };
  CapImages images;
  const auto src_path = input("src_image");
  images.draft_path = input("draft_image");
  const auto mask_path = input("mask_image");
  const auto face_path = in.contains("face_lam_image") ? input("face_lam_image") : fs::path{};
  images.output_path = validate_safe_path(req.at("output_path").get<std::string>(), cfg.allowed_roots, false, "output_path");
  if (parse::ascii_lower(images.draft_path.extension().string()) != ".png" ||
      parse::ascii_lower(images.output_path.extension().string()) != ".png")
    throw std::invalid_argument("cap_ti2i: draft_image and output_path must be .png");

  images.src = engine::read_picture(src_path);
  const int w = images.src.width, h = images.src.height;
  validate_dimensions(w, h);
  if (cap_integer(in, "width", w) != w || cap_integer(in, "height", h) != h)
    throw std::invalid_argument("cap_ti2i: requested dimensions must match src_image");
  auto read = [&](const fs::path& path, const char* label) {
    auto pic = engine::read_picture(path);
    if (pic.width != w || pic.height != h)
      throw std::invalid_argument(std::string("cap_ti2i: dimensions must match src_image for ") + label);
    return pic;
  };
  images.draft = read(images.draft_path, "draft_image");
  auto gray = [&](const fs::path& path, const char* label) {
    const auto pic = read(path, label);
    std::vector<std::uint8_t> pixels(std::size_t(w) * h);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
      pixels[i] = pic.rgb[3 * i];
      if (pixels[i] != pic.rgb[3 * i + 1] || pixels[i] != pic.rgb[3 * i + 2])
        throw std::invalid_argument(std::string("cap_ti2i: grayscale required for ") + label);
    }
    return pixels;
  };
  const auto mask = gray(mask_path, "mask_image");
  images.all_white = std::all_of(mask.begin(), mask.end(), [](auto p) { return p == 255; });
  const int lh = h / qwen21_vae::downscale, lw = w / qwen21_vae::downscale;
  if (local) images.mask = cap::pool(mask, h, w, lh, lw, cap::Pool::maximum);
  else images.mask.assign(std::size_t(lh) * lw, 1.f);
  if (!face_path.empty())
    images.face = cap::pool(gray(face_path, "face_lam_image"), h, w, lh, lw, cap::Pool::average);
  return images;
}

void write_cap(const CapImages& images, const std::vector<std::uint8_t>& rgb, bool copy) {
  const auto& out = images.output_path;
  if (copy && fs::exists(out) && fs::equivalent(images.draft_path, out)) return;
  if (out.has_parent_path()) fs::create_directories(out.parent_path());
  const auto dir = out.parent_path() / (".cap-" + std::to_string(Clock::now().time_since_epoch().count()));
  if (!fs::create_directory(dir)) throw std::runtime_error("cap_ti2i: cannot stage output");
  const auto tmp = dir / "output.png";
  try {
    if (copy) {
      fs::copy_file(images.draft_path, tmp);
    } else {
      h3_outputs view{};
      view.frames = rgb.data();
      view.frame_count = 1;
      view.width = images.src.width;
      view.height = images.src.height;
      engine::write_image(view, tmp);
    }
    fs::rename(tmp, out);
  } catch (...) {
    std::error_code ec;
    fs::remove(tmp, ec);
    fs::remove(dir, ec);
    throw;
  }
  fs::remove(dir);
}

struct CapTimings {
  double dit_load = 0, vae_encode = 0, te_load = 0, te_encode = 0, vae_decode = 0;
  qwen21_dit::CapStats dit;
};

void sync_cap_model(Qwen21Server& srv, const fs::path& path, bool sampling, CapTimings& times) {
  srv.lora.clear();
  srv.loaded_lora_key.clear();
  if (srv.loaded_dit_path != path || !srv.dit.loaded()) {
    srv.dit.unload();
    srv.loaded_dit_path.clear();
    if (sampling) {
      const auto t0 = Clock::now();
      srv.dit.load(path, srv.stream);
      srv.loaded_dit_path = path;
      times.dit_load = ms_since(t0);
    }
  }
  if (srv.dit.loaded() && srv.dit.block_format != linear::Format::int8)
    throw std::invalid_argument("cap_ti2i: Phase 1 requires an INT8 DiT");
  if (!srv.vae) srv.vae = qwen21_vae::open(srv.cfg.vae_path);
}

std::vector<std::uint8_t> render_cap(Qwen21Server& srv, const CapImages& images, const cap::Options& opt,
                                     const std::string& prompt_src, const std::string& prompt_tar, CapTimings& times) {
  const int h = images.src.height / qwen21_vae::downscale, w = images.src.width / qwen21_vae::downscale;
  auto encode = [&](const engine::Picture& pic) {
    const auto hwc = qwen21_vae::encode_rgb_u8(*srv.vae, pic.rgb.data(), pic.height, pic.width, srv.stream, true);
    return cap::transpose(hwc, h * w, qwen21_vae::latent_channels);
  };
  const auto t0 = Clock::now();
  const auto src = encode(images.src);
  auto anchor = encode(images.draft);
  times.vae_encode = ms_since(t0);
  cap::init_anchor(anchor, src, images.mask, opt);
  if (opt.start_step < opt.steps) {
    if (!srv.te) {
      const auto t1 = Clock::now();
      srv.te = text_encoder::open(srv.cfg.te_path, srv.cfg.tok_dir);
      times.te_load = ms_since(t1);
    }
    const auto t2 = Clock::now();
    const auto source = text_encoder::encode_qwen21(*srv.te, prompt_src, {}, srv.stream, false);
    const auto target = text_encoder::encode_qwen21(*srv.te, prompt_tar, {}, srv.stream, false);
    text_encoder::Qwen21Encoded empty;
    if (opt.needs_cfg()) empty = text_encoder::encode_qwen21(*srv.te, "", {}, srv.stream, false);
    times.te_encode = ms_since(t2);
    std::vector<float> lambda;
    if (opt.mode == cap::Mode::unified_lambda) lambda = cap::lambda_map(images.mask, images.face, opt.lam);
    times.dit = srv.dit.sample_cap(anchor, src, h, w, images.mask, lambda, opt,
                                   {source.states, source.rows}, {target.states, target.rows},
                                   {empty.states, empty.rows}, srv.stream);
  }
  const auto hwc = cap::transpose(anchor, qwen21_vae::latent_channels, h * w);
  const auto t3 = Clock::now();
  const auto rgba = qwen21_vae::decode_rgba(*srv.vae, hwc.data(), h, w, srv.stream, true);
  times.vae_decode = ms_since(t3);
  return qwen21_vae::rgba_f32_to_rgb_u8(rgba.data(), images.src.height, images.src.width);
}

Json cap_ti2i(Qwen21Server& srv, const Json& req, int device, Clock::time_point start) {
  if (req.value("backbone", "") != "qwen21")
    throw std::invalid_argument("cap_ti2i: Phase 1 supports only backbone=qwen21");
  const auto scope = req.value("content_scope", "private");
  if (scope != "private" && scope != "normal") throw std::invalid_argument("cap_ti2i: invalid content_scope");
  if (req.value("dit_format", "int8") != "int8" || (req.contains("loras") && !req.at("loras").empty()))
    throw std::invalid_argument("cap_ti2i: Phase 1 requires an INT8 DiT without LoRAs");
  const auto& in = req.at("inputs");
  const auto opt = parse_cap(in);
  const auto prompt_src = in.value("prompt_src", "");
  const auto prompt_tar = in.value("prompt_tar", "");
  const auto dit_path = validate_safe_path(req.value("dit_path", srv.cfg.dit_path.string()),
                                           srv.cfg.allowed_roots, true, "dit_path");
  if (dit_dtype(dit_path) != Dtype::i8) throw std::invalid_argument("cap_ti2i: Phase 1 requires an INT8 DiT");
  const auto images = read_cap_images(req, srv.cfg, opt.is_local);
  const bool copy = opt.copy_draft(images.all_white);
  const int active = copy ? 0 : opt.steps - opt.start_step;
  CapTimings times;
  std::lock_guard<std::mutex> lock(srv.mu);
  std::vector<std::uint8_t> rgb;
  if (!copy) {
    CUDA_CHECK(cudaSetDevice(device));
    sync_cap_model(srv, dit_path, active > 0, times);
    rgb = render_cap(srv, images, opt, prompt_src, prompt_tar, times);
  }
  write_cap(images, rgb, copy);
  srv.renders.fetch_add(1, std::memory_order_relaxed);
  const double wall_ms = ms_since(start);
  std::fprintf(stderr, "[tela:perf] operation=cap_ti2i active_steps=%d forwards=%d copy=%d "
                       "prefix_ms=%.2f steps_ms=%.2f total_ms=%.2f\n",
               active, times.dit.forwards, int(copy), times.dit.prefix_ms, times.dit.steps_ms, wall_ms);
  return {{"ok", true}, {"operation", "cap_ti2i"}, {"backbone", "qwen21"}, {"content_scope", scope},
          {"out", images.output_path.string()}, {"output_path", images.output_path.string()},
          {"width", images.src.width}, {"height", images.src.height}, {"mode", in.at("mode")},
          {"steps", opt.steps}, {"start_step", opt.start_step}, {"active_steps", active}, {"seed", opt.seed},
          {"dit_format", "int8"}, {"copied_draft", copy}, {"dit_forwards", times.dit.forwards},
          {"timings_ms", {{"wall", wall_ms}, {"te_load", times.te_load}, {"te_encode", times.te_encode},
                          {"vae_encode", times.vae_encode}, {"dit_load", times.dit_load}, {"dit_prefix", times.dit.prefix_ms},
                          {"dit_steps", times.dit.steps_ms}, {"dit_per_step", active ? times.dit.steps_ms / active : 0.0},
                          {"vae_decode", times.vae_decode}}}};
}

}  // namespace

nlohmann::json qwen21_generate(Qwen21Server& srv, const std::string& body_json, int device) {
  const auto wall_t0 = Clock::now();
  const auto req = nlohmann::json::parse(body_json);
  const auto operation = req.value("operation", "generate");
  if (operation == "cap_ti2i") return cap_ti2i(srv, req, device, wall_t0);
  if (operation != "generate") throw std::invalid_argument("qwen21: unknown operation");
  const std::string prompt = req.value("prompt", "");
  if (prompt.empty()) throw std::invalid_argument("qwen21 generate: prompt must be non-empty");
  const std::string neg_prompt = req.value("negative_prompt", "");
  const std::filesystem::path raw_out = req.value("out", "");
  if (raw_out.empty()) throw std::invalid_argument("qwen21 generate: out path is required");
  const std::filesystem::path out_path = validate_safe_path(raw_out, srv.cfg.allowed_roots, false, "out");

  const int width = req.value("width", 1024);
  const int height = req.value("height", 1024);
  validate_dimensions(width, height);

  const int steps = req.value("steps", 8);
  if (steps < 1 || steps > 60) throw std::invalid_argument("qwen21 generate: steps must be 1..60");
  const float cfg_scale = req.value("cfg_scale", 1.0f);
  if (cfg_scale < 0.5f || cfg_scale > 12.0f) throw std::invalid_argument("qwen21 generate: cfg_scale must be 0.5..12.0");
  const std::uint64_t seed = req.value("seed", 42ull);

  std::vector<std::filesystem::path> ref_paths;
  if (req.contains("ref_images")) {
    for (const auto& rp : req.at("ref_images")) {
      ref_paths.push_back(validate_safe_path(std::filesystem::path(rp.get<std::string>()), srv.cfg.allowed_roots, true, "ref_images"));
    }
  }
  if (ref_paths.size() > 8) throw std::invalid_argument("qwen21 generate: at most 8 reference images allowed");

  std::vector<qwen21_dit::LoraSpec> lora_specs;
  std::string lora_key;
  if (req.contains("loras")) {
    for (const auto& item : req.at("loras")) {
      qwen21_dit::LoraSpec sp;
      sp.path = validate_safe_path(std::filesystem::path(item.at("path").get<std::string>()), srv.cfg.allowed_roots, true, "loras.path");
      sp.strength = item.value("strength", 1.0f);
      lora_key += sp.path.string() + "@" + std::to_string(sp.strength) + ";";
      lora_specs.push_back(std::move(sp));
    }
  }

  const std::filesystem::path raw_dit =
      req.contains("dit_path") ? std::filesystem::path(req.at("dit_path").get<std::string>()) : srv.cfg.dit_path;
  if (raw_dit.empty()) throw std::invalid_argument("qwen21 generate: dit_path is not configured");
  const std::filesystem::path dit_path = validate_safe_path(raw_dit, srv.cfg.allowed_roots, true, "dit_path");
  const bool target_is_bf16 = dit_dtype(dit_path) == Dtype::bf16;

  // Load reference images on CPU before locking GPU
  std::vector<engine::Picture> ref_pics;
  ref_pics.reserve(ref_paths.size());
  for (const auto& rp : ref_paths) {
    auto pic = engine::read_picture(rp);
    const auto [rw, rh] = fit_ref_dimensions(pic.width, pic.height);
    ref_pics.push_back(resize_rgb_bilinear(pic, rw, rh));
  }

  std::lock_guard<std::mutex> lock(srv.mu);
  CUDA_CHECK(cudaSetDevice(device));

  double te_load_ms = 0.0, te_ms = 0.0, vae_enc_ms = 0.0, dit_load_ms = 0.0, lora_load_ms = 0.0;
  double prefix_ms = 0.0, steps_ms = 0.0, vae_dec_ms = 0.0;

  // Build TE cache key
  std::string te_key = prompt + "\x1f" + neg_prompt + "\x1f" + (cfg_scale != 1.0f ? "cfg" : "nocfg");
  for (const auto& rp : ref_paths) te_key += "\x1f" + file_fingerprint(rp);

  const bool need_te_encode = (te_key != srv.last_te_key);
  if (need_te_encode) {
    // If BF16 DiT is loaded (~14.2 GB), free DiT? No! Better: check free VRAM; if < 10.5 GB free, unload DiT only if needed.
    // Even better: if TE isn't loaded yet and free VRAM < 10.5 GB, unload DiT temporarily or keep INT8 resident.
    if (!srv.te) {
      const auto [free_mb, _] = query_vram_mb(device);
      if (free_mb < 10500.0 && srv.dit.loaded()) {
        srv.dit.unload();
        srv.loaded_dit_path.clear();
      }
      const auto t0 = Clock::now();
      srv.te = text_encoder::open(srv.cfg.te_path, srv.cfg.tok_dir);
      te_load_ms = ms_since(t0);
    }
    std::vector<text_encoder::Picture> te_views;
    te_views.reserve(ref_pics.size());
    for (const auto& p : ref_pics) {
      text_encoder::Picture v{};
      v.rgb = p.rgb.data();
      v.h = p.height;
      v.w = p.width;
      te_views.push_back(v);
    }
    srv.last_te_key.clear();
    const auto t0 = Clock::now();
    srv.last_cond = text_encoder::encode_qwen21(*srv.te, prompt, te_views, srv.stream, false);
    if (cfg_scale != 1.0f) {
      srv.last_uncond = text_encoder::encode_qwen21(*srv.te, neg_prompt, te_views, srv.stream, false);
    } else {
      srv.last_uncond = {};
    }
    te_ms = ms_since(t0);
    srv.last_te_key = te_key;

    // Release TE if we're about to run a BF16 DiT (14.23 GB) so we stay well inside 24 GB
    if (target_is_bf16) {
      srv.te.reset();
    }
  }

  // Ensure VAE loaded
  if (!srv.vae) {
    srv.vae = qwen21_vae::open(srv.cfg.vae_path);
  }

  // Encode reference images with VAE
  std::vector<std::vector<__nv_bfloat16>> ref_lats_nchw;
  std::vector<std::pair<int, int>> ref_lhw;
  if (!ref_pics.empty()) {
    const auto t0 = Clock::now();
    for (const auto& p : ref_pics) {
      const auto lat_hwc = qwen21_vae::encode_rgb_u8(*srv.vae, p.rgb.data(), p.height, p.width, srv.stream, true);
      const int lh = p.height / 16, lw = p.width / 16;
      std::vector<__nv_bfloat16> nchw(64ull * static_cast<std::size_t>(lh) * static_cast<std::size_t>(lw));
      for (int pos = 0; pos < lh * lw; ++pos) {
        for (int c = 0; c < 64; ++c) {
          nchw[static_cast<std::size_t>(c) * (lh * lw) + pos] = f32_to_bf16(lat_hwc[static_cast<std::size_t>(pos) * 64 + c]);
        }
      }
      ref_lats_nchw.push_back(std::move(nchw));
      ref_lhw.emplace_back(lh, lw);
    }
    vae_enc_ms = ms_since(t0);
  }

  // Ensure DiT loaded (hot-switch if dit_path changed)
  if (!srv.dit.loaded() || srv.loaded_dit_path != dit_path) {
    srv.dit.unload();
    srv.loaded_dit_path.clear();
    // If loading BF16 DiT while TE is resident, release TE first
    if (target_is_bf16 && srv.te) {
      srv.te.reset();
    }
    const auto t0 = Clock::now();
    srv.dit.load(dit_path, srv.stream);
    srv.loaded_dit_path = dit_path;
    dit_load_ms = ms_since(t0);
  }

  // Ensure LoRA stack matches request (clear key first so exceptions never leave a stale cache key)
  if (lora_key != srv.loaded_lora_key) {
    srv.loaded_lora_key = "\x01dirty";
    const auto t0 = Clock::now();
    srv.lora.load(lora_specs, srv.stream);
    srv.loaded_lora_key = lora_key;
    lora_load_ms = ms_since(t0);
  }

  // Upload conditioning, refs, and initial noise
  const int lat_h = height / 16, lat_w = width / 16;
  const std::size_t lat_elems = 64ull * static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<__nv_bfloat16> init_noise(lat_elems);
  for (auto& v : init_noise) v = f32_to_bf16(nd(rng));

  Bump isz = Bump::measure();
  (void)isz.alloc<__nv_bfloat16>(lat_elems);
  (void)isz.alloc<__nv_bfloat16>(srv.last_cond.states.size());
  if (!srv.last_uncond.states.empty()) (void)isz.alloc<__nv_bfloat16>(srv.last_uncond.states.size());
  for (const auto& rl : ref_lats_nchw) (void)isz.alloc<__nv_bfloat16>(rl.size());

  Arena io_arena;
  io_arena.resize(isz.bytes());
  Bump ib = Bump::over(io_arena.at(0), io_arena.capacity());
  auto* d_x = ib.alloc<__nv_bfloat16>(lat_elems);
  auto* d_cond = ib.alloc<__nv_bfloat16>(srv.last_cond.states.size());
  __nv_bfloat16* d_uncond = srv.last_uncond.states.empty() ? nullptr : ib.alloc<__nv_bfloat16>(srv.last_uncond.states.size());
  CUDA_CHECK(cudaMemcpyAsync(d_x, init_noise.data(), lat_elems * 2, cudaMemcpyHostToDevice, srv.stream));
  CUDA_CHECK(cudaMemcpyAsync(d_cond, srv.last_cond.states.data(), srv.last_cond.states.size() * 2, cudaMemcpyHostToDevice, srv.stream));
  if (d_uncond) {
    CUDA_CHECK(cudaMemcpyAsync(d_uncond, srv.last_uncond.states.data(), srv.last_uncond.states.size() * 2, cudaMemcpyHostToDevice, srv.stream));
  }
  std::vector<qwen21_dit::RefLatentView> ref_views;
  ref_views.reserve(ref_lats_nchw.size());
  for (std::size_t i = 0; i < ref_lats_nchw.size(); ++i) {
    auto* dr = ib.alloc<__nv_bfloat16>(ref_lats_nchw[i].size());
    CUDA_CHECK(cudaMemcpyAsync(dr, ref_lats_nchw[i].data(), ref_lats_nchw[i].size() * 2, cudaMemcpyHostToDevice, srv.stream));
    ref_views.push_back({dr, ref_lhw[i].first, ref_lhw[i].second});
  }

  const auto sigmas = qwen21_dit::make_sigmas(steps, lat_h, lat_w, 0.f);
  const qwen21_dit::LoraStack* active_lora = srv.lora.empty() ? nullptr : &srv.lora;
  srv.dit.sample_euler(d_x, lat_h, lat_w,
                       d_cond, srv.last_cond.rows, ref_views, srv.last_cond.image_slots,
                       d_uncond, srv.last_uncond.rows, ref_views, srv.last_uncond.image_slots,
                       sigmas, cfg_scale, srv.stream, &prefix_ms, &steps_ms, active_lora);

  std::vector<__nv_bfloat16> final_nchw(lat_elems);
  CUDA_CHECK(cudaMemcpyAsync(final_nchw.data(), d_x, lat_elems * 2, cudaMemcpyDeviceToHost, srv.stream));
  gpu::sync_download(srv.stream);

  std::vector<float> final_hwc(lat_elems);
  for (int p = 0; p < lat_h * lat_w; ++p) {
    for (int c = 0; c < 64; ++c) {
      final_hwc[static_cast<std::size_t>(p) * 64 + c] = bf16_to_f32(final_nchw[static_cast<std::size_t>(c) * (lat_h * lat_w) + p]);
    }
  }

  const auto t_vd0 = Clock::now();
  const auto rgba = qwen21_vae::decode_rgba(*srv.vae, final_hwc.data(), lat_h, lat_w, srv.stream, true);
  vae_dec_ms = ms_since(t_vd0);

  // Convert RGBA float [-1, 1] -> RGB u8 and write via engine::write_image
  std::vector<std::uint8_t> rgb_u8(static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
  for (std::size_t i = 0; i < static_cast<std::size_t>(width) * static_cast<std::size_t>(height); ++i) {
    for (int c = 0; c < 3; ++c) {
      const float v = std::clamp((rgba[i * 4 + c] + 1.f) * 0.5f, 0.f, 1.f);
      rgb_u8[i * 3 + c] = static_cast<std::uint8_t>(std::lround(v * 255.f));
    }
  }
  if (out_path.has_parent_path()) std::filesystem::create_directories(out_path.parent_path());
  h3_outputs out_view{};
  out_view.frames = rgb_u8.data();
  out_view.frame_count = 1;
  out_view.width = width;
  out_view.height = height;
  engine::write_image(out_view, out_path);

  srv.renders.fetch_add(1, std::memory_order_relaxed);
  const auto [free_mb, total_mb] = query_vram_mb(device);

  return {
      {"ok", true},
      {"out", out_path.string()},
      {"width", width},
      {"height", height},
      {"steps", steps},
      {"cfg_scale", cfg_scale},
      {"seed", seed},
      {"refs", static_cast<int>(ref_paths.size())},
      {"dit_format", srv.dit.block_format == linear::Format::int8 ? "int8" : "bf16"},
      {"lora_loaded_tensors", srv.lora.report.loaded_tensors},
      {"lora_total_tensors", srv.lora.report.total_tensors},
      {"lora_branches", srv.lora.report.branch_count},
      {"timings_ms", {
          {"wall", ms_since(wall_t0)},
          {"te_load", te_load_ms},
          {"te_encode", te_ms},
          {"vae_encode", vae_enc_ms},
          {"dit_load", dit_load_ms},
          {"lora_load", lora_load_ms},
          {"dit_prefix", prefix_ms},
          {"dit_steps", steps_ms},
          {"dit_per_step", steps_ms / static_cast<double>(steps)},
          {"vae_decode", vae_dec_ms},
      }},
      {"vram_used_mb", total_mb - free_mb},
      {"vram_free_mb", free_mb},
  };
}

}  // namespace h3::cli
