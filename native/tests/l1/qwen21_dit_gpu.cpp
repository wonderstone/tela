#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "gpu/profile.h"
#include "kernels/linear/linear.h"
#include "models/qwen21/ops.cuh"
#include "models/qwen21/qwen21_dit.h"
#include "models/text/encoder.h"
#include "models/vae/qwen21/qwen21_vae.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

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

std::vector<float> read_f32_bin(const std::filesystem::path& p) {
  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("cannot open " + p.string());
  const auto sz = ifs.tellg();
  ifs.seekg(0);
  std::vector<float> out(static_cast<std::size_t>(sz) / sizeof(float));
  ifs.read(reinterpret_cast<char*>(out.data()), sz);
  return out;
}

std::vector<std::uint8_t> read_u8_bin(const std::filesystem::path& p) {
  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  if (!ifs) throw std::runtime_error("cannot open " + p.string());
  const auto sz = ifs.tellg();
  ifs.seekg(0);
  std::vector<std::uint8_t> out(static_cast<std::size_t>(sz));
  ifs.read(reinterpret_cast<char*>(out.data()), sz);
  return out;
}

struct Metrics {
  double cos = 0.0;
  double rmse = 0.0;
  double max_abs = 0.0;
};

Metrics compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) throw std::runtime_error("size mismatch in compare_f32");
  double dot = 0.0, na = 0.0, nb = 0.0, sq = 0.0, ma = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double x = a[i], y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
    const double d = x - y;
    sq += d * d;
    if (std::fabs(d) > ma) ma = std::fabs(d);
  }
  Metrics m;
  m.cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
  m.rmse = std::sqrt(sq / static_cast<double>(a.size()));
  m.max_abs = ma;
  return m;
}

void write_ppm(const std::filesystem::path& p, const std::vector<float>& rgba, int h, int w) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream ofs(p, std::ios::binary);
  if (!ofs) throw std::runtime_error("cannot write " + p.string());
  ofs << "P6\n" << w << " " << h << "\n255\n";
  std::vector<std::uint8_t> rgb(static_cast<std::size_t>(h) * static_cast<std::size_t>(w) * 3);
  for (int i = 0; i < h * w; ++i) {
    for (int c = 0; c < 3; ++c) {
      const float v = std::clamp((rgba[static_cast<std::size_t>(i) * 4 + c] + 1.f) * 0.5f, 0.f, 1.f);
      rgb[static_cast<std::size_t>(i) * 3 + c] = static_cast<std::uint8_t>(std::lround(v * 255.f));
    }
  }
  ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
}

int run_kernel_check(cudaStream_t stream) {
  const int rows = 64, cols = 4096;
  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.f, 1.f);

  std::vector<__nv_bfloat16> h_x(static_cast<std::size_t>(rows) * cols);
  std::vector<__nv_bfloat16> h_s(cols);
  for (auto& v : h_x) v = f32_to_bf16(dist(rng));
  for (auto& v : h_s) v = f32_to_bf16(dist(rng) * 0.25f);

  const std::size_t x_bytes = h_x.size() * sizeof(__nv_bfloat16);
  const std::size_t s_bytes = h_s.size() * sizeof(__nv_bfloat16);
  const std::size_t c_bytes = h3::linear::int8::coded_bytes(h3::linear::Input::plain, rows, cols);

  h3::Arena arena;
  arena.resize(x_bytes * 2 + s_bytes + c_bytes * 2 + 2048);
  h3::Bump b = h3::Bump::over(arena.at(0), arena.capacity());
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(b.alloc<std::byte>(x_bytes));
  auto* d_s = reinterpret_cast<__nv_bfloat16*>(b.alloc<std::byte>(s_bytes));
  auto* d_norm = reinterpret_cast<__nv_bfloat16*>(b.alloc<std::byte>(x_bytes));
  void* d_fused = b.alloc<std::byte>(c_bytes);
  void* d_ref = b.alloc<std::byte>(c_bytes);

  CUDA_CHECK(cudaMemcpyAsync(d_x, h_x.data(), x_bytes, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_s, h_s.data(), s_bytes, cudaMemcpyHostToDevice, stream));

  // Fused kernel
  const auto fused = h3::qwen21_dit::ops::layernorm_mod_h256_quantize(d_x, d_s, rows, cols, 1e-6f, d_fused, stream);
  // 2-step oracle: layernorm_mod_bf16 -> linear::int8::quantize
  h3::qwen21_dit::ops::layernorm_mod_bf16(d_x, d_s, d_norm, rows, cols, 1e-6f, stream);
  const auto oracle = h3::linear::int8::quantize(h3::linear::Input::plain, d_norm, rows, cols, d_ref, stream);

  std::vector<std::int8_t> fc(static_cast<std::size_t>(rows) * cols), oc(static_cast<std::size_t>(rows) * cols);
  std::vector<float> fs(rows), os(rows);
  CUDA_CHECK(cudaMemcpyAsync(fc.data(), fused.codes, fc.size(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(oc.data(), oracle.codes, oc.size(), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(fs.data(), fused.scale, rows * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(os.data(), oracle.scale, rows * sizeof(float), cudaMemcpyDeviceToHost, stream));
  h3::gpu::sync_download(stream);

  std::vector<float> fd(fc.size()), od(oc.size());
  int max_cdiff = 0;
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      const std::size_t idx = static_cast<std::size_t>(r) * cols + c;
      fd[idx] = static_cast<float>(fc[idx]) * fs[r];
      od[idx] = static_cast<float>(oc[idx]) * os[r];
      max_cdiff = std::max(max_cdiff, std::abs(int(fc[idx]) - int(oc[idx])));
    }
  }
  const auto m = compare_f32(fd, od);
  std::printf("KERNEL_CHECK layernorm_mod_h256: cos=%.8f rmse=%.6f max_code_diff=%d\n", m.cos, m.rmse, max_cdiff);
  if (m.cos < 0.9999) {
    std::fprintf(stderr, "FAIL: layernorm_mod_h256 cos too low\n");
    return 1;
  }
  return 0;
}

int run_parity(const std::filesystem::path& ckpt, const std::filesystem::path& dump_dir, cudaStream_t stream) {
  std::ifstream mf(dump_dir / "meta.json");
  if (!mf) throw std::runtime_error("missing meta.json in " + dump_dir.string());
  const auto meta = nlohmann::json::parse(mf);
  const int H = meta.at("target_h").get<int>();
  const int W = meta.at("target_w").get<int>();
  const int txt_len = meta.at("txt_len").get<int>();
  const float timestep = meta.at("timestep").get<float>();
  const auto ref_shapes = meta.value("ref_shapes", std::vector<std::vector<int>>{});
  const auto image_slots = meta.value("image_slots", std::vector<int>{});

  const auto x_f = read_f32_bin(dump_dir / "x_nchw.bin");
  const auto txt_f = read_f32_bin(dump_dir / "txt.bin");
  const auto exp_f = read_f32_bin(dump_dir / "expected_out.bin");

  std::vector<__nv_bfloat16> x_bf(x_f.size()), txt_bf(txt_f.size());
  for (std::size_t i = 0; i < x_f.size(); ++i) x_bf[i] = f32_to_bf16(x_f[i]);
  for (std::size_t i = 0; i < txt_f.size(); ++i) txt_bf[i] = f32_to_bf16(txt_f[i]);

  std::vector<std::vector<__nv_bfloat16>> refs_bf;
  for (std::size_t r = 0; r < ref_shapes.size(); ++r) {
    const auto rf = read_f32_bin(dump_dir / ("ref" + std::to_string(r) + ".bin"));
    std::vector<__nv_bfloat16> rbf(rf.size());
    for (std::size_t i = 0; i < rf.size(); ++i) rbf[i] = f32_to_bf16(rf[i]);
    refs_bf.push_back(std::move(rbf));
  }

  const auto t_load0 = std::chrono::steady_clock::now();
  h3::qwen21_dit::Qwen21DiT dit;
  dit.load(ckpt, stream);
  const auto t_load1 = std::chrono::steady_clock::now();
  const double load_s = std::chrono::duration<double>(t_load1 - t_load0).count();

  std::size_t io_bytes = x_bf.size() * 4 + txt_bf.size() * 2 + 4096;
  for (const auto& rbf : refs_bf) io_bytes += rbf.size() * 2 + 256;
  h3::Arena io_arena;
  io_arena.resize(io_bytes);
  h3::Bump ib = h3::Bump::over(io_arena.at(0), io_arena.capacity());
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(ib.alloc<std::byte>(x_bf.size() * 2));
  auto* d_out = reinterpret_cast<__nv_bfloat16*>(ib.alloc<std::byte>(x_bf.size() * 2));
  auto* d_txt = reinterpret_cast<__nv_bfloat16*>(ib.alloc<std::byte>(txt_bf.size() * 2));
  CUDA_CHECK(cudaMemcpyAsync(d_x, x_bf.data(), x_bf.size() * 2, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_txt, txt_bf.data(), txt_bf.size() * 2, cudaMemcpyHostToDevice, stream));

  std::vector<h3::qwen21_dit::RefLatentView> ref_views;
  for (std::size_t r = 0; r < refs_bf.size(); ++r) {
    auto* d_r = reinterpret_cast<__nv_bfloat16*>(ib.alloc<std::byte>(refs_bf[r].size() * 2));
    CUDA_CHECK(cudaMemcpyAsync(d_r, refs_bf[r].data(), refs_bf[r].size() * 2, cudaMemcpyHostToDevice, stream));
    ref_views.push_back({d_r, ref_shapes[r][0], ref_shapes[r][1]});
  }

  h3::qwen21_dit::PrefixCache cache;
  h3::qwen21_dit::SequencePlan plan;
  const auto tp0 = std::chrono::steady_clock::now();
  dit.build_prefix_cache(d_txt, txt_len, ref_views, image_slots, H, W, cache, plan, stream);
  h3::gpu::sync_download(stream);
  const auto tp1 = std::chrono::steady_clock::now();

  const auto tf0 = std::chrono::steady_clock::now();
  dit.forward_target(d_x, H, W, timestep, cache, plan, d_out, stream);
  h3::gpu::sync_download(stream);
  const auto tf1 = std::chrono::steady_clock::now();

  std::vector<__nv_bfloat16> out_bf(x_bf.size());
  CUDA_CHECK(cudaMemcpyAsync(out_bf.data(), d_out, out_bf.size() * 2, cudaMemcpyDeviceToHost, stream));
  h3::gpu::sync_download(stream);
  std::vector<float> out_f(out_bf.size());
  for (std::size_t i = 0; i < out_bf.size(); ++i) out_f[i] = bf16_to_f32(out_bf[i]);

  const auto m = compare_f32(out_f, exp_f);
  std::printf("PARITY ckpt=%s load=%.2fs prefix_ms=%.1f step_ms=%.1f cos=%.6f rmse=%.6f max_abs=%.6f\n",
              ckpt.filename().string().c_str(), load_s,
              std::chrono::duration<double, std::milli>(tp1 - tp0).count(),
              std::chrono::duration<double, std::milli>(tf1 - tf0).count(),
              m.cos, m.rmse, m.max_abs);
  return m.cos >= 0.99 ? 0 : 1;
}

int run_e2e(int argc, char** argv, cudaStream_t stream) {
  // Args: --mode e2e <ckpt> <te_ckpt> <tokenizer_dir> <vae_ckpt> <prompt> <out_ppm>
  //       [steps=8] [cfg=1.0] [seed=42] [width=1024] [height=1024] [warm_repeats=2] [ref_rgb_bin ref_h ref_w]
  if (argc < 9) {
    std::fprintf(stderr, "Usage: --mode e2e <ckpt> <te> <tok_dir> <vae> <prompt> <out_ppm> [steps] [cfg] [seed] [W] [H] [repeats] [ref_rgb ref_h ref_w]\n");
    return 2;
  }
  const std::filesystem::path ckpt = argv[3];
  const std::filesystem::path te_ckpt = argv[4];
  const std::filesystem::path tok_dir = argv[5];
  const std::filesystem::path vae_ckpt = argv[6];
  const std::string prompt = argv[7];
  const std::filesystem::path out_ppm = argv[8];
  const int steps = argc > 9 ? std::stoi(argv[9]) : 8;
  const float cfg_scale = argc > 10 ? std::stof(argv[10]) : 1.0f;
  const std::uint64_t seed = argc > 11 ? std::stoull(argv[11]) : 42ull;
  const int width = argc > 12 ? std::stoi(argv[12]) : 1024;
  const int height = argc > 13 ? std::stoi(argv[13]) : 1024;
  const int repeats = argc > 14 ? std::stoi(argv[14]) : 2;
  const bool has_ref = argc > 17;
  const std::filesystem::path ref_rgb_path = has_ref ? std::filesystem::path(argv[15]) : std::filesystem::path();
  const int ref_h = has_ref ? std::stoi(argv[16]) : 0;
  const int ref_w = has_ref ? std::stoi(argv[17]) : 0;

  std::vector<std::uint8_t> ref_rgb;
  if (has_ref) ref_rgb = read_u8_bin(ref_rgb_path);

  // 1. Encode text (+ optional ref) with M1 TextEncoder (then release TE before loading 14GB turbo_bf16 so VRAM stays clean!)
  const auto t_te_load0 = std::chrono::steady_clock::now();
  auto te = h3::text_encoder::open(te_ckpt, tok_dir);
  const auto t_te_load1 = std::chrono::steady_clock::now();

  std::vector<h3::text_encoder::Picture> te_pics;
  if (has_ref) {
    h3::text_encoder::Picture pic{};
    pic.rgb = ref_rgb.data();
    pic.h = ref_h;
    pic.w = ref_w;
    te_pics.push_back(pic);
  }
  const auto t_te0 = std::chrono::steady_clock::now();
  const auto cond_enc = h3::text_encoder::encode_qwen21(*te, prompt, te_pics, stream, false);
  h3::text_encoder::Qwen21Encoded uncond_enc;
  if (cfg_scale != 1.0f) {
    uncond_enc = h3::text_encoder::encode_qwen21(*te, "", te_pics, stream, false);
  }
  const auto t_te1 = std::chrono::steady_clock::now();
  te.reset();  // free TE VRAM before loading 7B DiT (warm serving can keep TE on CPU or GPU depending on ckpt size)

  // 2. Load M2 VAE + encode optional reference image
  const auto t_vae_load0 = std::chrono::steady_clock::now();
  auto vae = h3::qwen21_vae::open(vae_ckpt);
  const auto t_vae_load1 = std::chrono::steady_clock::now();

  std::vector<__nv_bfloat16> ref_lat_nchw;
  int ref_lh = 0, ref_lw = 0;
  double vae_enc_ms = 0.0;
  if (has_ref) {
    std::vector<float> ref_rgba(static_cast<std::size_t>(ref_h) * static_cast<std::size_t>(ref_w) * 4, 1.0f);
    for (int i = 0; i < ref_h * ref_w; ++i) {
      ref_rgba[static_cast<std::size_t>(i) * 4 + 0] = (ref_rgb[static_cast<std::size_t>(i) * 3 + 0] / 255.f) * 2.f - 1.f;
      ref_rgba[static_cast<std::size_t>(i) * 4 + 1] = (ref_rgb[static_cast<std::size_t>(i) * 3 + 1] / 255.f) * 2.f - 1.f;
      ref_rgba[static_cast<std::size_t>(i) * 4 + 2] = (ref_rgb[static_cast<std::size_t>(i) * 3 + 2] / 255.f) * 2.f - 1.f;
    }
    const auto t_ve0 = std::chrono::steady_clock::now();
    const auto lat_hwc = h3::qwen21_vae::encode_rgba(*vae, ref_rgba.data(), ref_h, ref_w, stream, true);
    const auto t_ve1 = std::chrono::steady_clock::now();
    vae_enc_ms = std::chrono::duration<double, std::milli>(t_ve1 - t_ve0).count();
    ref_lh = ref_h / 16;
    ref_lw = ref_w / 16;
    ref_lat_nchw.resize(static_cast<std::size_t>(64) * static_cast<std::size_t>(ref_lh) * static_cast<std::size_t>(ref_lw));
    for (int p = 0; p < ref_lh * ref_lw; ++p) {
      for (int c = 0; c < 64; ++c) {
        ref_lat_nchw[static_cast<std::size_t>(c) * (ref_lh * ref_lw) + p] =
            f32_to_bf16(lat_hwc[static_cast<std::size_t>(p) * 64 + c]);
      }
    }
  }

  // 3. Load M3 DiT
  const auto t_dit_load0 = std::chrono::steady_clock::now();
  h3::qwen21_dit::Qwen21DiT dit;
  dit.load(ckpt, stream);
  const auto t_dit_load1 = std::chrono::steady_clock::now();

  const int lat_h = height / 16;
  const int lat_w = width / 16;
  const std::size_t lat_elems = 64ull * static_cast<std::size_t>(lat_h) * static_cast<std::size_t>(lat_w);

  // Generate fixed-seed standard normal noise
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<__nv_bfloat16> init_noise(lat_elems);
  for (auto& v : init_noise) v = f32_to_bf16(nd(rng));

  // Upload conditioning + noise
  const std::size_t io_bytes = lat_elems * 2 + cond_enc.states.size() * 2 + uncond_enc.states.size() * 2 +
                               ref_lat_nchw.size() * 2 + 4096;
  h3::Arena io_arena;
  io_arena.resize(io_bytes);
  h3::Bump ib = h3::Bump::over(io_arena.at(0), io_arena.capacity());
  auto* d_x = reinterpret_cast<__nv_bfloat16*>(ib.alloc<std::byte>(lat_elems * 2));
  auto* d_cond = reinterpret_cast<__nv_bfloat16*>(ib.alloc<std::byte>(cond_enc.states.size() * 2));
  __nv_bfloat16* d_uncond = uncond_enc.states.empty()
                                ? nullptr
                                : reinterpret_cast<__nv_bfloat16*>(ib.alloc<std::byte>(uncond_enc.states.size() * 2));
  __nv_bfloat16* d_ref = ref_lat_nchw.empty()
                             ? nullptr
                             : reinterpret_cast<__nv_bfloat16*>(ib.alloc<std::byte>(ref_lat_nchw.size() * 2));
  CUDA_CHECK(cudaMemcpyAsync(d_cond, cond_enc.states.data(), cond_enc.states.size() * 2, cudaMemcpyHostToDevice, stream));
  if (d_uncond) {
    CUDA_CHECK(cudaMemcpyAsync(d_uncond, uncond_enc.states.data(), uncond_enc.states.size() * 2, cudaMemcpyHostToDevice, stream));
  }
  if (d_ref) {
    CUDA_CHECK(cudaMemcpyAsync(d_ref, ref_lat_nchw.data(), ref_lat_nchw.size() * 2, cudaMemcpyHostToDevice, stream));
  }
  std::vector<h3::qwen21_dit::RefLatentView> cond_refs, uncond_refs;
  if (d_ref) {
    cond_refs.push_back({d_ref, ref_lh, ref_lw});
    uncond_refs.push_back({d_ref, ref_lh, ref_lw});
  }

  const auto sigmas = h3::qwen21_dit::make_sigmas(steps, lat_h, lat_w, 0.f);
  double prefix_ms = 0.0, steps_ms = 0.0, vae_dec_ms = 0.0;
  std::vector<float> decoded_rgba;

  for (int rep = 0; rep < repeats; ++rep) {
    CUDA_CHECK(cudaMemcpyAsync(d_x, init_noise.data(), lat_elems * 2, cudaMemcpyHostToDevice, stream));
    dit.sample_euler(d_x, lat_h, lat_w,
                     d_cond, cond_enc.rows, cond_refs, cond_enc.image_slots,
                     d_uncond, uncond_enc.rows, uncond_refs, uncond_enc.image_slots,
                     sigmas, cfg_scale, stream, &prefix_ms, &steps_ms);

    std::vector<__nv_bfloat16> final_nchw(lat_elems);
    CUDA_CHECK(cudaMemcpyAsync(final_nchw.data(), d_x, lat_elems * 2, cudaMemcpyDeviceToHost, stream));
    h3::gpu::sync_download(stream);

    // Transpose [64, H, W] -> [H, W, 64] for VAE decode
    std::vector<float> final_hwc(lat_elems);
    for (int p = 0; p < lat_h * lat_w; ++p) {
      for (int c = 0; c < 64; ++c) {
        final_hwc[static_cast<std::size_t>(p) * 64 + c] =
            bf16_to_f32(final_nchw[static_cast<std::size_t>(c) * (lat_h * lat_w) + p]);
      }
    }

    const auto t_vd0 = std::chrono::steady_clock::now();
    decoded_rgba = h3::qwen21_vae::decode_rgba(*vae, final_hwc.data(), lat_h, lat_w, stream, true);
    const auto t_vd1 = std::chrono::steady_clock::now();
    vae_dec_ms = std::chrono::duration<double, std::milli>(t_vd1 - t_vd0).count();

    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    const double used_gb = static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
    const double te_ms = std::chrono::duration<double, std::milli>(t_te1 - t_te0).count();
    const double warm_total_s = (te_ms + vae_enc_ms + prefix_ms + steps_ms + vae_dec_ms) / 1000.0;

    std::printf("E2E[rep=%d] ckpt=%s %dx%d steps=%d cfg=%.1f refs=%d | load(te=%.2fs,vae=%.2fs,dit=%.2fs) | "
                "te=%.0fms vae_enc=%.0fms dit_prefix=%.0fms dit_steps=%.0fms (%.0fms/step) vae_dec=%.0fms | "
                "warm_total=%.3fs vram_used=%.2fGB\n",
                rep, ckpt.filename().string().c_str(), width, height, steps, cfg_scale, has_ref ? 1 : 0,
                std::chrono::duration<double>(t_te_load1 - t_te_load0).count(),
                std::chrono::duration<double>(t_vae_load1 - t_vae_load0).count(),
                std::chrono::duration<double>(t_dit_load1 - t_dit_load0).count(),
                te_ms, vae_enc_ms, prefix_ms, steps_ms, steps_ms / static_cast<double>(steps), vae_dec_ms,
                warm_total_s, used_gb);
  }

  write_ppm(out_ppm, decoded_rgba, height, width);
  std::printf("WROTE %s\n", out_ppm.string().c_str());
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  int dev_cnt = 0; if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) return 77;
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));

  int rc = 0;
  try {
    std::string mode = "kernel_check";
    if (argc >= 3 && std::string(argv[1]) == "--mode") mode = argv[2];
    if (mode == "kernel_check") {
      rc = run_kernel_check(stream);
    } else if (mode == "parity") {
      if (argc < 5) throw std::invalid_argument("parity requires <ckpt> <dump_dir>");
      rc = run_parity(argv[3], argv[4], stream);
    } else if (mode == "e2e") {
      rc = run_e2e(argc, argv, stream);
    } else {
      throw std::invalid_argument("unknown mode: " + mode);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: %s\n", e.what());
    rc = 1;
  }

  CUDA_CHECK(cudaStreamDestroy(stream));
  return rc;
}
