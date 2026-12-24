// L1 parity + speed for the native CrispVAE decoder (vae::Decoder auto-detecting a crispvae checkpoint) against
// crispvae.py. Inputs: argv or env CRISPVAE_WEIGHTS (minimax_h3_crispvae_bf16.safetensors), CRISPVAE_LATENT (a
// safetensors holding the normalised latent [24,T,h,w], key "video" or its only tensor), optional CRISPVAE_REF (.npy
// [F,16h,16w,3], u1 from decode_clip or f4 from decode_latent; its F may be a prefix of the clip), CRISPVAE_MIN_PSNR
// (default 45 dB), CRISPVAE_RUNS (default 2), CRISPVAE_OUT (.npy u1 dump of the native frames).
#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "models/vae/video/vae.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

using namespace h3;
namespace fs = std::filesystem;

struct Npy {
  bool is_f32 = false;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> u8;
  std::vector<float> f32;
};

Npy read_npy(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  check::require(bool(f), "cannot open " + path.string());
  char magic[8];
  f.read(magic, 8);
  check::require(std::memcmp(magic, "\x93NUMPY", 6) == 0, "bad npy magic: " + path.string());
  std::uint32_t hlen = 0;
  if (magic[6] == 1) {
    std::uint16_t h16 = 0;
    f.read(reinterpret_cast<char*>(&h16), 2);
    hlen = h16;
  } else {
    f.read(reinterpret_cast<char*>(&hlen), 4);
  }
  std::string header(hlen, ' ');
  f.read(header.data(), hlen);
  Npy out;
  out.is_f32 = header.find("'<f4'") != std::string::npos;
  check::require(out.is_f32 || header.find("'|u1'") != std::string::npos, "reference must be u1 or <f4: " + header);
  check::require(header.find("'fortran_order': False") != std::string::npos, "reference must be C order");
  const std::size_t lp = header.find('(', header.find("'shape'")), rp = header.find(')', lp);
  std::string dims = header.substr(lp + 1, rp - lp - 1);
  std::size_t at = 0, count = 1;
  while (at < dims.size()) {
    const std::size_t comma = std::min(dims.find(',', at), dims.size());
    const std::string tok = dims.substr(at, comma - at);
    if (tok.find_first_of("0123456789") != std::string::npos) {
      out.shape.push_back(std::stoll(tok));
      count *= std::size_t(out.shape.back());
    }
    at = comma + 1;
  }
  if (out.is_f32) {
    out.f32.resize(count);
    f.read(reinterpret_cast<char*>(out.f32.data()), std::streamsize(count * 4));
  } else {
    out.u8.resize(count);
    f.read(reinterpret_cast<char*>(out.u8.data()), std::streamsize(count));
  }
  check::require(bool(f), "short read: " + path.string());
  return out;
}

void write_npy_u8(const fs::path& path, const std::vector<std::uint8_t>& data, int frames, int h, int w) {
  std::string header = "{'descr': '|u1', 'fortran_order': False, 'shape': (" + std::to_string(frames) + ", " +
                       std::to_string(h) + ", " + std::to_string(w) + ", 3), }";
  header.resize(((header.size() + 11 + 63) / 64) * 64 - 11, ' ');
  header += '\n';
  std::ofstream f(path, std::ios::binary);
  const std::uint16_t hlen = std::uint16_t(header.size());
  f.write("\x93NUMPY\x01\x00", 8);
  f.write(reinterpret_cast<const char*>(&hlen), 2);
  f.write(header.data(), std::streamsize(header.size()));
  f.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
  check::require(bool(f), "cannot write " + path.string());
}

fs::path input(int argc, char** argv, int index, const char* env, bool required) {
  if (argc > index) return fs::path(argv[index]);
  const std::string v = os::env_var(env);
  if (v.empty()) {
    if (required) throw check::Skip{std::string(env) + " is not set"};
    return {};
  }
  if (!fs::exists(v)) throw check::Skip{std::string("missing ") + v};
  return fs::path(v);
}

struct Latent {
  std::vector<float> data;
  int t = 0, h = 0, w = 0;
};

Latent read_latent(const fs::path& path) {
  const Safetensors st(path);
  const std::string name = st.has("video") ? "video" : st.names().front();
  const TensorView& v = st.at(name);
  check::require(v.shape.size() >= 4 && v.shape[v.shape.size() - 4] == 24, name + ": expected [..., 24, T, h, w]");
  Latent l;
  const std::size_t r = v.shape.size();
  l.t = int(v.shape[r - 3]), l.h = int(v.shape[r - 2]), l.w = int(v.shape[r - 1]);
  l.data.resize(std::size_t(24) * l.t * l.h * l.w);
  read_into(st, name, l.data.data(), l.data.size());
  return l;
}

struct Score {
  double psnr = 0, snr = 0, max_abs = 0, worst_frame_psnr = 1e9;
  int worst_frame = -1;
};

Score score(const Npy& ref, const std::vector<std::uint8_t>& u8, const std::vector<float>& f32, std::size_t frame_elems) {
  const double peak = ref.is_f32 ? 1.0 : 255.0;
  const std::size_t frames = (ref.is_f32 ? ref.f32.size() : ref.u8.size()) / frame_elems;
  double err = 0, sig = 0, ma = 0;
  Score s;
  for (std::size_t f = 0; f < frames; ++f) {
    double fe = 0;
    for (std::size_t i = f * frame_elems; i < (f + 1) * frame_elems; ++i) {
      const double a = ref.is_f32 ? double(ref.f32[i]) : double(ref.u8[i]);
      const double b = ref.is_f32 ? double(f32[i]) : double(u8[i]);
      fe += (a - b) * (a - b);
      sig += a * a;
      ma = std::max(ma, std::abs(a - b));
    }
    err += fe;
    const double fp = fe > 0 ? 10.0 * std::log10(peak * peak * double(frame_elems) / fe) : 200.0;
    if (fp < s.worst_frame_psnr) s.worst_frame_psnr = fp, s.worst_frame = int(f);
  }
  const double n = double(frames * frame_elems);
  s.psnr = err > 0 ? 10.0 * std::log10(peak * peak * n / err) : 200.0;
  s.snr = err > 0 ? 10.0 * std::log10(sig / err) : 200.0;
  s.max_abs = ma;
  return s;
}

double env_num(const char* name, double fallback) {
  const std::string v = os::env_var(name);
  return v.empty() ? fallback : std::stod(v);
}

}

int main(int argc, char** argv) {
  return check::run("crispvae_parity", [&] {
    const fs::path weights = input(argc, argv, 1, "CRISPVAE_WEIGHTS", true);
    const fs::path latent_path = input(argc, argv, 2, "CRISPVAE_LATENT", true);
    const fs::path ref_path = input(argc, argv, 3, "CRISPVAE_REF", false);
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};

    check::require(!check::error_of([&] { vae::Decoder bad(weights, vae::DecodePrecision::int8, vae::DecoderArch::stock36); })
                        .empty(),
                   "asking for stock36 on a CrispVAE checkpoint throws");
    const auto t_load = std::chrono::steady_clock::now();
    vae::Decoder dec(weights);
    const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load).count();
    check::require(dec.arch() == vae::DecoderArch::crisp, "auto-detect picks CrispVAE");

    const Latent lat = read_latent(latent_path);
    const Npy ref = ref_path.empty() ? Npy{} : read_npy(ref_path);
    const int frames = vae::Decoder::output_frames(lat.t), H = 16 * lat.h, W = 16 * lat.w;
    const std::size_t frame_elems = std::size_t(H) * W * 3;
    const bool want_f32 = !ref_path.empty() && ref.is_f32;
    const std::size_t scratch = dec.scratch_bytes(lat.t, lat.h, lat.w, want_f32);
    std::printf("crispvae: latent [24,%d,%d,%d] -> %d frames %dx%d, load_ms=%.1f scratch=%.2f GiB\n", lat.t, lat.h,
                lat.w, frames, W, H, load_ms, double(scratch) / double(1ull << 30));

    Arena arena;
    arena.resize(scratch);
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));

    std::vector<std::uint8_t> out;
    std::vector<float> out_f32;
    const int runs = std::max(1, int(env_num("CRISPVAE_RUNS", 2)));
    for (int r = 0; r < runs; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      out = dec.decode(lat.data.data(), lat.t, lat.h, lat.w, arena.at(0), arena.capacity(), stream,
                       want_f32 ? &out_f32 : nullptr);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::printf("crispvae: run %d decode_ms=%.1f (%.2f ms/frame)\n", r, ms, ms / frames);
    }
    std::printf("crispvae: vram used_by_process=%.2f GiB of %.2f GiB (scratch arena %.2f GiB)\n",
                double(total_b - free_b) / double(1ull << 30), double(total_b) / double(1ull << 30),
                double(scratch) / double(1ull << 30));
    CUDA_CHECK(cudaStreamDestroy(stream));
    check::require(out.size() == std::size_t(frames) * frame_elems, "frame count matches output_frames");

    if (const std::string dump = os::env_var("CRISPVAE_OUT"); !dump.empty()) {
      write_npy_u8(dump, out, frames, H, W);
      std::printf("crispvae: wrote %s\n", dump.c_str());
    }
    if (ref_path.empty()) {
      std::printf("crispvae: no CRISPVAE_REF, speed only\n");
      return;
    }
    check::require(ref.shape.size() == 4 && ref.shape[1] == H && ref.shape[2] == W && ref.shape[3] == 3 &&
                       ref.shape[0] >= 1 && ref.shape[0] <= frames,
                   "reference shape [F<=" + std::to_string(frames) + "," + std::to_string(H) + "," + std::to_string(W) + ",3]");
    const Score s = score(ref, out, out_f32, frame_elems);
    const double bar = env_num("CRISPVAE_MIN_PSNR", 45.0);
    std::printf("crispvae: vs crispvae.py (%s, %lld frames) PSNR=%.2f dB SNR=%.2f dB max_abs=%.4g worst_frame=%d (%.2f dB) bar=%.1f\n",
                ref.is_f32 ? "f32" : "u8", static_cast<long long>(ref.shape[0]), s.psnr, s.snr, s.max_abs,
                s.worst_frame, s.worst_frame_psnr, bar);
    check::require(s.psnr >= bar, "PSNR " + std::to_string(s.psnr) + " below " + std::to_string(bar) + " dB");
  });
}
