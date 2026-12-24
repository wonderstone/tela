#include "models/vae/video/config.h"
#include "models/vae/video/crisp.h"
#include "models/vae/video/decode_kernels.h"
#include "models/vae/video/vae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace h3::vae {
namespace {

constexpr int k_tile_overlap = 32;
constexpr int k_frame_pre_padding = 3;
constexpr int k_tokens_chunk_size = 5;
constexpr int k_token_overlap = 2;
constexpr int k_frame_overlap = 5;
constexpr int k_chunk_dec = k_tokens_chunk_size * k_vae_ratio_t;
constexpr int k_ring_slots = 2, k_max_tile_batch = 24, k_ff_tile_slice = 24;
constexpr int k_w4_group = 128, k_w4_out_group = 64;

constexpr int k_tileshare_start = 6;

int attn_micro_batch(int b_max) {
  static std::array<std::atomic<int>, 64> l2_cache{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return b_max;
  const bool in_cache = dev >= 0 && dev < int(l2_cache.size());
  int l2 = in_cache ? l2_cache[std::size_t(dev)].load(std::memory_order_relaxed) : 0;
  if (l2 == 0) {
    int attr = 0;
    l2 = (cudaDeviceGetAttribute(&attr, cudaDevAttrL2CacheSize, dev) == cudaSuccess && attr > 0) ? attr : -1;
    if (in_cache) l2_cache[std::size_t(dev)].store(l2, std::memory_order_relaxed);
  }
  return l2 >= (32 << 20) ? std::min(4, b_max) : b_max;
}

std::unique_ptr<Pinned> alloc_pinned(std::size_t bytes, const char* label) {
  const std::size_t avail = os::host_mem_available_bytes();
  if (avail > 0 && bytes > avail)
    throw std::runtime_error(std::string(label) + ": need " + std::to_string(bytes) +
                             " pinned host bytes, only " + std::to_string(avail) + " available");
  return std::make_unique<Pinned>(bytes);
}

float tile_weight_1d(int i, int n, int u, int len, int ov_prev, int ov_next) {
  float w = 1.f;
  if (i > 0 && u < ov_prev) w *= (float(u) + 0.5f) / float(ov_prev);
  if (i < n - 1 && u >= len - ov_next) w *= (float(len - 1 - u) + 0.5f) / float(ov_next);
  return w;
}
constexpr std::size_t k_blas_ws_bytes = 4 * 1024 * 1024, k_pinned_io_bytes = 128 * 1024 * 1024;

struct CudaEvent {
  cudaEvent_t ev = nullptr;
  CudaEvent() { CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); }
  ~CudaEvent() { if (ev) cudaEventDestroy(ev); }
  CudaEvent(const CudaEvent&) = delete;
  CudaEvent& operator=(const CudaEvent&) = delete;
};

struct CopyStream {
  cudaStream_t s = nullptr;
  CopyStream() { CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~CopyStream() { if (s) { gpu::drain_teardown(s); cudaStreamDestroy(s); } }
  CopyStream(const CopyStream&) = delete;
  CopyStream& operator=(const CopyStream&) = delete;
};

struct StreamSyncGuard {
  cudaStream_t s = nullptr;
  bool synced = false;
  ~StreamSyncGuard() { if (!synced) gpu::drain_teardown(s); }
};

struct LayerWeights {
  linear::Weight qkv, out, w1, w2;
};

linear::Weight carve_linear(Bump& b, int rows, int cols, bool is_int4, int group) {
  if (!is_int4) {
    return {.codes = b.alloc<std::int8_t>(std::size_t(rows) * cols),
            .scale = b.alloc<float>(std::size_t(rows)),
            .bias = b.alloc<__nv_bfloat16>(std::size_t(rows)),
            .rows = rows, .cols = cols};
  }
  linear::Weight w{};
  w.codes = b.alloc<std::uint8_t>(std::size_t(rows) * (cols / 2), 128);
  w.w_scale = b.alloc<__half>(std::size_t(cols / group) * rows, 128);
  w.bias = b.alloc<__nv_bfloat16>(std::size_t(rows), 128);
  w.rows = rows;
  w.cols = cols;
  w.group_size = group;
  return w;
}

LayerWeights carve_layer(Bump& b, bool is_int4) {
  return {.qkv = carve_linear(b, k_dec_qkv_dim, k_dec_dim, is_int4, k_w4_group),
          .out = carve_linear(b, k_dec_dim, k_dec_dim, is_int4, k_w4_out_group),
          .w1 = carve_linear(b, k_dec_ff_w1_dim, k_dec_dim, is_int4, k_w4_group),
          .w2 = carve_linear(b, k_dec_dim, k_dec_ff_dim, is_int4, k_w4_group)};
}

StaticWeights carve_static(Bump& b) {
  const std::size_t vec36 = std::size_t(k_dec_layers) * k_dec_dim;
  return {.post_q_w = b.alloc<float>(std::size_t(k_latent_channels) * k_latent_channels),
          .post_q_b = b.alloc<float>(k_latent_channels),
          .x_emb_w = b.alloc<float>(std::size_t(k_dec_dim) * k_latent_channels),
          .x_emb_b = b.alloc<float>(k_dec_dim),
          .reg_tokens = b.alloc<float>(std::size_t(k_dec_reg_tokens) * k_dec_dim),
          .norm_out_w = b.alloc<float>(k_dec_dim),
          .norm_out_b = b.alloc<float>(k_dec_dim),
          .proj_out_b = b.alloc<float>(k_dec_proj_out_dim),
          .proj_out_w = b.alloc<__half>(std::size_t(k_dec_proj_out_dim) * k_dec_dim),
          .norm1 = b.alloc<float>(vec36),
          .norm2 = b.alloc<float>(vec36),
          .scale1 = b.alloc<float>(vec36),
          .scale2 = b.alloc<float>(vec36)};
}

std::size_t static_weights_bytes() { Bump b = Bump::measure(); carve_static(b); return b.bytes(); }
std::size_t layer_slot_bytes(bool is_int4) { Bump b = Bump::measure(); carve_layer(b, is_int4); return b.bytes(); }

struct CodedInt4Buf {
  std::uint8_t* codes = nullptr;
  __half* scale = nullptr;
  int rows = 0, cols = 0, stride = 0, group = k_w4_group;
  linear::Coded view(int row_off = 0, int sub_rows = -1) const {
    const int r = sub_rows < 0 ? rows : sub_rows;
    return linear::Coded{codes + std::size_t(row_off) * (cols / 2), nullptr, r, cols,
                         scale + row_off, nullptr, stride, 0, group};
  }
};

CodedInt4Buf coded_int4_at(void* memory, int rows, int cols, int group) {
  const int stride = ((rows + 7) / 8) * 8;
  auto* base = static_cast<std::uint8_t*>(memory);
  const std::size_t code_bytes = round_up(std::size_t(rows) * (cols / 2), std::size_t(128));
  return {base, reinterpret_cast<__half*>(base + code_bytes), rows, cols, stride, group};
}

struct W4WeightConverter {
  static constexpr std::size_t k_max_elems = std::size_t(k_dec_ff_w1_dim) * k_dec_dim;
  std::vector<std::int8_t> host_i8;
  std::vector<float> host_s8;
  Arena arena;
  CopyStream stream;
  std::int8_t* dev_i8 = nullptr;
  float *dev_s8 = nullptr, *dev_f32 = nullptr;
  std::uint8_t* dev_q4 = nullptr;
  __half* dev_s4 = nullptr;

  void carve(Bump& b) {
    dev_i8 = b.alloc<std::int8_t>(k_max_elems);
    dev_s8 = b.alloc<float>(k_dec_ff_w1_dim);
    dev_f32 = b.alloc<float>(k_max_elems);
    dev_q4 = b.alloc<std::uint8_t>(k_max_elems / 2);
    dev_s4 = b.alloc<__half>(k_max_elems / k_w4_out_group);
  }

  W4WeightConverter() : host_i8(k_max_elems), host_s8(k_dec_ff_w1_dim) {
    Bump m = Bump::measure();
    carve(m);
    arena.resize(m.bytes());
    Bump b = Bump::over(arena.at(0), arena.capacity());
    carve(b);
  }

  void load(const Safetensors& st, const std::string& key_prefix, const linear::Weight& w) {
    const std::size_t elems = std::size_t(w.rows) * w.cols;
    read_into(st, key_prefix + ".weight", host_i8.data(), elems);
    read_into(st, key_prefix + ".weight_scale", host_s8.data(), w.rows);
    CUDA_CHECK(cudaMemcpyAsync(dev_i8, host_i8.data(), elems, cudaMemcpyHostToDevice, stream.s));
    CUDA_CHECK(cudaMemcpyAsync(dev_s8, host_s8.data(), std::size_t(w.rows) * sizeof(float), cudaMemcpyHostToDevice, stream.s));
    linear::int8::dequantize_weight({.codes = dev_i8, .scale = dev_s8, .rows = w.rows, .cols = w.cols}, dev_f32, stream.s);
    launch_quantize_weight_w4a4(dev_f32, w.rows, w.cols, w.group_size, dev_q4, dev_s4, stream.s);
    CUDA_CHECK(cudaMemcpyAsync(w.codes, dev_q4, elems / 2, cudaMemcpyDeviceToHost, stream.s));
    CUDA_CHECK(cudaMemcpyAsync(const_cast<__half*>(w.w_scale), dev_s4,
                               std::size_t(w.cols / w.group_size) * w.rows * sizeof(__half),
                               cudaMemcpyDeviceToHost, stream.s));
    gpu::sync_setup(stream.s);
  }
};

std::pair<int, int> decode_temporal_chunks(int z_len) {
  int pseudo = z_len + k_token_drop;
  int pad = (k_tokens_chunk_size - (pseudo % k_tokens_chunk_size)) % k_tokens_chunk_size;
  pseudo += pad;
  int num_chunks = pseudo / k_tokens_chunk_size - 1;
  if (num_chunks < 1) { pad += k_tokens_chunk_size; ++num_chunks; }
  return {pad, num_chunks};
}

int decode_temporal_pad_frames(int z_len_padded, int pad_tokens) {
  if (pad_tokens <= 0) return 0;
  const int intra_tail = k_clip_length % k_vae_ratio_t, z_before = z_len_padded - pad_tokens;
  int total = 0;
  for (int k = 0; k < pad_tokens; ++k)
    total += ((z_before + k) % k_tokens_chunk_size == 0) ? intra_tail : k_vae_ratio_t;
  return total;
}

struct ChunkFrames { int t0_lat = 0, t1_lat = 0, part0 = 0, part1 = 0; };

ChunkFrames chunk_frames(int ch, int z_t) {
  const int t0 = ch * k_tokens_chunk_size, t1 = std::min(t0 + k_tokens_chunk_size + k_token_overlap, z_t);
  const int cf = std::max(0, t1 - t0) * k_vae_ratio_t;
  auto part = [&](int j) {
    const int f0 = j * k_chunk_dec, f1 = std::min(f0 + k_chunk_dec, cf);
    return std::max(0, f1 - f0 - k_frame_pre_padding);
  };
  return {t0, t1, part(0), part(1)};
}

struct DecodePlan {
  bool single_tile = false, still = false, tileshare = false;
  int tileshare_k = 0, max_owned = 0;
  int t = 0, h_lat = 0, w_lat = 0, H = 0, W = 0;
  Tiles ty, tx;
  int ny = 1, nx = 1, total_tiles = 1, th = 0, tw = 0, th_lat = 0, tw_lat = 0;
  int B_max = 1, ff_slice = 1, tile_groups = 1, pad_tokens = 0, num_chunks = 1, z_t = 0, T_chunk = 0, kept_max = 0;
  int rows_per_tile = 0, total_rows = 0, ff_rows = 0, max_oy = 1, max_ox = 1;
  int n_unique = 0, n_shared = 0, proj_t_slice = 1, attn_batch = 1;
};

DecodePlan make_decode_plan(int t, int h_lat, int w_lat, bool single_tile = false,
                            int tile_batch_max = k_max_tile_batch, int ff_slice_max = k_ff_tile_slice,
                            bool tileshare = false, int proj_t_max = 0) {
  if (t <= 0 || h_lat <= 0 || w_lat <= 0) throw std::invalid_argument("vae decoder: invalid latent shape");
  DecodePlan p;
  p.single_tile = single_tile, p.t = t, p.h_lat = h_lat, p.w_lat = w_lat;
  p.H = h_lat * k_vae_ratio, p.W = w_lat * k_vae_ratio;
  if (single_tile) {
    p.th = p.H, p.tw = p.W, p.th_lat = h_lat, p.tw_lat = w_lat, p.z_t = t, p.T_chunk = t;
  } else {
    p.ty = split_tiles(p.H, k_tile_overlap, k_tile_size, k_vae_ratio);
    p.tx = split_tiles(p.W, k_tile_overlap, k_tile_size, k_vae_ratio);
    p.ny = int(p.ty.start.size()), p.nx = int(p.tx.start.size()), p.total_tiles = p.ny * p.nx;
    p.th = p.ty.length[0], p.tw = p.tx.length[0], p.th_lat = p.th / k_vae_ratio, p.tw_lat = p.tw / k_vae_ratio;
    p.B_max = std::min({std::max(1, tile_batch_max), k_max_tile_batch, p.total_tiles});
    p.tile_groups = div_up(p.total_tiles, p.B_max);
    p.still = (t == 1);
    if (p.still) {
      p.z_t = p.T_chunk = k_tokens_chunk_size, p.kept_max = 1;
    } else {
      const auto [pad, chunks] = decode_temporal_chunks(t);
      p.pad_tokens = pad, p.num_chunks = chunks;
      p.z_t = t + pad, p.T_chunk = std::min(p.z_t, k_tokens_chunk_size + k_token_overlap);
      p.kept_max = k_clip_length + k_frame_overlap;
    }
    p.max_oy = p.ty.overlap.empty() ? 1 : *std::max_element(p.ty.overlap.begin(), p.ty.overlap.end());
    p.max_ox = p.tx.overlap.empty() ? 1 : *std::max_element(p.tx.overlap.begin(), p.tx.overlap.end());
  }
  p.rows_per_tile = p.T_chunk * p.th_lat * p.tw_lat + k_dec_suffix_tokens;
  p.total_rows = p.B_max * p.rows_per_tile;
  p.ff_slice = std::min(std::max(1, ff_slice_max), p.B_max);
  p.ff_rows = p.ff_slice * p.rows_per_tile;
  p.tileshare = tileshare && !single_tile && p.total_tiles > 1;
  p.tileshare_k = p.tileshare ? k_tileshare_start : k_dec_layers;
  p.max_owned = p.th_lat * p.tw_lat;
  p.n_unique = p.T_chunk * p.h_lat * p.w_lat;
  p.n_shared = p.n_unique + p.total_tiles * k_dec_suffix_tokens;
  p.proj_t_slice = (proj_t_max > 0) ? std::min(proj_t_max, p.T_chunk) : p.T_chunk;
  p.attn_batch = tileshare ? attn_micro_batch(p.B_max) : p.B_max;
  return p;
}

struct DecodeScratch {
  std::byte *dev_static = nullptr, *dev_ring = nullptr, *dev_layers = nullptr;
  void* dev_blas_ws = nullptr;
  __half *dev_prev_overlap = nullptr, *dev_tiles_px = nullptr, *buf_x = nullptr;
  __half *buf_x_shared = nullptr, *buf_ln_shared = nullptr;
  float *buf_proj_shared = nullptr, *buf_x_accum = nullptr;
  float2* buf_rope = nullptr;
  std::int32_t* buf_segs = nullptr;
  int *dev_kept = nullptr, *dev_tile_yx = nullptr, *dev_ts_offsets = nullptr;
  TileCover* dev_ts_covers = nullptr;
  int* dev_ts_owned_counts = nullptr;
  std::int16_t* dev_ts_owned_lyx = nullptr;
  float *dev_z = nullptr, *dev_latent = nullptr, *dev_mean = nullptr, *dev_std = nullptr;
  std::byte *buf_coded_a = nullptr, *buf_coded_b = nullptr;
  __nv_bfloat16 *buf_qkv = nullptr, *buf_attn = nullptr;
  void* buf_attn_ws = nullptr;
  __half *dev_canvas = nullptr, *dev_strip_a = nullptr, *dev_strip_b = nullptr, *dev_left = nullptr;
  std::uint8_t* dev_out_u8 = nullptr;
  float* dev_out_f32 = nullptr;
};

DecodeScratch carve_decode(Bump& b, const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes,
                           bool resident_layers, bool is_int4, bool need_f32) {
  DecodeScratch s;
  s.dev_static = b.alloc<std::byte>(static_bytes);

  if (resident_layers) s.dev_layers = b.alloc<std::byte>(std::size_t(k_dec_layers) * slot_bytes);
  else s.dev_ring = b.alloc<std::byte>(std::size_t(k_ring_slots) * slot_bytes);
  s.dev_blas_ws = b.alloc<std::byte>(k_blas_ws_bytes);
  if (!p.single_tile) s.dev_prev_overlap = b.alloc<__half>(std::size_t(k_frame_overlap) * k_rgb_channels * p.H * p.W);
  const std::size_t rope_rows = is_int4 ? std::size_t(p.rows_per_tile) : std::size_t(p.total_rows);
  s.buf_rope = b.alloc<float2>(rope_rows * k_dec_rope_pairs);
  s.buf_segs = b.alloc<std::int32_t>(std::size_t(p.B_max + 1));
  if (!p.single_tile) {
    s.dev_kept = b.alloc<int>(32);
    s.dev_tile_yx = b.alloc<int>(std::size_t(p.total_tiles) * 2);
    s.dev_mean = b.alloc<float>(k_latent_channels);
    s.dev_std = b.alloc<float>(k_latent_channels);

    s.dev_latent = b.alloc<float>(std::size_t(k_latent_channels) * p.T_chunk * p.h_lat * p.w_lat);
  }
  s.dev_z = b.alloc<float>(std::size_t(p.B_max) * k_latent_channels * p.T_chunk * p.th_lat * p.tw_lat);

  if (p.tileshare) {
    const int hw = p.h_lat * p.w_lat;
    s.dev_ts_offsets = b.alloc<int>(std::size_t(hw + 1));
    s.dev_ts_covers = b.alloc<TileCover>(std::size_t(p.total_tiles) * p.th_lat * p.tw_lat);
    s.dev_ts_owned_counts = b.alloc<int>(std::size_t(p.total_tiles));
    s.dev_ts_owned_lyx = b.alloc<std::int16_t>(std::size_t(p.total_tiles) * p.th_lat * p.tw_lat);

    s.buf_x_shared = b.alloc<__half>(std::size_t(p.n_shared) * k_dec_dim);

    const bool micro_batch = (p.B_max < p.total_tiles);
    const int max_rows = std::max(p.total_rows, p.n_shared);
    Bump p1 = b.fork();
    s.buf_x = p1.alloc<__half>(std::size_t(p.total_rows) * k_dec_dim);
    const std::size_t coded_b = linear::int4::coded_bytes(linear::Input::plain, max_rows, k_dec_dim, 0, k_w4_out_group);
    s.buf_coded_a = p1.alloc<std::byte>(coded_b);
    s.buf_coded_b = p1.alloc<std::byte>(coded_b);
    std::size_t qkv_b = std::size_t(max_rows) * k_dec_qkv_dim * sizeof(__nv_bfloat16);
    const std::size_t qkv_tile_b = round_up(std::size_t(p.total_rows) * k_dec_qkv_dim * sizeof(__nv_bfloat16), std::size_t(256));
    if (micro_batch) {

      qkv_b = std::max(qkv_b, qkv_tile_b + std::size_t(p.n_shared) * k_dec_dim * sizeof(float));
    }
    std::byte* qkv_raw = p1.alloc<std::byte>(qkv_b);
    s.buf_qkv = reinterpret_cast<__nv_bfloat16*>(qkv_raw);
    if (micro_batch) s.buf_x_accum = reinterpret_cast<float*>(qkv_raw + qkv_tile_b);
    const int ff_cap = std::min(p.ff_rows, max_rows);
    const std::size_t attn_b = std::max(
        std::size_t(p.total_rows) * k_dec_dim * sizeof(__nv_bfloat16),
        linear::int4::coded_bytes(linear::Input::plain, ff_cap, k_dec_ff_dim, 0, k_w4_group));
    s.buf_attn = reinterpret_cast<__nv_bfloat16*>(p1.alloc<std::byte>(attn_b));
    s.buf_attn_ws = p1.alloc<std::byte>(dec_attn_workspace_bytes(p.attn_batch, p.rows_per_tile));

    Bump p2 = b.fork();
    s.buf_ln_shared = p2.alloc<__half>(std::size_t(p.n_unique) * k_dec_dim);
    s.buf_proj_shared = p2.alloc<float>(std::size_t(p.proj_t_slice) * hw * k_dec_proj_out_dim);
    s.dev_canvas = p2.alloc<__half>(std::size_t(p.kept_max) * k_rgb_channels * p.H * p.W);
    s.dev_out_u8 = p2.alloc<std::uint8_t>(std::size_t(k_clip_length) * p.H * p.W * k_rgb_channels);
    if (need_f32) s.dev_out_f32 = p2.alloc<float>(std::size_t(k_clip_length) * p.H * p.W * k_rgb_channels);

    b.take_max(p1);
    b.take_max(p2);
    return s;
  }

  if (!p.single_tile)
    s.dev_tiles_px = b.alloc<__half>(std::size_t(p.total_tiles) * p.kept_max * k_rgb_channels * p.th * p.tw);

  Bump p1 = b.fork();
  s.buf_x = p1.alloc<__half>(std::size_t(p.total_rows) * k_dec_dim);
  std::size_t coded_b = is_int4
      ? linear::int4::coded_bytes(linear::Input::plain, p.total_rows, k_dec_dim, 0, k_w4_out_group)
      : linear::int8::coded_bytes(linear::Input::plain, p.total_rows, k_dec_dim);
  if (p.single_tile) {
    coded_b = std::max(coded_b, std::size_t(k_rgb_channels) * (p.T_chunk * k_vae_ratio_t) * p.th * p.tw * sizeof(float));
  }
  s.buf_coded_a = p1.alloc<std::byte>(coded_b);
  s.buf_coded_b = p1.alloc<std::byte>(coded_b);
  std::size_t qkv_b = std::max(
      std::size_t(p.total_rows) * k_dec_qkv_dim * sizeof(__nv_bfloat16),
      std::size_t(p.ff_slice) * (p.T_chunk * p.th_lat * p.tw_lat) * k_dec_proj_out_dim * sizeof(float));
  if (!is_int4) qkv_b = std::max(qkv_b, std::size_t(p.ff_rows) * k_dec_ff_dim * sizeof(__nv_bfloat16));
  s.buf_qkv = reinterpret_cast<__nv_bfloat16*>(p1.alloc<std::byte>(qkv_b));
  const std::size_t attn_b = std::max(
      std::size_t(p.total_rows) * k_dec_dim * sizeof(__nv_bfloat16),
      is_int4 ? linear::int4::coded_bytes(linear::Input::plain, p.ff_rows, k_dec_ff_dim, 0, k_w4_out_group)
              : linear::int8::coded_bytes(linear::Input::plain, p.ff_rows, k_dec_ff_dim));
  s.buf_attn = reinterpret_cast<__nv_bfloat16*>(p1.alloc<std::byte>(attn_b));
  if (is_int4) s.buf_attn_ws = p1.alloc<std::byte>(dec_attn_workspace_bytes(p.B_max, p.rows_per_tile));

  Bump p2 = b.fork();
  if (!p.single_tile) {
    s.dev_canvas = p2.alloc<__half>(std::size_t(p.kept_max) * k_rgb_channels * p.H * p.W);
    s.dev_strip_a = p2.alloc<__half>(std::size_t(p.kept_max) * k_rgb_channels * p.max_oy * p.W);
    s.dev_strip_b = p2.alloc<__half>(std::size_t(p.kept_max) * k_rgb_channels * p.max_oy * p.W);
    s.dev_left = p2.alloc<__half>(std::size_t(p.kept_max) * k_rgb_channels * p.th * p.max_ox);
    s.dev_out_u8 = p2.alloc<std::uint8_t>(std::size_t(k_clip_length) * p.H * p.W * k_rgb_channels);
    if (need_f32) s.dev_out_f32 = p2.alloc<float>(std::size_t(k_clip_length) * p.H * p.W * k_rgb_channels);
  }
  b.take_max(p1);
  if (!p.single_tile) b.take_max(p2);
  return s;
}

std::size_t measure_decode(const DecodePlan& p, std::size_t static_bytes, std::size_t slot_bytes, bool resident,
                           bool is_int4, bool need_f32) {
  Bump b = Bump::measure();
  carve_decode(b, p, static_bytes, slot_bytes, resident, is_int4, need_f32);
  return b.bytes();
}

struct DecodeChoice {
  DecodePlan plan;
  bool resident = true;
  std::size_t bytes = 0;
};

DecodeChoice select_decode_choice(int t, int h_lat, int w_lat, std::size_t static_bytes, std::size_t slot_bytes,
                                  bool is_int4, std::size_t limit, bool need_f32) {
  const bool want_ts = is_int4;
  const DecodePlan full = make_decode_plan(t, h_lat, w_lat, false, k_max_tile_batch, k_ff_tile_slice, want_ts, 0);
  const std::size_t full_bytes = measure_decode(full, static_bytes, slot_bytes, true, is_int4, need_f32);
  if (limit == 0 || full_bytes <= limit) return {full, true, full_bytes};

  auto try_cfg = [&](bool resident, int b_lim, int ff_lim, bool ts, int proj_t, DecodeChoice& out) -> bool {
    const DecodePlan p = make_decode_plan(t, h_lat, w_lat, false, b_lim, ff_lim, ts, proj_t);
    const std::size_t bytes = measure_decode(p, static_bytes, slot_bytes, resident, is_int4, need_f32);
    if (bytes <= limit) {
      out = {p, resident, bytes};
      return true;
    }
    return false;
  };

  DecodeChoice choice{};
  if (want_ts && full.tileshare) {

    const std::size_t ts_cap = (limit <= (std::size_t(1024) << 20)) ? std::min(limit, std::size_t(800) << 20) : limit;
    auto try_ts = [&](bool resident, int b_lim, int ff_lim, int proj_t) -> bool {
      const DecodePlan p = make_decode_plan(t, h_lat, w_lat, false, b_lim, ff_lim, true, proj_t);
      const std::size_t bytes = measure_decode(p, static_bytes, slot_bytes, resident, is_int4, need_f32);
      if (bytes <= ts_cap) {
        choice = {p, resident, bytes};
        return true;
      }
      return false;
    };
    for (int b_cand : {full.B_max, 8, 4}) {
      if (b_cand > full.B_max) continue;
      if (try_ts(true, b_cand, k_ff_tile_slice, 0)) return choice;
      if (try_ts(true, b_cand, std::min(b_cand, 4), 1)) return choice;
    }
    for (int b_cand : {full.B_max, 8, 4, 2, 1}) {
      if (b_cand > full.B_max) continue;
      if (try_ts(false, b_cand, std::min(b_cand, 4), 1)) return choice;
    }
  }

  for (int b_cand : {full.B_max, 8, 4}) {
    if (b_cand > full.B_max) continue;
    if (try_cfg(true, b_cand, k_ff_tile_slice, false, 0, choice)) return choice;
  }
  for (int b_cand : {full.B_max, 8, 4, 2, 1}) {
    if (b_cand > full.B_max) continue;
    const int ff_lim = (!is_int4 && b_cand > 4) ? 4 : k_ff_tile_slice;
    if (try_cfg(false, b_cand, ff_lim, false, 0, choice)) return choice;
    if (ff_lim > 4 && try_cfg(false, b_cand, 4, false, 0, choice)) return choice;
  }
  const DecodePlan min_p = make_decode_plan(t, h_lat, w_lat, false, 1, 1, false, 0);
  return {min_p, false, measure_decode(min_p, static_bytes, slot_bytes, false, is_int4, need_f32)};
}

void proj_out(const __half* x, const __half* w, int m, float* y, void* ws, cudaStream_t stream) {
  linear::dense_gemm({.w = w, .x = x, .y = y, .m = m, .n = k_dec_proj_out_dim, .k = k_dec_dim,
                      .ab_type = CUDA_R_16F, .cd_type = CUDA_R_32F, .compute = CUBLAS_COMPUTE_32F,
                      .workspace = ws, .workspace_bytes = k_blas_ws_bytes}, stream);
}

void build_tileshare_tables(DecodePlan& p, const DecodeScratch& ws, cudaStream_t stream) {
  const int hw = p.h_lat * p.w_lat, tile_hw = p.th_lat * p.tw_lat;
  std::vector<std::vector<TileCover>> buckets(static_cast<std::size_t>(hw));
  for (int ti = 0; ti < p.ny; ++ti) {
    const int y0 = p.ty.start[ti] / k_vae_ratio;
    const int oy_prev = ti > 0 ? p.ty.overlap[ti - 1] / k_vae_ratio : 0;
    const int oy_next = ti < p.ny - 1 ? p.ty.overlap[ti] / k_vae_ratio : 0;
    for (int tj = 0; tj < p.nx; ++tj) {
      const int x0 = p.tx.start[tj] / k_vae_ratio;
      const int ox_prev = tj > 0 ? p.tx.overlap[tj - 1] / k_vae_ratio : 0;
      const int ox_next = tj < p.nx - 1 ? p.tx.overlap[tj] / k_vae_ratio : 0;
      const int b_id = ti * p.nx + tj;
      for (int ly = 0; ly < p.th_lat; ++ly) {
        const float wy = tile_weight_1d(ti, p.ny, ly, p.th_lat, oy_prev, oy_next);
        for (int lx = 0; lx < p.tw_lat; ++lx) {
          const float wx = tile_weight_1d(tj, p.nx, lx, p.tw_lat, ox_prev, ox_next);
          buckets[std::size_t((y0 + ly) * p.w_lat + (x0 + lx))].push_back(
              TileCover{static_cast<std::int16_t>(b_id), static_cast<std::int16_t>(ly * p.tw_lat + lx), wy * wx});
        }
      }
    }
  }
  std::vector<int> offsets(std::size_t(hw + 1), 0), owned_counts(std::size_t(p.total_tiles), 0);
  std::vector<TileCover> covers;
  covers.reserve(std::size_t(p.total_tiles) * tile_hw);
  std::vector<std::int16_t> owned_lyx(std::size_t(p.total_tiles) * tile_hw, 0);
  int max_own = 0;
  for (int yx = 0; yx < hw; ++yx) {
    auto& vec = buckets[std::size_t(yx)];
    float wsum = 0.f;
    int best_idx = 0;
    for (int i = 0; i < int(vec.size()); ++i) {
      wsum += vec[i].weight;
      if (vec[i].weight > vec[best_idx].weight) best_idx = i;
    }
    const float inv = wsum > 0.f ? (1.f / wsum) : 0.f;
    for (TileCover& c : vec) { c.weight *= inv; covers.push_back(c); }
    offsets[std::size_t(yx + 1)] = int(covers.size());
    const TileCover& best = vec[best_idx];
    int& cnt = owned_counts[std::size_t(best.tile)];
    owned_lyx[std::size_t(best.tile) * tile_hw + cnt] = best.local_yx;
    max_own = std::max(max_own, ++cnt);
  }
  p.max_owned = max_own;
  CUDA_CHECK(cudaMemcpyAsync(ws.dev_ts_offsets, offsets.data(), offsets.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ws.dev_ts_covers, covers.data(), covers.size() * sizeof(TileCover), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ws.dev_ts_owned_counts, owned_counts.data(), owned_counts.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(ws.dev_ts_owned_lyx, owned_lyx.data(), owned_lyx.size() * sizeof(std::int16_t), cudaMemcpyHostToDevice, stream));
}

void run_layer_int4_tail(int l, const StaticWeights& sw, const LayerWeights& lw, void* buf_attn, __half* x_buf,
                         const CodedInt4Buf& cur4, const CodedInt4Buf& out4, const CodedInt4Buf& alt4, int rows,
                         int raw_ff, const float* next_n1, cudaStream_t stream) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  launch_dec_w4a4_res(out4.codes, out4.scale, out4.stride, static_cast<const std::uint8_t*>(lw.out.codes),
                      lw.out.w_scale, lw.out.bias, sw.scale1 + vec_off,
                      rows, k_dec_dim, k_dec_dim, k_w4_out_group, x_buf, stream);
  launch_rms_norm_quant_int4(rows, k_w4_group, x_buf, sw.norm2 + vec_off,
                             cur4.codes, cur4.scale, cur4.stride, stream);

  const int ff_cap = (raw_ff >= rows) ? rows : std::max(8, (raw_ff / 8) * 8);
  for (int r0 = 0; r0 < rows; r0 += ff_cap) {
    const int sr = std::min(ff_cap, rows - r0);
    const CodedInt4Buf w2_in = coded_int4_at(buf_attn, sr, k_dec_ff_dim, k_w4_group);
    const linear::Coded x1 = cur4.view(r0, sr);
    launch_dec_w4a4_swiglu_quant(static_cast<const std::uint8_t*>(x1.codes), x1.group_scale, x1.scale_stride,
                                 static_cast<const std::uint8_t*>(lw.w1.codes), lw.w1.w_scale, lw.w1.bias,
                                 sr, k_dec_ff_dim, k_dec_dim, w2_in.codes, w2_in.scale, w2_in.stride, stream);
    launch_dec_w4a4_res(w2_in.codes, w2_in.scale, w2_in.stride, static_cast<const std::uint8_t*>(lw.w2.codes),
                        lw.w2.w_scale, lw.w2.bias, sw.scale2 + vec_off,
                        sr, k_dec_dim, k_dec_ff_dim, k_w4_group, x_buf + std::size_t(r0) * k_dec_dim, stream);
    if (next_n1) {
      launch_rms_norm_quant_int4(sr, k_w4_group, x_buf + std::size_t(r0) * k_dec_dim, next_n1,
                                 alt4.codes + std::size_t(r0) * (k_dec_dim / 2), alt4.scale + r0, alt4.stride, stream);
    }
  }
}

void run_layer_int4(int l, const StaticWeights& sw, const LayerWeights& lw, const DecodeScratch& ws,
                    std::byte* buf_cur, std::byte* buf_alt, int B, int ff_slice, int rows_per_tile, int total_rows,
                    cudaStream_t stream, bool quant_next = true, int attn_batch = 0) {
  const float* next_n1 = (quant_next && l + 1 < k_dec_layers) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
  const CodedInt4Buf cur4 = coded_int4_at(buf_cur, total_rows, k_dec_dim, k_w4_group);
  const CodedInt4Buf out4 = coded_int4_at(buf_cur, total_rows, k_dec_dim, k_w4_out_group);
  const CodedInt4Buf alt4 = coded_int4_at(buf_alt, total_rows, k_dec_dim, k_w4_group);

  linear::int4::multiply(cur4.view(), lw.qkv, ws.buf_qkv, stream);
  const int ab = (attn_batch > 0) ? std::min(attn_batch, B) : B;
  for (int t0 = 0; t0 < B; t0 += ab) {
    const int nb = std::min(ab, B - t0), r0 = t0 * rows_per_tile;
    launch_dec_attend_quant(ws.buf_qkv + std::size_t(r0) * k_dec_qkv_dim, ws.buf_rope, nb, rows_per_tile,
                            ws.buf_attn_ws, out4.codes + std::size_t(r0) * (k_dec_dim / 2), out4.scale + r0,
                            out4.stride, stream);
  }
  run_layer_int4_tail(l, sw, lw, ws.buf_attn, ws.buf_x, cur4, out4, alt4, total_rows,
                      std::min(ff_slice, B) * rows_per_tile, next_n1, stream);
}

void run_layer_int8(int l, const StaticWeights& sw, const LayerWeights& lw, const DecodeScratch& ws,
                    std::byte* buf_cur, std::byte* buf_alt, int B, int ff_slice, int rows_per_tile, int total_rows,
                    cudaStream_t stream) {
  const std::size_t vec_off = std::size_t(l) * k_dec_dim;
  const float* next_n1 = (l + 1 < k_dec_layers) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
  const linear::int8::CodedBuf cur8 = linear::int8::coded_at(buf_cur, total_rows, k_dec_dim);
  const linear::int8::CodedBuf alt8 = linear::int8::coded_at(buf_alt, total_rows, k_dec_dim);

  linear::int8::multiply(cur8.view(), lw.qkv, ws.buf_qkv, stream);
  flash::attend({.q = ws.buf_qkv, .k = ws.buf_qkv + k_dec_head_dim, .v = ws.buf_qkv + 2 * k_dec_head_dim,
                 .row_stride = k_dec_qkv_dim, .head_stride = 3 * k_dec_head_dim, .rows = total_rows,
                 .q_heads = k_dec_heads, .kv_heads = k_dec_heads, .head_dim = k_dec_head_dim,
                 .norm = flash::Norm::rms, .eps = k_dec_eps, .rope = ws.buf_rope, .rope_pairs = k_dec_rope_pairs,
                 .mask = flash::Mask::full, .segments = ws.buf_segs, .segment_count = B, .out = ws.buf_attn}, stream);
  const linear::Coded out_in =
      linear::int8::quantize(linear::Input::plain, ws.buf_attn, total_rows, k_dec_dim, cur8.codes, stream);
  linear::int8::multiply(out_in, lw.out, ws.buf_qkv, stream);
  launch_add_scaled_norm_quant(total_rows, ws.buf_x, ws.buf_qkv, sw.scale1 + vec_off, sw.norm2 + vec_off,
                               cur8.codes, cur8.scale, stream);

  const int slice_tiles = std::min(ff_slice, B);
  for (int t0 = 0; t0 < B; t0 += slice_tiles) {
    const int nt = std::min(slice_tiles, B - t0), r0 = t0 * rows_per_tile, sr = nt * rows_per_tile;
    linear::int8::multiply_swiglu({cur8.codes + std::size_t(r0) * k_dec_dim, cur8.scale + r0, sr, k_dec_dim},
                                  lw.w1, ws.buf_qkv, stream);
    const linear::Coded w2_in =
        linear::int8::quantize(linear::Input::plain, ws.buf_qkv, sr, k_dec_ff_dim, ws.buf_attn, stream);
    linear::int8::multiply(w2_in, lw.w2, ws.buf_qkv, stream);
    launch_add_scaled_norm_quant(sr, ws.buf_x + std::size_t(r0) * k_dec_dim, ws.buf_qkv, sw.scale2 + vec_off, next_n1,
                                 next_n1 ? (alt8.codes + std::size_t(r0) * k_dec_dim) : nullptr,
                                 next_n1 ? (alt8.scale + r0) : nullptr, stream);
  }
}

void run_layer_int4_tileshare(int l, const StaticWeights& sw, const LayerWeights& lw, const DecodeScratch& ws,
                              std::byte* buf_cur, std::byte* buf_alt, const DecodePlan& p, int ct, int rows_per_tile,
                              int n_shared, cudaStream_t stream) {
  const float* next_n1 = (l + 1 < k_dec_layers) ? (sw.norm1 + std::size_t(l + 1) * k_dec_dim) : nullptr;
  const CodedInt4Buf cur4 = coded_int4_at(buf_cur, n_shared, k_dec_dim, k_w4_group);
  const CodedInt4Buf out4 = coded_int4_at(buf_cur, n_shared, k_dec_dim, k_w4_out_group);
  const CodedInt4Buf alt4 = coded_int4_at(buf_alt, n_shared, k_dec_dim, k_w4_group);

  linear::int4::multiply(cur4.view(), lw.qkv, ws.buf_qkv, stream);

  const int tile_hw = p.th_lat * p.tw_lat;
  const int ab = std::max(1, std::min(p.attn_batch, p.B_max));
  for (int tg = 0; tg < p.total_tiles; tg += ab) {
    const int B = std::min(ab, p.total_tiles - tg);
    const TileShareGather gather{
        ws.dev_tile_yx + tg * 2,
        ws.dev_ts_owned_counts + tg,
        ws.dev_ts_owned_lyx + std::size_t(tg) * tile_hw,
        p.max_owned,
        tg, ct, p.h_lat, p.w_lat, p.th_lat, p.tw_lat};
    launch_dec_attend_quant(ws.buf_qkv, ws.buf_rope, B, rows_per_tile, ws.buf_attn_ws,
                            out4.codes, out4.scale, out4.stride, stream, gather);
  }
  run_layer_int4_tail(l, sw, lw, ws.buf_attn, ws.buf_x_shared, cur4, out4, alt4, n_shared,
                      std::min(p.ff_rows, std::max(p.total_rows, p.n_shared)), next_n1, stream);
}

void run_chunk_tileshare(Ring* ring, const CudaEvent* layer_ready, int ch, int& piece_idx, const DecodePlan& p,
                         const DecodeScratch& ws, std::size_t static_bytes, std::size_t slot_bytes, int t_slice,
                         int ct, int kept_count, cudaStream_t stream) {
  const int tile_hw = p.th_lat * p.tw_lat;
  const int num_patches = ct * tile_hw;
  const int rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int hw = p.h_lat * p.w_lat;
  const int n_unique = ct * hw;
  const int n_shared = n_unique + p.total_tiles * k_dec_suffix_tokens;
  const int k_split = p.tileshare_k;

  launch_build_rope(1, ct, p.th_lat, p.tw_lat, ws.buf_rope, ws.buf_segs, stream);
  Bump sb = Bump::over(ws.dev_static, static_bytes);
  const StaticWeights sw = carve_static(sb);
  std::byte *buf_cur = ws.buf_coded_a, *buf_alt = ws.buf_coded_b;

  for (int tg = 0; tg < p.total_tiles; tg += p.B_max) {
    const int B = std::min(p.B_max, p.total_tiles - tg);
    const int total_rows = B * rows_per_tile;
    launch_denorm_pack_tiles(ws.dev_latent, ws.dev_mean, ws.dev_std, ws.dev_tile_yx + tg * 2, B, t_slice, 0, ct,
                             p.h_lat, p.w_lat, p.th_lat, p.tw_lat, ws.dev_z, stream);
    buf_cur = ws.buf_coded_a;
    buf_alt = ws.buf_coded_b;
    const CodedInt4Buf c0 = coded_int4_at(buf_cur, total_rows, k_dec_dim, k_w4_group);
    launch_embed_norm0_quant_int4(ws.dev_z, B, ct, p.th_lat, p.tw_lat, true, sw, k_w4_group, ws.buf_x,
                                  c0.codes, c0.scale, c0.stride, stream);

    for (int l = 0; l < k_split; ++l) {
      if (layer_ready && ch == 0 && tg == 0) CUDA_CHECK(cudaStreamWaitEvent(stream, layer_ready[l].ev, 0));
      const int piece = piece_idx++;
      std::byte* layer_ptr = ws.dev_layers ? (ws.dev_layers + std::size_t(l) * slot_bytes)
                                           : const_cast<std::byte*>(ring->acquire(piece));
      Bump lb = Bump::over(layer_ptr, slot_bytes);
      const LayerWeights lw = carve_layer(lb, true);
      run_layer_int4(l, sw, lw, ws, buf_cur, buf_alt, B, p.ff_slice, rows_per_tile, total_rows, stream,
                      (l + 1 < k_split), p.attn_batch);
      if (ring) ring->release(piece);
      std::swap(buf_cur, buf_alt);
    }

    const CodedInt4Buf cs = coded_int4_at(buf_cur, n_shared, k_dec_dim, k_w4_group);
    launch_tileshare_blend_x_norm_quant_int4(ws.buf_x, ws.dev_ts_offsets, ws.dev_ts_covers, tg, B, ct, p.h_lat, p.w_lat,
                                             tile_hw, rows_per_tile, p.total_tiles,
                                             sw.norm1 + std::size_t(k_split) * k_dec_dim, ws.buf_x_accum,
                                             ws.buf_x_shared, cs.codes, cs.scale, cs.stride, stream);
  }

  for (int l = k_split; l < k_dec_layers; ++l) {
    if (layer_ready && ch == 0) CUDA_CHECK(cudaStreamWaitEvent(stream, layer_ready[l].ev, 0));
    const int piece = piece_idx++;
    std::byte* layer_ptr = ws.dev_layers ? (ws.dev_layers + std::size_t(l) * slot_bytes)
                                         : const_cast<std::byte*>(ring->acquire(piece));
    Bump lb = Bump::over(layer_ptr, slot_bytes);
    const LayerWeights lw = carve_layer(lb, true);
    run_layer_int4_tileshare(l, sw, lw, ws, buf_cur, buf_alt, p, ct, rows_per_tile, n_shared, stream);
    if (ring) ring->release(piece);
    std::swap(buf_cur, buf_alt);
  }

  launch_layernorm_patches(ws.buf_x_shared, n_unique, n_unique, n_unique, sw.norm_out_w, sw.norm_out_b,
                           ws.buf_ln_shared, stream);
  for (int t0 = 0; t0 < ct; t0 += p.proj_t_slice) {
    const int tc = std::min(p.proj_t_slice, ct - t0);
    proj_out(ws.buf_ln_shared + std::size_t(t0 * hw) * k_dec_dim, sw.proj_out_w, tc * hw, ws.buf_proj_shared,
             ws.dev_blas_ws, stream);
    launch_unpatchify_kept(ws.buf_proj_shared, sw.proj_out_b, ws.dev_kept, kept_count, 1, tc, p.h_lat, p.w_lat,
                           ws.dev_canvas, stream, t0, tc);
  }
}

void run_vit_batch(Ring* ring, const CudaEvent* layer_ready, bool is_int4, int pass_idx,
                   const DecodeScratch& ws, std::size_t static_bytes, std::size_t slot_bytes, int B, int ff_slice,
                   int T, int H_lat, int W_lat, bool apply_post_quant, int kept_count, __half* out_tiles_fp16,
                   DecodeTap* tap, cudaStream_t stream) {
  const int num_patches = T * H_lat * W_lat, rows_per_tile = num_patches + k_dec_suffix_tokens;
  const int total_rows = B * rows_per_tile;
  launch_build_rope(is_int4 ? 1 : B, T, H_lat, W_lat, ws.buf_rope, ws.buf_segs, stream);

  Bump sb = Bump::over(ws.dev_static, static_bytes);
  const StaticWeights sw = carve_static(sb);
  std::byte *buf_cur = ws.buf_coded_a, *buf_alt = ws.buf_coded_b;

  if (is_int4) {
    const CodedInt4Buf c0 = coded_int4_at(buf_cur, total_rows, k_dec_dim, k_w4_group);
    launch_embed_norm0_quant_int4(ws.dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, k_w4_group, ws.buf_x,
                                  c0.codes, c0.scale, c0.stride, stream);
  } else {
    const linear::int8::CodedBuf c0 = linear::int8::coded_at(buf_cur, total_rows, k_dec_dim);
    launch_embed_norm0_quant(ws.dev_z, B, T, H_lat, W_lat, apply_post_quant, sw, ws.buf_x, c0.codes, c0.scale, stream);
  }

  std::vector<__half> tap_row_h;
  if (tap) {
    tap->blocks.resize(std::size_t(k_dec_layers) * rows_per_tile * k_dec_dim);
    tap_row_h.resize(std::size_t(rows_per_tile) * k_dec_dim);
  }

  for (int l = 0; l < k_dec_layers; ++l) {
    const int piece = pass_idx * k_dec_layers + l;
    if (layer_ready && pass_idx == 0) CUDA_CHECK(cudaStreamWaitEvent(stream, layer_ready[l].ev, 0));
    std::byte* layer_ptr = ws.dev_layers ? (ws.dev_layers + std::size_t(l) * slot_bytes)
                                         : const_cast<std::byte*>(ring->acquire(piece));
    Bump lb = Bump::over(layer_ptr, slot_bytes);
    const LayerWeights lw = carve_layer(lb, is_int4);

    if (is_int4) run_layer_int4(l, sw, lw, ws, buf_cur, buf_alt, B, ff_slice, rows_per_tile, total_rows, stream);
    else run_layer_int8(l, sw, lw, ws, buf_cur, buf_alt, B, ff_slice, rows_per_tile, total_rows, stream);

    if (ring) ring->release(piece);
    std::swap(buf_cur, buf_alt);

    if (tap) {
      CUDA_CHECK(cudaMemcpyAsync(tap_row_h.data(), ws.buf_x, tap_row_h.size() * sizeof(__half), cudaMemcpyDeviceToHost, stream));
      gpu::sync_diagnostic(stream);
      float* dst = tap->blocks.data() + std::size_t(l) * rows_per_tile * k_dec_dim;
      for (std::size_t i = 0; i < tap_row_h.size(); ++i) dst[i] = __half2float(tap_row_h[i]);
    }
  }

  auto* buf_ln = reinterpret_cast<__half*>(ws.buf_attn);
  launch_layernorm_patches(ws.buf_x, B * num_patches, num_patches, rows_per_tile, sw.norm_out_w, sw.norm_out_b, buf_ln, stream);
  auto* buf_proj = reinterpret_cast<float*>(ws.buf_qkv);
  if (tap) {
    proj_out(buf_ln, sw.proj_out_w, num_patches, buf_proj, ws.dev_blas_ws, stream);
    const std::size_t px_elems = std::size_t(k_rgb_channels) * (T * k_vae_ratio_t) * (H_lat * k_vae_ratio) * (W_lat * k_vae_ratio);
    auto* dev_px = reinterpret_cast<float*>(buf_cur);
    launch_unpatchify_tile_f32(buf_proj, sw.proj_out_b, T, H_lat, W_lat, dev_px, stream);
    tap->pixels.resize(px_elems);
    CUDA_CHECK(cudaMemcpyAsync(tap->pixels.data(), dev_px, px_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    gpu::sync_diagnostic(stream);
    return;
  }

  const int slice_tiles = std::min(ff_slice, B);
  const std::size_t tile_px_elems = std::size_t(kept_count) * k_rgb_channels * (H_lat * k_vae_ratio) * (W_lat * k_vae_ratio);
  for (int t0 = 0; t0 < B; t0 += slice_tiles) {
    const int nt = std::min(slice_tiles, B - t0);
    proj_out(buf_ln + std::size_t(t0 * num_patches) * k_dec_dim, sw.proj_out_w, nt * num_patches, buf_proj, ws.dev_blas_ws, stream);
    launch_unpatchify_kept(buf_proj, sw.proj_out_b, ws.dev_kept, kept_count, nt, T, H_lat, W_lat,
                           out_tiles_fp16 + std::size_t(t0) * tile_px_elems, stream);
  }
}

class D2hStager {
 public:
  explicit D2hStager(std::byte* pinned_base) : base_(pinned_base) {}

  void copy_async(std::uint8_t* dst, const std::uint8_t* dev_src, std::size_t bytes, cudaStream_t stream) {
    if (bytes > k_half) {
      CUDA_CHECK(cudaMemcpyAsync(dst, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
      return;
    }
    flush(slot_);
    std::byte* stage = base_ + std::size_t(slot_) * k_half;
    CUDA_CHECK(cudaMemcpyAsync(stage, dev_src, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(slots_[slot_].ev.ev, stream));
    slots_[slot_].dst = dst;
    slots_[slot_].src = stage;
    slots_[slot_].bytes = bytes;
    slots_[slot_].active = true;
    slot_ ^= 1;
  }

  void flush_all() { flush(0); flush(1); }

 private:
  static constexpr std::size_t k_half = k_pinned_io_bytes / 2;
  struct Pending {
    CudaEvent ev;
    std::uint8_t* dst = nullptr;
    const std::byte* src = nullptr;
    std::size_t bytes = 0;
    bool active = false;
  };
  void flush(int idx) {
    if (!slots_[idx].active) return;
    CUDA_CHECK(cudaEventSynchronize(slots_[idx].ev.ev));
    std::memcpy(slots_[idx].dst, slots_[idx].src, slots_[idx].bytes);
    slots_[idx].active = false;
  }
  std::byte* base_ = nullptr;
  Pending slots_[2];
  int slot_ = 0;
};

struct DecodeChunkState {
  const DecodePlan& p;
  const DecodeScratch& ws;
  Ring* ring = nullptr;
  const CudaEvent* layer_ready = nullptr;
  D2hStager& stager;
  std::vector<std::uint8_t>& out_u8;
  std::vector<float>* frames_f32 = nullptr;
  int out_f = 0;
  float* pinned_lat = nullptr;
  std::size_t slot_elems = 0, slot_stride_f = 0;
  CudaEvent lat_ev[2];
  bool lat_busy[2] = {false, false}, has_prev_overlap = false;
  int lat_slot = 0, pass_idx = 0, write_pos = 0, prev_overlap_frames = 0;

  void ensure_out_u8() {
    if (!out_u8.empty()) return;
    const std::size_t n = std::size_t(out_f) * p.H * p.W * k_rgb_channels;
    out_u8.resize(n);
    if (frames_f32) frames_f32->resize(n);
  }
};

void emit_decode_frames(DecodeChunkState& st, const __half* dev_frames, int n_frames, cudaStream_t stream) {
  const int copy_f = std::min(n_frames, std::max(0, st.out_f - st.write_pos));
  if (copy_f <= 0) return;
  const std::size_t u8_bytes = std::size_t(copy_f) * st.p.H * st.p.W * k_rgb_channels;
  launch_finalize_frames(dev_frames, copy_f, st.p.H, st.p.W, st.ws.dev_out_u8,
                         st.frames_f32 ? st.ws.dev_out_f32 : nullptr, stream);
  st.ensure_out_u8();
  const std::size_t byte_off = std::size_t(st.write_pos) * st.p.H * st.p.W * k_rgb_channels;
  st.stager.copy_async(st.out_u8.data() + byte_off, st.ws.dev_out_u8, u8_bytes, stream);
  if (st.frames_f32)
    CUDA_CHECK(cudaMemcpyAsync(st.frames_f32->data() + byte_off, st.ws.dev_out_f32, u8_bytes * sizeof(float),
                               cudaMemcpyDeviceToHost, stream));
  st.write_pos += copy_f;
}

}

void blend_tiles_2d(const Tiles& ty, const Tiles& tx, int th, int tw, int H, int W, int fc,
                    __half* canvas, __half* left, __half*& strip, __half*& new_strip,
                    int& out_y, int& out_x, __half* tiles_px, int first_tile, int batch_tiles,
                    cudaStream_t stream) {
  const int ny = int(ty.start.size()), nx = int(tx.start.size());
  const std::size_t tile_elems = std::size_t(fc) * th * tw;
  for (int bi = 0; bi < batch_tiles; ++bi) {
    const int t_idx = first_tile + bi, i = t_idx / nx, j = t_idx % nx;
    if (j == 0) out_x = 0;
    const int oy_prev = i > 0 ? ty.overlap[i - 1] : 0, oy_next = i < ny - 1 ? ty.overlap[i] : 0;
    const int ox_prev = j > 0 ? tx.overlap[j - 1] : 0, ox_next = j < nx - 1 ? tx.overlap[j] : 0;
    const int keep_h = th - oy_next, keep_w = tw - ox_next;
    __half* tile = tiles_px + std::size_t(bi) * tile_elems;
    if (i > 0) launch_blend_strip_y(strip, tile, fc, th, tw, oy_prev, W, tx.start[j], stream);
    if (j > 0) launch_blend_left_x(left, tile, fc, th, tw, ox_prev, stream);
    if (j < nx - 1) launch_copy_rect(tile, th, tw, 0, keep_w, left, th, ox_next, 0, 0, fc, th, ox_next, stream);
    if (i < ny - 1) launch_copy_rect(tile, th, tw, keep_h, 0, new_strip, oy_next, W, 0, out_x, fc, oy_next, keep_w, stream);
    launch_copy_rect(tile, th, tw, 0, 0, canvas, H, W, out_y, out_x, fc, keep_h, keep_w, stream);
    out_x += keep_w;
    if (j == nx - 1) {
      std::swap(strip, new_strip);
      out_y += keep_h;
    }
  }
}

struct Decoder::Impl {
  bool is_int4 = false;
  std::size_t vram_budget_bytes = 0;
  std::size_t static_bytes = static_weights_bytes(), slot_bytes = 0, layers_base_off = 0;
  std::array<float, k_latent_channels> latents_mean{}, latents_std{};
  std::unique_ptr<Pinned> pinned;
  std::unique_ptr<Pinned> pinned_io = alloc_pinned(k_pinned_io_bytes, "vae decoder io");
  mutable std::unique_ptr<Pinned> pinned_latent;
  mutable std::size_t pinned_latent_bytes = 0;

  float* ensure_pinned_latent(std::size_t bytes) const {
    if (!pinned_latent || pinned_latent_bytes < bytes) {
      pinned_latent.reset();
      pinned_latent_bytes = 0;
      pinned_latent = alloc_pinned(bytes, "vae decoder latent");
      pinned_latent_bytes = bytes;
    }
    return reinterpret_cast<float*>(pinned_latent->data());
  }

  Pieces build_pieces(int passes) const {
    Pieces p;
    p.slot_bytes = slot_bytes;
    p.copies.reserve(std::size_t(passes) * k_dec_layers);
    const std::byte* base = pinned->data() + layers_base_off;
    for (int pass = 0; pass < passes; ++pass)
      for (int l = 0; l < k_dec_layers; ++l)
        p.copies.push_back({Copy{base + std::size_t(l) * slot_bytes, 0, slot_bytes}});
    return p;
  }

  Pieces build_tileshare_pieces(int chunks, int tile_groups, int k_split) const {
    Pieces p;
    p.slot_bytes = slot_bytes;
    p.copies.reserve(std::size_t(chunks) * (std::size_t(tile_groups) * k_split + (k_dec_layers - k_split)));
    const std::byte* base = pinned->data() + layers_base_off;
    for (int ch = 0; ch < chunks; ++ch) {
      for (int tg = 0; tg < tile_groups; ++tg)
        for (int l = 0; l < k_split; ++l)
          p.copies.push_back({Copy{base + std::size_t(l) * slot_bytes, 0, slot_bytes}});
      for (int l = k_split; l < k_dec_layers; ++l)
        p.copies.push_back({Copy{base + std::size_t(l) * slot_bytes, 0, slot_bytes}});
    }
    return p;
  }

  void upload_decode_inputs(DecodePlan& p, const DecodeScratch& ws, bool resident,
                            std::unique_ptr<CopyStream>& copy_stream, CudaEvent& start_ev,
                            std::array<CudaEvent, k_dec_layers>& layer_ready, cudaStream_t stream) const {
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_static, pinned->data(), static_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_mean, latents_mean.data(), k_latent_channels * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_std, latents_std.data(), k_latent_channels * sizeof(float), cudaMemcpyHostToDevice, stream));
    std::vector<int> tile_yx_host(std::size_t(p.total_tiles) * 2);
    for (int ti = 0; ti < p.ny; ++ti)
      for (int tj = 0; tj < p.nx; ++tj) {
        tile_yx_host[(ti * p.nx + tj) * 2] = p.ty.start[ti] / k_vae_ratio;
        tile_yx_host[(ti * p.nx + tj) * 2 + 1] = p.tx.start[tj] / k_vae_ratio;
      }
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_tile_yx, tile_yx_host.data(), tile_yx_host.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    if (p.tileshare) build_tileshare_tables(p, ws, stream);
    if (!resident) return;
    copy_stream = std::make_unique<CopyStream>();
    CUDA_CHECK(cudaEventRecord(start_ev.ev, stream));
    CUDA_CHECK(cudaStreamWaitEvent(copy_stream->s, start_ev.ev, 0));
    const std::byte* host_layers = pinned->data() + layers_base_off;
    for (int l = 0; l < k_dec_layers; ++l) {
      CUDA_CHECK(cudaMemcpyAsync(ws.dev_layers + std::size_t(l) * slot_bytes,
                                 host_layers + std::size_t(l) * slot_bytes, slot_bytes,
                                 cudaMemcpyHostToDevice, copy_stream->s));
      CUDA_CHECK(cudaEventRecord(layer_ready[l].ev, copy_stream->s));
    }
  }

  void run_decode_chunk(DecodeChunkState& st, int ch, const float* latent, int t, int h_lat, int w_lat,
                        cudaStream_t stream) const {
    const DecodePlan& p = st.p;
    const DecodeScratch& ws = st.ws;
    int kept_host[32], kept_count = 0, t0_lat = 0, ct = p.T_chunk, part0_len = 1, part1_len = 0;
    if (p.still) {
      kept_host[kept_count++] = k_frame_pre_padding;
    } else {
      const ChunkFrames cf = chunk_frames(ch, p.z_t);
      t0_lat = cf.t0_lat, ct = cf.t1_lat - cf.t0_lat, part0_len = cf.part0, part1_len = cf.part1;
      for (int k = 0; k < cf.part0; ++k) kept_host[kept_count++] = k_frame_pre_padding + k;
      for (int k = 0; k < cf.part1; ++k) kept_host[kept_count++] = k_chunk_dec + k_frame_pre_padding + k;
    }

    const std::size_t lat_hw = std::size_t(h_lat) * w_lat;
    const int t_start = std::min(t0_lat, t - 1), t_slice = std::min(ct, t - t_start);
    if (st.lat_busy[st.lat_slot]) CUDA_CHECK(cudaEventSynchronize(st.lat_ev[st.lat_slot].ev));
    float* stage = st.pinned_lat + std::size_t(st.lat_slot) * st.slot_stride_f;
    int* pinned_kept = reinterpret_cast<int*>(stage + st.slot_elems);
    std::memcpy(pinned_kept, kept_host, std::size_t(kept_count) * sizeof(int));
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_kept, pinned_kept, std::size_t(kept_count) * sizeof(int), cudaMemcpyHostToDevice, stream));
    const std::size_t slice_bytes = std::size_t(t_slice) * lat_hw * sizeof(float);
    for (int c = 0; c < k_latent_channels; ++c)
      std::memcpy(stage + std::size_t(c) * t_slice * lat_hw, latent + (std::size_t(c) * t + t_start) * lat_hw, slice_bytes);
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_latent, stage, std::size_t(k_latent_channels) * slice_bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(st.lat_ev[st.lat_slot].ev, stream));
    st.lat_busy[st.lat_slot] = true;
    st.lat_slot ^= 1;

    if (p.tileshare) {
      run_chunk_tileshare(st.ring, st.layer_ready, ch, st.pass_idx, p, ws, static_bytes, slot_bytes, t_slice, ct, kept_count, stream);
      if (ch == 0) st.ensure_out_u8();
    } else {
      const std::size_t tile_px_elems = std::size_t(kept_count) * k_rgb_channels * p.th * p.tw;
      for (int tg = 0; tg < p.total_tiles; tg += p.B_max, ++st.pass_idx) {
        const int B = std::min(p.B_max, p.total_tiles - tg);
        launch_denorm_pack_tiles(ws.dev_latent, ws.dev_mean, ws.dev_std, ws.dev_tile_yx + tg * 2, B, t_slice, 0, ct,
                                 h_lat, w_lat, p.th_lat, p.tw_lat, ws.dev_z, stream);
        run_vit_batch(st.ring, st.layer_ready, is_int4, st.pass_idx, ws, static_bytes, slot_bytes, B, p.ff_slice, ct,
                      p.th_lat, p.tw_lat, true, kept_count, ws.dev_tiles_px + std::size_t(tg) * tile_px_elems, nullptr, stream);
      }
      if (ch == 0) st.ensure_out_u8();
      __half *strip = ws.dev_strip_a, *new_strip = ws.dev_strip_b;
      int out_y = 0, out_x = 0;
      blend_tiles_2d(p.ty, p.tx, p.th, p.tw, p.H, p.W, kept_count * k_rgb_channels,
                     ws.dev_canvas, ws.dev_left, strip, new_strip, out_y, out_x, ws.dev_tiles_px, 0, p.total_tiles, stream);
    }

    const std::size_t frame_elems = std::size_t(k_rgb_channels) * p.H * p.W;
    if (p.still) { emit_decode_frames(st, ws.dev_canvas, 1, stream); return; }
    if (part0_len > 0) {
      if (st.has_prev_overlap) {
        launch_blend_temporal(ws.dev_prev_overlap, ws.dev_canvas,
                              std::min({st.prev_overlap_frames, part0_len, k_frame_overlap}), int(frame_elems), stream);
        st.has_prev_overlap = false;
      }
      emit_decode_frames(st, ws.dev_canvas, part0_len, stream);
    }
    if (part1_len > 0) {
      CUDA_CHECK(cudaMemcpyAsync(ws.dev_prev_overlap, ws.dev_canvas + std::size_t(part0_len) * frame_elems,
                                 std::size_t(part1_len) * frame_elems * sizeof(__half), cudaMemcpyDeviceToDevice, stream));
      st.has_prev_overlap = true, st.prev_overlap_frames = part1_len;
    }
    if (ch == p.num_chunks - 1 && st.has_prev_overlap) {
      emit_decode_frames(st, ws.dev_prev_overlap, st.prev_overlap_frames, stream);
      st.has_prev_overlap = false;
    }
  }
};

namespace {

DecoderArch resolve_arch(const Safetensors& st, DecoderArch want, const std::filesystem::path& file) {
  const DecoderArch found = crisp::is_crisp(st.metadata(), st.names()) ? DecoderArch::crisp : DecoderArch::stock36;
  if (want != DecoderArch::automatic && want != found)
    throw std::runtime_error("vae decoder: asked for " + std::string(crisp::arch_name(want)) + " but " +
                             file.filename().string() + " is a " + crisp::arch_name(found) + " checkpoint");
  return found;
}

}

Decoder::Decoder(const std::filesystem::path& checkpoint, DecodePrecision precision, DecoderArch arch) {
  const Safetensors st(checkpoint);
  if (resolve_arch(st, arch, checkpoint) == DecoderArch::crisp) {
    crisp_ = std::make_unique<crisp::Decoder>(st);
    return;
  }
  impl_ = std::make_unique<Impl>();
  impl_->is_int4 = (precision == DecodePrecision::int4);
  impl_->slot_bytes = layer_slot_bytes(impl_->is_int4);
  read_into(st, "latents_mean", impl_->latents_mean.data(), k_latent_channels);
  read_into(st, "latents_std", impl_->latents_std.data(), k_latent_channels);

  impl_->layers_base_off = round_up(impl_->static_bytes, std::size_t(256));
  impl_->pinned = alloc_pinned(impl_->layers_base_off + std::size_t(k_dec_layers) * impl_->slot_bytes,
                               "vae decoder weights");
  Bump sb = Bump::over(impl_->pinned->data(), impl_->static_bytes);
  const StaticWeights sw = carve_static(sb);
  read_into(st, "post_quant_conv.weight", sw.post_q_w, k_latent_channels * k_latent_channels);
  read_into(st, "post_quant_conv.bias", sw.post_q_b, k_latent_channels);
  {
    std::vector<float> tmp_emb(std::size_t(k_dec_dim) * k_latent_channels);
    read_into(st, "decoder.x_embedder.weight", tmp_emb.data(), tmp_emb.size());
    for (int ch = 0; ch < k_dec_dim; ++ch)
      for (int c = 0; c < k_latent_channels; ++c)
        sw.x_emb_w[std::size_t(c) * k_dec_dim + ch] = tmp_emb[std::size_t(ch) * k_latent_channels + c];
  }
  read_into(st, "decoder.x_embedder.bias", sw.x_emb_b, k_dec_dim);
  read_into(st, "decoder.register_tokens", sw.reg_tokens, std::size_t(k_dec_reg_tokens) * k_dec_dim);
  read_into(st, "decoder.norm_out.weight", sw.norm_out_w, k_dec_dim);
  read_into(st, "decoder.norm_out.bias", sw.norm_out_b, k_dec_dim);
  read_into(st, "decoder.proj_out.weight", sw.proj_out_w, std::size_t(k_dec_proj_out_dim) * k_dec_dim);
  read_into(st, "decoder.proj_out.bias", sw.proj_out_b, k_dec_proj_out_dim);

  std::unique_ptr<W4WeightConverter> w4_conv;
  if (impl_->is_int4) w4_conv = std::make_unique<W4WeightConverter>();

  for (int l = 0; l < k_dec_layers; ++l) {
    const std::string p = "decoder.transformer_blocks." + std::to_string(l);
    read_into(st, p + ".norm1.weight", sw.norm1 + std::size_t(l) * k_dec_dim, k_dec_dim);
    read_into(st, p + ".norm2.weight", sw.norm2 + std::size_t(l) * k_dec_dim, k_dec_dim);
    read_into(st, p + ".scale1", sw.scale1 + std::size_t(l) * k_dec_dim, k_dec_dim);
    read_into(st, p + ".scale2", sw.scale2 + std::size_t(l) * k_dec_dim, k_dec_dim);

    Bump lb = Bump::over(impl_->pinned->data() + impl_->layers_base_off + std::size_t(l) * impl_->slot_bytes, impl_->slot_bytes);
    const LayerWeights lw = carve_layer(lb, impl_->is_int4);
    auto load_lin = [&](const char* sub, const linear::Weight& w) {
      const std::string key = p + sub;
      read_into(st, key + ".bias", const_cast<__nv_bfloat16*>(w.bias), w.rows);
      if (w4_conv) {
        w4_conv->load(st, key, w);
      } else {
        read_into(st, key + ".weight", static_cast<std::int8_t*>(w.codes), std::size_t(w.rows) * w.cols);
        read_into(st, key + ".weight_scale", w.scale, w.rows);
      }
    };
    load_lin(".attn.to_qkv", lw.qkv);
    load_lin(".attn.to_out", lw.out);
    load_lin(".ff.w1", lw.w1);
    load_lin(".ff.w2", lw.w2);
  }
}

Decoder::~Decoder() = default;

DecoderArch Decoder::arch() const { return crisp_ ? DecoderArch::crisp : DecoderArch::stock36; }

void Decoder::set_vram_budget(std::size_t bytes) {
  if (crisp_) return crisp_->set_vram_budget(bytes);
  impl_->vram_budget_bytes = bytes;
}

int Decoder::output_frames(int latent_t) {
  if (latent_t <= 0) throw std::invalid_argument("vae decoder: latent_t must be positive");
  if (latent_t == 1) return 1;
  const auto [pad, num_chunks] = decode_temporal_chunks(latent_t);
  const int z_len = latent_t + pad;
  int total = 0, final_overlap = 0;
  for (int ch = 0; ch < num_chunks; ++ch) {
    const ChunkFrames cf = chunk_frames(ch, z_len);
    total += cf.part0;
    final_overlap = cf.part1;
  }
  return total + final_overlap - decode_temporal_pad_frames(z_len, pad);
}

std::size_t Decoder::scratch_bytes(int t, int h, int w, bool with_f32) const {
  if (crisp_) return crisp_->scratch_bytes(t, h, w, with_f32);
  return select_decode_choice(t, h, w, impl_->static_bytes, impl_->slot_bytes, impl_->is_int4,
                              impl_->vram_budget_bytes, with_f32)
      .bytes;
}

DecodeTap Decoder::decode_tile(const float* post_quant_z, int t, int h, int w, void* scratch, std::size_t scratch_bytes,
                               cudaStream_t stream) const {
  if (crisp_) throw std::runtime_error("vae decoder: decode_tile taps the stock 36L ViT only");
  const DecodePlan p = make_decode_plan(t, h, w, true);
  const std::size_t limit =
      impl_->vram_budget_bytes > 0 ? std::min(impl_->vram_budget_bytes, scratch_bytes) : scratch_bytes;
  const bool resident =
      limit >= measure_decode(p, impl_->static_bytes, impl_->slot_bytes, true, impl_->is_int4, false);
  Bump b = Bump::over(scratch, scratch_bytes);
  const DecodeScratch ws = carve_decode(b, p, impl_->static_bytes, impl_->slot_bytes, resident, impl_->is_int4, false);

  CUDA_CHECK(cudaMemcpyAsync(ws.dev_static, impl_->pinned->data(), impl_->static_bytes, cudaMemcpyHostToDevice, stream));
  if (resident) {
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_layers, impl_->pinned->data() + impl_->layers_base_off,
                               std::size_t(k_dec_layers) * impl_->slot_bytes, cudaMemcpyHostToDevice, stream));
  }
  const std::size_t z_bytes = std::size_t(k_latent_channels) * t * h * w * sizeof(float);
  if (z_bytes <= k_pinned_io_bytes) {
    std::memcpy(impl_->pinned_io->data(), post_quant_z, z_bytes);
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_z, impl_->pinned_io->data(), z_bytes, cudaMemcpyHostToDevice, stream));
  } else {
    CUDA_CHECK(cudaMemcpyAsync(ws.dev_z, post_quant_z, z_bytes, cudaMemcpyHostToDevice, stream));
  }

  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  if (!resident) {
    ring_pieces = impl_->build_pieces(1);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, ws.dev_ring, stream);
  }
  DecodeTap tap;
  run_vit_batch(ring.get(), nullptr, impl_->is_int4, 0, ws, impl_->static_bytes, impl_->slot_bytes, 1, 1, t, h, w,
                false, 0, nullptr, &tap, stream);
  return tap;
}

std::vector<std::uint8_t> Decoder::decode(const float* latent, int t, int h_lat, int w_lat, void* scratch,
                                          std::size_t scratch_bytes, cudaStream_t stream,
                                          std::vector<float>* frames_f32) const {
  if (crisp_) return crisp_->decode(latent, t, h_lat, w_lat, scratch, scratch_bytes, stream, frames_f32);
  const bool need_f32 = (frames_f32 != nullptr);
  const std::size_t limit =
      impl_->vram_budget_bytes > 0 ? std::min(impl_->vram_budget_bytes, scratch_bytes) : scratch_bytes;
  DecodeChoice choice =
      select_decode_choice(t, h_lat, w_lat, impl_->static_bytes, impl_->slot_bytes, impl_->is_int4, limit, need_f32);
  DecodePlan& p = choice.plan;
  const bool resident = choice.resident;
  Bump b = Bump::over(scratch, scratch_bytes);
  const DecodeScratch ws = carve_decode(b, p, impl_->static_bytes, impl_->slot_bytes, resident, impl_->is_int4, need_f32);

  CudaEvent start_ev;
  std::array<CudaEvent, k_dec_layers> layer_ready;
  std::unique_ptr<CopyStream> copy_stream;
  impl_->upload_decode_inputs(p, ws, resident, copy_stream, start_ev, layer_ready, stream);

  Pieces ring_pieces;
  std::unique_ptr<Ring> ring;
  if (!resident) {
    ring_pieces = p.tileshare ? impl_->build_tileshare_pieces(p.num_chunks, p.tile_groups, p.tileshare_k)
                              : impl_->build_pieces(p.num_chunks * p.tile_groups);
    ring = std::make_unique<Ring>(ring_pieces, k_ring_slots, ws.dev_ring, stream);
  }

  std::vector<std::uint8_t> out_u8;
  StreamSyncGuard stream_guard{stream};
  D2hStager stager(impl_->pinned_io->data());
  const std::size_t slot_elems = std::size_t(k_latent_channels) * p.T_chunk * std::size_t(h_lat) * w_lat;
  const std::size_t slot_stride_f = round_up(slot_elems + 32, std::size_t(64));
  DecodeChunkState state{.p = p, .ws = ws, .ring = ring.get(),
                         .layer_ready = resident ? layer_ready.data() : nullptr,
                         .stager = stager, .out_u8 = out_u8, .frames_f32 = frames_f32,
                         .out_f = output_frames(t),
                         .pinned_lat = impl_->ensure_pinned_latent(2 * slot_stride_f * sizeof(float)),
                         .slot_elems = slot_elems, .slot_stride_f = slot_stride_f};
  for (int ch = 0; ch < p.num_chunks; ++ch) impl_->run_decode_chunk(state, ch, latent, t, h_lat, w_lat, stream);

  stager.flush_all();
  gpu::sync_download(stream);
  stream_guard.synced = true;
  if (copy_stream) gpu::sync_download(copy_stream->s);
  return out_u8;
}

}
