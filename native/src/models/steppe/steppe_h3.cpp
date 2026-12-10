#include "models/steppe/steppe_h3.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/steppe/steppe_h3_ops.cuh"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::steppe {
namespace {

constexpr float k_norm_eps = 1e-6f;
constexpr int k_source_frame_step = 2;
constexpr std::size_t k_blas_ws_bytes = 4 * 1024 * 1024;
constexpr int k_attn_chunk_tokens = 65536;
constexpr int k_ff_chunk_tokens = 32768;
constexpr int k_src_chunk_tokens = 16384;

std::array<std::uint32_t, 4> philox(std::uint64_t index, std::uint32_t stream_id, std::uint64_t seed) {
  std::array<std::uint32_t, 4> c = {std::uint32_t(index), std::uint32_t(index >> 32), stream_id, 0};
  std::uint32_t k0 = std::uint32_t(seed), k1 = std::uint32_t(seed >> 32);
  for (int round = 0; round < 10; ++round) {
    const std::uint64_t p0 = std::uint64_t(0xD2511F53u) * c[0];
    const std::uint64_t p1 = std::uint64_t(0xCD9E8D57u) * c[2];
    c = {std::uint32_t(p1 >> 32) ^ c[1] ^ k0, std::uint32_t(p1),
         std::uint32_t(p0 >> 32) ^ c[3] ^ k1, std::uint32_t(p0)};
    k0 += 0x9E3779B9u;
    k1 += 0xBB67AE85u;
  }
  return c;
}

void box_muller(std::uint32_t r_word, std::uint32_t a_word, float* out) {
  const float u = (float(r_word >> 9) + 0.5f) * 0x1p-23f;
  const float angle = float(a_word >> 8) * 0x1p-24f * 2.0f * std::numbers::pi_v<float>;
  const float radius = std::sqrt(-2.0f * std::log(u));
  out[0] = radius * std::cos(angle);
  out[1] = radius * std::sin(angle);
}

std::vector<__nv_bfloat16> sinusoidal_embedding_bf16(float value, float scale) {
  constexpr int half_dim = k_frequency_dim / 2;
  std::vector<__nv_bfloat16> out(k_frequency_dim);
  const double log_10000 = std::log(10000.0);
  for (int i = 0; i < half_dim; ++i) {
    const double freq = std::exp(-log_10000 * double(i) / double(half_dim));
    const double angle = double(value) * double(scale) * freq;
    out[i] = __float2bfloat16_rn(float(std::sin(angle)));
    out[half_dim + i] = __float2bfloat16_rn(float(std::cos(angle)));
  }
  return out;
}

void build_axial_rope_tables(int axes, int t_frames, int window_size, int head_dim, std::vector<float>& cos_out,
                             std::vector<float>& sin_out) {
  const int pairs = head_dim / 2;
  const int per_axis = pairs / axes;
  std::vector<double> freqs(per_axis);
  for (int k = 0; k < per_axis; ++k) freqs[k] = std::pow(double(k_rope_base), -double(k) / double(per_axis));

  const int spatial_len = window_size * window_size;
  const int seq_len = (axes == 3) ? (t_frames * spatial_len) : spatial_len;
  cos_out.assign(std::size_t(seq_len) * pairs, 1.0f);
  sin_out.assign(std::size_t(seq_len) * pairs, 0.0f);

  for (int pos = 0; pos < seq_len; ++pos) {
    const int t = (axes == 3) ? (pos / spatial_len) : 0;
    const int sp = pos % spatial_len;
    const int r = sp / window_size;
    const int c = sp % window_size;
    float* cos_row = cos_out.data() + std::size_t(pos) * pairs;
    float* sin_row = sin_out.data() + std::size_t(pos) * pairs;
    if (axes == 2) {
      for (int k = 0; k < per_axis; ++k) {
        const double a0 = double(r) * freqs[k];
        const double a1 = double(c) * freqs[k];
        cos_row[k] = float(std::cos(a0));
        sin_row[k] = float(std::sin(a0));
        cos_row[per_axis + k] = float(std::cos(a1));
        sin_row[per_axis + k] = float(std::sin(a1));
      }
    } else {
      for (int k = 0; k < per_axis; ++k) {
        const double a0 = double(t) * freqs[k];
        const double a1 = double(r) * freqs[k];
        const double a2 = double(c) * freqs[k];
        cos_row[k] = float(std::cos(a0));
        sin_row[k] = float(std::sin(a0));
        cos_row[per_axis + k] = float(std::cos(a1));
        sin_row[per_axis + k] = float(std::sin(a1));
        cos_row[2 * per_axis + k] = float(std::cos(a2));
        sin_row[2 * per_axis + k] = float(std::sin(a2));
      }
    }
  }
}

void bf16_linear(const __nv_bfloat16* x, int m, const __nv_bfloat16* w, const __nv_bfloat16* bias, int n, int k,
                 __nv_bfloat16* y, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  linear::DenseGemm g{
      .w = w,
      .x = x,
      .y = y,
      .bias = bias,
      .m = m,
      .n = n,
      .k = k,
      .ab_type = CUDA_R_16BF,
      .cd_type = CUDA_R_16BF,
      .compute = CUBLAS_COMPUTE_32F,
      .workspace = blas_ws,
      .workspace_bytes = blas_ws_bytes,
      .trans_w = true,
      .trans_x = false,
  };
  if (linear::try_dense_gemm(g, stream)) return;
  if (bias != nullptr) {
    g.bias = nullptr;
    if (linear::try_dense_gemm(g, stream)) {
      ops::add_bias_rows_bf16(y, bias, m, n, stream);
      return;
    }
  }
  linear::dense_gemm(g, stream);
}

struct LinearDev {
  const __nv_bfloat16* w = nullptr;
  const __nv_bfloat16* bias = nullptr;
  int out_dim = 0;
  int in_dim = 0;
};

struct Conv2dDev {
  const __nv_bfloat16* w = nullptr;
  const __nv_bfloat16* bias = nullptr;
  int out_c = 0;
  int in_c = 0;
  int kh = 3;
  int kw = 3;
};

struct ResBlockDev {
  const __nv_bfloat16 *norm1_w = nullptr, *norm1_b = nullptr;
  Conv2dDev conv1;
  const __nv_bfloat16 *norm2_w = nullptr, *norm2_b = nullptr;
  Conv2dDev conv2;
};

struct BlockDev {
  bool shifted = false;
  bool spatiotemporal = false;
  LinearDev modulation;
  LinearDev qkv;
  LinearDev attn_out;
  const __nv_bfloat16 *q_norm = nullptr, *k_norm = nullptr;
  LinearDev temp_in;
  const __nv_bfloat16* temp_w = nullptr;
  LinearDev temp_out;
  LinearDev st_qkv;
  LinearDev st_out;
  const __nv_bfloat16 *st_q_norm = nullptr, *st_k_norm = nullptr;
  LinearDev ff_in;
  const __nv_bfloat16 *ff_conv_w = nullptr, *ff_conv_b = nullptr;
  LinearDev ff_out;
};

struct ModelWeightsDev {
  H3VideoConfig cfg;
  LinearDev sigma_proj_0, sigma_proj_2;
  LinearDev hff_proj_0, hff_proj_2;
  LinearDev guid_proj_0, guid_proj_2;
  const __nv_bfloat16* null_hff = nullptr;
  const __nv_bfloat16* mode_emb = nullptr;
  const __nv_bfloat16* phase_emb = nullptr;
  Conv2dDev input_conv;
  Conv2dDev src_input_conv;
  std::vector<ResBlockDev> src_blocks;
  const __nv_bfloat16 *src_up_norm_w = nullptr, *src_up_norm_b = nullptr;
  Conv2dDev src_upsample;
  Conv2dDev src_temp_corr;
  Conv2dDev src_output;
  std::vector<BlockDev> blocks;
  LinearDev out_mod;
  LinearDev out_proj;
  const float* residual_mean = nullptr;  // [3, 24]
  const float* residual_std = nullptr;   // [3, 24]
  const float* cos_2d = nullptr;         // [64, 32]
  const float* sin_2d = nullptr;         // [64, 32]
};

std::size_t tensor_elems(const TensorView& tv) {
  std::size_t n = 1;
  for (std::int64_t d : tv.shape) n *= static_cast<std::size_t>(d);
  return n;
}

std::string shape_str(const std::vector<std::int64_t>& shape) {
  std::string s = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) {
    if (i) s += ", ";
    s += std::to_string(shape[i]);
  }
  return s + "]";
}

void check_shape(const Safetensors& st, std::string_view name, const std::vector<std::int64_t>& want) {
  const TensorView& v = st.at(name);
  if (v.shape != want) {
    throw std::runtime_error("steppe: tensor '" + std::string(name) + "' has shape " + shape_str(v.shape) +
                             ", expected " + shape_str(want));
  }
}

void upload_weights(const Safetensors& st, const SteppeH3Info& info, Arena& arena, ModelWeightsDev& dev,
                    cudaStream_t stream) {
  const H3VideoConfig& cfg = info.config;
  const int dim = cfg.width;
  const int hidden = cfg.mlp_ratio * dim;
  const int cdim = cfg.condition_dim;

  auto plan_weights = [&](Bump& b, bool copy_from_st) {
    std::vector<__nv_bfloat16> host_bf16;
    auto alloc_bf16 = [&](std::string_view name, const std::vector<std::int64_t>& want) -> const __nv_bfloat16* {
      if (copy_from_st) check_shape(st, name, want);
      std::size_t count = 1;
      for (std::int64_t d : want) count *= static_cast<std::size_t>(d);
      __nv_bfloat16* dst = b.alloc<__nv_bfloat16>(count);
      if (copy_from_st) {
        host_bf16.resize(count);
        read_into(st, name, host_bf16.data(), count);
        CUDA_CHECK(cudaMemcpyAsync(dst, host_bf16.data(), count * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      }
      return dst;
    };
    auto alloc_f32 = [&](std::string_view name, const std::vector<std::int64_t>& want) -> const float* {
      if (copy_from_st) check_shape(st, name, want);
      std::size_t count = 1;
      for (std::int64_t d : want) count *= static_cast<std::size_t>(d);
      float* dst = b.alloc<float>(count);
      if (copy_from_st) {
        std::vector<float> host_f32(count);
        read_into(st, name, host_f32.data(), count);
        CUDA_CHECK(cudaMemcpyAsync(dst, host_f32.data(), count * sizeof(float), cudaMemcpyHostToDevice, stream));
      }
      return dst;
    };
    auto load_linear = [&](const std::string& prefix, int out_d, int in_d) -> LinearDev {
      LinearDev l;
      l.out_dim = out_d;
      l.in_dim = in_d;
      l.w = alloc_bf16(prefix + ".weight", {out_d, in_d});
      l.bias = alloc_bf16(prefix + ".bias", {out_d});
      return l;
    };
    auto load_conv = [&](const std::string& prefix, int out_c, int in_c, int kh, int kw) -> Conv2dDev {
      Conv2dDev c;
      c.out_c = out_c;
      c.in_c = in_c;
      c.kh = kh;
      c.kw = kw;
      c.w = alloc_bf16(prefix + ".weight", {out_c, in_c, kh, kw});
      c.bias = alloc_bf16(prefix + ".bias", {out_c});
      return c;
    };

    dev.cfg = cfg;
    dev.sigma_proj_0 = load_linear("conditioning.sigma_projection.0", cdim, k_frequency_dim);
    dev.sigma_proj_2 = load_linear("conditioning.sigma_projection.2", cdim, cdim);
    dev.hff_proj_0 = load_linear("conditioning.hff_projection.0", cdim, k_frequency_dim);
    dev.hff_proj_2 = load_linear("conditioning.hff_projection.2", cdim, cdim);
    if (cfg.guided) {
      dev.guid_proj_0 = load_linear("conditioning.guidance_projection.0", cdim, k_frequency_dim);
      dev.guid_proj_2 = load_linear("conditioning.guidance_projection.2", cdim, cdim);
    }
    dev.null_hff = alloc_bf16("conditioning.null_hff", {cdim});
    dev.mode_emb = alloc_bf16("conditioning.mode_embedding.weight", {3, cdim});
    dev.phase_emb = alloc_bf16("phase_embedding.weight", {k_h3_latents_per_chunk, dim});
    dev.input_conv = load_conv("input_conv", dim, 2 * k_latent_channels, 3, 3);

    dev.src_input_conv = load_conv("source_encoder.input_conv", dim, k_latent_channels, 3, 3);
    dev.src_blocks.resize(cfg.source_encoder_blocks);
    for (int i = 0; i < cfg.source_encoder_blocks; ++i) {
      const std::string p = "source_encoder.blocks." + std::to_string(i);
      dev.src_blocks[i].norm1_w = alloc_bf16(p + ".norm_first.weight", {dim});
      dev.src_blocks[i].norm1_b = alloc_bf16(p + ".norm_first.bias", {dim});
      dev.src_blocks[i].conv1 = load_conv(p + ".conv_first", dim, dim, 3, 3);
      dev.src_blocks[i].norm2_w = alloc_bf16(p + ".norm_second.weight", {dim});
      dev.src_blocks[i].norm2_b = alloc_bf16(p + ".norm_second.bias", {dim});
      dev.src_blocks[i].conv2 = load_conv(p + ".conv_second", dim, dim, 3, 3);
    }
    dev.src_up_norm_w = alloc_bf16("source_encoder.upsample_norm.weight", {dim});
    dev.src_up_norm_b = alloc_bf16("source_encoder.upsample_norm.bias", {dim});
    dev.src_upsample = load_conv("source_encoder.upsample", 4 * dim, dim, 3, 3);
    dev.src_temp_corr = load_conv("source_encoder.temporal_correction", dim, 2 * dim, 1, 1);
    dev.src_output = load_conv("source_encoder.output", dim, dim, 1, 1);

    dev.blocks.resize(cfg.depth);
    for (int i = 0; i < cfg.depth; ++i) {
      BlockDev& blk = dev.blocks[i];
      blk.shifted = (i % 2 == 1);
      blk.spatiotemporal =
          (cfg.spatiotemporal_every > 0) && (i % cfg.spatiotemporal_every == cfg.spatiotemporal_every - 1);
      const int nsub = blk.spatiotemporal ? 4 : 3;
      const std::string p = "blocks." + std::to_string(i);
      blk.modulation = load_linear(p + ".modulation.1", 3 * nsub * dim, cdim);
      blk.qkv = load_linear(p + ".qkv", 3 * dim, dim);
      blk.attn_out = load_linear(p + ".attention_output", dim, dim);
      blk.q_norm = alloc_bf16(p + ".query_norm.weight", {cfg.head_dim});
      blk.k_norm = alloc_bf16(p + ".key_norm.weight", {cfg.head_dim});
      blk.temp_in = load_linear(p + ".temporal.input", 2 * dim, dim);
      blk.temp_w = alloc_bf16(p + ".temporal.weight", {3, dim});
      blk.temp_out = load_linear(p + ".temporal.output", dim, dim);
      if (blk.spatiotemporal) {
        blk.st_qkv = load_linear(p + ".spatiotemporal.qkv", 3 * dim, dim);
        blk.st_out = load_linear(p + ".spatiotemporal.output", dim, dim);
        blk.st_q_norm = alloc_bf16(p + ".spatiotemporal.query_norm.weight", {cfg.head_dim});
        blk.st_k_norm = alloc_bf16(p + ".spatiotemporal.key_norm.weight", {cfg.head_dim});
      }
      blk.ff_in = load_linear(p + ".feed_forward_input", hidden, dim);
      blk.ff_conv_w = alloc_bf16(p + ".feed_forward_conv.weight", {hidden, 1, 3, 3});
      blk.ff_conv_b = alloc_bf16(p + ".feed_forward_conv.bias", {hidden});
      blk.ff_out = load_linear(p + ".feed_forward_output", dim, hidden);
    }
    dev.out_mod = load_linear("output_modulation.1", 2 * dim, cdim);
    dev.out_proj = load_linear("output", k_latent_channels, dim);
    dev.residual_mean = alloc_f32("residual_mean", {3, k_latent_channels});
    dev.residual_std = alloc_f32("residual_std", {3, k_latent_channels});

    const std::size_t rope_2d_elems = std::size_t(k_window_size * k_window_size) * (cfg.head_dim / 2);
    float* c2 = b.alloc<float>(rope_2d_elems);
    float* s2 = b.alloc<float>(rope_2d_elems);
    if (copy_from_st) {
      std::vector<float> hc, hs;
      build_axial_rope_tables(2, 1, k_window_size, cfg.head_dim, hc, hs);
      CUDA_CHECK(cudaMemcpyAsync(c2, hc.data(), hc.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(s2, hs.data(), hs.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }
    dev.cos_2d = c2;
    dev.sin_2d = s2;
  };

  Bump measure = Bump::measure();
  plan_weights(measure, false);
  arena.resize(measure.bytes());
  Bump live = Bump::over(arena.at(0), arena.capacity());
  plan_weights(live, true);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void run_conv2d_nhwc(const __nv_bfloat16* in, int n, int h, int w, const Conv2dDev& conv, __nv_bfloat16* out,
                     __nv_bfloat16* col_buf, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  const int m = n * h * w;
  if (conv.kh == 1 && conv.kw == 1) {
    bf16_linear(in, m, conv.w, conv.bias, conv.out_c, conv.in_c, out, blas_ws, blas_ws_bytes, stream);
    return;
  }
  if (conv.kh != 3 || conv.kw != 3) throw std::invalid_argument("steppe: only 1x1 and 3x3 conv2d supported");
  ops::im2col_3x3_nhwc_bf16(in, n, h, w, conv.in_c, col_buf, stream);
  bf16_linear(col_buf, m, conv.w, conv.bias, conv.out_c, conv.in_c * 9, out, blas_ws, blas_ws_bytes, stream);
}

void encode_source_features(const ModelWeightsDev& w, const float* dev_src_pad, int t_src, int h_src, int w_src,
                            int t_tgt, int h_tgt, int w_tgt, bool spatial, const TemporalInterp& interp,
                            __nv_bfloat16* dev_src_feat, Bump scratch, cudaStream_t stream) {
  const int dim = w.cfg.width;
  const std::size_t hw_src = std::size_t(h_src) * w_src;
  const std::size_t hw_tgt = std::size_t(h_tgt) * w_tgt;
  const int n_chunk_src = std::min(t_src, std::max(1, int(k_src_chunk_tokens / hw_src)));
  const std::size_t enc_frame_elems = hw_tgt * dim;
  const std::size_t max_src_tok = std::size_t(n_chunk_src) * hw_src;
  const std::size_t col_elems = max_src_tok * std::size_t(dim) * 9;

  __nv_bfloat16* dev_enc_frames = scratch.alloc<__nv_bfloat16>(std::size_t(t_src) * enc_frame_elems);
  __nv_bfloat16* dev_h0 = scratch.alloc<__nv_bfloat16>(max_src_tok * dim);
  __nv_bfloat16* dev_h1 = scratch.alloc<__nv_bfloat16>(max_src_tok * dim);
  __nv_bfloat16* dev_h2 = scratch.alloc<__nv_bfloat16>(max_src_tok * (spatial ? 4 * dim : dim));
  __nv_bfloat16* dev_col = scratch.alloc<__nv_bfloat16>(col_elems);
  void* blas_ws = scratch.alloc<std::byte>(k_blas_ws_bytes);

  // Allocate full [t_src, h_src, w_src, 24] BF16 once so chunking slices cleanly along t0.
  __nv_bfloat16* dev_full_src_nhwc = scratch.alloc<__nv_bfloat16>(std::size_t(t_src) * hw_src * k_latent_channels);
  ops::planar_f32_to_nhwc_bf16(dev_src_pad, k_latent_channels, t_src, h_src, w_src, dev_full_src_nhwc, stream);

  for (int t0 = 0; t0 < t_src; t0 += n_chunk_src) {
    const int n = std::min(n_chunk_src, t_src - t0);
    const std::size_t n_tok = std::size_t(n) * hw_src;
    const __nv_bfloat16* chunk_in = dev_full_src_nhwc + std::size_t(t0) * hw_src * k_latent_channels;
    run_conv2d_nhwc(chunk_in, n, h_src, w_src, w.src_input_conv, dev_h0, dev_col, blas_ws, k_blas_ws_bytes, stream);

    for (int bi = 0; bi < w.cfg.source_encoder_blocks; ++bi) {
      const ResBlockDev& rb = w.src_blocks[bi];
      ops::group_norm_silu_nhwc_bf16(dev_h0, rb.norm1_w, rb.norm1_b, n, h_src, w_src, dim, 32, k_norm_eps, dev_h1,
                                     stream);
      run_conv2d_nhwc(dev_h1, n, h_src, w_src, rb.conv1, dev_h2, dev_col, blas_ws, k_blas_ws_bytes, stream);
      ops::group_norm_silu_nhwc_bf16(dev_h2, rb.norm2_w, rb.norm2_b, n, h_src, w_src, dim, 32, k_norm_eps, dev_h1,
                                     stream);
      run_conv2d_nhwc(dev_h1, n, h_src, w_src, rb.conv2, dev_h2, dev_col, blas_ws, k_blas_ws_bytes, stream);
      ops::add_inplace_bf16(dev_h0, dev_h2, n_tok * dim, stream);
    }

    __nv_bfloat16* dst_chunk = dev_enc_frames + std::size_t(t0) * enc_frame_elems;
    if (spatial) {
      ops::group_norm_silu_nhwc_bf16(dev_h0, w.src_up_norm_w, w.src_up_norm_b, n, h_src, w_src, dim, 32, k_norm_eps,
                                     dev_h1, stream);
      run_conv2d_nhwc(dev_h1, n, h_src, w_src, w.src_upsample, dev_h2, dev_col, blas_ws, k_blas_ws_bytes, stream);
      ops::pixel_shuffle_2x_nhwc_bf16(dev_h2, n, h_src, w_src, dim, dst_chunk, stream);
    } else {
      CUDA_CHECK(cudaMemcpyAsync(dst_chunk, dev_h0, n_tok * dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    }
  }

  if (t_tgt == t_src) {
    const int n_chunk_tgt = std::min(t_tgt, std::max(1, int(k_src_chunk_tokens / hw_tgt)));
    for (int t0 = 0; t0 < t_tgt; t0 += n_chunk_tgt) {
      const int n = std::min(n_chunk_tgt, t_tgt - t0);
      run_conv2d_nhwc(dev_enc_frames + std::size_t(t0) * enc_frame_elems, n, h_tgt, w_tgt, w.src_output,
                      dev_src_feat + std::size_t(t0) * enc_frame_elems, dev_col, blas_ws, k_blas_ws_bytes, stream);
    }
  } else {
    __nv_bfloat16* dev_interp = scratch.alloc<__nv_bfloat16>(enc_frame_elems);
    __nv_bfloat16* dev_pair = scratch.alloc<__nv_bfloat16>(hw_tgt * 2 * dim);
    __nv_bfloat16* dev_corr = scratch.alloc<__nv_bfloat16>(enc_frame_elems);
    for (int ti = 0; ti < t_tgt; ++ti) {
      ops::source_interp_pair_nhwc_bf16(dev_enc_frames, h_tgt, w_tgt, dim, interp.first[ti], interp.second[ti],
                                        interp.weight[ti], dev_interp, dev_pair, stream);
      run_conv2d_nhwc(dev_pair, 1, h_tgt, w_tgt, w.src_temp_corr, dev_corr, dev_col, blas_ws, k_blas_ws_bytes, stream);
      ops::add_inplace_bf16(dev_interp, dev_corr, enc_frame_elems, stream);
      run_conv2d_nhwc(dev_interp, 1, h_tgt, w_tgt, w.src_output, dev_src_feat + std::size_t(ti) * enc_frame_elems,
                      dev_col, blas_ws, k_blas_ws_bytes, stream);
    }
  }
}

void compute_condition_vec(const ModelWeightsDev& w, float sigma, float hff, bool hff_valid, int mode_index,
                           float guidance, __nv_bfloat16* dev_cond, Bump scratch, cudaStream_t stream) {
  const int cdim = w.cfg.condition_dim;
  __nv_bfloat16* dev_in = scratch.alloc<__nv_bfloat16>(k_frequency_dim);
  __nv_bfloat16* dev_h1 = scratch.alloc<__nv_bfloat16>(cdim);
  __nv_bfloat16* dev_sigma = scratch.alloc<__nv_bfloat16>(cdim);
  __nv_bfloat16* dev_hff = scratch.alloc<__nv_bfloat16>(cdim);
  __nv_bfloat16* dev_guid = w.cfg.guided ? scratch.alloc<__nv_bfloat16>(cdim) : nullptr;
  void* blas_ws = scratch.alloc<std::byte>(k_blas_ws_bytes);

  auto run_proj = [&](float val, float scale, const LinearDev& l0, const LinearDev& l2, __nv_bfloat16* dst) {
    const std::vector<__nv_bfloat16> emb = sinusoidal_embedding_bf16(val, scale);
    CUDA_CHECK(cudaMemcpyAsync(dev_in, emb.data(), k_frequency_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    bf16_linear(dev_in, 1, l0.w, l0.bias, l0.out_dim, l0.in_dim, dev_h1, blas_ws, k_blas_ws_bytes, stream);
    ops::silu_inplace_bf16(dev_h1, cdim, stream);
    bf16_linear(dev_h1, 1, l2.w, l2.bias, l2.out_dim, l2.in_dim, dst, blas_ws, k_blas_ws_bytes, stream);
  };

  run_proj(sigma, k_sigma_scale, w.sigma_proj_0, w.sigma_proj_2, dev_sigma);
  run_proj(hff_valid ? hff : 0.0f, k_hff_scale, w.hff_proj_0, w.hff_proj_2, dev_hff);
  if (w.cfg.guided) run_proj(guidance - 1.0f, k_guidance_scale, w.guid_proj_0, w.guid_proj_2, dev_guid);
  ops::conditioning_combine_rms_bf16(dev_sigma, dev_hff, w.null_hff, hff_valid, w.mode_emb + std::size_t(mode_index) * cdim,
                                     dev_guid, cdim, dev_cond, stream);
}

void forward_dit(const ModelWeightsDev& w, const float* dev_noisy, const float* dev_aligned,
                 const __nv_bfloat16* dev_source_feat, float sigma, float hff, bool hff_valid, int mode_index,
                 float guidance, int t_tgt, int h_tgt, int w_tgt, const float* dev_cos_3d, const float* dev_sin_3d,
                 __nv_bfloat16* dev_tokens, float* dev_vel_out, Bump scratch, cudaStream_t stream) {
  const int dim = w.cfg.width;
  const int hidden = w.cfg.mlp_ratio * dim;
  const int cdim = w.cfg.condition_dim;
  const int heads = dim / w.cfg.head_dim;
  const std::size_t hw_tgt = std::size_t(h_tgt) * w_tgt;
  const std::size_t total_tok = std::size_t(t_tgt) * hw_tgt;

  __nv_bfloat16* dev_cond = scratch.alloc<__nv_bfloat16>(cdim);
  __nv_bfloat16* dev_cond_silu = scratch.alloc<__nv_bfloat16>(cdim);
  __nv_bfloat16* dev_mod = scratch.alloc<__nv_bfloat16>(3 * 4 * dim);
  __nv_bfloat16* dev_out_mod = scratch.alloc<__nv_bfloat16>(2 * dim);
  void* blas_ws = scratch.alloc<std::byte>(k_blas_ws_bytes);

  compute_condition_vec(w, sigma, hff, hff_valid, mode_index, guidance, dev_cond, scratch.fork(), stream);
  CUDA_CHECK(cudaMemcpyAsync(dev_cond_silu, dev_cond, std::size_t(cdim) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  ops::silu_inplace_bf16(dev_cond_silu, cdim, stream);
  bf16_linear(dev_cond_silu, 1, w.out_mod.w, w.out_mod.bias, w.out_mod.out_dim, w.out_mod.in_dim, dev_out_mod, blas_ws,
              k_blas_ws_bytes, stream);

  // Input stem (chunked by frames): input_conv([noisy, aligned]) + source_feat -> tokens + phase_emb
  {
    Bump sb = scratch.fork();
    const int n_chunk = std::min(t_tgt, std::max(1, int(k_ff_chunk_tokens / hw_tgt)));
    const std::size_t chunk_tok = std::size_t(n_chunk) * hw_tgt;
    __nv_bfloat16* dev_packed = sb.alloc<__nv_bfloat16>(chunk_tok * 2 * k_latent_channels);
    __nv_bfloat16* dev_col = sb.alloc<__nv_bfloat16>(chunk_tok * 2 * k_latent_channels * 9);
    // Pack all frames or chunked: wait, pack_input_nhwc_bf16 reads [24, t_tgt, hw_tgt], so chunking needs full or
    // simple direct pack of full [t_tgt, hw_tgt, 48] (at 243f 1088x768, 248k * 48 * 2 = 24 MB!).
    if (n_chunk == t_tgt) {
      ops::pack_input_nhwc_bf16(dev_noisy, dev_aligned, k_latent_channels, t_tgt, h_tgt, w_tgt, dev_packed, stream);
      run_conv2d_nhwc(dev_packed, t_tgt, h_tgt, w_tgt, w.input_conv, dev_tokens, dev_col, blas_ws, k_blas_ws_bytes, stream);
    } else {
      __nv_bfloat16* dev_full_packed = sb.alloc<__nv_bfloat16>(total_tok * 2 * k_latent_channels);
      ops::pack_input_nhwc_bf16(dev_noisy, dev_aligned, k_latent_channels, t_tgt, h_tgt, w_tgt, dev_full_packed, stream);
      for (int t0 = 0; t0 < t_tgt; t0 += n_chunk) {
        const int n = std::min(n_chunk, t_tgt - t0);
        const std::size_t off = std::size_t(t0) * hw_tgt;
        run_conv2d_nhwc(dev_full_packed + off * 2 * k_latent_channels, n, h_tgt, w_tgt, w.input_conv,
                        dev_tokens + off * dim, dev_col, blas_ws, k_blas_ws_bytes, stream);
      }
    }
    ops::add_inplace_bf16(dev_tokens, dev_source_feat, total_tok * dim, stream);
    ops::add_phase_embedding_bf16(dev_tokens, w.phase_emb, t_tgt, int(hw_tgt), dim, stream);
  }

  // Scratch allocations shared across blocks
  const int win_per_frame = (h_tgt / k_window_size) * (w_tgt / k_window_size);
  const int sp_t_chunk = std::min(t_tgt, std::max(1, k_attn_chunk_tokens / int(hw_tgt)));
  const int st_seq_len = t_tgt * k_window_size * k_window_size;
  const int st_win_chunk = std::min(win_per_frame, std::max(1, k_attn_chunk_tokens / st_seq_len));
  const int tc_pix_chunk = std::min(int(hw_tgt), std::max(1, k_attn_chunk_tokens / t_tgt));
  const int ff_t_chunk = std::min(t_tgt, std::max(1, k_ff_chunk_tokens / int(hw_tgt)));

  const std::size_t max_attn_tok =
      std::max(std::size_t(sp_t_chunk) * hw_tgt, std::size_t(st_win_chunk) * st_seq_len);
  const std::size_t max_tc_tok = std::size_t(t_tgt) * tc_pix_chunk;
  const std::size_t max_ff_tok = std::size_t(ff_t_chunk) * hw_tgt;

  Bump bb = scratch.fork();
  __nv_bfloat16* buf_a = bb.alloc<__nv_bfloat16>(std::max({max_attn_tok * dim, max_tc_tok * dim, max_ff_tok * dim}));
  __nv_bfloat16* buf_b =
      bb.alloc<__nv_bfloat16>(std::max({max_attn_tok * 3 * dim, max_tc_tok * 2 * dim, max_ff_tok * hidden}));
  __nv_bfloat16* buf_c = bb.alloc<__nv_bfloat16>(std::max({max_attn_tok * dim, max_tc_tok * dim, max_ff_tok * hidden}));

  for (int bi = 0; bi < w.cfg.depth; ++bi) {
    const BlockDev& blk = w.blocks[bi];
    const int roll_shift = blk.shifted ? (k_window_size / 2) : 0;
    bf16_linear(dev_cond_silu, 1, blk.modulation.w, blk.modulation.bias, blk.modulation.out_dim, blk.modulation.in_dim,
                dev_mod, blas_ws, k_blas_ws_bytes, stream);

    const __nv_bfloat16* mod0_sh = dev_mod + 0 * dim;
    const __nv_bfloat16* mod0_sc = dev_mod + 1 * dim;
    const __nv_bfloat16* mod0_gt = dev_mod + 2 * dim;
    const __nv_bfloat16* mod1_sh = dev_mod + 3 * dim;
    const __nv_bfloat16* mod1_sc = dev_mod + 4 * dim;
    const __nv_bfloat16* mod1_gt = dev_mod + 5 * dim;
    const __nv_bfloat16* mod2_sh = dev_mod + 6 * dim;
    const __nv_bfloat16* mod2_sc = dev_mod + 7 * dim;
    const __nv_bfloat16* mod2_gt = dev_mod + 8 * dim;

    // 1. Spatial 8x8 Window Attention
    for (int t0 = 0; t0 < t_tgt; t0 += sp_t_chunk) {
      const int tc = std::min(sp_t_chunk, t_tgt - t0);
      const int rows = tc * int(hw_tgt);
      const int segs = tc * win_per_frame;
      ops::spatial_window_gather_mod_bf16(dev_tokens, t0, tc, h_tgt, w_tgt, dim, roll_shift, mod0_sh, mod0_sc,
                                          k_norm_eps, buf_a, stream);
      bf16_linear(buf_a, rows, blk.qkv.w, blk.qkv.bias, blk.qkv.out_dim, blk.qkv.in_dim, buf_b, blas_ws,
                  k_blas_ws_bytes, stream);
      ops::qk_norm_interleaved_rope_bf16(buf_b, rows, k_window_size * k_window_size, heads, w.cfg.head_dim, blk.q_norm,
                                          blk.k_norm, w.cos_2d, w.sin_2d, k_norm_eps, stream);
      flash::Args fa{};
      fa.q = buf_b;
      fa.k = buf_b + dim;
      fa.v = buf_b + 2 * dim;
      fa.row_stride = 3 * dim;
      fa.head_stride = w.cfg.head_dim;
      fa.rows = rows;
      fa.q_heads = heads;
      fa.kv_heads = heads;
      fa.head_dim = w.cfg.head_dim;
      fa.mask = flash::Mask::full;
      fa.segment_count = segs;
      fa.uniform_seg_len = k_window_size * k_window_size;
      fa.out = buf_c;
      flash::attend(fa, stream);
      bf16_linear(buf_c, rows, blk.attn_out.w, blk.attn_out.bias, blk.attn_out.out_dim, blk.attn_out.in_dim, buf_a,
                  blas_ws, k_blas_ws_bytes, stream);
      ops::spatial_window_scatter_gate_add_bf16(dev_tokens, buf_a, t0, tc, h_tgt, w_tgt, dim, roll_shift, mod0_gt,
                                                stream);
    }

    // 2. Bidirectional Gated Depthwise Temporal Convolution
    for (int p0 = 0; p0 < int(hw_tgt); p0 += tc_pix_chunk) {
      const int pc = std::min(tc_pix_chunk, int(hw_tgt) - p0);
      const int rows = t_tgt * pc;
      ops::gather_pix_slice_mod_bf16(dev_tokens, t_tgt, int(hw_tgt), p0, pc, dim, mod1_sh, mod1_sc, k_norm_eps, buf_a,
                                     stream);
      bf16_linear(buf_a, rows, blk.temp_in.w, blk.temp_in.bias, blk.temp_in.out_dim, blk.temp_in.in_dim, buf_b,
                  blas_ws, k_blas_ws_bytes, stream);
      ops::temporal_gated_conv_bf16(buf_b, blk.temp_w, t_tgt, pc, dim, buf_c, stream);
      bf16_linear(buf_c, rows, blk.temp_out.w, blk.temp_out.bias, blk.temp_out.out_dim, blk.temp_out.in_dim, buf_a,
                  blas_ws, k_blas_ws_bytes, stream);
      ops::scatter_pix_slice_gate_add_bf16(dev_tokens, buf_a, t_tgt, int(hw_tgt), p0, pc, dim, mod1_gt, stream);
    }

    // 3. Optional 3D Spatiotemporal Window Attention
    if (blk.spatiotemporal) {
      const __nv_bfloat16* mod3_sh = dev_mod + 9 * dim;
      const __nv_bfloat16* mod3_sc = dev_mod + 10 * dim;
      const __nv_bfloat16* mod3_gt = dev_mod + 11 * dim;
      for (int w0 = 0; w0 < win_per_frame; w0 += st_win_chunk) {
        const int wc = std::min(st_win_chunk, win_per_frame - w0);
        const int rows = wc * st_seq_len;
        ops::spatiotemporal_window_gather_mod_bf16(dev_tokens, t_tgt, h_tgt, w_tgt, dim, w0, wc, roll_shift, mod3_sh,
                                                   mod3_sc, k_norm_eps, buf_a, stream);
        bf16_linear(buf_a, rows, blk.st_qkv.w, blk.st_qkv.bias, blk.st_qkv.out_dim, blk.st_qkv.in_dim, buf_b, blas_ws,
                    k_blas_ws_bytes, stream);
        ops::qk_norm_interleaved_rope_bf16(buf_b, rows, st_seq_len, heads, w.cfg.head_dim, blk.st_q_norm,
                                            blk.st_k_norm, dev_cos_3d, dev_sin_3d, k_norm_eps, stream);
        flash::Args fa{};
        fa.q = buf_b;
        fa.k = buf_b + dim;
        fa.v = buf_b + 2 * dim;
        fa.row_stride = 3 * dim;
        fa.head_stride = w.cfg.head_dim;
        fa.rows = rows;
        fa.q_heads = heads;
        fa.kv_heads = heads;
        fa.head_dim = w.cfg.head_dim;
        fa.mask = flash::Mask::full;
        fa.segment_count = wc;
        fa.uniform_seg_len = st_seq_len;
        fa.out = buf_c;
        flash::attend(fa, stream);
        bf16_linear(buf_c, rows, blk.st_out.w, blk.st_out.bias, blk.st_out.out_dim, blk.st_out.in_dim, buf_a, blas_ws,
                    k_blas_ws_bytes, stream);
        ops::spatiotemporal_window_scatter_gate_add_bf16(dev_tokens, buf_a, t_tgt, h_tgt, w_tgt, dim, w0, wc,
                                                         roll_shift, mod3_gt, stream);
      }
    }

    // 4. Feed-Forward (whole frames per chunk so 3x3 depthwise conv sees full frame boundaries)
    for (int t0 = 0; t0 < t_tgt; t0 += ff_t_chunk) {
      const int tc = std::min(ff_t_chunk, t_tgt - t0);
      const int rows = tc * int(hw_tgt);
      __nv_bfloat16* tok_slice = dev_tokens + std::size_t(t0) * hw_tgt * dim;
      ops::layernorm_modulate_bf16(tok_slice, rows, dim, k_norm_eps, mod2_sh, mod2_sc, buf_a, stream);
      bf16_linear(buf_a, rows, blk.ff_in.w, blk.ff_in.bias, blk.ff_in.out_dim, blk.ff_in.in_dim, buf_b, blas_ws,
                  k_blas_ws_bytes, stream);
      ops::dwconv3x3_gelu_nhwc_bf16(buf_b, blk.ff_conv_w, blk.ff_conv_b, tc, h_tgt, w_tgt, hidden, buf_c, stream);
      bf16_linear(buf_c, rows, blk.ff_out.w, blk.ff_out.bias, blk.ff_out.out_dim, blk.ff_out.in_dim, buf_a, blas_ws,
                  k_blas_ws_bytes, stream);
      ops::gated_add_inplace_bf16(tok_slice, buf_a, mod2_gt, rows, dim, stream);
    }
  }

  // Output head (chunked by frames)
  {
    Bump ob = scratch.fork();
    const int n_chunk = std::min(t_tgt, std::max(1, k_ff_chunk_tokens / int(hw_tgt)));
    const std::size_t chunk_tok = std::size_t(n_chunk) * hw_tgt;
    __nv_bfloat16* dev_head_in = ob.alloc<__nv_bfloat16>(chunk_tok * dim);
    __nv_bfloat16* dev_vel_nhwc = ob.alloc<__nv_bfloat16>(total_tok * k_latent_channels);
    for (int t0 = 0; t0 < t_tgt; t0 += n_chunk) {
      const int tc = std::min(n_chunk, t_tgt - t0);
      const int rows = tc * int(hw_tgt);
      const __nv_bfloat16* tok_slice = dev_tokens + std::size_t(t0) * hw_tgt * dim;
      ops::layernorm_modulate_bf16(tok_slice, rows, dim, k_norm_eps, dev_out_mod, dev_out_mod + dim, dev_head_in,
                                   stream);
      bf16_linear(dev_head_in, rows, w.out_proj.w, w.out_proj.bias, w.out_proj.out_dim, w.out_proj.in_dim,
                  dev_vel_nhwc + std::size_t(t0) * hw_tgt * k_latent_channels, blas_ws, k_blas_ws_bytes, stream);
    }
    ops::unpack_nhwc_to_f32(dev_vel_nhwc, k_latent_channels, t_tgt, h_tgt, w_tgt, dev_vel_out, stream);
  }
}

void measure_window_scratch(const H3VideoConfig& cfg, int t_src, int h_src, int w_src, int t_tgt, int h_tgt, int w_tgt,
                            bool need_neg_vel, Bump& b) {
  const int dim = cfg.width;
  const int hidden = cfg.mlp_ratio * dim;
  const int cdim = cfg.condition_dim;
  const std::size_t hw_src = std::size_t(h_src) * w_src;
  const std::size_t hw_tgt = std::size_t(h_tgt) * w_tgt;
  const std::size_t total_tgt_tok = std::size_t(t_tgt) * hw_tgt;

  b.alloc<float>(std::size_t(k_latent_channels) * t_src * hw_src);  // dev_src_pad
  b.alloc<float>(std::size_t(k_latent_channels) * total_tgt_tok);   // dev_aligned
  b.alloc<float>(std::size_t(k_latent_channels) * total_tgt_tok);   // dev_samples
  b.alloc<float>(std::size_t(k_latent_channels) * total_tgt_tok);   // dev_vel
  if (need_neg_vel) b.alloc<float>(std::size_t(k_latent_channels) * total_tgt_tok);
  b.alloc<float>(std::size_t(k_latent_channels) * total_tgt_tok);   // dev_out
  b.alloc<__nv_bfloat16>(total_tgt_tok * dim);                      // dev_source_feat
  b.alloc<__nv_bfloat16>(total_tgt_tok * dim);                      // dev_tokens
  b.alloc<float>(std::size_t(t_tgt) * 64 * (cfg.head_dim / 2));     // dev_cos_3d
  b.alloc<float>(std::size_t(t_tgt) * 64 * (cfg.head_dim / 2));     // dev_sin_3d
  b.alloc<int>(t_tgt);
  b.alloc<int>(t_tgt);
  b.alloc<float>(t_tgt);
  b.alloc<__nv_bfloat16>(cdim);
  b.alloc<__nv_bfloat16>(cdim);
  b.alloc<__nv_bfloat16>(3 * 4 * dim);
  b.alloc<__nv_bfloat16>(2 * dim);
  b.alloc<std::byte>(k_blas_ws_bytes);

  // Branch A: SourceEncoder scratch
  {
    Bump ba = b.fork();
    const int n_chunk_src = std::min(t_src, std::max(1, int(k_src_chunk_tokens / hw_src)));
    const std::size_t max_src_tok = std::size_t(n_chunk_src) * hw_src;
    ba.alloc<__nv_bfloat16>(std::size_t(t_src) * hw_tgt * dim);
    ba.alloc<__nv_bfloat16>(max_src_tok * dim);
    ba.alloc<__nv_bfloat16>(max_src_tok * dim);
    ba.alloc<__nv_bfloat16>(max_src_tok * 4 * dim);
    ba.alloc<__nv_bfloat16>(max_src_tok * std::size_t(dim) * 9);
    ba.alloc<std::byte>(k_blas_ws_bytes);
    ba.alloc<__nv_bfloat16>(std::size_t(t_src) * hw_src * k_latent_channels);
    if (t_tgt != t_src) {
      ba.alloc<__nv_bfloat16>(hw_tgt * dim);
      ba.alloc<__nv_bfloat16>(hw_tgt * 2 * dim);
      ba.alloc<__nv_bfloat16>(hw_tgt * dim);
    }
    b.take_max(ba);
  }

  // Branch B: Input stem + Output head + Blocks
  {
    Bump bb = b.fork();
    const int n_chunk = std::min(t_tgt, std::max(1, int(k_ff_chunk_tokens / hw_tgt)));
    const std::size_t chunk_tok = std::size_t(n_chunk) * hw_tgt;
    Bump stem = bb.fork();
    stem.alloc<__nv_bfloat16>(chunk_tok * 2 * k_latent_channels);
    stem.alloc<__nv_bfloat16>(chunk_tok * 2 * k_latent_channels * 9);
    if (n_chunk != t_tgt) stem.alloc<__nv_bfloat16>(total_tgt_tok * 2 * k_latent_channels);
    bb.take_max(stem);

    Bump cond = bb.fork();
    cond.alloc<__nv_bfloat16>(k_frequency_dim);
    cond.alloc<__nv_bfloat16>(cdim);
    cond.alloc<__nv_bfloat16>(cdim);
    cond.alloc<__nv_bfloat16>(cdim);
    if (cfg.guided) cond.alloc<__nv_bfloat16>(cdim);
    cond.alloc<std::byte>(k_blas_ws_bytes);
    bb.take_max(cond);

    Bump head = bb.fork();
    head.alloc<__nv_bfloat16>(chunk_tok * dim);
    head.alloc<__nv_bfloat16>(total_tgt_tok * k_latent_channels);
    bb.take_max(head);

    Bump blk = bb.fork();
    const int sp_t_chunk = std::min(t_tgt, std::max(1, k_attn_chunk_tokens / int(hw_tgt)));
    const int win_per_frame = (h_tgt / k_window_size) * (w_tgt / k_window_size);
    const int st_seq_len = t_tgt * k_window_size * k_window_size;
    const int st_win_chunk = std::min(win_per_frame, std::max(1, k_attn_chunk_tokens / st_seq_len));
    const int tc_pix_chunk = std::min(int(hw_tgt), std::max(1, k_attn_chunk_tokens / t_tgt));
    const int ff_t_chunk = std::min(t_tgt, std::max(1, k_ff_chunk_tokens / int(hw_tgt)));
    const std::size_t max_attn_tok =
        std::max(std::size_t(sp_t_chunk) * hw_tgt, std::size_t(st_win_chunk) * st_seq_len);
    const std::size_t max_tc_tok = std::size_t(t_tgt) * tc_pix_chunk;
    const std::size_t max_ff_tok = std::size_t(ff_t_chunk) * hw_tgt;
    blk.alloc<__nv_bfloat16>(std::max({max_attn_tok * dim, max_tc_tok * dim, max_ff_tok * dim}));
    blk.alloc<__nv_bfloat16>(std::max({max_attn_tok * 3 * dim, max_tc_tok * 2 * dim, max_ff_tok * hidden}));
    blk.alloc<__nv_bfloat16>(std::max({max_attn_tok * dim, max_tc_tok * dim, max_ff_tok * hidden}));
    bb.take_max(blk);
    b.take_max(bb);
  }
}

std::size_t measure_max_window_scratch(const H3VideoConfig& cfg, const TargetGeometry& geom,
                                       const std::vector<TemporalWindow>& windows, bool need_neg_vel) {
  std::size_t max_bytes = 0;
  for (const TemporalWindow& w : windows) {
    Bump scratch = Bump::measure();
    measure_window_scratch(cfg, w.src_end - w.src_begin, geom.h_src_pad, geom.w_src_pad, w.tgt_end - w.tgt_begin,
                           geom.h_tgt_pad, geom.w_tgt_pad, need_neg_vel, scratch);
    max_bytes = std::max(max_bytes, scratch.bytes());
  }
  return max_bytes;
}

}  // namespace

int pixel_frames_of(int num_latent_frames) {
  return 5 + k_h3_chunk_frames * ((num_latent_frames - 2) / k_h3_latents_per_chunk);
}

std::vector<double> latent_time_centers(int num_pixel_frames, double frame_step) {
  const int num_chunks = (num_pixel_frames + k_h3_chunk_frames - 1) / k_h3_chunk_frames;
  std::vector<double> centers;
  centers.reserve(std::size_t(num_chunks) * 5);
  for (int chunk = 0; chunk < num_chunks; ++chunk) {
    const int start = chunk * k_h3_chunk_frames;
    const int first_clamped = std::min(start, num_pixel_frames - 1);
    centers.push_back(double(first_clamped) * frame_step);
    for (int g = 0; g < 4; ++g) {
      double sum = 0.0;
      for (int k = 0; k < 4; ++k) {
        sum += double(std::min(start + 1 + 4 * g + k, num_pixel_frames - 1));
      }
      centers.push_back((sum / 4.0) * frame_step);
    }
  }
  if (centers.size() > std::size_t(k_h3_token_drop)) centers.resize(centers.size() - k_h3_token_drop);
  return centers;
}

TemporalInterp compute_temporal_interpolation(int t_src, int t_tgt) {
  const std::vector<double> source_times = latent_time_centers(pixel_frames_of(t_src), double(k_source_frame_step));
  const std::vector<double> target_times = latent_time_centers(pixel_frames_of(t_tgt), 1.0);
  TemporalInterp out;
  out.first.reserve(target_times.size());
  out.second.reserve(target_times.size());
  out.weight.reserve(target_times.size());
  for (double tv : target_times) {
    int second = int(source_times.size()) - 1;
    for (int i = 0; i < int(source_times.size()); ++i) {
      if (source_times[i] >= tv) {
        second = i;
        break;
      }
    }
    const int first = (source_times[second] > tv) ? std::max(0, second - 1) : second;
    const double span = source_times[second] - source_times[first];
    const double w = (span == 0.0) ? 0.0 : std::clamp((tv - source_times[first]) / span, 0.0, 1.0);
    out.first.push_back(first);
    out.second.push_back(second);
    out.weight.push_back(float(w));
  }
  return out;
}

TargetGeometry compute_target_geometry(int t_src, int h_src, int w_src, bool spatial, bool temporal) {
  if (!spatial && !temporal) throw std::invalid_argument("steppe: enable spatial and/or temporal upscaling");
  if (t_src <= 0 || h_src <= 0 || w_src <= 0)
    throw std::invalid_argument("steppe: source latent dimensions must be positive");
  if (t_src != 1 && (t_src < 2 || (t_src - 2) % k_h3_latents_per_chunk != 0))
    throw std::invalid_argument("steppe: H3 video expects 1 or 2 + 5n source latent frames, got " +
                                std::to_string(t_src));
  if (temporal && t_src < 7)
    throw std::invalid_argument("steppe: H3 temporal upscaling requires >= 7 source latents (22 pixel frames)");

  TargetGeometry g;
  g.t_out = temporal ? (2 * t_src - 2) : t_src;
  g.h_out = spatial ? (2 * h_src) : h_src;
  g.w_out = spatial ? (2 * w_src) : w_src;
  const int mult = spatial ? (k_window_size / 2) : k_window_size;
  g.h_src_pad = round_up(h_src, mult);
  g.w_src_pad = round_up(w_src, mult);
  g.h_tgt_pad = spatial ? (2 * g.h_src_pad) : g.h_src_pad;
  g.w_tgt_pad = spatial ? (2 * g.w_src_pad) : g.w_src_pad;
  g.mode_index = (spatial && temporal) ? 0 : (spatial ? 1 : 2);
  return g;
}

std::vector<TemporalWindow> compute_temporal_windows(int t_src, bool temporal, int window, int context) {
  const int t_tgt = temporal ? (2 * t_src - 2) : t_src;
  if (window <= 0 || t_src <= window) return {{0, t_src, 0, t_tgt, 0}};
  const int eff_context = std::max(1, context);
  const int stride = std::max(1, window / k_h3_latents_per_chunk) * k_h3_latents_per_chunk;
  std::vector<int> ends;
  for (int e = 2 + stride; e < t_src; e += stride) ends.push_back(e);
  ends.push_back(t_src);

  std::vector<TemporalWindow> out;
  int prev_end = 0, prev_out_end = 0;
  const int scale = temporal ? 2 : 1;
  for (int end : ends) {
    int first = std::max(0, prev_end - eff_context);
    first -= first % k_h3_latents_per_chunk;
    const int target_start = scale * first;
    const int target_end = temporal ? (2 * end - 2) : end;
    out.push_back({first, end, target_start, target_end, prev_out_end - target_start});
    prev_end = end;
    prev_out_end = target_end;
  }
  return out;
}

std::vector<float> build_steppe_sigmas(const H3VideoConfig& cfg, int steps, float shift) {
  int eff_steps = steps;
  float eff_shift = shift;
  if (cfg.guided) {
    if (eff_steps <= 0) eff_steps = 4;
    if (eff_steps < 1 || eff_steps > 4)
      throw std::invalid_argument("steppe: H3 4-step distilled model supports 1 to 4 Euler steps");
    if (eff_shift <= 0.0f) eff_shift = 1.0f;
    if (std::abs(eff_shift - 1.0f) > 1e-5f)
      throw std::invalid_argument("steppe: H3 4-step distilled model requires uniform Euler steps (shift=1.0)");
  } else {
    if (eff_steps <= 0) eff_steps = 30;
    if (eff_shift <= 0.0f) eff_shift = 2.0f;
  }
  std::vector<float> sigmas(std::size_t(eff_steps) + 1);
  for (int i = 0; i <= eff_steps; ++i) {
    const float g = 1.0f - float(i) / float(eff_steps);
    sigmas[i] = eff_shift * g / (1.0f + (eff_shift - 1.0f) * g);
  }
  sigmas.back() = 0.0f;
  return sigmas;
}

std::vector<float> generate_steppe_noise(std::size_t count, std::uint64_t seed, float noise_scale) {
  std::vector<float> out(count);
  for (std::size_t i = 0; i < count; i += 4) {
    const auto words = philox(i / 4, 0x53544550u, seed);
    float z[4];
    box_muller(words[0], words[1], z);
    box_muller(words[2], words[3], z + 2);
    for (std::size_t j = 0; j < 4 && i + j < count; ++j) out[i + j] = z[j] * noise_scale;
  }
  return out;
}

SteppeH3Info read_h3_video_info(const std::filesystem::path& path) {
  const Safetensors st(path);
  const auto& meta = st.metadata();
  SteppeH3Info info;
  std::string config_json;

  if (const auto it = meta.find("steppe.format"); it != meta.end()) {
    const auto ls_it = meta.find("steppe.latent_space");
    if (ls_it == meta.end() || ls_it->second != "h3_video")
      throw std::runtime_error(path.string() + ": expected steppe.latent_space='h3_video'");
    const auto kind_it = meta.find("steppe.kind");
    if (kind_it == meta.end()) throw std::runtime_error(path.string() + ": missing steppe.kind metadata");
    info.kind = kind_it->second;
    if (info.kind == "multistep_student") info.config.guided = true;
    else if (info.kind == "flow") info.config.guided = false;
    else throw std::runtime_error(path.string() + ": unsupported H3 kind '" + info.kind + "'");
    const auto cfg_it = meta.find("steppe.model_config");
    if (cfg_it == meta.end()) throw std::runtime_error(path.string() + ": missing steppe.model_config");
    config_json = cfg_it->second;
    info.name = meta.count("steppe.name") ? meta.at("steppe.name") : path.stem().string();
  } else if (const auto mc_it = meta.find("model_config"); mc_it != meta.end()) {
    const auto vae_it = meta.find("vae");
    if (vae_it == meta.end() || vae_it->second != "h3_video")
      throw std::runtime_error(path.string() + ": expected vae='h3_video'");
    const auto arch_it = meta.find("architecture");
    const std::string arch = arch_it != meta.end() ? arch_it->second : "";
    if (arch == "H3VideoMultistepStudentTransformer") {
      info.kind = "multistep_student";
      info.config.guided = true;
    } else if (arch == "H3VideoUpscalerTransformer") {
      info.kind = "flow";
      info.config.guided = false;
    } else {
      throw std::runtime_error(path.string() + ": unsupported Steppe architecture '" + arch + "'");
    }
    config_json = mc_it->second;
    info.name = path.stem().string();
  } else {
    throw std::runtime_error(path.string() + ": not a Steppe H3 model file (missing metadata)");
  }

  const nlohmann::json j = nlohmann::json::parse(config_json);
  info.config.width = j.at("width").get<int>();
  info.config.depth = j.at("depth").get<int>();
  info.config.head_dim = j.value("head_dim", 64);
  info.config.mlp_ratio = j.value("mlp_ratio", 4);
  info.config.condition_dim = j.value("condition_dim", 512);
  info.config.source_encoder_blocks = j.value("source_encoder_blocks", 2);
  info.config.spatiotemporal_every = j.value("spatiotemporal_every", 4);
  if (info.config.head_dim != 64 || info.config.width % info.config.head_dim != 0)
    throw std::runtime_error(path.string() + ": unsupported head_dim=" + std::to_string(info.config.head_dim));
  return info;
}

std::size_t estimate_vram_bytes(const H3VideoConfig& cfg, int t_src, int h_src, int w_src, bool spatial,
                                bool temporal, int temporal_window, int temporal_context) {
  const TargetGeometry g = compute_target_geometry(t_src, h_src, w_src, spatial, temporal);
  const auto windows = compute_temporal_windows(t_src, temporal, temporal_window, temporal_context);
  const std::size_t max_scratch = measure_max_window_scratch(cfg, g, windows, !cfg.guided);
  const std::size_t weight_est = 580ull << 20;  // ~520 MB BF16 weights + headroom
  return weight_est + max_scratch;
}

SteppeH3Output upscale_h3_video(const std::filesystem::path& model_path, std::span<const float> src_latent,
                                int t_src, int h_src, int w_src, const SteppeH3Params& params,
                                cudaStream_t stream, std::span<const float> override_noise) {
  const auto t0 = std::chrono::steady_clock::now();
  const std::size_t expected_src_elems = std::size_t(k_latent_channels) * t_src * h_src * w_src;
  if (src_latent.size() != expected_src_elems) {
    throw std::invalid_argument("steppe: src_latent size mismatch (got " + std::to_string(src_latent.size()) +
                                ", expected " + std::to_string(expected_src_elems) + ")");
  }

  const SteppeH3Info info = read_h3_video_info(model_path);
  const H3VideoConfig& cfg = info.config;
  const TargetGeometry geom = compute_target_geometry(t_src, h_src, w_src, params.spatial, params.temporal);
  const std::vector<float> sigmas = build_steppe_sigmas(cfg, params.steps, params.shift);
  const float noise_scale = (params.noise_scale >= 0.0f) ? params.noise_scale : (params.spatial ? 1.0f : 0.8f);
  const std::vector<TemporalWindow> windows =
      compute_temporal_windows(t_src, params.temporal, params.temporal_window, params.temporal_context);

  const std::size_t full_pad_tgt_elems =
      std::size_t(k_latent_channels) * geom.t_out * geom.h_tgt_pad * geom.w_tgt_pad;
  std::vector<float> full_noise;
  if (!override_noise.empty()) {
    if (override_noise.size() != full_pad_tgt_elems) {
      throw std::invalid_argument("steppe: override_noise size mismatch");
    }
    full_noise.assign(override_noise.begin(), override_noise.end());
    if (noise_scale != 1.0f) {
      for (float& v : full_noise) v *= noise_scale;
    }
  } else {
    full_noise = generate_steppe_noise(full_pad_tgt_elems, params.seed, noise_scale);
  }

  // Pad entire source [24, t_src, h_src, w_src] -> [24, t_src, h_src_pad, w_src_pad] on host or per window.
  // Doing per-channel replicate pad on CPU once keeps window slicing O(1) and clean.
  std::vector<float> padded_src(std::size_t(k_latent_channels) * t_src * geom.h_src_pad * geom.w_src_pad);
  for (int c = 0; c < k_latent_channels; ++c) {
    for (int ti = 0; ti < t_src; ++ti) {
      const float* s_plane = src_latent.data() + (std::size_t(c) * t_src + ti) * h_src * w_src;
      float* d_plane = padded_src.data() + (std::size_t(c) * t_src + ti) * geom.h_src_pad * geom.w_src_pad;
      for (int y = 0; y < geom.h_src_pad; ++y) {
        const int sy = std::min(y, h_src - 1);
        const float* s_row = s_plane + std::size_t(sy) * w_src;
        float* d_row = d_plane + std::size_t(y) * geom.w_src_pad;
        std::memcpy(d_row, s_row, std::size_t(w_src) * sizeof(float));
        for (int x = w_src; x < geom.w_src_pad; ++x) d_row[x] = s_row[w_src - 1];
      }
    }
  }

  Arena weights_arena, scratch_arena;
  ModelWeightsDev weights_dev;
  {
    const Safetensors st(model_path);
    upload_weights(st, info, weights_arena, weights_dev, stream);
  }

  const bool use_cfg = (!cfg.guided && std::abs(params.guidance - 1.0f) > 1e-6f);
  scratch_arena.resize(measure_max_window_scratch(cfg, geom, windows, use_cfg));

  const std::size_t out_hw = std::size_t(geom.h_out) * geom.w_out;
  SteppeH3Output out;
  out.t_out = geom.t_out;
  out.h_out = geom.h_out;
  out.w_out = geom.w_out;
  out.mode_index = geom.mode_index;
  out.steps_run = int(sigmas.size()) - 1;
  out.video.resize(std::size_t(k_latent_channels) * geom.t_out * out_hw);
  out.peak_vram_bytes = weights_arena.capacity() + scratch_arena.capacity();

  const std::size_t pad_hw_src = std::size_t(geom.h_src_pad) * geom.w_src_pad;
  const std::size_t pad_hw_tgt = std::size_t(geom.h_tgt_pad) * geom.w_tgt_pad;

  auto slice_planar = [](const float* src, int t_total, std::size_t hw, int t0, int t_len, std::vector<float>& dst) {
    dst.resize(std::size_t(k_latent_channels) * t_len * hw);
    const std::size_t bytes = std::size_t(t_len) * hw * sizeof(float);
    for (int c = 0; c < k_latent_channels; ++c) {
      std::memcpy(dst.data() + std::size_t(c) * t_len * hw,
                  src + (std::size_t(c) * t_total + t0) * hw, bytes);
    }
  };

  std::vector<float> win_src_host, win_noise_host, win_out_host;
  const int steps = int(sigmas.size()) - 1;

  for (const TemporalWindow& win : windows) {
    const int wt_src = win.src_end - win.src_begin;
    const int wt_tgt = win.tgt_end - win.tgt_begin;
    const std::size_t src_elems = std::size_t(k_latent_channels) * wt_src * pad_hw_src;
    const std::size_t tgt_elems = std::size_t(k_latent_channels) * wt_tgt * pad_hw_tgt;
    const std::size_t tgt_thw = std::size_t(wt_tgt) * pad_hw_tgt;

    Bump b = Bump::over(scratch_arena.at(0), scratch_arena.capacity());
    float* dev_src_pad = b.alloc<float>(src_elems);
    float* dev_aligned = b.alloc<float>(tgt_elems);
    float* dev_samples = b.alloc<float>(tgt_elems);
    float* dev_vel = b.alloc<float>(tgt_elems);
    float* dev_vel_neg = use_cfg ? b.alloc<float>(tgt_elems) : nullptr;
    float* dev_out_pad = b.alloc<float>(tgt_elems);
    __nv_bfloat16* dev_source_feat = b.alloc<__nv_bfloat16>(tgt_thw * cfg.width);
    __nv_bfloat16* dev_tokens = b.alloc<__nv_bfloat16>(tgt_thw * cfg.width);
    const std::size_t rope3d_elems = std::size_t(wt_tgt) * 64 * (cfg.head_dim / 2);
    float* dev_cos_3d = b.alloc<float>(rope3d_elems);
    float* dev_sin_3d = b.alloc<float>(rope3d_elems);
    int* dev_first = b.alloc<int>(wt_tgt);
    int* dev_second = b.alloc<int>(wt_tgt);
    float* dev_weight = b.alloc<float>(wt_tgt);

    slice_planar(padded_src.data(), t_src, pad_hw_src, win.src_begin, wt_src, win_src_host);
    slice_planar(full_noise.data(), geom.t_out, pad_hw_tgt, win.tgt_begin, wt_tgt, win_noise_host);
    CUDA_CHECK(cudaMemcpyAsync(dev_src_pad, win_src_host.data(), src_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(dev_samples, win_noise_host.data(), tgt_elems * sizeof(float), cudaMemcpyHostToDevice, stream));

    TemporalInterp interp;
    if (wt_tgt != wt_src) {
      interp = compute_temporal_interpolation(wt_src, wt_tgt);
      CUDA_CHECK(cudaMemcpyAsync(dev_first, interp.first.data(), wt_tgt * sizeof(int), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(dev_second, interp.second.data(), wt_tgt * sizeof(int), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(dev_weight, interp.weight.data(), wt_tgt * sizeof(float), cudaMemcpyHostToDevice, stream));
      ops::align_source_f32(dev_src_pad, k_latent_channels, wt_src, geom.h_src_pad, geom.w_src_pad, wt_tgt,
                            geom.h_tgt_pad, geom.w_tgt_pad, dev_first, dev_second, dev_weight, params.spatial,
                            dev_aligned, stream);
    } else {
      ops::align_source_f32(dev_src_pad, k_latent_channels, wt_src, geom.h_src_pad, geom.w_src_pad, wt_tgt,
                            geom.h_tgt_pad, geom.w_tgt_pad, nullptr, nullptr, nullptr, params.spatial,
                            dev_aligned, stream);
    }

    {
      std::vector<float> hc3, hs3;
      build_axial_rope_tables(3, wt_tgt, k_window_size, cfg.head_dim, hc3, hs3);
      CUDA_CHECK(cudaMemcpyAsync(dev_cos_3d, hc3.data(), hc3.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(dev_sin_3d, hs3.data(), hs3.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    }

    encode_source_features(weights_dev, dev_src_pad, wt_src, geom.h_src_pad, geom.w_src_pad, wt_tgt, geom.h_tgt_pad,
                           geom.w_tgt_pad, params.spatial, interp, dev_source_feat, b.fork(), stream);

    const bool hff_valid = (params.hff >= 0.0f);
    const bool neg_hff_valid = (params.negative_hff >= 0.0f);
    for (int s = 0; s < steps; ++s) {
      const float sigma = sigmas[s];
      const float dt = sigmas[s + 1] - sigma;
      forward_dit(weights_dev, dev_samples, dev_aligned, dev_source_feat, sigma, params.hff, hff_valid, geom.mode_index,
                  params.guidance, wt_tgt, geom.h_tgt_pad, geom.w_tgt_pad, dev_cos_3d, dev_sin_3d, dev_tokens, dev_vel,
                  b.fork(), stream);
      if (use_cfg) {
        forward_dit(weights_dev, dev_samples, dev_aligned, dev_source_feat, sigma, params.negative_hff, neg_hff_valid,
                    geom.mode_index, 1.0f, wt_tgt, geom.h_tgt_pad, geom.w_tgt_pad, dev_cos_3d, dev_sin_3d, dev_tokens,
                    dev_vel_neg, b.fork(), stream);
        ops::cfg_combine_f32(dev_vel, dev_vel_neg, params.guidance, tgt_elems, stream);
      }
      ops::euler_step_f32(dev_samples, dev_vel, dt, tgt_elems, stream);
    }

    const float* mean_ptr = weights_dev.residual_mean + geom.mode_index * k_latent_channels;
    const float* std_ptr = weights_dev.residual_std + geom.mode_index * k_latent_channels;
    ops::from_residual_f32(dev_samples, dev_aligned, mean_ptr, std_ptr, k_latent_channels, tgt_thw, dev_out_pad, stream);

    // Crop [24, wt_tgt, h_tgt_pad, w_tgt_pad] -> dev_samples [24, wt_tgt, h_out, w_out]
    const std::size_t win_out_elems = std::size_t(k_latent_channels) * wt_tgt * out_hw;
    ops::crop_latent_f32(dev_out_pad, k_latent_channels, wt_tgt, geom.h_tgt_pad, geom.w_tgt_pad, geom.h_out,
                         geom.w_out, dev_samples, stream);
    win_out_host.resize(win_out_elems);
    CUDA_CHECK(cudaMemcpyAsync(win_out_host.data(), dev_samples, win_out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int keep_len = wt_tgt - win.keep_from;
    const int out_t0 = win.tgt_begin + win.keep_from;
    for (int c = 0; c < k_latent_channels; ++c) {
      std::memcpy(out.video.data() + (std::size_t(c) * geom.t_out + out_t0) * out_hw,
                  win_out_host.data() + (std::size_t(c) * wt_tgt + win.keep_from) * out_hw,
                  std::size_t(keep_len) * out_hw * sizeof(float));
    }
  }

  out.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

std::size_t measure_max_window_scratch(const H3VideoConfig& cfg, const TargetGeometry& geom,
                                       const std::vector<TemporalWindow>& windows, bool need_neg_vel) {
  std::size_t max_bytes = 0;
  for (const TemporalWindow& w : windows) {
    Bump scratch = Bump::measure();
    measure_window_scratch(cfg, w.src_end - w.src_begin, geom.h_src_pad, geom.w_src_pad, w.tgt_end - w.tgt_begin,
                           geom.h_tgt_pad, geom.w_tgt_pad, need_neg_vel, scratch);
    max_bytes = std::max(max_bytes, scratch.bytes());
  }
  return max_bytes;
}

}  // namespace h3::steppe
