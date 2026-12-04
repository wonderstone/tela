#include "models/vae/qwen21/qwen21_vae.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/blas.h"
#include "models/vae/qwen21/ops.cuh"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::qwen21_vae {

namespace {

constexpr int k_strip_h = 128;
constexpr std::size_t k_cublas_ws_bytes = std::size_t(32) << 20;  // 32 MiB cuBLASLt workspace
constexpr std::size_t k_align = 256;

struct ConvWeight {
  const __nv_bfloat16* w = nullptr;  // [out_c, k*k*in_c] BF16 (transposed from PyTorch OIHW -> OHWI)
  const __nv_bfloat16* b = nullptr;  // [out_c] BF16
  int out_c = 0, in_c = 0, k = 1;
};

struct ResBlockWeights {
  const __nv_bfloat16* g0 = nullptr;
  ConvWeight c0;
  const __nv_bfloat16* g1 = nullptr;
  ConvWeight c1;
  bool has_shortcut = false;
  ConvWeight shortcut;
};

struct AttnWeights {
  const __nv_bfloat16* gamma = nullptr;
  ConvWeight to_qkv;
  ConvWeight proj;
  int c = 0;
};

struct DownStageWeights {
  ResBlockWeights res[2];
  bool has_resample = false;
  ConvWeight resample;
  int factor_t = 1, factor_s = 1;
  int in_c = 0, out_c = 0;
};

struct UpStageWeights {
  ResBlockWeights res[3];
  bool has_resample = false;
  ConvWeight resample;
  int factor_t = 1, factor_s = 1;
  int in_c = 0, out_c = 0;
};

// Stage builder staging all weights into one contiguous host buffer, then uploading once to GPU.
class WeightPacker {
 public:
  explicit WeightPacker(const Safetensors& st) : st_(st) {}

  std::size_t add_1d_bf16(const std::string& name, int expected_len) {
    const TensorView& tv = st_.at(name);
    if (tv.dtype != Dtype::bf16) throw std::runtime_error("qwen21_vae: expected BF16 for " + name);
    const std::size_t elems = tv.bytes / sizeof(std::uint16_t);
    if (elems != std::size_t(expected_len))
      throw std::runtime_error("qwen21_vae: unexpected element count for " + name);
    return push_raw(tv.data, tv.bytes);
  }

  std::pair<std::size_t, std::size_t> add_conv(const std::string& prefix, int out_c, int in_c, int k) {
    const std::string wname = prefix + ".weight";
    const std::string bname = prefix + ".bias";
    const TensorView& wv = st_.at(wname);
    const TensorView& bv = st_.at(bname);
    if (wv.dtype != Dtype::bf16 || bv.dtype != Dtype::bf16)
      throw std::runtime_error("qwen21_vae: expected BF16 for " + prefix);
    const std::size_t expected_w = std::size_t(out_c) * in_c * k * k * sizeof(std::uint16_t);
    const std::size_t expected_b = std::size_t(out_c) * sizeof(std::uint16_t);
    if (wv.bytes != expected_w || bv.bytes != expected_b)
      throw std::runtime_error("qwen21_vae: shape mismatch for " + prefix);

    std::size_t w_off = 0;
    if (k == 1) {
      w_off = push_raw(wv.data, wv.bytes);
    } else {
      // Transpose PyTorch [out_c, in_c, k, k] -> NHWC-friendly [out_c, k, k, in_c]
      const auto* src = reinterpret_cast<const std::uint16_t*>(wv.data);
      const int kk = k * k;
      std::vector<std::uint16_t> trans(std::size_t(out_c) * kk * in_c);
      for (int co = 0; co < out_c; ++co) {
        for (int ci = 0; ci < in_c; ++ci) {
          for (int p = 0; p < kk; ++p) {
            trans[(std::size_t(co) * kk + p) * in_c + ci] = src[(std::size_t(co) * in_c + ci) * kk + p];
          }
        }
      }
      w_off = push_raw(reinterpret_cast<const std::byte*>(trans.data()), trans.size() * sizeof(std::uint16_t));
    }
    const std::size_t b_off = push_raw(bv.data, bv.bytes);
    return {w_off, b_off};
  }

  const std::vector<std::byte>& bytes() const { return buf_; }

 private:
  std::size_t push_raw(const std::byte* data, std::size_t n) {
    const std::size_t off = round_up(buf_.size(), k_align);
    buf_.resize(off + n);
    std::memcpy(buf_.data() + off, data, n);
    return off;
  }

  const Safetensors& st_;
  std::vector<std::byte> buf_;
};

// Offsets mirror weight structs before binding to GPU base pointer.
struct ConvOff { std::size_t w = 0, b = 0; int out_c = 0, in_c = 0, k = 1; };
struct ResOff { std::size_t g0 = 0, g1 = 0; ConvOff c0, c1, shortcut; bool has_shortcut = false; };
struct AttnOff { std::size_t gamma = 0; ConvOff to_qkv, proj; int c = 0; };
struct DownOff { ResOff res[2]; ConvOff resample; bool has_resample = false; int ft = 1, fs = 1, in_c = 0, out_c = 0; };
struct UpOff { ResOff res[3]; ConvOff resample; bool has_resample = false; int ft = 1, fs = 1, in_c = 0, out_c = 0; };

ConvWeight bind_conv(const std::byte* base, const ConvOff& o) {
  return {reinterpret_cast<const __nv_bfloat16*>(base + o.w),
          reinterpret_cast<const __nv_bfloat16*>(base + o.b), o.out_c, o.in_c, o.k};
}
ResBlockWeights bind_res(const std::byte* base, const ResOff& o) {
  ResBlockWeights r;
  r.g0 = reinterpret_cast<const __nv_bfloat16*>(base + o.g0);
  r.c0 = bind_conv(base, o.c0);
  r.g1 = reinterpret_cast<const __nv_bfloat16*>(base + o.g1);
  r.c1 = bind_conv(base, o.c1);
  r.has_shortcut = o.has_shortcut;
  if (o.has_shortcut) r.shortcut = bind_conv(base, o.shortcut);
  return r;
}
AttnWeights bind_attn(const std::byte* base, const AttnOff& o) {
  return {reinterpret_cast<const __nv_bfloat16*>(base + o.gamma),
          bind_conv(base, o.to_qkv), bind_conv(base, o.proj), o.c};
}

}  // namespace

struct Vae {
  Arena weight_arena;
  Arena work_arena;

  // Encoder weights
  ConvWeight enc_conv1;
  DownStageWeights enc_down[5];
  ResBlockWeights enc_mid0, enc_mid2;
  AttnWeights enc_mid1;
  const __nv_bfloat16* enc_head_gamma = nullptr;
  ConvWeight enc_head_conv;
  ConvWeight quant_conv1;  // 128 -> 128

  // Decoder weights
  ConvWeight post_quant_conv2;  // 64 -> 64
  ConvWeight dec_conv1;
  ResBlockWeights dec_mid0, dec_mid2;
  AttnWeights dec_mid1;
  UpStageWeights dec_up[5];
  const __nv_bfloat16* dec_head_gamma = nullptr;
  ConvWeight dec_head_conv;
};

namespace {

struct Scratch {
  float* buf_a = nullptr;
  float* buf_b = nullptr;
  float* buf_c = nullptr;
  float* buf_d = nullptr;  // stage shortcut copy
  __nv_bfloat16* col_bf16 = nullptr;
  void* cublas_ws = nullptr;
  float* attn_scores = nullptr;
  __nv_bfloat16* attn_qkv = nullptr;
};

void run_conv1x1(const float* x, int pixels, const ConvWeight& w, __nv_bfloat16* x_bf16, float* out,
                 void* cublas_ws, cudaStream_t stream) {
  ops::f32_to_bf16(x, x_bf16, std::size_t(pixels) * w.in_c, stream);
  linear::DenseGemm g{};
  g.w = w.w;
  g.x = x_bf16;
  g.y = out;
  g.m = pixels;
  g.n = w.out_c;
  g.k = w.in_c;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_32F;
  g.compute = CUBLAS_COMPUTE_32F;
  g.trans_w = true;
  g.trans_x = false;
  g.workspace = cublas_ws;
  g.workspace_bytes = k_cublas_ws_bytes;
  linear::dense_gemm(g, stream);
  ops::add_bias_bf16(out, w.b, pixels, w.out_c, stream);
}

void run_conv3x3(const float* x, int h_in, int w_in, int stride, const ConvWeight& w, __nv_bfloat16* col_bf16,
                 float* out, void* cublas_ws, cudaStream_t stream) {
  const int h_out = (stride == 1) ? h_in : (h_in / 2);
  const int w_out = (stride == 1) ? w_in : (w_in / 2);
  const int k_dim = 9 * w.in_c;

  for (int y0 = 0; y0 < h_out; y0 += k_strip_h) {
    const int sh = std::min(k_strip_h, h_out - y0);
    const int m = sh * w_out;
    ops::im2col_3x3_strip(x, h_in, w_in, w.in_c, y0, sh, w_out, stride, col_bf16, stream);
    linear::DenseGemm g{};
    g.w = w.w;
    g.x = col_bf16;
    g.y = out + std::size_t(y0) * w_out * w.out_c;
    g.m = m;
    g.n = w.out_c;
    g.k = k_dim;
    g.ab_type = CUDA_R_16BF;
    g.cd_type = CUDA_R_32F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.trans_w = true;
    g.trans_x = false;
    g.workspace = cublas_ws;
    g.workspace_bytes = k_cublas_ws_bytes;
    linear::dense_gemm(g, stream);
  }
  ops::add_bias_bf16(out, w.b, h_out * w_out, w.out_c, stream);
}

// Runs ResidualBlock: x [h, w, in_c] -> out [h, w, out_c]. Uses tmp1/tmp2 as scratch.
// Note: out may alias x ONLY if in_c == out_c (we avoid aliasing by writing to out while x stays intact).
void run_resblock(const float* x, int h, int w, const ResBlockWeights& rb, float* tmp1, float* tmp2,
                  __nv_bfloat16* col_bf16, float* out, void* cublas_ws, cudaStream_t stream) {
  const int pixels = h * w;
  ops::rms_norm(x, rb.g0, pixels, rb.c0.in_c, /*apply_silu=*/true, tmp1, stream);
  run_conv3x3(tmp1, h, w, 1, rb.c0, col_bf16, tmp2, cublas_ws, stream);
  ops::rms_norm(tmp2, rb.g1, pixels, rb.c1.in_c, /*apply_silu=*/true, tmp1, stream);
  run_conv3x3(tmp1, h, w, 1, rb.c1, col_bf16, out, cublas_ws, stream);

  if (rb.has_shortcut) {
    run_conv1x1(x, pixels, rb.shortcut, col_bf16, tmp1, cublas_ws, stream);
    ops::add_inplace(out, tmp1, std::size_t(pixels) * rb.c1.out_c, stream);
  } else {
    ops::add_inplace(out, x, std::size_t(pixels) * rb.c1.out_c, stream);
  }
}

// Single-head full-frame middle attention: x [h, w, c] -> out [h, w, c] (never tiled).
void run_middle_attn(const float* x, int h, int w, const AttnWeights& aw, Scratch& sc, float* out,
                     cudaStream_t stream) {
  const int n = h * w;
  const int c = aw.c;
  // 1. RMS_norm -> buf_c (tmp), 1x1 to_qkv -> out (needs 3*N*C, use buf_b/out safely via buf_c + buf_d)
  ops::rms_norm(x, aw.gamma, n, c, /*apply_silu=*/false, sc.buf_c, stream);
  run_conv1x1(sc.buf_c, n, aw.to_qkv, sc.col_bf16, sc.attn_scores, sc.cublas_ws, stream);

  // Split [N, 3C] -> Q, K, V [N, C] BF16
  __nv_bfloat16* q = sc.attn_qkv;
  __nv_bfloat16* k = q + std::size_t(n) * c;
  __nv_bfloat16* v = k + std::size_t(n) * c;
  ops::split_qkv_to_bf16(sc.attn_scores, q, k, v, n, c, stream);

  // S[N, N] = Q[N, C] @ K[N, C]^T
  {
    linear::DenseGemm g{};
    g.w = k;
    g.x = q;
    g.y = sc.attn_scores;
    g.m = n;
    g.n = n;
    g.k = c;
    g.ab_type = CUDA_R_16BF;
    g.cd_type = CUDA_R_32F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.trans_w = true;
    g.trans_x = false;
    g.workspace = sc.cublas_ws;
    g.workspace_bytes = k_cublas_ws_bytes;
    linear::dense_gemm(g, stream);
  }

  // Row-wise scaled softmax -> probs [N, N] BF16 (stored in col_bf16 which is sized >= N*N)
  const float scale = 1.0f / std::sqrt(float(c));
  ops::scale_softmax_to_bf16(sc.attn_scores, sc.col_bf16, n, scale, stream);

  // O[N, C] = probs[N, N] @ V[N, C] -> buf_c
  {
    linear::DenseGemm g{};
    g.w = v;
    g.x = sc.col_bf16;
    g.y = sc.buf_c;
    g.m = n;
    g.n = c;
    g.k = n;
    g.ab_type = CUDA_R_16BF;
    g.cd_type = CUDA_R_32F;
    g.compute = CUBLAS_COMPUTE_32F;
    g.trans_w = false;
    g.trans_x = false;
    g.workspace = sc.cublas_ws;
    g.workspace_bytes = k_cublas_ws_bytes;
    linear::dense_gemm(g, stream);
  }

  // proj 1x1 -> out, then add residual x
  run_conv1x1(sc.buf_c, n, aw.proj, sc.col_bf16, out, sc.cublas_ws, stream);
  ops::add_inplace(out, x, std::size_t(n) * c, stream);
}

Scratch allocate_scratch(Arena& arena, int img_h, int img_w, bool is_decode) {
  const int lh = img_h / downscale, lw = img_w / downscale;
  const int mid_n = lh * lw;
  const int mid_c = is_decode ? (dec_dim * 8) : (enc_dim * 8);  // 1152 vs 768

  // Peak spatial feature map element count across all stages:
  // Decode: stage 4 has [img_h, img_w, 144], stage 3 has [img_h/2, img_w/2, 288] (same elems!), stage 2 has [img_h/4, img_w/4, 576], stage 1 has [img_h/8, img_w/8, 1152]
  // Note: during ResBlock0 of stage 2/3/4, in_c = 2 * out_c at H_stage, so max elems = max(img_h*img_w*288/4? Wait: stage 4 ResBlock0 input is [img_h, img_w, 288]!).
  // Exact peak for decode: [img_h, img_w, 288] = 288 * H * W floats!
  // Exact peak for encode: [img_h, img_w, 96] = 96 * H * W floats! (stage 1 input is [H/2, W/2, 96], output [H/2, W/2, 192] = 48*H*W).
  const std::size_t feat_elems = std::max<std::size_t>(
      std::size_t(img_h) * img_w * (is_decode ? 288 : 96),
      std::size_t(mid_n) * mid_c);

  // Peak col_bf16: max(strip_h * W * 9 * C, N*N for softmax probs, 1x1 conv pixels * C)
  const std::size_t strip_elems_max = std::max<std::size_t>({
      std::size_t(std::min(k_strip_h, img_h)) * img_w * 9 * (is_decode ? 288 : 96),
      std::size_t(std::min(k_strip_h, img_h / 2)) * (img_w / 2) * 9 * (is_decode ? 576 : 192),
      std::size_t(std::min(k_strip_h, img_h / 4)) * (img_w / 4) * 9 * (is_decode ? 1152 : 384),
      std::size_t(std::min(k_strip_h, img_h / 8)) * (img_w / 8) * 9 * (is_decode ? 1152 : 768),
      std::size_t(mid_n) * mid_n,
      feat_elems,
  });

  // attn_scores holds max(N*N, 3*N*C) floats
  const std::size_t attn_score_elems = std::max<std::size_t>(std::size_t(mid_n) * mid_n, std::size_t(3) * mid_n * mid_c);
  const std::size_t attn_qkv_elems = std::size_t(3) * mid_n * mid_c;

  Bump measure = Bump::measure();
  measure.alloc<float>(feat_elems);
  measure.alloc<float>(feat_elems);
  measure.alloc<float>(feat_elems);
  measure.alloc<float>(feat_elems);
  measure.alloc<__nv_bfloat16>(strip_elems_max);
  measure.alloc<std::byte>(k_cublas_ws_bytes);
  measure.alloc<float>(attn_score_elems);
  measure.alloc<__nv_bfloat16>(attn_qkv_elems);

  arena.resize(measure.bytes());
  Bump b = Bump::over(arena.at(0), measure.bytes());
  Scratch sc;
  sc.buf_a = b.alloc<float>(feat_elems);
  sc.buf_b = b.alloc<float>(feat_elems);
  sc.buf_c = b.alloc<float>(feat_elems);
  sc.buf_d = b.alloc<float>(feat_elems);
  sc.col_bf16 = b.alloc<__nv_bfloat16>(strip_elems_max);
  sc.cublas_ws = b.alloc<std::byte>(k_cublas_ws_bytes);
  sc.attn_scores = b.alloc<float>(attn_score_elems);
  sc.attn_qkv = b.alloc<__nv_bfloat16>(attn_qkv_elems);
  return sc;
}

}  // namespace

void Close::operator()(Vae* vae) const { delete vae; }

std::unique_ptr<Vae, Close> open(const std::filesystem::path& checkpoint) {
  const Safetensors st(checkpoint);
  WeightPacker pk(st);

  auto pack_conv = [&](const std::string& p, int oc, int ic, int k) -> ConvOff {
    const auto [w, b] = pk.add_conv(p, oc, ic, k);
    return {w, b, oc, ic, k};
  };
  auto pack_res = [&](const std::string& p, int ic, int oc) -> ResOff {
    ResOff r;
    r.g0 = pk.add_1d_bf16(p + ".residual.0.gamma", ic);
    r.c0 = pack_conv(p + ".residual.2", oc, ic, 3);
    r.g1 = pk.add_1d_bf16(p + ".residual.3.gamma", oc);
    r.c1 = pack_conv(p + ".residual.6", oc, oc, 3);
    r.has_shortcut = (ic != oc);
    if (r.has_shortcut) r.shortcut = pack_conv(p + ".shortcut", oc, ic, 1);
    return r;
  };
  auto pack_attn = [&](const std::string& p, int c) -> AttnOff {
    AttnOff a;
    a.c = c;
    a.gamma = pk.add_1d_bf16(p + ".norm.gamma", c);
    a.to_qkv = pack_conv(p + ".to_qkv", 3 * c, c, 1);
    a.proj = pack_conv(p + ".proj", c, c, 1);
    return a;
  };

  // Encoder layout: dim=96, mult=[1,2,4,8,8] -> dims=[96, 96, 192, 384, 768, 768]
  // temperal_downsample=[False, True, True, True]
  const int enc_dims[6] = {96, 96, 192, 384, 768, 768};
  const int enc_ft[5] = {1, 2, 2, 2, 1};
  const ConvOff enc_conv1 = pack_conv("encoder.conv1", 96, 4, 3);
  DownOff enc_down[5];
  for (int i = 0; i < 5; ++i) {
    const std::string sp = "encoder.downsamples." + std::to_string(i) + ".downsamples.";
    const int ic = enc_dims[i], oc = enc_dims[i + 1];
    enc_down[i].in_c = ic;
    enc_down[i].out_c = oc;
    enc_down[i].ft = enc_ft[i];
    enc_down[i].fs = (i < 4) ? 2 : 1;
    enc_down[i].res[0] = pack_res(sp + "0", ic, oc);
    enc_down[i].res[1] = pack_res(sp + "1", oc, oc);
    enc_down[i].has_resample = (i < 4);
    if (i < 4) enc_down[i].resample = pack_conv(sp + "2.resample.1", oc, oc, 3);
  }
  const ResOff enc_mid0 = pack_res("encoder.middle.0", 768, 768);
  const AttnOff enc_mid1 = pack_attn("encoder.middle.1", 768);
  const ResOff enc_mid2 = pack_res("encoder.middle.2", 768, 768);
  const std::size_t enc_head_g = pk.add_1d_bf16("encoder.head.0.gamma", 768);
  const ConvOff enc_head_c = pack_conv("encoder.head.2", 128, 768, 3);
  const ConvOff quant_c1 = pack_conv("conv1", 128, 128, 1);

  // Decoder layout: dec_dim=144, mult=[1,2,4,8,8] -> dims=[1152, 1152, 1152, 576, 288, 144]
  // temperal_upsample=[True, True, True, False]
  const int dec_dims[6] = {1152, 1152, 1152, 576, 288, 144};
  const int dec_ft[5] = {2, 2, 2, 1, 1};
  const ConvOff post_quant_c2 = pack_conv("conv2", 64, 64, 1);
  const ConvOff dec_conv1 = pack_conv("decoder.conv1", 1152, 64, 3);
  const ResOff dec_mid0 = pack_res("decoder.middle.0", 1152, 1152);
  const AttnOff dec_mid1 = pack_attn("decoder.middle.1", 1152);
  const ResOff dec_mid2 = pack_res("decoder.middle.2", 1152, 1152);
  UpOff dec_up[5];
  for (int i = 0; i < 5; ++i) {
    const std::string sp = "decoder.upsamples." + std::to_string(i) + ".upsamples.";
    const int ic = dec_dims[i], oc = dec_dims[i + 1];
    dec_up[i].in_c = ic;
    dec_up[i].out_c = oc;
    dec_up[i].ft = dec_ft[i];
    dec_up[i].fs = (i < 4) ? 2 : 1;
    dec_up[i].res[0] = pack_res(sp + "0", ic, oc);
    dec_up[i].res[1] = pack_res(sp + "1", oc, oc);
    dec_up[i].res[2] = pack_res(sp + "2", oc, oc);
    dec_up[i].has_resample = (i < 4);
    if (i < 4) dec_up[i].resample = pack_conv(sp + "3.resample.1", oc, oc, 3);
  }
  const std::size_t dec_head_g = pk.add_1d_bf16("decoder.head.0.gamma", 144);
  const ConvOff dec_head_c = pack_conv("decoder.head.2", 4, 144, 3);

  auto vae = std::unique_ptr<Vae, Close>(new Vae());
  vae->weight_arena.resize(pk.bytes().size());
  CUDA_CHECK(cudaMemcpy(vae->weight_arena.at(0), pk.bytes().data(), pk.bytes().size(), cudaMemcpyHostToDevice));
  const std::byte* base = vae->weight_arena.at(0);

  vae->enc_conv1 = bind_conv(base, enc_conv1);
  for (int i = 0; i < 5; ++i) {
    vae->enc_down[i].in_c = enc_down[i].in_c;
    vae->enc_down[i].out_c = enc_down[i].out_c;
    vae->enc_down[i].factor_t = enc_down[i].ft;
    vae->enc_down[i].factor_s = enc_down[i].fs;
    vae->enc_down[i].res[0] = bind_res(base, enc_down[i].res[0]);
    vae->enc_down[i].res[1] = bind_res(base, enc_down[i].res[1]);
    vae->enc_down[i].has_resample = enc_down[i].has_resample;
    if (enc_down[i].has_resample) vae->enc_down[i].resample = bind_conv(base, enc_down[i].resample);
  }
  vae->enc_mid0 = bind_res(base, enc_mid0);
  vae->enc_mid1 = bind_attn(base, enc_mid1);
  vae->enc_mid2 = bind_res(base, enc_mid2);
  vae->enc_head_gamma = reinterpret_cast<const __nv_bfloat16*>(base + enc_head_g);
  vae->enc_head_conv = bind_conv(base, enc_head_c);
  vae->quant_conv1 = bind_conv(base, quant_c1);

  vae->post_quant_conv2 = bind_conv(base, post_quant_c2);
  vae->dec_conv1 = bind_conv(base, dec_conv1);
  vae->dec_mid0 = bind_res(base, dec_mid0);
  vae->dec_mid1 = bind_attn(base, dec_mid1);
  vae->dec_mid2 = bind_res(base, dec_mid2);
  for (int i = 0; i < 5; ++i) {
    vae->dec_up[i].in_c = dec_up[i].in_c;
    vae->dec_up[i].out_c = dec_up[i].out_c;
    vae->dec_up[i].factor_t = dec_up[i].ft;
    vae->dec_up[i].factor_s = dec_up[i].fs;
    vae->dec_up[i].res[0] = bind_res(base, dec_up[i].res[0]);
    vae->dec_up[i].res[1] = bind_res(base, dec_up[i].res[1]);
    vae->dec_up[i].res[2] = bind_res(base, dec_up[i].res[2]);
    vae->dec_up[i].has_resample = dec_up[i].has_resample;
    if (dec_up[i].has_resample) vae->dec_up[i].resample = bind_conv(base, dec_up[i].resample);
  }
  vae->dec_head_gamma = reinterpret_cast<const __nv_bfloat16*>(base + dec_head_g);
  vae->dec_head_conv = bind_conv(base, dec_head_c);
  return vae;
}

std::vector<float> encode_rgba(Vae& vae, const float* rgba_hwc, int height, int width,
                               cudaStream_t stream, bool normalize) {
  if (!rgba_hwc) throw std::invalid_argument("qwen21_vae::encode_rgba: null input");
  if (height <= 0 || width <= 0 || height % downscale != 0 || width % downscale != 0)
    throw std::invalid_argument("qwen21_vae::encode_rgba: height and width must be positive multiples of 16");

  Scratch sc = allocate_scratch(vae.work_arena, height, width, /*is_decode=*/false);
  const std::size_t in_bytes = std::size_t(height) * width * image_channels * sizeof(float);
  CUDA_CHECK(cudaMemcpyAsync(sc.buf_a, rgba_hwc, in_bytes, cudaMemcpyHostToDevice, stream));

  // encoder.conv1: [H, W, 4] -> [H, W, 96] in buf_b
  run_conv3x3(sc.buf_a, height, width, 1, vae.enc_conv1, sc.col_bf16, sc.buf_b, sc.cublas_ws, stream);

  float* cur = sc.buf_b;
  float* nxt = sc.buf_a;
  int h = height, w = width;

  // encoder.downsamples[0..4]
  for (int i = 0; i < 5; ++i) {
    const DownStageWeights& stg = vae.enc_down[i];
    // Preserve stage input in buf_d for AvgDown3D shortcut
    CUDA_CHECK(cudaMemcpyAsync(sc.buf_d, cur, std::size_t(h) * w * stg.in_c * sizeof(float),
                               cudaMemcpyDeviceToDevice, stream));

    run_resblock(cur, h, w, stg.res[0], sc.buf_c, nxt, sc.col_bf16, nxt, sc.cublas_ws, stream);
    std::swap(cur, nxt);
    run_resblock(cur, h, w, stg.res[1], sc.buf_c, nxt, sc.col_bf16, nxt, sc.cublas_ws, stream);
    std::swap(cur, nxt);

    const int h_in = h, w_in = w;
    if (stg.has_resample) {
      run_conv3x3(cur, h, w, 2, stg.resample, sc.col_bf16, nxt, sc.cublas_ws, stream);
      std::swap(cur, nxt);
      h /= 2;
      w /= 2;
    }
    ops::avg_down_3d_t1_add(sc.buf_d, cur, h_in, w_in, stg.in_c, stg.out_c, stg.factor_t, stg.factor_s, stream);
  }

  // encoder.middle: ResBlock -> AttentionBlock -> ResBlock
  run_resblock(cur, h, w, vae.enc_mid0, sc.buf_c, nxt, sc.col_bf16, nxt, sc.cublas_ws, stream);
  std::swap(cur, nxt);
  run_middle_attn(cur, h, w, vae.enc_mid1, sc, nxt, stream);
  std::swap(cur, nxt);
  run_resblock(cur, h, w, vae.enc_mid2, sc.buf_c, nxt, sc.col_bf16, nxt, sc.cublas_ws, stream);
  std::swap(cur, nxt);

  // encoder.head: RMS_norm -> SiLU -> Conv3x3(768 -> 128)
  ops::rms_norm(cur, vae.enc_head_gamma, h * w, 768, /*apply_silu=*/true, sc.buf_c, stream);
  run_conv3x3(sc.buf_c, h, w, 1, vae.enc_head_conv, sc.col_bf16, nxt, sc.cublas_ws, stream);
  std::swap(cur, nxt);

  // quant conv1: 1x1 (128 -> 128), then take first 64 channels (mu)
  run_conv1x1(cur, h * w, vae.quant_conv1, sc.col_bf16, nxt, sc.cublas_ws, stream);
  ops::slice_first_half_channels(nxt, sc.buf_c, h * w, latent_channels, stream);

  const std::size_t out_elems = std::size_t(h) * w * latent_channels;
  std::vector<float> host_out(out_elems);
  CUDA_CHECK(cudaMemcpyAsync(host_out.data(), sc.buf_c, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  if (normalize) normalize_latents(host_out.data(), std::size_t(h) * w);
  return host_out;
}

std::vector<float> encode_rgb_u8(Vae& vae, const std::uint8_t* rgb_hwc, int height, int width,
                                 cudaStream_t stream, bool normalize) {
  if (!rgb_hwc) throw std::invalid_argument("qwen21_vae::encode_rgb_u8: null input");
  if (height <= 0 || width <= 0) throw std::invalid_argument("qwen21_vae::encode_rgb_u8: invalid dimensions");
  const std::size_t pixels = std::size_t(height) * width;
  std::vector<float> rgba(pixels * 4);
  for (std::size_t i = 0; i < pixels; ++i) {
    rgba[i * 4 + 0] = (float(rgb_hwc[i * 3 + 0]) / 255.0f) * 2.0f - 1.0f;
    rgba[i * 4 + 1] = (float(rgb_hwc[i * 3 + 1]) / 255.0f) * 2.0f - 1.0f;
    rgba[i * 4 + 2] = (float(rgb_hwc[i * 3 + 2]) / 255.0f) * 2.0f - 1.0f;
    rgba[i * 4 + 3] = 1.0f;  // opaque alpha per comfy/sd.py:852
  }
  return encode_rgba(vae, rgba.data(), height, width, stream, normalize);
}

std::vector<float> decode_rgba(Vae& vae, const float* latent_hwc, int latent_h, int latent_w,
                               cudaStream_t stream, bool denormalize) {
  if (!latent_hwc) throw std::invalid_argument("qwen21_vae::decode_rgba: null input");
  if (latent_h <= 0 || latent_w <= 0)
    throw std::invalid_argument("qwen21_vae::decode_rgba: latent dimensions must be positive");

  const int img_h = latent_h * downscale;
  const int img_w = latent_w * downscale;
  Scratch sc = allocate_scratch(vae.work_arena, img_h, img_w, /*is_decode=*/true);

  const std::size_t lat_elems = std::size_t(latent_h) * latent_w * latent_channels;
  if (denormalize) {
    std::vector<float> denorm(latent_hwc, latent_hwc + lat_elems);
    denormalize_latents(denorm.data(), std::size_t(latent_h) * latent_w);
    CUDA_CHECK(cudaMemcpyAsync(sc.buf_a, denorm.data(), lat_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  } else {
    CUDA_CHECK(cudaMemcpyAsync(sc.buf_a, latent_hwc, lat_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  }

  // post_quant conv2: 1x1 (64 -> 64)
  run_conv1x1(sc.buf_a, latent_h * latent_w, vae.post_quant_conv2, sc.col_bf16, sc.buf_b, sc.cublas_ws, stream);

  // decoder.conv1: 3x3 (64 -> 1152)
  run_conv3x3(sc.buf_b, latent_h, latent_w, 1, vae.dec_conv1, sc.col_bf16, sc.buf_a, sc.cublas_ws, stream);

  float* cur = sc.buf_a;
  float* nxt = sc.buf_b;
  int h = latent_h, w = latent_w;

  // decoder.middle: ResBlock -> AttentionBlock -> ResBlock (full frame, untiled)
  run_resblock(cur, h, w, vae.dec_mid0, sc.buf_c, nxt, sc.col_bf16, nxt, sc.cublas_ws, stream);
  std::swap(cur, nxt);
  run_middle_attn(cur, h, w, vae.dec_mid1, sc, nxt, stream);
  std::swap(cur, nxt);
  run_resblock(cur, h, w, vae.dec_mid2, sc.buf_c, nxt, sc.col_bf16, nxt, sc.cublas_ws, stream);
  std::swap(cur, nxt);

  // decoder.upsamples[0..4] (full frame, untiled)
  for (int i = 0; i < 5; ++i) {
    const UpStageWeights& stg = vae.dec_up[i];
    const int h_in = h, w_in = w;
    if (stg.has_resample) {
      CUDA_CHECK(cudaMemcpyAsync(sc.buf_d, cur, std::size_t(h) * w * stg.in_c * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
    }

    for (int r = 0; r < 3; ++r) {
      run_resblock(cur, h, w, stg.res[r], sc.buf_c, nxt, sc.col_bf16, nxt, sc.cublas_ws, stream);
      std::swap(cur, nxt);
    }

    if (stg.has_resample) {
      ops::upsample_nearest_2x(cur, sc.buf_c, h, w, stg.out_c, stream);
      h *= 2;
      w *= 2;
      run_conv3x3(sc.buf_c, h, w, 1, stg.resample, sc.col_bf16, nxt, sc.cublas_ws, stream);
      std::swap(cur, nxt);
      ops::dup_up_3d_t1_add(sc.buf_d, cur, h_in, w_in, stg.in_c, stg.out_c, stg.factor_t, stg.factor_s, stream);
    }
  }

  // decoder.head: RMS_norm(144) -> SiLU -> Conv3x3(144 -> 4)
  ops::rms_norm(cur, vae.dec_head_gamma, h * w, dec_dim, /*apply_silu=*/true, sc.buf_c, stream);
  run_conv3x3(sc.buf_c, h, w, 1, vae.dec_head_conv, sc.col_bf16, nxt, sc.cublas_ws, stream);

  const std::size_t out_elems = std::size_t(h) * w * image_channels;
  std::vector<float> host_out(out_elems);
  CUDA_CHECK(cudaMemcpyAsync(host_out.data(), nxt, out_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return host_out;
}

void normalize_latents(float* latent_hwc, std::size_t pixels) {
  for (std::size_t p = 0; p < pixels; ++p) {
    float* row = latent_hwc + p * latent_channels;
    for (int c = 0; c < latent_channels; ++c) row[c] = (row[c] - latents_mean[c]) / latents_std[c];
  }
}

void denormalize_latents(float* latent_hwc, std::size_t pixels) {
  for (std::size_t p = 0; p < pixels; ++p) {
    float* row = latent_hwc + p * latent_channels;
    for (int c = 0; c < latent_channels; ++c) row[c] = row[c] * latents_std[c] + latents_mean[c];
  }
}

std::vector<std::uint8_t> rgba_f32_to_rgb_u8(const float* rgba_hwc, int height, int width) {
  if (!rgba_hwc || height <= 0 || width <= 0)
    throw std::invalid_argument("qwen21_vae::rgba_f32_to_rgb_u8: invalid input");
  const std::size_t pixels = std::size_t(height) * width;
  std::vector<std::uint8_t> rgb(pixels * 3);
  for (std::size_t i = 0; i < pixels; ++i) {
    for (int c = 0; c < 3; ++c) {
      const float v = std::clamp((rgba_hwc[i * 4 + c] + 1.0f) * 0.5f, 0.0f, 1.0f);
      rgb[i * 3 + c] = static_cast<std::uint8_t>(std::lrintf(v * 255.0f));
    }
  }
  return rgb;
}

}
