#include "models/qwen21/qwen21_dit.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/flash/flash.h"
#include "models/qwen21/ops.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace h3::qwen21_dit {
namespace {

__nv_bfloat16 float_to_bf16_host(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  const std::uint32_t lsb = (bits >> 16) & 1u;
  bits += 0x7fffu + lsb;
  const std::uint16_t h = static_cast<std::uint16_t>(bits >> 16);
  __nv_bfloat16 out;
  std::memcpy(&out, &h, sizeof(out));
  return out;
}

float bf16_to_float_host(__nv_bfloat16 b) {
  std::uint16_t h = 0;
  std::memcpy(&h, &b, sizeof(h));
  const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
  float out = 0.f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

float round_bf16_host(float f) {
  return bf16_to_float_host(float_to_bf16_host(f));
}

void bf16_linear(const linear::Weight& w, const __nv_bfloat16* x, __nv_bfloat16* y, int rows, cudaStream_t stream) {
  if (rows <= 0) return;
  linear::bf16::multiply(linear::Coded{x, nullptr, rows, w.cols}, w, y, stream);
}

std::string find_prefix(const Safetensors& st) {
  if (st.has("img_in.weight")) return "";
  if (st.has("model.diffusion_model.img_in.weight")) return "model.diffusion_model.";
  throw std::runtime_error("qwen21_dit: cannot find img_in.weight in safetensors");
}

void upload_bytes(void* dst, const void* src, std::size_t nbytes, cudaStream_t stream) {
  CUDA_CHECK(cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream));
}

void compute_modulation(const Qwen21DiT& m, float t_raw,
                        __nv_bfloat16* scratch_t_emb,
                        __nv_bfloat16* scratch_temb,
                        __nv_bfloat16* scratch_temb_silu,
                        __nv_bfloat16* scratch_mod4,
                        cudaStream_t stream) {
  // Match ComfyUI: t = ((timesteps * 1000).to(bf16) / 1000).to(bf16)
  const float t_rounded = round_bf16_host(round_bf16_host(t_raw * 1000.f) / 1000.f);
  const std::vector<float> emb_f = timestep_embedding_cpu(t_rounded, 256, 10000.f, 1000.f);
  std::vector<__nv_bfloat16> emb_bf(256);
  for (int i = 0; i < 256; ++i) emb_bf[i] = float_to_bf16_host(emb_f[i]);
  upload_bytes(scratch_t_emb, emb_bf.data(), 256 * sizeof(__nv_bfloat16), stream);

  // temb = linear_2(SiLU(linear_1(t_emb)))
  bf16_linear(m.time_lin1, scratch_t_emb, scratch_temb_silu, 1, stream);
  ops::silu_inplace_bf16(scratch_temb_silu, static_cast<std::size_t>(m.cfg.inner_dim), stream);
  bf16_linear(m.time_lin2, scratch_temb_silu, scratch_temb, 1, stream);

  // temb_silu = SiLU(temb) (reused by modulation and norm_out)
  CUDA_CHECK(cudaMemcpyAsync(scratch_temb_silu, scratch_temb,
                             static_cast<std::size_t>(m.cfg.inner_dim) * sizeof(__nv_bfloat16),
                             cudaMemcpyDeviceToDevice, stream));
  ops::silu_inplace_bf16(scratch_temb_silu, static_cast<std::size_t>(m.cfg.inner_dim), stream);

  // [scale1, gate1, scale2, gate2] = modulation.1(SiLU(temb)); gate = tanh(gate)
  bf16_linear(m.mod_linear, scratch_temb_silu, scratch_mod4, 1, stream);
  ops::tanh_inplace_bf16(scratch_mod4 + m.cfg.inner_dim, static_cast<std::size_t>(m.cfg.inner_dim), stream);
  ops::tanh_inplace_bf16(scratch_mod4 + 3 * m.cfg.inner_dim, static_cast<std::size_t>(m.cfg.inner_dim), stream);
}

}  // namespace

float compute_dynamic_mu(int latent_h, int latent_w) {
  constexpr float k_base_seq = 256.f;
  constexpr float k_max_seq = 8192.f;
  constexpr float k_base_shift = 0.5f;
  constexpr float k_max_shift = 0.9f;
  const float seq = static_cast<float>(latent_h * latent_w);
  const float m = (k_max_shift - k_base_shift) / (k_max_seq - k_base_seq);
  const float b = k_base_shift - m * k_base_seq;
  return seq * m + b;
}

std::vector<float> make_sigmas(int steps, int latent_h, int latent_w, float shift_override) {
  if (steps <= 0) throw std::invalid_argument("qwen21_dit::make_sigmas: steps must be > 0");
  const double mu = (shift_override > 0.f) ? static_cast<double>(shift_override)
                                           : static_cast<double>(compute_dynamic_mu(latent_h, latent_w));
  const double exp_mu = std::exp(mu);
  std::vector<float> sigmas(static_cast<std::size_t>(steps) + 1, 0.f);
  for (int i = 0; i < steps; ++i) {
    const double t = 1.0 - static_cast<double>(i) / static_cast<double>(steps);
    if (i == 0) {
      sigmas[0] = 1.0f;
    } else {
      sigmas[static_cast<std::size_t>(i)] = static_cast<float>(exp_mu / (exp_mu + (1.0 / t - 1.0)));
    }
  }
  sigmas[static_cast<std::size_t>(steps)] = 0.0f;
  return sigmas;
}

std::vector<float> timestep_embedding_cpu(float t, int dim, float max_period, float time_factor) {
  const int half = dim / 2;
  std::vector<float> out(static_cast<std::size_t>(dim), 0.f);
  const double tf = static_cast<double>(time_factor) * static_cast<double>(t);
  const double log_mp = std::log(static_cast<double>(max_period));
  for (int i = 0; i < half; ++i) {
    const double freq = std::exp(-log_mp * static_cast<double>(i) / static_cast<double>(half));
    const double arg = tf * freq;
    out[static_cast<std::size_t>(i)] = static_cast<float>(std::cos(arg));
    out[static_cast<std::size_t>(half + i)] = static_cast<float>(std::sin(arg));
  }
  return out;
}

SequencePlan build_sequence_plan(int txt_len, const std::vector<std::pair<int, int>>& ref_hw,
                                 const std::vector<int>& image_slots, int target_h, int target_w,
                                 const Config& cfg) {
  if (txt_len < 0 || target_h <= 0 || target_w <= 0) {
    throw std::invalid_argument("qwen21_dit::build_sequence_plan: invalid dimensions");
  }
  const int num_refs = static_cast<int>(ref_hw.size());
  for (const auto& [rh, rw] : ref_hw) {
    if (rh <= 0 || rw <= 0) {
      throw std::invalid_argument("qwen21_dit::build_sequence_plan: reference dimensions must be > 0");
    }
  }
  std::vector<int> slots;
  slots.reserve(static_cast<std::size_t>(num_refs));
  for (int i = 0; i < num_refs; ++i) {
    int s = (i < static_cast<int>(image_slots.size())) ? image_slots[static_cast<std::size_t>(i)] : txt_len;
    s = std::clamp(s, 0, txt_len);
    if (!slots.empty() && s < slots.back()) {
      throw std::invalid_argument("qwen21_dit::build_sequence_plan: image_slots must be non-decreasing");
    }
    slots.push_back(s);
  }
  std::vector<int> bounds;
  bounds.reserve(static_cast<std::size_t>(num_refs) + 2);
  bounds.push_back(0);
  for (int s : slots) bounds.push_back(s);
  bounds.push_back(txt_len);

  // Precompute fp64 inverse frequencies for the 3 axes: dims (16, 56, 56) -> (8, 28, 28) pairs.
  const int pairs[3] = {cfg.axes_dim[0] / 2, cfg.axes_dim[1] / 2, cfg.axes_dim[2] / 2};
  const int total_pairs = pairs[0] + pairs[1] + pairs[2];
  if (total_pairs != cfg.head_dim / 2) {
    throw std::invalid_argument("qwen21_dit::build_sequence_plan: axes_dim sum != head_dim");
  }
  std::vector<double> omega[3];
  for (int a = 0; a < 3; ++a) {
    omega[a].resize(static_cast<std::size_t>(pairs[a]));
    for (int j = 0; j < pairs[a]; ++j) {
      const double scale = static_cast<double>(2 * j) / static_cast<double>(cfg.axes_dim[a]);
      omega[a][static_cast<std::size_t>(j)] = 1.0 / std::pow(cfg.rope_theta, scale);
    }
  }

  SequencePlan plan;
  plan.text_bounds = bounds;

  auto append_pos = [&](float p0, float p1, float p2) {
    const double p[3] = {static_cast<double>(p0), static_cast<double>(p1), static_cast<double>(p2)};
    for (int a = 0; a < 3; ++a) {
      for (int j = 0; j < pairs[a]; ++j) {
        const double ang = p[a] * omega[a][static_cast<std::size_t>(j)];
        plan.rope_cos_sin.push_back(make_float2(static_cast<float>(std::cos(ang)),
                                                static_cast<float>(std::sin(ang))));
      }
    }
  };

  int pos = 0;
  int length = 0;
  for (int k = 0; k <= num_refs; ++k) {
    const int start = bounds[static_cast<std::size_t>(k)];
    const int end = bounds[static_cast<std::size_t>(k + 1)];
    const int n = end - start;
    if (n > 0) {
      for (int i = 0; i < n; ++i) {
        const float v = static_cast<float>(pos + i);
        append_pos(v, v, v);
      }
      plan.prefix_segments.push_back(Segment{length, length + n, true});
      pos += n;
      length += n;
    }

    const bool is_target = (k == num_refs);
    const int h = is_target ? target_h : ref_hw[static_cast<std::size_t>(k)].first;
    const int w = is_target ? target_w : ref_hw[static_cast<std::size_t>(k)].second;
    const float h_parity = 0.5f * static_cast<float>((h % 2) - (target_h % 2));
    const float w_parity = 0.5f * static_cast<float>((w % 2) - (target_w % 2));
    const float h_center = static_cast<float>(h - h / 2);
    const float w_center = static_cast<float>(w - w / 2);
    for (int r = 0; r < h; ++r) {
      const float hh = static_cast<float>(r) - h_center + h_parity;
      for (int c = 0; c < w; ++c) {
        const float ww = static_cast<float>(c) - w_center + w_parity;
        append_pos(static_cast<float>(pos), hh, ww);
      }
    }
    if (!is_target) {
      plan.prefix_segments.push_back(Segment{length, length + h * w, false});
    }
    pos += std::max(h, w);
    length += h * w;
  }

  plan.target_len = target_h * target_w;
  plan.prefix_len = length - plan.target_len;
  plan.total_len = length;
  return plan;
}

void Qwen21DiT::load(const std::filesystem::path& path, cudaStream_t stream) {
  const Safetensors st(path);
  const std::string pfx = find_prefix(st);

  // Detect block weight format from block 0 to_q
  const std::string probe = pfx + "transformer_blocks.0.attn.to_q.weight";
  if (!st.has(probe)) throw std::runtime_error("qwen21_dit::load: missing " + probe);
  const auto& probe_t = st.at(probe);
  if (probe_t.dtype == Dtype::i8) {
    block_format = linear::Format::int8;
  } else if (probe_t.dtype == Dtype::bf16) {
    block_format = linear::Format::bf16;
  } else {
    throw std::runtime_error("qwen21_dit::load: unsupported block weight dtype for " + probe);
  }

  // Pass 1: compute total weight arena size
  Bump sz = Bump::measure();
  auto plan_bf16 = [&](const std::string& key, int rows, int cols) {
    const auto& t = st.at(pfx + key);
    if (t.dtype != Dtype::bf16) throw std::runtime_error("qwen21_dit::load: expected BF16 for " + key);
    const std::size_t expected = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols) * sizeof(__nv_bfloat16);
    if (t.bytes != expected) throw std::runtime_error("qwen21_dit::load: size mismatch for " + key);
    (void)sz.alloc<std::byte>(expected);
  };
  auto plan_linear = [&](const std::string& key, int rows, int cols) {
    const auto& t = st.at(pfx + key);
    if (block_format == linear::Format::int8) {
      if (t.dtype != Dtype::i8) throw std::runtime_error("qwen21_dit::load: expected I8 for " + key);
      const std::string skey = key.substr(0, key.size() - 6) + "weight_scale";
      const auto& ts = st.at(pfx + skey);
      if (ts.dtype != Dtype::f32) throw std::runtime_error("qwen21_dit::load: expected F32 scale for " + skey);
      const std::size_t w_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
      const std::size_t s_bytes = static_cast<std::size_t>(rows) * sizeof(float);
      if (t.bytes != w_bytes) throw std::runtime_error("qwen21_dit::load: I8 weight size mismatch for " + key);
      if (ts.bytes != s_bytes) throw std::runtime_error("qwen21_dit::load: scale size mismatch for " + skey);
      (void)sz.alloc<std::byte>(w_bytes);
      (void)sz.alloc<std::byte>(s_bytes);
    } else {
      plan_bf16(key, rows, cols);
    }
  };

  plan_bf16("img_in.weight", cfg.inner_dim, cfg.in_channels);
  plan_bf16("txt_in.text_norm.weight", cfg.inner_dim, 1);
  plan_bf16("txt_in.in_layer.weight", cfg.inner_dim, cfg.inner_dim);
  plan_bf16("txt_in.out_layer.weight", cfg.inner_dim, cfg.inner_dim);
  plan_bf16("time_text_embed.timestep_embedder.linear_1.weight", cfg.inner_dim, 256);
  plan_bf16("time_text_embed.timestep_embedder.linear_2.weight", cfg.inner_dim, cfg.inner_dim);
  plan_bf16("modulation.1.weight", 4 * cfg.inner_dim, cfg.inner_dim);
  plan_bf16("norm_out.linear.weight", cfg.inner_dim, cfg.inner_dim);
  plan_bf16("proj_out.weight", cfg.out_channels, cfg.inner_dim);

  for (int i = 0; i < cfg.num_layers; ++i) {
    const std::string bp = "transformer_blocks." + std::to_string(i) + ".";
    plan_bf16(bp + "attn.norm_q.weight", cfg.head_dim, 1);
    plan_bf16(bp + "attn.norm_k.weight", cfg.head_dim, 1);
    plan_linear(bp + "attn.to_q.weight", cfg.inner_dim, cfg.inner_dim);
    plan_linear(bp + "attn.to_k.weight", cfg.inner_dim, cfg.inner_dim);
    plan_linear(bp + "attn.to_v.weight", cfg.inner_dim, cfg.inner_dim);
    plan_linear(bp + "attn.to_out.0.weight", cfg.inner_dim, cfg.inner_dim);
    plan_linear(bp + "img_mlp.gate_up.weight", 2 * cfg.mlp_hidden, cfg.inner_dim);
    plan_linear(bp + "img_mlp.out.weight", cfg.inner_dim, cfg.mlp_hidden);
  }

  weight_arena.resize(sz.bytes());
  Bump alloc = Bump::over(weight_arena.at(0), weight_arena.capacity());

  auto load_bf16_ptr = [&](const std::string& key, int rows, int cols) -> __nv_bfloat16* {
    const auto& t = st.at(pfx + key);
    auto* ptr = reinterpret_cast<__nv_bfloat16*>(alloc.alloc<std::byte>(t.bytes));
    upload_bytes(ptr, t.data, t.bytes, stream);
    return ptr;
  };
  auto load_bf16_w = [&](const std::string& key, int rows, int cols) -> linear::Weight {
    auto* ptr = load_bf16_ptr(key, rows, cols);
    return linear::Weight{ptr, nullptr, nullptr, rows, cols};
  };
  auto load_block_w = [&](const std::string& key, int rows, int cols) -> linear::Weight {
    if (block_format == linear::Format::int8) {
      const auto& tw = st.at(pfx + key);
      const std::string skey = key.substr(0, key.size() - 6) + "weight_scale";
      const auto& ts = st.at(pfx + skey);
      void* codes = alloc.alloc<std::byte>(tw.bytes);
      auto* scale = reinterpret_cast<float*>(alloc.alloc<std::byte>(ts.bytes));
      upload_bytes(codes, tw.data, tw.bytes, stream);
      upload_bytes(scale, ts.data, ts.bytes, stream);
      return linear::Weight{codes, scale, nullptr, rows, cols};
    }
    return load_bf16_w(key, rows, cols);
  };

  img_in = load_bf16_w("img_in.weight", cfg.inner_dim, cfg.in_channels);
  txt_norm = load_bf16_ptr("txt_in.text_norm.weight", cfg.inner_dim, 1);
  txt_in_1 = load_bf16_w("txt_in.in_layer.weight", cfg.inner_dim, cfg.inner_dim);
  txt_in_2 = load_bf16_w("txt_in.out_layer.weight", cfg.inner_dim, cfg.inner_dim);
  time_lin1 = load_bf16_w("time_text_embed.timestep_embedder.linear_1.weight", cfg.inner_dim, 256);
  time_lin2 = load_bf16_w("time_text_embed.timestep_embedder.linear_2.weight", cfg.inner_dim, cfg.inner_dim);
  mod_linear = load_bf16_w("modulation.1.weight", 4 * cfg.inner_dim, cfg.inner_dim);
  norm_out_lin = load_bf16_w("norm_out.linear.weight", cfg.inner_dim, cfg.inner_dim);
  proj_out = load_bf16_w("proj_out.weight", cfg.out_channels, cfg.inner_dim);

  blocks.resize(static_cast<std::size_t>(cfg.num_layers));
  for (int i = 0; i < cfg.num_layers; ++i) {
    const std::string bp = "transformer_blocks." + std::to_string(i) + ".";
    auto& b = blocks[static_cast<std::size_t>(i)];
    b.norm_q = load_bf16_ptr(bp + "attn.norm_q.weight", cfg.head_dim, 1);
    b.norm_k = load_bf16_ptr(bp + "attn.norm_k.weight", cfg.head_dim, 1);
    b.to_q = load_block_w(bp + "attn.to_q.weight", cfg.inner_dim, cfg.inner_dim);
    b.to_k = load_block_w(bp + "attn.to_k.weight", cfg.inner_dim, cfg.inner_dim);
    b.to_v = load_block_w(bp + "attn.to_v.weight", cfg.inner_dim, cfg.inner_dim);
    b.to_out = load_block_w(bp + "attn.to_out.0.weight", cfg.inner_dim, cfg.inner_dim);
    b.gate_up = load_block_w(bp + "img_mlp.gate_up.weight", 2 * cfg.mlp_hidden, cfg.inner_dim);
    b.mlp_out = load_block_w(bp + "img_mlp.out.weight", cfg.inner_dim, cfg.mlp_hidden);
  }

  gpu::sync_download(stream);
}

void Qwen21DiT::unload() {
  blocks.clear();
  weight_arena.release();
  scratch_arena.release();
}

void Qwen21DiT::build_prefix_cache(const __nv_bfloat16* txt_context, int txt_len,
                                   const std::vector<RefLatentView>& refs,
                                   const std::vector<int>& image_slots,
                                   int target_h, int target_w,
                                   PrefixCache& out_cache, SequencePlan& out_plan,
                                   cudaStream_t stream,
                                   const LoraStack* lora) {
  std::vector<std::pair<int, int>> ref_hw;
  ref_hw.reserve(refs.size());
  int max_ref_hw = 0;
  for (const auto& r : refs) {
    ref_hw.emplace_back(r.h, r.w);
    max_ref_hw = std::max(max_ref_hw, r.h * r.w);
  }
  out_plan = build_sequence_plan(txt_len, ref_hw, image_slots, target_h, target_w, cfg);

  const int plen = out_plan.prefix_len;
  out_cache.prefix_len = plen;
  out_cache.num_layers = cfg.num_layers;
  out_cache.num_heads = cfg.num_heads;
  out_cache.head_dim = cfg.head_dim;
  out_cache.layer_kv.assign(static_cast<std::size_t>(cfg.num_layers), nullptr);
  if (plen == 0) {
    out_cache.storage.resize(0);
    return;
  }

  const std::size_t layer_kv_bytes =
      2ull * static_cast<std::size_t>(cfg.num_heads) * static_cast<std::size_t>(plen) *
      static_cast<std::size_t>(cfg.head_dim) * sizeof(__nv_bfloat16);
  Bump csz = Bump::measure();
  for (int i = 0; i < cfg.num_layers; ++i) (void)csz.alloc<std::byte>(layer_kv_bytes);
  out_cache.storage.resize(csz.bytes());
  Bump calloc = Bump::over(out_cache.storage.at(0), out_cache.storage.capacity());
  for (int i = 0; i < cfg.num_layers; ++i) {
    out_cache.layer_kv[static_cast<std::size_t>(i)] = reinterpret_cast<__nv_bfloat16*>(calloc.alloc<std::byte>(layer_kv_bytes));
  }

  // Size scratch for prefix_len rows
  const std::size_t d = static_cast<std::size_t>(cfg.inner_dim);
  const std::size_t h_mlp = static_cast<std::size_t>(cfg.mlp_hidden);
  const std::size_t plen_s = static_cast<std::size_t>(plen);
  const std::size_t txt_s = static_cast<std::size_t>(std::max(txt_len, 1));
  const std::size_t max_ref_s = static_cast<std::size_t>(std::max(max_ref_hw, 1));

  Bump ssz = Bump::measure();
  (void)ssz.alloc<std::byte>(256 * sizeof(__nv_bfloat16));                     // t_emb
  (void)ssz.alloc<std::byte>(d * sizeof(__nv_bfloat16));                       // temb
  (void)ssz.alloc<std::byte>(d * sizeof(__nv_bfloat16));                       // temb_silu
  (void)ssz.alloc<std::byte>(4 * d * sizeof(__nv_bfloat16));                   // mod4
  (void)ssz.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16));              // h
  (void)ssz.alloc<std::byte>(txt_s * d * sizeof(__nv_bfloat16));               // txt_tmp1
  (void)ssz.alloc<std::byte>(txt_s * d * sizeof(__nv_bfloat16));               // txt_tmp2
  (void)ssz.alloc<std::byte>(max_ref_s * cfg.in_channels * sizeof(__nv_bfloat16));  // ref_nhwc
  (void)ssz.alloc<std::byte>(plen_s * 64 * sizeof(float2));                    // prefix_rope
  (void)ssz.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16));              // q
  (void)ssz.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16));              // k
  (void)ssz.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16));              // v
  (void)ssz.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16));              // attn_out / tmp_out
  (void)ssz.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16));              // norm_buf
  (void)ssz.alloc<std::byte>(plen_s * h_mlp * sizeof(__nv_bfloat16));          // mlp_mid
  const bool need_gate_up_buf = (block_format != linear::Format::int8) || (lora != nullptr && lora->has_any_gate_up());
  if (block_format == linear::Format::int8) {
    (void)ssz.alloc<std::byte>(linear::int8::coded_bytes(linear::Input::plain, plen, cfg.inner_dim));
    (void)ssz.alloc<std::byte>(linear::int8::coded_bytes(linear::Input::plain, plen, cfg.mlp_hidden));
  }
  if (need_gate_up_buf) {
    (void)ssz.alloc<std::byte>(plen_s * 2 * h_mlp * sizeof(__nv_bfloat16));    // mlp_gate_up
  }
  const bool need_seg_prefix = (out_plan.prefix_segments.size() > 1);
  if (need_seg_prefix) {
    (void)ssz.alloc<std::byte>(layer_kv_bytes);                                // seg_prefix_kv
  }

  if (scratch_arena.capacity() < ssz.bytes()) {
    if (scratch_arena.capacity() > 0) gpu::sync_download(stream);
    scratch_arena.resize(ssz.bytes());
  }
  Bump sc = Bump::over(scratch_arena.at(0), scratch_arena.capacity());

  auto* t_emb = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(256 * sizeof(__nv_bfloat16)));
  auto* temb = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(d * sizeof(__nv_bfloat16)));
  auto* temb_silu = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(d * sizeof(__nv_bfloat16)));
  auto* mod4 = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(4 * d * sizeof(__nv_bfloat16)));
  auto* h = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16)));
  auto* txt_tmp1 = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(txt_s * d * sizeof(__nv_bfloat16)));
  auto* txt_tmp2 = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(txt_s * d * sizeof(__nv_bfloat16)));
  auto* ref_nhwc = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(max_ref_s * cfg.in_channels * sizeof(__nv_bfloat16)));
  auto* prefix_rope = reinterpret_cast<float2*>(sc.alloc<std::byte>(plen_s * 64 * sizeof(float2)));
  auto* q = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16)));
  auto* k = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16)));
  auto* v = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16)));
  auto* attn_out = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16)));
  auto* norm_buf = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(plen_s * d * sizeof(__nv_bfloat16)));
  auto* mlp_mid = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(plen_s * h_mlp * sizeof(__nv_bfloat16)));
  void* coded_d = nullptr;
  void* coded_mlp = nullptr;
  __nv_bfloat16* mlp_gate_up = nullptr;
  if (block_format == linear::Format::int8) {
    coded_d = sc.alloc<std::byte>(linear::int8::coded_bytes(linear::Input::plain, plen, cfg.inner_dim));
    coded_mlp = sc.alloc<std::byte>(linear::int8::coded_bytes(linear::Input::plain, plen, cfg.mlp_hidden));
  }
  if (need_gate_up_buf) {
    mlp_gate_up = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(plen_s * 2 * h_mlp * sizeof(__nv_bfloat16)));
  }
  __nv_bfloat16* seg_prefix_kv = need_seg_prefix
                                     ? reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(layer_kv_bytes))
                                     : nullptr;

  // 1. Project text: out_layer(gelu_tanh(in_layer(ZeroCenteredRMSNorm(txt_context))))
  if (txt_len > 0) {
    ops::zero_centered_rmsnorm_bf16(txt_context, txt_norm, txt_tmp1, txt_len, cfg.inner_dim, cfg.eps, stream);
    bf16_linear(txt_in_1, txt_tmp1, txt_tmp2, txt_len, stream);
    ops::gelu_tanh_inplace_bf16(txt_tmp2, static_cast<std::size_t>(txt_len) * d, stream);
    bf16_linear(txt_in_2, txt_tmp2, txt_tmp1, txt_len, stream);  // projected text now in txt_tmp1
  }

  // 2. Splice text slices + projected ref latents into `h` [plen, 4096]
  int dst_row = 0;
  const int num_refs = static_cast<int>(refs.size());
  for (int r_idx = 0; r_idx <= num_refs; ++r_idx) {
    const int s0 = out_plan.text_bounds[static_cast<std::size_t>(r_idx)];
    const int s1 = out_plan.text_bounds[static_cast<std::size_t>(r_idx + 1)];
    const int n = s1 - s0;
    if (n > 0) {
      CUDA_CHECK(cudaMemcpyAsync(h + static_cast<std::size_t>(dst_row) * d,
                                 txt_tmp1 + static_cast<std::size_t>(s0) * d,
                                 static_cast<std::size_t>(n) * d * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream));
      dst_row += n;
    }
    if (r_idx < num_refs) {
      const auto& ref = refs[static_cast<std::size_t>(r_idx)];
      const int hw = ref.h * ref.w;
      ops::nchw_to_nhwc_bf16(ref.data, ref_nhwc, cfg.in_channels, hw, stream);
      bf16_linear(img_in, ref_nhwc, h + static_cast<std::size_t>(dst_row) * d, hw, stream);
      dst_row += hw;
    }
  }

  // 3. Upload prefix RoPE + compute t=0 modulation
  upload_bytes(prefix_rope, out_plan.rope_cos_sin.data(), plen_s * 64 * sizeof(float2), stream);
  compute_modulation(*this, 0.0f, t_emb, temb, temb_silu, mod4, stream);
  const __nv_bfloat16* scale1 = mod4;
  const __nv_bfloat16* gate1 = mod4 + d;
  const __nv_bfloat16* scale2 = mod4 + 2 * d;
  const __nv_bfloat16* gate2 = mod4 + 3 * d;

  // 4. Run 32 transformer blocks on prefix, caching K/V per layer
  for (int li = 0; li < cfg.num_layers; ++li) {
    const auto& blk = blocks[static_cast<std::size_t>(li)];
    const bool has_qkv_lora = (lora != nullptr && lora->has_block_qkv(li));
    if (block_format == linear::Format::int8) {
      const auto cqkv = ops::layernorm_mod_h256_quantize(
          h, scale1, plen, cfg.inner_dim, cfg.eps, coded_d, stream, has_qkv_lora ? norm_buf : nullptr);
      linear::int8::multiply(cqkv, blk.to_q, q, stream);
      linear::int8::multiply(cqkv, blk.to_k, k, stream);
      linear::int8::multiply(cqkv, blk.to_v, v, stream);
    } else {
      ops::layernorm_mod_bf16(h, scale1, norm_buf, plen, cfg.inner_dim, cfg.eps, stream);
      bf16_linear(blk.to_q, norm_buf, q, plen, stream);
      bf16_linear(blk.to_k, norm_buf, k, plen, stream);
      bf16_linear(blk.to_v, norm_buf, v, plen, stream);
    }
    if (has_qkv_lora) {
      lora->apply(li, LoraTarget::to_q, norm_buf, q, plen, cfg.inner_dim, stream);
      lora->apply(li, LoraTarget::to_k, norm_buf, k, plen, cfg.inner_dim, stream);
      lora->apply(li, LoraTarget::to_v, norm_buf, v, plen, cfg.inner_dim, stream);
    }

    ops::qk_rmsnorm_rope_cache_bf16(q, k, v, blk.norm_q, blk.norm_k, prefix_rope, plen, cfg.num_heads, cfg.eps,
                                    out_cache.layer_kv[static_cast<std::size_t>(li)], plen, 0, stream);

    // Block-causal attention across prefix segments
    for (const auto& seg : out_plan.prefix_segments) {
      const int seg_len = seg.end - seg.start;
      if (seg_len <= 0) continue;
      if (seg.start > 0) {
        ops::pack_kv_prefix_bf16(k, v, seg_prefix_kv, seg.start, cfg.num_heads, stream);
      }
      flash::Args fa{};
      fa.q = q + static_cast<std::size_t>(seg.start) * d;
      fa.k = k + static_cast<std::size_t>(seg.start) * d;
      fa.v = v + static_cast<std::size_t>(seg.start) * d;
      fa.out = attn_out + static_cast<std::size_t>(seg.start) * d;
      fa.rows = seg_len;
      fa.q_heads = cfg.num_heads;
      fa.kv_heads = cfg.num_heads;
      fa.head_dim = cfg.head_dim;
      fa.row_stride = d;
      fa.head_stride = static_cast<std::size_t>(cfg.head_dim);
      fa.norm = flash::Norm::none;
      fa.mask = seg.is_text ? flash::Mask::causal : flash::Mask::full;
      if (seg.start > 0) {
        fa.prefix = seg_prefix_kv;
        fa.prefix_rows = seg.start;
      }
      flash::attend(fa, stream);
    }

    if (block_format == linear::Format::int8) {
      const auto cout = linear::int8::quantize(linear::Input::plain, attn_out, plen, cfg.inner_dim, coded_d, stream);
      linear::int8::multiply(cout, blk.to_out, norm_buf, stream);
    } else {
      bf16_linear(blk.to_out, attn_out, norm_buf, plen, stream);
    }
    if (lora != nullptr && lora->has_block_target(li, LoraTarget::to_out)) {
      lora->apply(li, LoraTarget::to_out, attn_out, norm_buf, plen, cfg.inner_dim, stream);
    }
    ops::residual_gate_add_bf16(h, norm_buf, gate1, plen, cfg.inner_dim, stream);

    // MLP
    const bool has_gu_lora = (lora != nullptr && lora->has_block_target(li, LoraTarget::gate_up));
    if (block_format == linear::Format::int8) {
      const auto cmlp = ops::layernorm_mod_h256_quantize(
          h, scale2, plen, cfg.inner_dim, cfg.eps, coded_d, stream, has_gu_lora ? norm_buf : nullptr);
      if (has_gu_lora) {
        linear::int8::multiply(cmlp, blk.gate_up, mlp_gate_up, stream);
        lora->apply(li, LoraTarget::gate_up, norm_buf, mlp_gate_up, plen, 2 * cfg.mlp_hidden, stream);
        ops::swiglu_split_bf16(mlp_gate_up, mlp_mid, plen, cfg.mlp_hidden, stream);
      } else {
        linear::int8::multiply_swiglu(cmlp, blk.gate_up, mlp_mid, stream);
      }
      const auto cmid = linear::int8::quantize(linear::Input::plain, mlp_mid, plen, cfg.mlp_hidden, coded_mlp, stream);
      linear::int8::multiply(cmid, blk.mlp_out, norm_buf, stream);
    } else {
      ops::layernorm_mod_bf16(h, scale2, norm_buf, plen, cfg.inner_dim, cfg.eps, stream);
      bf16_linear(blk.gate_up, norm_buf, mlp_gate_up, plen, stream);
      if (has_gu_lora) {
        lora->apply(li, LoraTarget::gate_up, norm_buf, mlp_gate_up, plen, 2 * cfg.mlp_hidden, stream);
      }
      ops::swiglu_split_bf16(mlp_gate_up, mlp_mid, plen, cfg.mlp_hidden, stream);
      bf16_linear(blk.mlp_out, mlp_mid, norm_buf, plen, stream);
    }
    if (lora != nullptr && lora->has_block_target(li, LoraTarget::mlp_out)) {
      lora->apply(li, LoraTarget::mlp_out, mlp_mid, norm_buf, plen, cfg.inner_dim, stream);
    }
    ops::residual_gate_add_bf16(h, norm_buf, gate2, plen, cfg.inner_dim, stream);
  }
}

void Qwen21DiT::forward_target(const __nv_bfloat16* x_nchw, int target_h, int target_w, float timestep,
                               const PrefixCache& cache, const SequencePlan& plan,
                               __nv_bfloat16* out_nchw, cudaStream_t stream,
                               const LoraStack* lora) {
  const int hw = target_h * target_w;
  if (hw != plan.target_len) {
    throw std::invalid_argument("qwen21_dit::forward_target: target_h*target_w != plan.target_len");
  }
  if (cache.prefix_len != plan.prefix_len) {
    throw std::invalid_argument("qwen21_dit::forward_target: cache.prefix_len != plan.prefix_len");
  }
  const std::size_t d = static_cast<std::size_t>(cfg.inner_dim);
  const std::size_t h_mlp = static_cast<std::size_t>(cfg.mlp_hidden);
  const std::size_t hw_s = static_cast<std::size_t>(hw);

  Bump ssz = Bump::measure();
  (void)ssz.alloc<std::byte>(256 * sizeof(__nv_bfloat16));                         // t_emb
  (void)ssz.alloc<std::byte>(d * sizeof(__nv_bfloat16));                           // temb
  (void)ssz.alloc<std::byte>(d * sizeof(__nv_bfloat16));                           // temb_silu
  (void)ssz.alloc<std::byte>(4 * d * sizeof(__nv_bfloat16));                       // mod4
  (void)ssz.alloc<std::byte>(d * sizeof(__nv_bfloat16));                           // scale_out
  (void)ssz.alloc<std::byte>(hw_s * cfg.in_channels * sizeof(__nv_bfloat16));      // x_nhwc
  (void)ssz.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16));                    // h
  (void)ssz.alloc<std::byte>(hw_s * 64 * sizeof(float2));                          // target_rope
  (void)ssz.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16));                    // q
  (void)ssz.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16));                    // k
  (void)ssz.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16));                    // v
  (void)ssz.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16));                    // attn_out
  (void)ssz.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16));                    // norm_buf
  (void)ssz.alloc<std::byte>(hw_s * h_mlp * sizeof(__nv_bfloat16));                // mlp_mid
  const bool need_gate_up_buf = (block_format != linear::Format::int8) || (lora != nullptr && lora->has_any_gate_up());
  if (block_format == linear::Format::int8) {
    (void)ssz.alloc<std::byte>(linear::int8::coded_bytes(linear::Input::plain, hw, cfg.inner_dim));
    (void)ssz.alloc<std::byte>(linear::int8::coded_bytes(linear::Input::plain, hw, cfg.mlp_hidden));
  }
  if (need_gate_up_buf) {
    (void)ssz.alloc<std::byte>(hw_s * 2 * h_mlp * sizeof(__nv_bfloat16));          // mlp_gate_up
  }

  if (scratch_arena.capacity() < ssz.bytes()) {
    if (scratch_arena.capacity() > 0) gpu::sync_download(stream);
    scratch_arena.resize(ssz.bytes());
  }
  Bump sc = Bump::over(scratch_arena.at(0), scratch_arena.capacity());

  auto* t_emb = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(256 * sizeof(__nv_bfloat16)));
  auto* temb = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(d * sizeof(__nv_bfloat16)));
  auto* temb_silu = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(d * sizeof(__nv_bfloat16)));
  auto* mod4 = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(4 * d * sizeof(__nv_bfloat16)));
  auto* scale_out = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(d * sizeof(__nv_bfloat16)));
  auto* x_nhwc = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * cfg.in_channels * sizeof(__nv_bfloat16)));
  auto* h = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16)));
  auto* target_rope = reinterpret_cast<float2*>(sc.alloc<std::byte>(hw_s * 64 * sizeof(float2)));
  auto* q = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16)));
  auto* k = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16)));
  auto* v = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16)));
  auto* attn_out = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16)));
  auto* norm_buf = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * d * sizeof(__nv_bfloat16)));
  auto* mlp_mid = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * h_mlp * sizeof(__nv_bfloat16)));
  void* coded_d = nullptr;
  void* coded_mlp = nullptr;
  __nv_bfloat16* mlp_gate_up = nullptr;
  if (block_format == linear::Format::int8) {
    coded_d = sc.alloc<std::byte>(linear::int8::coded_bytes(linear::Input::plain, hw, cfg.inner_dim));
    coded_mlp = sc.alloc<std::byte>(linear::int8::coded_bytes(linear::Input::plain, hw, cfg.mlp_hidden));
  }
  if (need_gate_up_buf) {
    mlp_gate_up = reinterpret_cast<__nv_bfloat16*>(sc.alloc<std::byte>(hw_s * 2 * h_mlp * sizeof(__nv_bfloat16)));
  }

  // 1. Target input projection + RoPE upload + modulation
  ops::nchw_to_nhwc_bf16(x_nchw, x_nhwc, cfg.in_channels, hw, stream);
  bf16_linear(img_in, x_nhwc, h, hw, stream);
  upload_bytes(target_rope,
               plan.rope_cos_sin.data() + static_cast<std::size_t>(plan.prefix_len) * 64,
               hw_s * 64 * sizeof(float2), stream);

  compute_modulation(*this, timestep, t_emb, temb, temb_silu, mod4, stream);
  const __nv_bfloat16* scale1 = mod4;
  const __nv_bfloat16* gate1 = mod4 + d;
  const __nv_bfloat16* scale2 = mod4 + 2 * d;
  const __nv_bfloat16* gate2 = mod4 + 3 * d;

  // 2. 32 transformer blocks (target-only queries attending to [cached prefix_kv, target_kv])
  for (int li = 0; li < cfg.num_layers; ++li) {
    const auto& blk = blocks[static_cast<std::size_t>(li)];
    const bool has_qkv_lora = (lora != nullptr && lora->has_block_qkv(li));
    if (block_format == linear::Format::int8) {
      const auto cqkv = ops::layernorm_mod_h256_quantize(
          h, scale1, hw, cfg.inner_dim, cfg.eps, coded_d, stream, has_qkv_lora ? norm_buf : nullptr);
      linear::int8::multiply(cqkv, blk.to_q, q, stream);
      linear::int8::multiply(cqkv, blk.to_k, k, stream);
      linear::int8::multiply(cqkv, blk.to_v, v, stream);
    } else {
      ops::layernorm_mod_bf16(h, scale1, norm_buf, hw, cfg.inner_dim, cfg.eps, stream);
      bf16_linear(blk.to_q, norm_buf, q, hw, stream);
      bf16_linear(blk.to_k, norm_buf, k, hw, stream);
      bf16_linear(blk.to_v, norm_buf, v, hw, stream);
    }
    if (has_qkv_lora) {
      lora->apply(li, LoraTarget::to_q, norm_buf, q, hw, cfg.inner_dim, stream);
      lora->apply(li, LoraTarget::to_k, norm_buf, k, hw, cfg.inner_dim, stream);
      lora->apply(li, LoraTarget::to_v, norm_buf, v, hw, cfg.inner_dim, stream);
    }

    ops::qk_rmsnorm_rope_cache_bf16(q, k, v, blk.norm_q, blk.norm_k, target_rope, hw, cfg.num_heads, cfg.eps,
                                    nullptr, 0, 0, stream);

    flash::Args fa{};
    fa.q = q;
    fa.k = k;
    fa.v = v;
    fa.out = attn_out;
    fa.rows = hw;
    fa.q_heads = cfg.num_heads;
    fa.kv_heads = cfg.num_heads;
    fa.head_dim = cfg.head_dim;
    fa.row_stride = d;
    fa.head_stride = static_cast<std::size_t>(cfg.head_dim);
    fa.norm = flash::Norm::none;
    fa.mask = flash::Mask::full;
    if (cache.prefix_len > 0) {
      fa.prefix = cache.layer_kv[static_cast<std::size_t>(li)];
      fa.prefix_rows = cache.prefix_len;
    }
    flash::attend(fa, stream);

    if (block_format == linear::Format::int8) {
      const auto cout = linear::int8::quantize(linear::Input::plain, attn_out, hw, cfg.inner_dim, coded_d, stream);
      linear::int8::multiply(cout, blk.to_out, norm_buf, stream);
    } else {
      bf16_linear(blk.to_out, attn_out, norm_buf, hw, stream);
    }
    if (lora != nullptr && lora->has_block_target(li, LoraTarget::to_out)) {
      lora->apply(li, LoraTarget::to_out, attn_out, norm_buf, hw, cfg.inner_dim, stream);
    }
    ops::residual_gate_add_bf16(h, norm_buf, gate1, hw, cfg.inner_dim, stream);

    const bool has_gu_lora = (lora != nullptr && lora->has_block_target(li, LoraTarget::gate_up));
    if (block_format == linear::Format::int8) {
      const auto cmlp = ops::layernorm_mod_h256_quantize(
          h, scale2, hw, cfg.inner_dim, cfg.eps, coded_d, stream, has_gu_lora ? norm_buf : nullptr);
      if (has_gu_lora) {
        linear::int8::multiply(cmlp, blk.gate_up, mlp_gate_up, stream);
        lora->apply(li, LoraTarget::gate_up, norm_buf, mlp_gate_up, hw, 2 * cfg.mlp_hidden, stream);
        ops::swiglu_split_bf16(mlp_gate_up, mlp_mid, hw, cfg.mlp_hidden, stream);
      } else {
        linear::int8::multiply_swiglu(cmlp, blk.gate_up, mlp_mid, stream);
      }
      const auto cmid = linear::int8::quantize(linear::Input::plain, mlp_mid, hw, cfg.mlp_hidden, coded_mlp, stream);
      linear::int8::multiply(cmid, blk.mlp_out, norm_buf, stream);
    } else {
      ops::layernorm_mod_bf16(h, scale2, norm_buf, hw, cfg.inner_dim, cfg.eps, stream);
      bf16_linear(blk.gate_up, norm_buf, mlp_gate_up, hw, stream);
      if (has_gu_lora) {
        lora->apply(li, LoraTarget::gate_up, norm_buf, mlp_gate_up, hw, 2 * cfg.mlp_hidden, stream);
      }
      ops::swiglu_split_bf16(mlp_gate_up, mlp_mid, hw, cfg.mlp_hidden, stream);
      bf16_linear(blk.mlp_out, mlp_mid, norm_buf, hw, stream);
    }
    if (lora != nullptr && lora->has_block_target(li, LoraTarget::mlp_out)) {
      lora->apply(li, LoraTarget::mlp_out, mlp_mid, norm_buf, hw, cfg.inner_dim, stream);
    }
    ops::residual_gate_add_bf16(h, norm_buf, gate2, hw, cfg.inner_dim, stream);
  }

  // 3. LastLayer norm_out + proj_out + NHWC -> NCHW
  bf16_linear(norm_out_lin, temb_silu, scale_out, 1, stream);
  ops::layernorm_mod_bf16(h, scale_out, norm_buf, hw, cfg.inner_dim, cfg.eps, stream);
  bf16_linear(proj_out, norm_buf, x_nhwc, hw, stream);
  ops::nhwc_to_nchw_bf16(x_nhwc, out_nchw, cfg.out_channels, hw, stream);
}

namespace {

struct CapPrefix {
  CapContext context;
  PrefixCache cache{};
  SequencePlan plan{};

  void build(Qwen21DiT& dit, __nv_bfloat16* text, int h, int w, cudaStream_t stream) {
    if (context.rows <= 0 || context.states.size() != std::size_t(context.rows) * dit.cfg.inner_dim)
      throw std::invalid_argument("cap_ti2i: missing or invalid text context");
    upload_bytes(text, context.states.data(), context.states.size_bytes(), stream);
    dit.build_prefix_cache(text, context.rows, {}, {}, h, w, cache, plan, stream);
  }
};

ops::CapBuffers allocate_cap(Bump& arena, int hw, bool fresh, bool use_source, bool use_cfg) {
  const int n = 64 * hw;
  ops::CapBuffers b{};
  b.hw = hw;
  b.count = n;
  b.src = arena.alloc<float>(n);
  b.anchor = arena.alloc<float>(n);
  b.mask = arena.alloc<float>(hw);
  if (!fresh) b.lambda = arena.alloc<float>(hw);
  b.state = arena.alloc<float>(n);
  if (use_source) {
    b.v_src = arena.alloc<float>(n);
    b.ref = arena.alloc<__nv_bfloat16>(n);
  }
  b.v_tar = arena.alloc<float>(n);
  b.target = arena.alloc<__nv_bfloat16>(n);
  b.cond = arena.alloc<__nv_bfloat16>(n);
  if (use_cfg) b.uncond = arena.alloc<__nv_bfloat16>(n);
  return b;
}

}  // namespace

CapStats Qwen21DiT::sample_cap(std::span<float> anchor, std::span<const float> src, int h, int w,
                               std::span<const float> mask, std::span<const float> lambda, const cap::Options& opt,
                               CapContext source, CapContext target, CapContext empty, cudaStream_t stream) {
  opt.validate();
  const bool fresh = opt.mode == cap::Mode::flowedit_fresh;
  if (!loaded() || block_format != linear::Format::int8 || opt.mode == cap::Mode::code_only ||
      opt.start_step == opt.steps || h <= 0 || w <= 0 || h > 128 || w > 128 ||
      mask.size() != std::size_t(h) * w || (!fresh && lambda.size() != mask.size()) ||
      src.size() != 64 * mask.size() || anchor.size() != src.size())
    throw std::invalid_argument("cap_ti2i: invalid INT8 sampling inputs");

  const bool use_source = cap::needs_source(opt.mode, lambda);
  const bool use_cfg = opt.needs_cfg();
  CapStats stats;
  const auto sigmas = make_sigmas(opt.steps, h, w);
  const auto noise = cap::make_noise(opt, src.size());
  const auto layout = [&](Bump& mem) {
    return std::pair{allocate_cap(mem, h * w, fresh, use_source, use_cfg), mem.alloc<float>(noise.size())};
  };
  Bump size = Bump::measure();
  layout(size);
  Arena arena;
  arena.resize(size.bytes());
  Bump mem = Bump::over(arena.at(0), arena.capacity());
  const auto [b, eps] = layout(mem);
  upload_bytes(b.src, src.data(), src.size_bytes(), stream);
  upload_bytes(b.anchor, anchor.data(), anchor.size_bytes(), stream);
  upload_bytes(b.mask, mask.data(), mask.size_bytes(), stream);
  if (!fresh) upload_bytes(b.lambda, lambda.data(), lambda.size_bytes(), stream);
  upload_bytes(eps, noise.data(), noise.size() * sizeof(float), stream);

  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();
  CapPrefix src_prefix{source}, tar_prefix{target}, uncond{empty};
  Arena text;
  text.resize(std::max({source.states.size_bytes(), target.states.size_bytes(), empty.states.size_bytes()}));
  auto* d_text = reinterpret_cast<__nv_bfloat16*>(text.at(0));
  if (use_source) src_prefix.build(*this, d_text, h, w, stream);
  tar_prefix.build(*this, d_text, h, w, stream);
  if (use_cfg) uncond.build(*this, d_text, h, w, stream);
  gpu::sync_setup(stream);
  const auto t1 = Clock::now();
  stats.prefix_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  auto velocity = [&](const __nv_bfloat16* input, const CapPrefix& prefix, float sigma, float scale, float* out) {
    forward_target(input, h, w, sigma, prefix.cache, prefix.plan, b.cond, stream);
    ++stats.forwards;
    if (scale != 1.f) {
      if (uncond.cache.prefix_len <= 0) throw std::invalid_argument("cap_ti2i: missing unconditional cache");
      forward_target(input, h, w, sigma, uncond.cache, uncond.plan, b.uncond, stream);
      ++stats.forwards;
    }
    ops::cap_velocity(b, scale, out, stream);
  };
  for (int i = opt.start_step; i < opt.steps; ++i) {
    const cap::Step step{sigmas[i], sigmas[i + 1], fresh, i == opt.start_step, opt.is_local};
    const float* draw = eps + (fresh ? (i - opt.start_step) * src.size() : 0);
    ops::cap_inputs(b, step, draw, stream);
    if (use_source) velocity(b.ref, src_prefix, step.sigma, opt.src_cfg, b.v_src);
    velocity(b.target, tar_prefix, step.sigma, opt.tar_cfg, b.v_tar);
    ops::cap_update(b, step, draw, stream);
  }
  CUDA_CHECK(cudaMemcpyAsync(anchor.data(), b.state, anchor.size_bytes(), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  stats.steps_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
  return stats;
}

void Qwen21DiT::sample_euler(__nv_bfloat16* x_nchw, int target_h, int target_w,
                             const __nv_bfloat16* cond_context, int cond_len,
                             const std::vector<RefLatentView>& cond_refs, const std::vector<int>& cond_slots,
                             const __nv_bfloat16* uncond_context, int uncond_len,
                             const std::vector<RefLatentView>& uncond_refs, const std::vector<int>& uncond_slots,
                             const std::vector<float>& sigmas, float cfg_scale,
                             cudaStream_t stream,
                             double* out_prefix_ms,
                             double* out_steps_ms,
                             const LoraStack* lora) {
  if (sigmas.size() < 2) throw std::invalid_argument("qwen21_dit::sample_euler: need >= 2 sigmas");
  const bool use_cfg = (cfg_scale != 1.0f) && (uncond_context != nullptr);

  const auto t0 = std::chrono::steady_clock::now();
  PrefixCache cond_cache;
  SequencePlan cond_plan;
  build_prefix_cache(cond_context, cond_len, cond_refs, cond_slots, target_h, target_w, cond_cache, cond_plan, stream, lora);

  PrefixCache uncond_cache;
  SequencePlan uncond_plan;
  if (use_cfg) {
    build_prefix_cache(uncond_context, uncond_len, uncond_refs, uncond_slots, target_h, target_w,
                       uncond_cache, uncond_plan, stream, lora);
  }
  gpu::sync_download(stream);
  const auto t1 = std::chrono::steady_clock::now();
  if (out_prefix_ms) *out_prefix_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  const std::size_t n_elems = static_cast<std::size_t>(cfg.out_channels) * static_cast<std::size_t>(target_h) *
                              static_cast<std::size_t>(target_w);
  const std::size_t buf_bytes = n_elems * sizeof(__nv_bfloat16);
  Arena step_arena;
  step_arena.resize(use_cfg ? (2 * buf_bytes + 512) : (buf_bytes + 256));
  Bump sb = Bump::over(step_arena.at(0), step_arena.capacity());
  auto* v_cond = reinterpret_cast<__nv_bfloat16*>(sb.alloc<std::byte>(buf_bytes));
  auto* v_uncond = use_cfg ? reinterpret_cast<__nv_bfloat16*>(sb.alloc<std::byte>(buf_bytes)) : nullptr;

  const auto ts0 = std::chrono::steady_clock::now();
  const int steps = static_cast<int>(sigmas.size()) - 1;
  for (int i = 0; i < steps; ++i) {
    const float sigma = sigmas[static_cast<std::size_t>(i)];
    const float sigma_next = sigmas[static_cast<std::size_t>(i + 1)];
    const float dt = sigma_next - sigma;

    forward_target(x_nchw, target_h, target_w, sigma, cond_cache, cond_plan, v_cond, stream, lora);
    if (use_cfg) {
      forward_target(x_nchw, target_h, target_w, sigma, uncond_cache, uncond_plan, v_uncond, stream, lora);
      ops::cfg_combine_bf16(v_uncond, v_cond, v_cond, cfg_scale, n_elems, stream);
    }
    ops::euler_step_bf16(x_nchw, v_cond, dt, n_elems, stream);
  }
  gpu::sync_download(stream);
  const auto ts1 = std::chrono::steady_clock::now();
  if (out_steps_ms) *out_steps_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();
}

}  // namespace h3::qwen21_dit
