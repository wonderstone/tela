#include "models/ltx23/ltx23_gemma3.h"

#include "core/arena.h"
#include "core/check.h"
#include "core/math.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/ltx23/ltx23_ops.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::ltx23 {
namespace {

struct LayerSlotSpec {
  struct TensorLoc {
    std::size_t offset = 0;
    std::size_t bytes = 0;
    ops::WeightFormat format = ops::WeightFormat::bf16;
    float weight_scale = 1.0f;
    int rows = 0;
    int cols = 0;
  };
  TensorLoc in_norm;
  TensorLoc post_attn_norm;
  TensorLoc pre_ff_norm;
  TensorLoc post_ff_norm;
  TensorLoc q_norm;
  TensorLoc k_norm;
  TensorLoc q_proj;
  TensorLoc k_proj;
  TensorLoc v_proj;
  TensorLoc o_proj;
  TensorLoc gate_proj;
  TensorLoc up_proj;
  TensorLoc down_proj;
};

std::size_t tv_numel(const TensorView& tv) {
  std::size_t n = 1;
  for (std::int64_t d : tv.shape) n *= static_cast<std::size_t>(d);
  return n;
}

float read_scalar_f32(const Safetensors& st, const std::string& key, float fallback) {
  if (!st.has(key)) return fallback;
  const auto& tv = st.at(key);
  const std::size_t n = tv_numel(tv);
  if (n != 1 || !(tv.shape.empty() || (tv.shape.size() == 1 && tv.shape[0] == 1))) {
    throw std::runtime_error("ltx23 gemma3: expected scalar tensor for '" + key + "'");
  }
  std::vector<float> v = read_as<float>(st, key);
  return v.empty() ? fallback : v[0];
}

std::vector<__nv_bfloat16> read_tensor_bf16(const Safetensors& st, const std::string& key) {
  const auto& tv = st.at(key);
  const std::size_t count = tv_numel(tv);
  std::vector<__nv_bfloat16> out(count);
  if (tv.dtype == Dtype::bf16) {
    std::memcpy(out.data(), tv.data, count * sizeof(__nv_bfloat16));
  } else {
    std::vector<float> tmp(count);
    read_into(st, key, tmp.data(), count);
    for (std::size_t i = 0; i < count; ++i) {
      out[i] = __float2bfloat16_rn(tmp[i]);
    }
  }
  return out;
}

LayerSlotSpec::TensorLoc inspect_gemma_weight(const Safetensors& st, const std::string& weight_key,
                                              const std::string& scale_key, int exp_rows, int exp_cols) {
  const auto& tv = st.at(weight_key);
  LayerSlotSpec::TensorLoc loc;
  if (tv.shape.size() == 2) {
    loc.rows = static_cast<int>(tv.shape[0]);
    loc.cols = static_cast<int>(tv.shape[1]);
  } else if (tv.shape.size() == 1) {
    loc.rows = static_cast<int>(tv.shape[0]);
    loc.cols = 1;
  } else {
    throw std::runtime_error("ltx23 gemma3: expected 1D or 2D tensor '" + weight_key + "'");
  }
  if (loc.rows != exp_rows || loc.cols != exp_cols) {
    throw std::runtime_error("ltx23 gemma3: tensor '" + weight_key + "' shape mismatch (got " +
                             std::to_string(loc.rows) + "x" + std::to_string(loc.cols) + ", expected " +
                             std::to_string(exp_rows) + "x" + std::to_string(exp_cols) + ")");
  }
  if (tv.dtype == Dtype::f8_e4m3) {
    loc.format = ops::WeightFormat::f8_e4m3;
    loc.bytes = tv.bytes;
    loc.weight_scale = read_scalar_f32(st, scale_key, 1.0f);
    if (!std::isfinite(loc.weight_scale) || loc.weight_scale <= 0.0f) {
      throw std::runtime_error("ltx23 gemma3: invalid scale for '" + weight_key + "'");
    }
  } else {
    loc.format = ops::WeightFormat::bf16;
    loc.bytes = tv_numel(tv) * sizeof(__nv_bfloat16);
    loc.weight_scale = 1.0f;
  }
  return loc;
}

void copy_gemma_tensor_to_host(const Safetensors& st, const std::string& key,
                               const LayerSlotSpec::TensorLoc& loc, std::byte* dst) {
  const auto& tv = st.at(key);
  if (loc.format == ops::WeightFormat::f8_e4m3 || tv.dtype == Dtype::bf16) {
    std::memcpy(dst, tv.data, loc.bytes);
    return;
  }
  const std::size_t count = tv_numel(tv);
  std::vector<float> tmp(count);
  read_into(st, key, tmp.data(), count);
  auto* dst_bf16 = reinterpret_cast<__nv_bfloat16*>(dst);
  for (std::size_t i = 0; i < count; ++i) dst_bf16[i] = __float2bfloat16_rn(tmp[i]);
}

std::string find_key(const Safetensors& st, const std::string& primary, const std::string& alt) {
  if (st.has(primary)) return primary;
  if (!alt.empty() && st.has(alt)) return alt;
  throw std::runtime_error("ltx23 gemma3: missing required tensor '" + primary + "'");
}

struct ConnectorLayerHost {
  std::vector<__nv_bfloat16> q_w, q_b;
  std::vector<__nv_bfloat16> k_w, k_b;
  std::vector<__nv_bfloat16> v_w, v_b;
  std::vector<__nv_bfloat16> o_w, o_b;
  std::vector<__nv_bfloat16> q_norm;
  std::vector<__nv_bfloat16> k_norm;
  std::vector<__nv_bfloat16> gate_w, gate_b;
  std::vector<__nv_bfloat16> ff0_w, ff0_b;
  std::vector<__nv_bfloat16> ff2_w, ff2_b;
};

struct ConnectorHost {
  std::vector<__nv_bfloat16> registers;
  std::vector<ConnectorLayerHost> blocks;
};

std::vector<__nv_bfloat16> read_tensor_bf16_checked(const Safetensors& st, const std::string& key, int exp_r,
                                                    int exp_c) {
  const auto& tv = st.at(key);
  int r = 0, c = 1;
  if (tv.shape.size() == 2) {
    r = static_cast<int>(tv.shape[0]);
    c = static_cast<int>(tv.shape[1]);
  } else if (tv.shape.size() == 1) {
    r = static_cast<int>(tv.shape[0]);
  } else {
    throw std::runtime_error("ltx23 gemma3: unexpected rank for '" + key + "'");
  }
  if (r != exp_r || c != exp_c) {
    throw std::runtime_error("ltx23 gemma3: shape mismatch for '" + key + "'");
  }
  return read_tensor_bf16(st, key);
}

ConnectorHost load_connector_host(const Safetensors& st, const std::string& base_prefix, int num_layers,
                                  int dim, int heads, int num_registers, bool gated) {
  ConnectorHost out;
  const std::string pfx = st.has(base_prefix + ".learnable_registers")
                              ? base_prefix
                              : ("model.diffusion_model." + base_prefix);
  out.registers = read_tensor_bf16_checked(st, pfx + ".learnable_registers", num_registers, dim);
  out.blocks.resize(static_cast<std::size_t>(num_layers));
  for (int i = 0; i < num_layers; ++i) {
    const std::string b = pfx + ".transformer_1d_blocks." + std::to_string(i);
    auto& bl = out.blocks[static_cast<std::size_t>(i)];
    bl.q_w = read_tensor_bf16_checked(st, b + ".attn1.to_q.weight", dim, dim);
    bl.q_b = read_tensor_bf16_checked(st, b + ".attn1.to_q.bias", dim, 1);
    bl.k_w = read_tensor_bf16_checked(st, b + ".attn1.to_k.weight", dim, dim);
    bl.k_b = read_tensor_bf16_checked(st, b + ".attn1.to_k.bias", dim, 1);
    bl.v_w = read_tensor_bf16_checked(st, b + ".attn1.to_v.weight", dim, dim);
    bl.v_b = read_tensor_bf16_checked(st, b + ".attn1.to_v.bias", dim, 1);
    bl.o_w = read_tensor_bf16_checked(st, b + ".attn1.to_out.0.weight", dim, dim);
    bl.o_b = read_tensor_bf16_checked(st, b + ".attn1.to_out.0.bias", dim, 1);
    bl.q_norm = read_tensor_bf16_checked(st, b + ".attn1.q_norm.weight", dim, 1);
    bl.k_norm = read_tensor_bf16_checked(st, b + ".attn1.k_norm.weight", dim, 1);
    if (gated) {
      bl.gate_w = read_tensor_bf16_checked(st, b + ".attn1.to_gate_logits.weight", heads, dim);
      bl.gate_b = read_tensor_bf16_checked(st, b + ".attn1.to_gate_logits.bias", heads, 1);
    }
    bl.ff0_w = read_tensor_bf16_checked(st, b + ".ff.net.0.proj.weight", dim * 4, dim);
    bl.ff0_b = read_tensor_bf16_checked(st, b + ".ff.net.0.proj.bias", dim * 4, 1);
    bl.ff2_w = read_tensor_bf16_checked(st, b + ".ff.net.2.weight", dim, dim * 4);
    bl.ff2_b = read_tensor_bf16_checked(st, b + ".ff.net.2.bias", dim, 1);
  }
  return out;
}

std::vector<__nv_bfloat16> run_connector_gpu(const ConnectorHost& host, const __nv_bfloat16* d_valid_proj,
                                             int valid_len, int padded_len, int dim, int heads, int head_dim,
                                             const ConnectorConfig& cfg, void* blas_ws, std::size_t blas_ws_bytes,
                                             cudaStream_t stream) {
  const int mlp_dim = dim * 4;
  std::size_t max_block_bytes = 0;
  for (const auto& bl : host.blocks) {
    const std::size_t elems = bl.q_w.size() + bl.q_b.size() + bl.k_w.size() + bl.k_b.size() + bl.v_w.size() +
                              bl.v_b.size() + bl.o_w.size() + bl.o_b.size() + bl.q_norm.size() + bl.k_norm.size() +
                              bl.gate_w.size() + bl.gate_b.size() + bl.ff0_w.size() + bl.ff0_b.size() + bl.ff2_w.size() +
                              bl.ff2_b.size();
    max_block_bytes = std::max(max_block_bytes, elems * sizeof(__nv_bfloat16) + 4096u);
  }

  const std::size_t attn_ws_bytes = ops::attention_scratch_bytes(padded_len, padded_len, heads, head_dim);
  const std::size_t rope_elems = std::size_t(padded_len) * (dim / 2);
  const std::size_t act_bytes =
      round_up(std::size_t(host.registers.size()) * 2 + 256, std::size_t(256)) +
      round_up(std::size_t(padded_len) * dim * 2 * 6 + 1024, std::size_t(256)) +
      round_up(std::size_t(padded_len) * mlp_dim * 2 + 256, std::size_t(256)) +
      round_up(std::size_t(padded_len) * heads * 2 + 256, std::size_t(256)) +
      round_up(rope_elems * 2 * 2 + 256, std::size_t(256)) + round_up(attn_ws_bytes + 256, std::size_t(256));

  Arena arena;
  arena.resize(round_up(act_bytes + max_block_bytes + 4096u, std::size_t(256)));
  std::byte* ptr = arena.at(0);
  auto take = [&](std::size_t bytes) -> void* {
    void* p = ptr;
    ptr += round_up(bytes, std::size_t(256));
    return p;
  };

  auto* d_regs = static_cast<__nv_bfloat16*>(take(host.registers.size() * 2));
  auto* d_x = static_cast<__nv_bfloat16*>(take(std::size_t(padded_len) * dim * 2));
  auto* d_h = static_cast<__nv_bfloat16*>(take(std::size_t(padded_len) * dim * 2));
  auto* d_q = static_cast<__nv_bfloat16*>(take(std::size_t(padded_len) * dim * 2));
  auto* d_k = static_cast<__nv_bfloat16*>(take(std::size_t(padded_len) * dim * 2));
  auto* d_v = static_cast<__nv_bfloat16*>(take(std::size_t(padded_len) * dim * 2));
  auto* d_attn = static_cast<__nv_bfloat16*>(take(std::size_t(padded_len) * dim * 2));
  auto* d_gate_logits = static_cast<__nv_bfloat16*>(take(std::size_t(padded_len) * heads * 2));
  auto* d_mlp = static_cast<__nv_bfloat16*>(take(std::size_t(padded_len) * mlp_dim * 2));
  auto* d_cos = static_cast<__nv_bfloat16*>(take(rope_elems * 2));
  auto* d_sin = static_cast<__nv_bfloat16*>(take(rope_elems * 2));
  void* attn_ws = take(attn_ws_bytes);
  std::byte* blk_mem = ptr;

  CUDA_CHECK(cudaMemcpyAsync(d_regs, host.registers.data(), host.registers.size() * 2, cudaMemcpyHostToDevice, stream));
  ops::tile_registers_bf16(d_valid_proj, valid_len, d_regs, cfg.num_registers, padded_len, dim, d_x, stream);

  std::vector<double> pos_idx(static_cast<std::size_t>(padded_len));
  for (int i = 0; i < padded_len; ++i) pos_idx[static_cast<std::size_t>(i)] = static_cast<double>(i);
  const double max_p = static_cast<double>(cfg.max_pos);
  const ops::RopeTables rope =
      ops::build_ltx_rope(1, padded_len, pos_idx.data(), nullptr, &max_p, dim, cfg.rope_theta, cfg.split_rope, false);
  CUDA_CHECK(cudaMemcpyAsync(d_cos, rope.cos_half.data(), rope.cos_half.size() * 2, cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_sin, rope.sin_half.data(), rope.sin_half.size() * 2, cudaMemcpyHostToDevice, stream));
  // Ensure host staging vectors remain alive until copy finishes before returning or reusing.
  gpu::sync_setup(stream);

  for (const auto& bl : host.blocks) {
    std::byte* cur = blk_mem;
    auto upload = [&](const std::vector<__nv_bfloat16>& vec) -> const __nv_bfloat16* {
      if (vec.empty()) return nullptr;
      auto* dst = reinterpret_cast<__nv_bfloat16*>(cur);
      CUDA_CHECK(cudaMemcpyAsync(dst, vec.data(), vec.size() * 2, cudaMemcpyHostToDevice, stream));
      cur += round_up(vec.size() * 2, std::size_t(256));
      return dst;
    };
    const auto* qw = upload(bl.q_w);
    const auto* qb = upload(bl.q_b);
    const auto* kw = upload(bl.k_w);
    const auto* kb = upload(bl.k_b);
    const auto* vw = upload(bl.v_w);
    const auto* vb = upload(bl.v_b);
    const auto* ow = upload(bl.o_w);
    const auto* ob = upload(bl.o_b);
    const auto* qn = upload(bl.q_norm);
    const auto* kn = upload(bl.k_norm);
    const auto* gw = upload(bl.gate_w);
    const auto* gb = upload(bl.gate_b);
    const auto* fw0 = upload(bl.ff0_w);
    const auto* fb0 = upload(bl.ff0_b);
    const auto* fw2 = upload(bl.ff2_w);
    const auto* fb2 = upload(bl.ff2_b);

    auto make_w = [&](const __nv_bfloat16* w, const __nv_bfloat16* b, int rows, int cols) {
      return ops::LinearWeight{w, b, ops::WeightFormat::bf16, 1.0f, rows, cols};
    };

    ops::rms_norm_bf16(d_x, padded_len, dim, 1e-6f, nullptr, false, d_h, stream);
    ops::run_linear(d_h, padded_len, make_w(qw, qb, dim, dim), d_q, nullptr, {}, nullptr, blas_ws, blas_ws_bytes,
                    stream);
    ops::run_linear(d_h, padded_len, make_w(kw, kb, dim, dim), d_k, nullptr, {}, nullptr, blas_ws, blas_ws_bytes,
                    stream);
    ops::run_linear(d_h, padded_len, make_w(vw, vb, dim, dim), d_v, nullptr, {}, nullptr, blas_ws, blas_ws_bytes,
                    stream);
    ops::rms_norm_bf16(d_q, padded_len, dim, 1e-6f, qn, false, d_q, stream);
    ops::rms_norm_bf16(d_k, padded_len, dim, 1e-6f, kn, false, d_k, stream);
    ops::apply_rope_bf16(d_q, d_cos, d_sin, padded_len, heads, head_dim, true, cfg.split_rope, stream);
    ops::apply_rope_bf16(d_k, d_cos, d_sin, padded_len, heads, head_dim, true, cfg.split_rope, stream);

    ops::AttentionArgs aa;
    aa.q = d_q;
    aa.k = d_k;
    aa.v = d_v;
    aa.out = d_attn;
    aa.q_rows = padded_len;
    aa.kv_rows = padded_len;
    aa.q_heads = heads;
    aa.kv_heads = heads;
    aa.head_dim = head_dim;
    aa.scratch = attn_ws;
    aa.scratch_bytes = attn_ws_bytes;
    aa.blas_ws = blas_ws;
    aa.blas_ws_bytes = blas_ws_bytes;
    ops::run_attention_bf16(aa, stream);

    if (cfg.gated_attention && gw != nullptr) {
      ops::run_linear(d_h, padded_len, make_w(gw, gb, heads, dim), d_gate_logits, nullptr, {}, nullptr, blas_ws,
                      blas_ws_bytes, stream);
      ops::apply_head_gates_bf16(d_attn, d_gate_logits, padded_len, heads, head_dim, stream);
    }
    ops::run_linear(d_attn, padded_len, make_w(ow, ob, dim, dim), d_h, nullptr, {}, nullptr, blas_ws, blas_ws_bytes,
                    stream);
    ops::residual_add_bf16(d_x, d_h, std::size_t(padded_len) * dim, stream);

    ops::rms_norm_bf16(d_x, padded_len, dim, 1e-6f, nullptr, false, d_h, stream);
    ops::run_linear(d_h, padded_len, make_w(fw0, fb0, mlp_dim, dim), d_mlp, nullptr, {}, nullptr, blas_ws,
                    blas_ws_bytes, stream);
    ops::gelu_tanh_inplace_bf16(d_mlp, std::size_t(padded_len) * mlp_dim, stream);
    ops::run_linear(d_mlp, padded_len, make_w(fw2, fb2, dim, mlp_dim), d_h, nullptr, {}, nullptr, blas_ws,
                    blas_ws_bytes, stream);
    ops::residual_add_bf16(d_x, d_h, std::size_t(padded_len) * dim, stream);
  }

  if (cfg.norm_output) {
    ops::rms_norm_bf16(d_x, padded_len, dim, 1e-6f, nullptr, false, d_x, stream);
  }
  std::vector<__nv_bfloat16> host_out(std::size_t(padded_len) * dim);
  CUDA_CHECK(cudaMemcpyAsync(host_out.data(), d_x, host_out.size() * 2, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return host_out;
}

}  // namespace

struct Gemma3TextEncoder::Impl {
  std::unique_ptr<Safetensors> gemma_st;
  std::unique_ptr<Safetensors> aux_st;
  Gemma3Tokenizer tokenizer;
  std::unique_ptr<Pinned> gemma_pinned;
  std::vector<LayerSlotSpec> layers;
  Pieces ring_pieces;
  std::vector<__nv_bfloat16> final_norm;
  std::vector<__nv_bfloat16> proj_v_bias, proj_a_bias;
  ConnectorHost video_conn;
  ConnectorHost audio_conn;
  std::size_t vram_budget = 0;

  void build_layer_cache(const Gemma3Config& cfg) {
    layers.resize(static_cast<std::size_t>(cfg.num_layers));
    const int qdim = cfg.num_heads * cfg.head_dim;
    const int kvdim = cfg.num_kv_heads * cfg.head_dim;
    std::size_t slot_bytes = 0;
    for (int l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l);
      auto& sp = layers[static_cast<std::size_t>(l)];
      std::size_t off = 0;
      auto plan = [&](LayerSlotSpec::TensorLoc& dst, const std::string& w_sub, const std::string& s_sub, int r, int c) {
        dst = inspect_gemma_weight(*gemma_st, p + "." + w_sub, p + "." + s_sub, r, c);
        off = round_up(off, std::size_t(256));
        dst.offset = off;
        off += dst.bytes;
      };
      plan(sp.in_norm, "input_layernorm.weight", "", cfg.hidden_size, 1);
      plan(sp.post_attn_norm, "post_attention_layernorm.weight", "", cfg.hidden_size, 1);
      plan(sp.pre_ff_norm, "pre_feedforward_layernorm.weight", "", cfg.hidden_size, 1);
      plan(sp.post_ff_norm, "post_feedforward_layernorm.weight", "", cfg.hidden_size, 1);
      plan(sp.q_norm, "self_attn.q_norm.weight", "", cfg.head_dim, 1);
      plan(sp.k_norm, "self_attn.k_norm.weight", "", cfg.head_dim, 1);
      plan(sp.q_proj, "self_attn.q_proj.weight", "self_attn.q_proj.weight_scale", qdim, cfg.hidden_size);
      plan(sp.k_proj, "self_attn.k_proj.weight", "self_attn.k_proj.weight_scale", kvdim, cfg.hidden_size);
      plan(sp.v_proj, "self_attn.v_proj.weight", "self_attn.v_proj.weight_scale", kvdim, cfg.hidden_size);
      plan(sp.o_proj, "self_attn.o_proj.weight", "self_attn.o_proj.weight_scale", cfg.hidden_size, qdim);
      plan(sp.gate_proj, "mlp.gate_proj.weight", "mlp.gate_proj.weight_scale", cfg.intermediate_size, cfg.hidden_size);
      plan(sp.up_proj, "mlp.up_proj.weight", "mlp.up_proj.weight_scale", cfg.intermediate_size, cfg.hidden_size);
      plan(sp.down_proj, "mlp.down_proj.weight", "mlp.down_proj.weight_scale", cfg.hidden_size, cfg.intermediate_size);
      slot_bytes = std::max(slot_bytes, round_up(off, std::size_t(256)));
    }

    const std::size_t total_pinned = slot_bytes * static_cast<std::size_t>(cfg.num_layers);
    const std::size_t avail = os::host_mem_available_bytes();
    if (avail > 0 && avail < total_pinned + (std::size_t(1) << 30)) {
      throw std::runtime_error("ltx23 gemma3: insufficient host RAM for Gemma-3 12B pinned weights (need " +
                               std::to_string(total_pinned >> 20) + " MiB, avail " + std::to_string(avail >> 20) +
                               " MiB)");
    }
    gemma_pinned = try_pin(total_pinned);
    ring_pieces.slot_bytes = slot_bytes;
    ring_pieces.copies.clear();
    ring_pieces.copies.resize(static_cast<std::size_t>(cfg.num_layers));

    for (int l = 0; l < cfg.num_layers; ++l) {
      const std::string p = "model.layers." + std::to_string(l);
      const auto& sp = layers[static_cast<std::size_t>(l)];
      std::byte* blk_host = gemma_pinned->data() + std::size_t(l) * slot_bytes;
      auto stage = [&](const std::string& w_sub, const LayerSlotSpec::TensorLoc& loc) {
        copy_gemma_tensor_to_host(*gemma_st, p + "." + w_sub, loc, blk_host + loc.offset);
      };
      stage("input_layernorm.weight", sp.in_norm);
      stage("post_attention_layernorm.weight", sp.post_attn_norm);
      stage("pre_feedforward_layernorm.weight", sp.pre_ff_norm);
      stage("post_feedforward_layernorm.weight", sp.post_ff_norm);
      stage("self_attn.q_norm.weight", sp.q_norm);
      stage("self_attn.k_norm.weight", sp.k_norm);
      stage("self_attn.q_proj.weight", sp.q_proj);
      stage("self_attn.k_proj.weight", sp.k_proj);
      stage("self_attn.v_proj.weight", sp.v_proj);
      stage("self_attn.o_proj.weight", sp.o_proj);
      stage("mlp.gate_proj.weight", sp.gate_proj);
      stage("mlp.up_proj.weight", sp.up_proj);
      stage("mlp.down_proj.weight", sp.down_proj);
      ring_pieces.copies[static_cast<std::size_t>(l)].push_back(Copy{blk_host, 0, slot_bytes});
    }
  }

  void run_transformer_and_project(const std::vector<std::int32_t>& ids, const std::vector<std::int32_t>& mask,
                                   int valid_len, const Ltx23ModelConfig& cfg, Arena& out_proj_arena,
                                   __nv_bfloat16** d_proj_v_out, __nv_bfloat16** d_proj_a_out, void* blas_ws,
                                   std::size_t blas_ws_bytes, cudaStream_t stream) {
    const int seq = static_cast<int>(ids.size());
    const int hdim = cfg.gemma.hidden_size;
    const int idim = cfg.gemma.intermediate_size;
    const int qdim = cfg.gemma.num_heads * cfg.gemma.head_dim;
    const int kvdim = cfg.gemma.num_kv_heads * cfg.gemma.head_dim;
    const int n_layers_in = cfg.gemma.num_layers + 1;

    // 1. Gather & scale embedding vectors on host from mmap'd embed_tokens.weight.
    const std::string emb_key = find_key(*gemma_st, "model.embed_tokens.weight", "embed_tokens.weight");
    const auto& emb_tv = gemma_st->at(emb_key);
    const float emb_scale = std::sqrt(static_cast<float>(hdim));
    std::vector<__nv_bfloat16> host_x(std::size_t(seq) * hdim);
    if (emb_tv.dtype != Dtype::bf16 || emb_tv.shape.size() != 2 || emb_tv.shape[0] <= 0 || emb_tv.shape[1] != hdim) {
      throw std::runtime_error("ltx23 gemma3: expected 2D BF16 embed_tokens.weight [vocab, hidden_size]");
    }
    const int max_vocab_idx = static_cast<int>(emb_tv.shape[0]) - 1;
    const auto* emb_bf16 = reinterpret_cast<const __nv_bfloat16*>(emb_tv.data);
    for (int t = 0; t < seq; ++t) {
      const std::int32_t tok_id = std::clamp(ids[static_cast<std::size_t>(t)], 0, max_vocab_idx);
      const __nv_bfloat16* row = emb_bf16 + std::size_t(tok_id) * hdim;
      __nv_bfloat16* dst = host_x.data() + std::size_t(t) * hdim;
      for (int d = 0; d < hdim; ++d) {
        dst[d] = __float2bfloat16_rn(__bfloat162float(row[d]) * emb_scale);
      }
    }

    // 2. Allocate bounded scratch Arena for Gemma-3 streaming pass.
    const std::size_t attn_ws_bytes =
        ops::attention_scratch_bytes(seq, seq, cfg.gemma.num_heads, cfg.gemma.head_dim);
    const std::size_t rope_elems = std::size_t(seq) * (cfg.gemma.head_dim / 2);
    const std::size_t w_scratch_bytes = std::size_t(idim) * hdim * sizeof(__nv_bfloat16);
    const std::size_t layers_49_bytes = std::size_t(n_layers_in) * seq * hdim * sizeof(__nv_bfloat16);

    Arena arena;
    const std::size_t total_gemma_bytes =
        round_up(ring_pieces.slot_bytes * 2u, std::size_t(256)) + round_up(w_scratch_bytes, std::size_t(256)) +
        round_up(layers_49_bytes, std::size_t(256)) +
        round_up(std::size_t(seq) * hdim * 2u * 4u, std::size_t(256)) +
        round_up(std::size_t(seq) * qdim * 2u * 2u, std::size_t(256)) +
        round_up(std::size_t(seq) * kvdim * 2u * 2u, std::size_t(256)) +
        round_up(std::size_t(seq) * idim * 2u * 2u, std::size_t(256)) + round_up(attn_ws_bytes, std::size_t(256)) +
        round_up(rope_elems * 2u * 4u, std::size_t(256)) + round_up(std::size_t(seq) * 4u, std::size_t(256)) +
        round_up(std::size_t(hdim) * 2u, std::size_t(256)) + 8192u;
    arena.resize(total_gemma_bytes);

    std::byte* ptr = arena.at(0);
    auto take = [&](std::size_t bytes) -> void* {
      void* p = ptr;
      ptr += round_up(bytes, std::size_t(256));
      return p;
    };

    auto* ring_dev = static_cast<std::byte*>(take(ring_pieces.slot_bytes * 2u));
    auto* w_scratch = static_cast<__nv_bfloat16*>(take(w_scratch_bytes));
    auto* d_layers49 = static_cast<__nv_bfloat16*>(take(layers_49_bytes));
    auto* d_x = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * hdim * 2u));
    auto* d_h = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * hdim * 2u));
    auto* d_o = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * hdim * 2u));
    auto* d_q = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * qdim * 2u));
    auto* d_k = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * kvdim * 2u));
    auto* d_v = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * kvdim * 2u));
    auto* d_attn = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * qdim * 2u));
    auto* d_gate = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * idim * 2u));
    auto* d_up = static_cast<__nv_bfloat16*>(take(std::size_t(seq) * idim * 2u));
    void* attn_ws = take(attn_ws_bytes);
    auto* d_cos_gl = static_cast<__nv_bfloat16*>(take(rope_elems * 2u));
    auto* d_sin_gl = static_cast<__nv_bfloat16*>(take(rope_elems * 2u));
    auto* d_cos_lo = static_cast<__nv_bfloat16*>(take(rope_elems * 2u));
    auto* d_sin_lo = static_cast<__nv_bfloat16*>(take(rope_elems * 2u));
    auto* d_mask = static_cast<std::int32_t*>(take(std::size_t(seq) * 4u));
    auto* d_final_norm = static_cast<__nv_bfloat16*>(take(std::size_t(hdim) * 2u));

    const ops::RopeTables rope_gl =
        ops::build_llama_rope_1d(seq, cfg.gemma.head_dim, cfg.gemma.rope_theta_global, cfg.gemma.rope_scale_global);
    const ops::RopeTables rope_lo =
        ops::build_llama_rope_1d(seq, cfg.gemma.head_dim, cfg.gemma.rope_theta_local, cfg.gemma.rope_scale_local);
    CUDA_CHECK(cudaMemcpyAsync(d_x, host_x.data(), host_x.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_mask, mask.data(), mask.size() * 4u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_final_norm, final_norm.data(), final_norm.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cos_gl, rope_gl.cos_half.data(), rope_gl.cos_half.size() * 2u, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sin_gl, rope_gl.sin_half.data(), rope_gl.sin_half.size() * 2u, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_cos_lo, rope_lo.cos_half.data(), rope_lo.cos_half.size() * 2u, cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sin_lo, rope_lo.sin_half.data(), rope_lo.sin_half.size() * 2u, cudaMemcpyHostToDevice,
                               stream));

    {
      Ring ring(ring_pieces, 2, ring_dev, stream);
      ring.prefetch();

      for (int l = 0; l < cfg.gemma.num_layers; ++l) {
        const auto& sp = layers[static_cast<std::size_t>(l)];
        const std::size_t layer_elems = std::size_t(seq) * hdim;
        CUDA_CHECK(cudaMemcpyAsync(d_layers49 + std::size_t(l) * layer_elems, d_x, layer_elems * 2u,
                                   cudaMemcpyDeviceToDevice, stream));

        const std::byte* slot = ring.acquire(l);
        auto w_at = [&](const LayerSlotSpec::TensorLoc& loc) -> ops::LinearWeight {
          return ops::LinearWeight{slot + loc.offset, nullptr, loc.format, loc.weight_scale, loc.rows, loc.cols};
        };
        auto norm_at = [&](const LayerSlotSpec::TensorLoc& loc) -> const __nv_bfloat16* {
          return reinterpret_cast<const __nv_bfloat16*>(slot + loc.offset);
        };

        ops::rms_norm_bf16(d_x, seq, hdim, cfg.gemma.rms_norm_eps, norm_at(sp.in_norm), cfg.gemma.rms_norm_add, d_h,
                           stream);
        ops::run_linear(d_h, seq, w_at(sp.q_proj), d_q, w_scratch, {}, nullptr, blas_ws, blas_ws_bytes, stream);
        ops::run_linear(d_h, seq, w_at(sp.k_proj), d_k, w_scratch, {}, nullptr, blas_ws, blas_ws_bytes, stream);
        ops::run_linear(d_h, seq, w_at(sp.v_proj), d_v, w_scratch, {}, nullptr, blas_ws, blas_ws_bytes, stream);

        ops::rms_norm_bf16(d_q, seq * cfg.gemma.num_heads, cfg.gemma.head_dim, cfg.gemma.rms_norm_eps,
                           norm_at(sp.q_norm), cfg.gemma.rms_norm_add, d_q, stream);
        ops::rms_norm_bf16(d_k, seq * cfg.gemma.num_kv_heads, cfg.gemma.head_dim, cfg.gemma.rms_norm_eps,
                           norm_at(sp.k_norm), cfg.gemma.rms_norm_add, d_k, stream);

        const bool is_global = (l % cfg.gemma.global_attn_period) == (cfg.gemma.global_attn_period - 1);
        const __nv_bfloat16* c_tbl = is_global ? d_cos_gl : d_cos_lo;
        const __nv_bfloat16* s_tbl = is_global ? d_sin_gl : d_sin_lo;
        ops::apply_rope_bf16(d_q, c_tbl, s_tbl, seq, cfg.gemma.num_heads, cfg.gemma.head_dim, false, true, stream);
        ops::apply_rope_bf16(d_k, c_tbl, s_tbl, seq, cfg.gemma.num_kv_heads, cfg.gemma.head_dim, false, true, stream);

        ops::AttentionArgs aa;
        aa.q = d_q;
        aa.k = d_k;
        aa.v = d_v;
        aa.out = d_attn;
        aa.q_rows = seq;
        aa.kv_rows = seq;
        aa.q_heads = cfg.gemma.num_heads;
        aa.kv_heads = cfg.gemma.num_kv_heads;
        aa.head_dim = cfg.gemma.head_dim;
        aa.causal = true;
        aa.sliding_window = is_global ? 0 : cfg.gemma.sliding_window;
        aa.key_mask = d_mask;
        aa.scratch = attn_ws;
        aa.scratch_bytes = attn_ws_bytes;
        aa.blas_ws = blas_ws;
        aa.blas_ws_bytes = blas_ws_bytes;
        ops::run_attention_bf16(aa, stream);

        ops::run_linear(d_attn, seq, w_at(sp.o_proj), d_o, w_scratch, {}, nullptr, blas_ws, blas_ws_bytes, stream);
        ops::rms_norm_bf16(d_o, seq, hdim, cfg.gemma.rms_norm_eps, norm_at(sp.post_attn_norm), cfg.gemma.rms_norm_add,
                           d_o, stream);
        ops::residual_add_bf16(d_x, d_o, layer_elems, stream);

        ops::rms_norm_bf16(d_x, seq, hdim, cfg.gemma.rms_norm_eps, norm_at(sp.pre_ff_norm), cfg.gemma.rms_norm_add,
                           d_h, stream);
        ops::run_linear(d_h, seq, w_at(sp.gate_proj), d_gate, w_scratch, {}, nullptr, blas_ws, blas_ws_bytes, stream);
        ops::run_linear(d_h, seq, w_at(sp.up_proj), d_up, w_scratch, {}, nullptr, blas_ws, blas_ws_bytes, stream);
        ops::geglu_tanh_mul_bf16(d_gate, d_up, d_gate, std::size_t(seq) * idim, stream);
        ops::run_linear(d_gate, seq, w_at(sp.down_proj), d_o, w_scratch, {}, nullptr, blas_ws, blas_ws_bytes, stream);
        ops::rms_norm_bf16(d_o, seq, hdim, cfg.gemma.rms_norm_eps, norm_at(sp.post_ff_norm), cfg.gemma.rms_norm_add,
                           d_o, stream);
        ops::residual_add_bf16(d_x, d_o, layer_elems, stream);

        ring.release(l);
      }
    }

    // Store layer 48 = final_norm(last_hidden)
    ops::rms_norm_bf16(d_x, seq, hdim, cfg.gemma.rms_norm_eps, d_final_norm, cfg.gemma.rms_norm_add,
                       d_layers49 + std::size_t(cfg.gemma.num_layers) * seq * hdim, stream);

    // Move packed valid tokens + DualLinearProjection matrices into out_proj_arena after freeing ring/layer scratch.
    const int flat_dim = n_layers_in * hdim;  // 188160
    const int vdim = cfg.connector.video_dim;
    const int adim = cfg.connector.audio_dim;
    const auto& pv_tv = aux_st->at("text_embedding_projection.video_aggregate_embed.weight");
    const auto& pa_tv = aux_st->at("text_embedding_projection.audio_aggregate_embed.weight");
    if (pv_tv.dtype != Dtype::bf16 || pv_tv.shape.size() != 2 || pv_tv.shape[0] != vdim ||
        pv_tv.shape[1] != flat_dim || pa_tv.dtype != Dtype::bf16 || pa_tv.shape.size() != 2 ||
        pa_tv.shape[0] != adim || pa_tv.shape[1] != flat_dim) {
      throw std::runtime_error("ltx23 gemma3: DualLinearProjection weight shape/dtype mismatch");
    }

    const std::size_t packed_bytes = std::size_t(valid_len) * flat_dim * 2u;
    const std::size_t pv_out_bytes = std::size_t(valid_len) * vdim * 2u;
    const std::size_t pa_out_bytes = std::size_t(valid_len) * adim * 2u;
    const std::size_t w_proj_bytes = std::max(pv_tv.bytes, pa_tv.bytes);

    out_proj_arena.resize(round_up(packed_bytes, std::size_t(256)) + round_up(pv_out_bytes, std::size_t(256)) +
                          round_up(pa_out_bytes, std::size_t(256)) + round_up(std::size_t(vdim) * 2u, std::size_t(256)) +
                          round_up(std::size_t(adim) * 2u, std::size_t(256)) + round_up(w_proj_bytes, std::size_t(256)) +
                          4096u);
    std::byte* op = out_proj_arena.at(0);
    auto take_o = [&](std::size_t bytes) -> void* {
      void* p = op;
      op += round_up(bytes, std::size_t(256));
      return p;
    };
    auto* d_packed = static_cast<__nv_bfloat16*>(take_o(packed_bytes));
    auto* d_pv_out = static_cast<__nv_bfloat16*>(take_o(pv_out_bytes));
    auto* d_pa_out = static_cast<__nv_bfloat16*>(take_o(pa_out_bytes));
    auto* d_pv_bias = static_cast<__nv_bfloat16*>(take_o(std::size_t(vdim) * 2u));
    auto* d_pa_bias = static_cast<__nv_bfloat16*>(take_o(std::size_t(adim) * 2u));
    auto* d_w_proj = static_cast<__nv_bfloat16*>(take_o(w_proj_bytes));

    const float v_proj_scale = std::sqrt(static_cast<float>(vdim) / static_cast<float>(hdim));
    const float a_rel_scale = std::sqrt(static_cast<float>(adim) / static_cast<float>(vdim));
    ops::pack_per_token_rms_bf16(d_layers49, n_layers_in, seq, valid_len, hdim, 1e-6f, v_proj_scale, true, d_packed,
                                 stream);
    gpu::sync_setup(stream);
    arena.release();  // Free ~1.2 GB Gemma-3 scratch before uploading 1.43 GB projection weights.

    CUDA_CHECK(cudaMemcpyAsync(d_pv_bias, proj_v_bias.data(), proj_v_bias.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pa_bias, proj_a_bias.data(), proj_a_bias.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_w_proj, pv_tv.data, pv_tv.bytes, cudaMemcpyHostToDevice, stream));
    ops::run_linear(d_packed, valid_len, ops::LinearWeight{d_w_proj, d_pv_bias, ops::WeightFormat::bf16, 1.0f, vdim, flat_dim},
                    d_pv_out, nullptr, {}, nullptr, blas_ws, blas_ws_bytes, stream);

    ops::scale_inplace_bf16(d_packed, a_rel_scale, std::size_t(valid_len) * flat_dim, stream);
    CUDA_CHECK(cudaMemcpyAsync(d_w_proj, pa_tv.data, pa_tv.bytes, cudaMemcpyHostToDevice, stream));
    ops::run_linear(d_packed, valid_len, ops::LinearWeight{d_w_proj, d_pa_bias, ops::WeightFormat::bf16, 1.0f, adim, flat_dim},
                    d_pa_out, nullptr, {}, nullptr, blas_ws, blas_ws_bytes, stream);

    *d_proj_v_out = d_pv_out;
    *d_proj_a_out = d_pa_out;
    gemma_st->advise_dontneed();
    aux_st->advise_dontneed();
  }
};

Gemma3TextEncoder::Gemma3TextEncoder() = default;
Gemma3TextEncoder::~Gemma3TextEncoder() = default;

void Gemma3TextEncoder::load(const std::filesystem::path& gemma_safetensors,
                             const std::filesystem::path& ltx23_aux_safetensors,
                             const std::filesystem::path& tokenizer_model_path, const Ltx23ModelConfig& cfg,
                             std::size_t vram_budget_bytes) {
  cfg_ = cfg;
  auto imp = std::make_unique<Impl>();
  imp->vram_budget = vram_budget_bytes;
  imp->gemma_st = std::make_unique<Safetensors>(gemma_safetensors);
  imp->aux_st = std::make_unique<Safetensors>(ltx23_aux_safetensors);

  if (imp->gemma_st->has("spiece_model")) {
    imp->tokenizer = Gemma3Tokenizer::from_safetensors(*imp->gemma_st, cfg_.gemma);
  } else if (!tokenizer_model_path.empty()) {
    imp->tokenizer = Gemma3Tokenizer::from_model_file(tokenizer_model_path, cfg_.gemma);
  } else {
    throw std::runtime_error("ltx23 gemma3: tokenizer.model missing and spiece_model not embedded");
  }

  const std::string emb_k = find_key(*imp->gemma_st, "model.embed_tokens.weight", "embed_tokens.weight");
  const auto& emb_init = imp->gemma_st->at(emb_k);
  if (emb_init.dtype != Dtype::bf16 || emb_init.shape.size() != 2 || emb_init.shape[0] <= 0 ||
      emb_init.shape[1] != cfg_.gemma.hidden_size) {
    throw std::runtime_error("ltx23 gemma3: invalid embed_tokens.weight shape/dtype");
  }
  imp->final_norm =
      read_tensor_bf16_checked(*imp->gemma_st, find_key(*imp->gemma_st, "model.norm.weight", "norm.weight"),
                               cfg_.gemma.hidden_size, 1);
  imp->proj_v_bias = read_tensor_bf16_checked(*imp->aux_st, "text_embedding_projection.video_aggregate_embed.bias",
                                              cfg_.connector.video_dim, 1);
  imp->proj_a_bias = read_tensor_bf16_checked(*imp->aux_st, "text_embedding_projection.audio_aggregate_embed.bias",
                                              cfg_.connector.audio_dim, 1);
  const int flat_dim = (cfg_.gemma.num_layers + 1) * cfg_.gemma.hidden_size;
  const auto& pv_chk = imp->aux_st->at("text_embedding_projection.video_aggregate_embed.weight");
  const auto& pa_chk = imp->aux_st->at("text_embedding_projection.audio_aggregate_embed.weight");
  if (pv_chk.dtype != Dtype::bf16 || pv_chk.shape.size() != 2 || pv_chk.shape[0] != cfg_.connector.video_dim ||
      pv_chk.shape[1] != flat_dim || pa_chk.dtype != Dtype::bf16 || pa_chk.shape.size() != 2 ||
      pa_chk.shape[0] != cfg_.connector.audio_dim || pa_chk.shape[1] != flat_dim) {
    throw std::runtime_error("ltx23 gemma3: projection weight shape/dtype mismatch at load");
  }
  imp->video_conn = load_connector_host(*imp->aux_st, "video_embeddings_connector", cfg_.connector.num_layers,
                                        cfg_.connector.video_dim, cfg_.connector.video_heads,
                                        cfg_.connector.num_registers, cfg_.connector.gated_attention);
  imp->audio_conn = load_connector_host(*imp->aux_st, "audio_embeddings_connector", cfg_.connector.num_layers,
                                        cfg_.connector.audio_dim, cfg_.connector.audio_heads,
                                        cfg_.connector.num_registers, cfg_.connector.gated_attention);
  imp->build_layer_cache(cfg_.gemma);
  imp->gemma_st->advise_dontneed();
  imp->aux_st->advise_dontneed();
  impl_ = std::move(imp);
}

bool Gemma3TextEncoder::is_loaded() const noexcept { return impl_ != nullptr; }

void Gemma3TextEncoder::release_device() noexcept {
  // All encoder device arenas are ephemeral per call; nothing persistent resides in VRAM.
}

void Gemma3TextEncoder::release_all() noexcept { impl_.reset(); }

const Gemma3Tokenizer& Gemma3TextEncoder::tokenizer() const {
  if (!impl_) throw std::runtime_error("ltx23 gemma3: encoder not loaded");
  return impl_->tokenizer;
}

EncodedPrompt Gemma3TextEncoder::encode(std::string_view prompt, bool apply_chat_template, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 gemma3: encoder not loaded");
  const TokenizedPrompt tok = impl_->tokenizer.encode_prompt(prompt, apply_chat_template, {}, cfg_.gemma.min_tokens);

  Arena blas_arena;
  constexpr std::size_t k_blas_ws = std::size_t(32) << 20;
  blas_arena.resize(k_blas_ws);

  Arena proj_arena;
  __nv_bfloat16* d_pv = nullptr;
  __nv_bfloat16* d_pa = nullptr;
  impl_->run_transformer_and_project(tok.ids, tok.attention_mask, tok.valid_tokens, cfg_, proj_arena, &d_pv, &d_pa,
                                     blas_arena.at(0), k_blas_ws, stream);

  const int reg_gran = std::max(1, cfg_.connector.num_registers);
  const int padded_len =
      std::max(cfg_.connector.min_seq, ((tok.valid_tokens + reg_gran - 1) / reg_gran) * reg_gran);

  EncodedPrompt out;
  out.seq_len = padded_len;
  out.video_dim = cfg_.connector.video_dim;
  out.audio_dim = cfg_.connector.audio_dim;
  out.valid_tokens = tok.valid_tokens;
  out.video_context_bf16 =
      run_connector_gpu(impl_->video_conn, d_pv, tok.valid_tokens, padded_len, cfg_.connector.video_dim,
                        cfg_.connector.video_heads, cfg_.connector.video_head_dim, cfg_.connector, blas_arena.at(0),
                        k_blas_ws, stream);
  out.audio_context_bf16 =
      run_connector_gpu(impl_->audio_conn, d_pa, tok.valid_tokens, padded_len, cfg_.connector.audio_dim,
                        cfg_.connector.audio_heads, cfg_.connector.audio_head_dim, cfg_.connector, blas_arena.at(0),
                        k_blas_ws, stream);
  return out;
}

void Gemma3TextEncoder::debug_forward_hidden_and_proj(const std::vector<std::int32_t>& token_ids,
                                                      const std::vector<std::int32_t>& attention_mask,
                                                      std::vector<float>& out_proj_video,
                                                      std::vector<float>& out_proj_audio, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 gemma3: encoder not loaded");
  int valid = 0;
  for (std::int32_t m : attention_mask) valid += (m != 0) ? 1 : 0;
  valid = std::max(valid, 1);

  Arena blas_arena;
  constexpr std::size_t k_blas_ws = std::size_t(32) << 20;
  blas_arena.resize(k_blas_ws);

  Arena proj_arena;
  __nv_bfloat16* d_pv = nullptr;
  __nv_bfloat16* d_pa = nullptr;
  impl_->run_transformer_and_project(token_ids, attention_mask, valid, cfg_, proj_arena, &d_pv, &d_pa,
                                     blas_arena.at(0), k_blas_ws, stream);

  const std::size_t v_n = std::size_t(valid) * cfg_.connector.video_dim;
  const std::size_t a_n = std::size_t(valid) * cfg_.connector.audio_dim;
  std::vector<__nv_bfloat16> hv(v_n), ha(a_n);
  CUDA_CHECK(cudaMemcpyAsync(hv.data(), d_pv, v_n * 2u, cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(ha.data(), d_pa, a_n * 2u, cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);

  out_proj_video.resize(v_n);
  out_proj_audio.resize(a_n);
  for (std::size_t i = 0; i < v_n; ++i) out_proj_video[i] = __bfloat162float(hv[i]);
  for (std::size_t i = 0; i < a_n; ++i) out_proj_audio[i] = __bfloat162float(ha[i]);
}

}  // namespace h3::ltx23
