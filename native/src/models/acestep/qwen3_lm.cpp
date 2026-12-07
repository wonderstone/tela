#include "models/acestep/qwen3_lm.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/acestep/ops.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::acestep {

namespace {

void gemm_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, __nv_bfloat16* y,
               int m, int n, int k, void* ws, std::size_t ws_bytes, cudaStream_t stream) {
  if (m == 1) {
    ops::bf16_gemv(w, x, nullptr, nullptr, y, n, k, stream);
    return;
  }
  linear::dense_gemm(linear::DenseGemm{
      .w = w,
      .x = x,
      .y = y,
      .bias = nullptr,
      .m = m,
      .n = n,
      .k = k,
      .ab_type = CUDA_R_16BF,
      .cd_type = CUDA_R_16BF,
      .compute = CUBLAS_COMPUTE_32F,
      .min_align = 16,
      .workspace = ws,
      .workspace_bytes = ws_bytes,
  }, stream);
}

std::size_t tv_elems(const TensorView& v) {
  std::size_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::size_t>(d);
  return n;
}

}  // namespace

Qwen3Model::~Qwen3Model() { release(); }

void Qwen3Model::release() {
  loaded_ = false;
  layers_.clear();
  k_caches_.clear();
  v_caches_.clear();
  slot_pos_.clear();
  prefill_arena_.release();
  decode_arena_.release();
  kv_arena_.release();
  weights_arena_.release();
  pf_cap_ = 0;
  embed_tokens_ = nullptr;
  lm_head_ = nullptr;
  final_norm_ = nullptr;
  rope_table_ = nullptr;
}

int Qwen3Model::slot_pos(int slot) const {
  if (slot < 0 || slot >= kv_slots_) throw std::out_of_range("qwen3_lm: invalid kv slot");
  return slot_pos_[slot];
}

void Qwen3Model::load(const std::filesystem::path& model_dir, int max_seq, int kv_slots,
                      bool allocate_kv_cache, cudaStream_t stream) {
  release();
  cfg_ = load_qwen3_config(model_dir / "config.json");
  max_seq_ = max_seq;
  kv_slots_ = allocate_kv_cache ? std::max(1, kv_slots) : 0;

  const std::filesystem::path index_json = model_dir / "model.safetensors.index.json";
  const std::filesystem::path single_sf = model_dir / "model.safetensors";
  const ShardedSafetensors sf(std::filesystem::exists(index_json) ? index_json : single_sf);

  const std::string pfx = sf.has("model.embed_tokens.weight") ? "model." : "";
  if (!sf.has(pfx + "embed_tokens.weight")) {
    throw std::runtime_error("qwen3_lm: missing embed_tokens.weight in " + model_dir.string());
  }

  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int L = cfg_.num_hidden_layers;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const bool has_separate_lm_head = sf.has("lm_head.weight") || (!cfg_.tie_word_embeddings && sf.has(pfx + "lm_head.weight"));
  const std::string lm_head_key = sf.has("lm_head.weight") ? "lm_head.weight" : (pfx + "lm_head.weight");

  auto measure_w = [&](Bump& b) {
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.vocab_size) * H);
    if (has_separate_lm_head) b.alloc<__nv_bfloat16>(std::size_t(cfg_.vocab_size) * H);
    b.alloc<__nv_bfloat16>(H);
    for (int l = 0; l < L; ++l) {
      b.alloc<__nv_bfloat16>(H);
      b.alloc<__nv_bfloat16>(std::size_t(qkv_dim) * H);
      b.alloc<__nv_bfloat16>(D);
      b.alloc<__nv_bfloat16>(D);
      b.alloc<__nv_bfloat16>(std::size_t(H) * q_dim);
      b.alloc<__nv_bfloat16>(H);
      b.alloc<__nv_bfloat16>(std::size_t(2 * I) * H);
      b.alloc<__nv_bfloat16>(std::size_t(H) * I);
    }
  };

  Bump wb_m = Bump::measure();
  measure_w(wb_m);
  weights_arena_.resize(wb_m.bytes());

  std::vector<__nv_bfloat16> host_buf(wb_m.bytes() / sizeof(__nv_bfloat16));
  std::byte* host_base = reinterpret_cast<std::byte*>(host_buf.data());
  Bump wb = Bump::over(weights_arena_.at(0), weights_arena_.capacity());

  auto upload_tensor = [&](const std::string& name, const __nv_bfloat16*& ptr) {
    const TensorView& tv = sf.at(name);
    const std::size_t elems = tv_elems(tv);
    __nv_bfloat16* dev_ptr = wb.alloc<__nv_bfloat16>(elems);
    const std::size_t off = static_cast<std::size_t>(reinterpret_cast<std::byte*>(dev_ptr) - weights_arena_.at(0));
    read_into(sf, name, reinterpret_cast<__nv_bfloat16*>(host_base + off), elems);
    ptr = dev_ptr;
  };

  auto upload_fused3 = [&](const std::string& n0, const std::string& n1, const std::string& n2, const __nv_bfloat16*& ptr) {
    const std::size_t e0 = tv_elems(sf.at(n0));
    const std::size_t e1 = tv_elems(sf.at(n1));
    const std::size_t e2 = tv_elems(sf.at(n2));
    __nv_bfloat16* dev_ptr = wb.alloc<__nv_bfloat16>(e0 + e1 + e2);
    const std::size_t off = static_cast<std::size_t>(reinterpret_cast<std::byte*>(dev_ptr) - weights_arena_.at(0));
    auto* dst = reinterpret_cast<__nv_bfloat16*>(host_base + off);
    read_into(sf, n0, dst, e0);
    read_into(sf, n1, dst + e0, e1);
    read_into(sf, n2, dst + e0 + e1, e2);
    ptr = dev_ptr;
  };

  auto upload_fused2 = [&](const std::string& n0, const std::string& n1, const __nv_bfloat16*& ptr) {
    const std::size_t e0 = tv_elems(sf.at(n0));
    const std::size_t e1 = tv_elems(sf.at(n1));
    __nv_bfloat16* dev_ptr = wb.alloc<__nv_bfloat16>(e0 + e1);
    const std::size_t off = static_cast<std::size_t>(reinterpret_cast<std::byte*>(dev_ptr) - weights_arena_.at(0));
    auto* dst = reinterpret_cast<__nv_bfloat16*>(host_base + off);
    read_into(sf, n0, dst, e0);
    read_into(sf, n1, dst + e0, e1);
    ptr = dev_ptr;
  };

  upload_tensor(pfx + "embed_tokens.weight", embed_tokens_);
  if (has_separate_lm_head) {
    upload_tensor(lm_head_key, lm_head_);
  } else {
    lm_head_ = embed_tokens_;
  }
  upload_tensor(pfx + "norm.weight", final_norm_);

  layers_.resize(L);
  for (int l = 0; l < L; ++l) {
    const std::string lp = pfx + "layers." + std::to_string(l) + ".";
    auto& lw = layers_[l];
    upload_tensor(lp + "input_layernorm.weight", lw.input_norm);
    upload_fused3(lp + "self_attn.q_proj.weight", lp + "self_attn.k_proj.weight", lp + "self_attn.v_proj.weight", lw.qkv);
    upload_tensor(lp + "self_attn.q_norm.weight", lw.q_norm);
    upload_tensor(lp + "self_attn.k_norm.weight", lw.k_norm);
    upload_tensor(lp + "self_attn.o_proj.weight", lw.o_proj);
    upload_tensor(lp + "post_attention_layernorm.weight", lw.post_norm);
    upload_fused2(lp + "mlp.gate_proj.weight", lp + "mlp.up_proj.weight", lw.gate_up);
    upload_tensor(lp + "mlp.down_proj.weight", lw.down_proj);
  }

  CUDA_CHECK(cudaMemcpyAsync(weights_arena_.at(0), host_buf.data(), wb.bytes(), cudaMemcpyHostToDevice, stream));

  // Decode scratch + RoPE table (used even in prefill)
  {
    auto lay = [&](Bump& b) {
      b.alloc<float2>(std::size_t(max_seq_) * (D / 2));
      if (allocate_kv_cache) {
        b.alloc<std::int32_t>(2);
        b.alloc<__nv_bfloat16>(std::size_t(2) * H);
        b.alloc<__nv_bfloat16>(std::size_t(2) * H);
        b.alloc<__nv_bfloat16>(std::size_t(2) * qkv_dim);
        b.alloc<__nv_bfloat16>(std::size_t(2) * q_dim);
        b.alloc<__nv_bfloat16>(std::size_t(2) * q_dim);
        b.alloc<__nv_bfloat16>(std::size_t(2) * H);
        b.alloc<__nv_bfloat16>(std::size_t(2) * 2 * I);
        b.alloc<__nv_bfloat16>(std::size_t(2) * I);
        b.alloc<float>(std::size_t(ops::k_gqa_splits) * Q * 2);
        b.alloc<float>(std::size_t(ops::k_gqa_splits) * Q * D);
        b.alloc<float>(cfg_.vocab_size);
        b.alloc<float>(cfg_.vocab_size);
        b.alloc<std::byte>(k_blas_ws_bytes);
      }
    };
    Bump dm = Bump::measure();
    lay(dm);
    decode_arena_.resize(dm.bytes());
    Bump dp = Bump::over(decode_arena_.at(0), decode_arena_.capacity());
    rope_table_ = dp.alloc<float2>(std::size_t(max_seq_) * (D / 2));
    if (allocate_kv_cache) {
      dec_ids_ = dp.alloc<std::int32_t>(2);
      dec_h_ = dp.alloc<__nv_bfloat16>(std::size_t(2) * H);
      dec_normed_ = dp.alloc<__nv_bfloat16>(std::size_t(2) * H);
      dec_qkv_ = dp.alloc<__nv_bfloat16>(std::size_t(2) * qkv_dim);
      dec_q_ = dp.alloc<__nv_bfloat16>(std::size_t(2) * q_dim);
      dec_attn_ = dp.alloc<__nv_bfloat16>(std::size_t(2) * q_dim);
      dec_proj_ = dp.alloc<__nv_bfloat16>(std::size_t(2) * H);
      dec_gate_up_ = dp.alloc<__nv_bfloat16>(std::size_t(2) * 2 * I);
      dec_mlp_ = dp.alloc<__nv_bfloat16>(std::size_t(2) * I);
      dec_partial_ml_ = dp.alloc<float>(std::size_t(ops::k_gqa_splits) * Q * 2);
      dec_partial_o_ = dp.alloc<float>(std::size_t(ops::k_gqa_splits) * Q * D);
      dec_logits0_ = dp.alloc<float>(cfg_.vocab_size);
      dec_logits1_ = dp.alloc<float>(cfg_.vocab_size);
      blas_ws_ = dp.alloc<std::byte>(k_blas_ws_bytes);
    }
    ops::bf16_build_rope_table(rope_table_, max_seq_, D / 2, cfg_.rope_theta, stream);
  }

  if (allocate_kv_cache) {
    slot_pos_.assign(kv_slots_, 0);
    const std::size_t per_layer_kv = std::size_t(KV) * max_seq_ * D;
    Bump km = Bump::measure();
    for (int s = 0; s < kv_slots_; ++s) {
      for (int l = 0; l < L; ++l) {
        km.alloc<__nv_bfloat16>(per_layer_kv);
        km.alloc<__nv_bfloat16>(per_layer_kv);
      }
    }
    kv_arena_.resize(km.bytes());
    Bump kp = Bump::over(kv_arena_.at(0), kv_arena_.capacity());
    k_caches_.assign(kv_slots_, std::vector<__nv_bfloat16*>(L, nullptr));
    v_caches_.assign(kv_slots_, std::vector<__nv_bfloat16*>(L, nullptr));
    for (int s = 0; s < kv_slots_; ++s) {
      for (int l = 0; l < L; ++l) {
        k_caches_[s][l] = kp.alloc<__nv_bfloat16>(per_layer_kv);
        v_caches_[s][l] = kp.alloc<__nv_bfloat16>(per_layer_kv);
      }
    }
  }

  gpu::sync_setup(stream);
  sf.advise_dontneed();
  loaded_ = true;
}

void Qwen3Model::ensure_prefill_scratch(int rows) {
  if (rows <= pf_cap_ && prefill_arena_.capacity() > 0) return;
  pf_cap_ = std::max(rows, 256);
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int qkv_dim = q_dim + 2 * kv_dim;

  auto lay = [&](Bump& b) {
    b.alloc<std::int32_t>(pf_cap_);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * qkv_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * q_dim);
    b.alloc<__nv_bfloat16>(std::size_t(kv_dim) * pf_cap_);
    b.alloc<__nv_bfloat16>(std::size_t(kv_dim) * pf_cap_);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * q_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * 2 * I);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * I);
    b.alloc<float>(std::size_t(pf_cap_) * H);
    b.alloc<std::byte>(k_blas_ws_bytes);
  };
  Bump bm = Bump::measure();
  lay(bm);
  prefill_arena_.resize(bm.bytes());

  Bump bp = Bump::over(prefill_arena_.at(0), prefill_arena_.capacity());
  pf_ids_ = bp.alloc<std::int32_t>(pf_cap_);
  pf_h_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
  pf_normed_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
  pf_qkv_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * qkv_dim);
  pf_q_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * q_dim);
  pf_k_ = bp.alloc<__nv_bfloat16>(std::size_t(kv_dim) * pf_cap_);
  pf_v_ = bp.alloc<__nv_bfloat16>(std::size_t(kv_dim) * pf_cap_);
  pf_attn_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * q_dim);
  pf_proj_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
  pf_gate_up_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * 2 * I);
  pf_mlp_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * I);
  pf_f32_ = bp.alloc<float>(std::size_t(pf_cap_) * H);
  pf_blas_ws_ = bp.alloc<std::byte>(k_blas_ws_bytes);
}

void Qwen3Model::run_transformer_prefill(std::span<const std::int32_t> token_ids, int pos_offset,
                                         std::vector<__nv_bfloat16*>* opt_k_caches,
                                         std::vector<__nv_bfloat16*>* opt_v_caches,
                                         __nv_bfloat16* d_last_hidden_out, __nv_bfloat16* d_final_row_out,
                                         cudaStream_t stream) {
  const int rows = static_cast<int>(token_ids.size());
  if (rows <= 0 || pos_offset + rows > max_seq_) {
    throw std::invalid_argument("qwen3_lm: invalid prefill sequence length");
  }
  ensure_prefill_scratch(rows);

  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int L = cfg_.num_hidden_layers;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const int cache_stride = (opt_k_caches != nullptr) ? max_seq_ : rows;

  CUDA_CHECK(cudaMemcpyAsync(pf_ids_, token_ids.data(), std::size_t(rows) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  ops::bf16_embed_lookup(embed_tokens_, pf_ids_, rows, H, pf_h_, stream);
  ops::bf16_rms_norm(pf_h_, layers_[0].input_norm, pf_normed_, rows, H, cfg_.rms_norm_eps, stream);

  for (int l = 0; l < L; ++l) {
    const auto& lw = layers_[l];
    __nv_bfloat16* k_dst = opt_k_caches ? (*opt_k_caches)[l] : pf_k_;
    __nv_bfloat16* v_dst = opt_v_caches ? (*opt_v_caches)[l] : pf_v_;

    gemm_bf16(lw.qkv, pf_normed_, pf_qkv_, rows, qkv_dim, H, pf_blas_ws_, k_blas_ws_bytes, stream);
    ops::qk_norm_rope_kv_write(pf_qkv_, lw.q_norm, lw.k_norm, rope_table_, pos_offset, rows,
                                Q, KV, D, cfg_.rms_norm_eps, pf_q_, k_dst, v_dst, cache_stride, stream);

    flash::attend(flash::Args{
                      .q = pf_q_,
                      .k = k_dst,
                      .v = v_dst,
                      .row_stride = q_dim,
                      .head_stride = D,
                      .rows = rows,
                      .q_heads = Q,
                      .kv_heads = KV,
                      .head_dim = D,
                      .kv_rows = pos_offset + rows,
                      .kv_row_stride = D,
                      .kv_head_stride = static_cast<long long>(cache_stride) * D,
                      .norm = flash::Norm::none,
                      .mask = flash::Mask::causal,
                      .out = pf_attn_,
                  },
                  stream);

    gemm_bf16(lw.o_proj, pf_attn_, pf_proj_, rows, H, q_dim, pf_blas_ws_, k_blas_ws_bytes, stream);
    ops::bf16_add_rms_norm(pf_h_, pf_proj_, lw.post_norm, pf_normed_, rows, H, cfg_.rms_norm_eps, stream);
    gemm_bf16(lw.gate_up, pf_normed_, pf_gate_up_, rows, 2 * I, H, pf_blas_ws_, k_blas_ws_bytes, stream);
    ops::bf16_swiglu(pf_gate_up_, pf_mlp_, rows, I, stream);
    gemm_bf16(lw.down_proj, pf_mlp_, pf_proj_, rows, H, I, pf_blas_ws_, k_blas_ws_bytes, stream);
    const __nv_bfloat16* next_nw = (l + 1 < L) ? layers_[l + 1].input_norm : final_norm_;
    ops::bf16_add_rms_norm(pf_h_, pf_proj_, next_nw, pf_normed_, rows, H, cfg_.rms_norm_eps, stream);
  }

  if (d_last_hidden_out != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(d_last_hidden_out, pf_normed_, std::size_t(rows) * H * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  }
  if (d_final_row_out != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(d_final_row_out, pf_normed_ + std::size_t(rows - 1) * H,
                               std::size_t(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  }
}

void Qwen3Model::encode_last_hidden_bf16(std::span<const std::int32_t> token_ids, __nv_bfloat16* d_out,
                                         cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("qwen3_lm: model not loaded");
  run_transformer_prefill(token_ids, 0, nullptr, nullptr, d_out, nullptr, stream);
}

void Qwen3Model::lookup_embeddings_bf16(std::span<const std::int32_t> token_ids, __nv_bfloat16* d_out,
                                        cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("qwen3_lm: model not loaded");
  const int rows = static_cast<int>(token_ids.size());
  if (rows <= 0) return;
  ensure_prefill_scratch(rows);
  CUDA_CHECK(cudaMemcpyAsync(pf_ids_, token_ids.data(), std::size_t(rows) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  ops::bf16_embed_lookup(embed_tokens_, pf_ids_, rows, cfg_.hidden_size, d_out, stream);
}

std::vector<float> Qwen3Model::encode_last_hidden_f32(std::span<const std::int32_t> token_ids, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("qwen3_lm: model not loaded");
  const int rows = static_cast<int>(token_ids.size());
  const int H = cfg_.hidden_size;
  ensure_prefill_scratch(rows);
  run_transformer_prefill(token_ids, 0, nullptr, nullptr, nullptr, nullptr, stream);
  ops::bf16_to_f32(pf_normed_, pf_f32_, std::size_t(rows) * H, stream);
  std::vector<float> out(std::size_t(rows) * H);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), pf_f32_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return out;
}

std::vector<float> Qwen3Model::lookup_embeddings_f32(std::span<const std::int32_t> token_ids, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("qwen3_lm: model not loaded");
  const int rows = static_cast<int>(token_ids.size());
  const int H = cfg_.hidden_size;
  ensure_prefill_scratch(rows);
  lookup_embeddings_bf16(token_ids, pf_h_, stream);
  ops::bf16_to_f32(pf_h_, pf_f32_, std::size_t(rows) * H, stream);
  std::vector<float> out(std::size_t(rows) * H);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), pf_f32_, out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
  return out;
}

void Qwen3Model::reset_kv(int slot) {
  if (slot < 0 || slot >= kv_slots_) throw std::out_of_range("qwen3_lm: invalid kv slot");
  slot_pos_[slot] = 0;
}

void Qwen3Model::prefill_logits(int slot, std::span<const std::int32_t> prompt_ids, std::vector<float>& out_logits_f32,
                                cudaStream_t stream) {
  if (!loaded_ || kv_slots_ <= 0) throw std::runtime_error("qwen3_lm: KV cache not allocated");
  if (slot < 0 || slot >= kv_slots_) throw std::out_of_range("qwen3_lm: invalid kv slot");
  if (prompt_ids.empty()) throw std::invalid_argument("qwen3_lm: empty prefill prompt");

  run_transformer_prefill(prompt_ids, 0, &k_caches_[slot], &v_caches_[slot], nullptr, dec_normed_, stream);
  slot_pos_[slot] = static_cast<int>(prompt_ids.size());

  ops::bf16_gemv_f32(lm_head_, dec_normed_, nullptr, dec_logits0_, cfg_.vocab_size, cfg_.hidden_size, stream);
  out_logits_f32.resize(cfg_.vocab_size);
  CUDA_CHECK(cudaMemcpyAsync(out_logits_f32.data(), dec_logits0_, std::size_t(cfg_.vocab_size) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
}

void Qwen3Model::step_logits(int slot, std::int32_t token_id, std::vector<float>& out_logits_f32,
                             cudaStream_t stream) {
  if (!loaded_ || kv_slots_ <= 0) throw std::runtime_error("qwen3_lm: KV cache not allocated");
  if (slot < 0 || slot >= kv_slots_) throw std::out_of_range("qwen3_lm: invalid kv slot");
  const int pos = slot_pos_[slot];
  if (pos >= max_seq_) throw std::runtime_error("qwen3_lm: exceeded max_seq KV length");

  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int L = cfg_.num_hidden_layers;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int qkv_dim = q_dim + 2 * kv_dim;

  CUDA_CHECK(cudaMemcpyAsync(dec_ids_, &token_id, sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  ops::bf16_embed_lookup(embed_tokens_, dec_ids_, 1, H, dec_h_, stream);
  ops::bf16_rms_norm(dec_h_, layers_[0].input_norm, dec_normed_, 1, H, cfg_.rms_norm_eps, stream);

  for (int l = 0; l < L; ++l) {
    const auto& lw = layers_[l];
    ops::bf16_gemv(lw.qkv, dec_normed_, nullptr, nullptr, dec_qkv_, qkv_dim, H, stream);
    ops::qk_norm_rope_kv_write(dec_qkv_, lw.q_norm, lw.k_norm, rope_table_, pos, 1,
                                Q, KV, D, cfg_.rms_norm_eps, dec_q_, k_caches_[slot][l], v_caches_[slot][l],
                                max_seq_, stream);
    ops::gqa_decode_attn(dec_q_, k_caches_[slot][l], v_caches_[slot][l], pos, max_seq_,
                         Q, KV, D, dec_partial_ml_, dec_partial_o_, dec_attn_, stream);
    ops::bf16_gemv(lw.o_proj, dec_attn_, nullptr, nullptr, dec_proj_, H, q_dim, stream);
    ops::bf16_add_rms_norm(dec_h_, dec_proj_, lw.post_norm, dec_normed_, 1, H, cfg_.rms_norm_eps, stream);
    ops::bf16_gemv(lw.gate_up, dec_normed_, nullptr, nullptr, dec_gate_up_, 2 * I, H, stream);
    ops::bf16_swiglu(dec_gate_up_, dec_mlp_, 1, I, stream);
    ops::bf16_gemv(lw.down_proj, dec_mlp_, nullptr, nullptr, dec_proj_, H, I, stream);
    const __nv_bfloat16* next_nw = (l + 1 < L) ? layers_[l + 1].input_norm : final_norm_;
    ops::bf16_add_rms_norm(dec_h_, dec_proj_, next_nw, dec_normed_, 1, H, cfg_.rms_norm_eps, stream);
  }

  slot_pos_[slot] = pos + 1;
  ops::bf16_gemv_f32(lm_head_, dec_normed_, nullptr, dec_logits0_, cfg_.vocab_size, H, stream);
  out_logits_f32.resize(cfg_.vocab_size);
  CUDA_CHECK(cudaMemcpyAsync(out_logits_f32.data(), dec_logits0_, std::size_t(cfg_.vocab_size) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
}

void Qwen3Model::step_logits_cfg(int slot_cond, int slot_uncond, std::int32_t token_id,
                                 std::vector<float>& out_cond_f32, std::vector<float>& out_uncond_f32,
                                 cudaStream_t stream) {
  if (!loaded_ || kv_slots_ < 2) throw std::runtime_error("qwen3_lm: CFG requires kv_slots >= 2");
  if (slot_cond < 0 || slot_cond >= kv_slots_ || slot_uncond < 0 || slot_uncond >= kv_slots_) {
    throw std::out_of_range("qwen3_lm: invalid kv slot");
  }
  const int pos0 = slot_pos_[slot_cond];
  const int pos1 = slot_pos_[slot_uncond];
  if (pos0 >= max_seq_ || pos1 >= max_seq_) throw std::runtime_error("qwen3_lm: exceeded max_seq KV length");

  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int L = cfg_.num_hidden_layers;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int qkv_dim = q_dim + 2 * kv_dim;

  const std::int32_t ids2[2] = {token_id, token_id};
  CUDA_CHECK(cudaMemcpyAsync(dec_ids_, ids2, sizeof(ids2), cudaMemcpyHostToDevice, stream));
  ops::bf16_embed_lookup(embed_tokens_, dec_ids_, 2, H, dec_h_, stream);
  ops::bf16_rms_norm(dec_h_, layers_[0].input_norm, dec_normed_, 2, H, cfg_.rms_norm_eps, stream);

  for (int l = 0; l < L; ++l) {
    const auto& lw = layers_[l];
    gemm_bf16(lw.qkv, dec_normed_, dec_qkv_, 2, qkv_dim, H, blas_ws_, k_blas_ws_bytes, stream);

    ops::qk_norm_rope_kv_write(dec_qkv_, lw.q_norm, lw.k_norm, rope_table_, pos0, 1,
                                Q, KV, D, cfg_.rms_norm_eps, dec_q_, k_caches_[slot_cond][l], v_caches_[slot_cond][l],
                                max_seq_, stream);
    ops::qk_norm_rope_kv_write(dec_qkv_ + qkv_dim, lw.q_norm, lw.k_norm, rope_table_, pos1, 1,
                                Q, KV, D, cfg_.rms_norm_eps, dec_q_ + q_dim, k_caches_[slot_uncond][l], v_caches_[slot_uncond][l],
                                max_seq_, stream);

    ops::gqa_decode_attn(dec_q_, k_caches_[slot_cond][l], v_caches_[slot_cond][l], pos0, max_seq_,
                         Q, KV, D, dec_partial_ml_, dec_partial_o_, dec_attn_, stream);
    ops::gqa_decode_attn(dec_q_ + q_dim, k_caches_[slot_uncond][l], v_caches_[slot_uncond][l], pos1, max_seq_,
                         Q, KV, D, dec_partial_ml_, dec_partial_o_, dec_attn_ + q_dim, stream);

    gemm_bf16(lw.o_proj, dec_attn_, dec_proj_, 2, H, q_dim, blas_ws_, k_blas_ws_bytes, stream);
    ops::bf16_add_rms_norm(dec_h_, dec_proj_, lw.post_norm, dec_normed_, 2, H, cfg_.rms_norm_eps, stream);
    gemm_bf16(lw.gate_up, dec_normed_, dec_gate_up_, 2, 2 * I, H, blas_ws_, k_blas_ws_bytes, stream);
    ops::bf16_swiglu(dec_gate_up_, dec_mlp_, 2, I, stream);
    gemm_bf16(lw.down_proj, dec_mlp_, dec_proj_, 2, H, I, blas_ws_, k_blas_ws_bytes, stream);
    const __nv_bfloat16* next_nw = (l + 1 < L) ? layers_[l + 1].input_norm : final_norm_;
    ops::bf16_add_rms_norm(dec_h_, dec_proj_, next_nw, dec_normed_, 2, H, cfg_.rms_norm_eps, stream);
  }

  slot_pos_[slot_cond] = pos0 + 1;
  slot_pos_[slot_uncond] = pos1 + 1;

  ops::bf16_gemv2_f32(lm_head_, dec_normed_, dec_normed_ + H, dec_logits0_, dec_logits1_, cfg_.vocab_size, H, stream);
  out_cond_f32.resize(cfg_.vocab_size);
  out_uncond_f32.resize(cfg_.vocab_size);
  CUDA_CHECK(cudaMemcpyAsync(out_cond_f32.data(), dec_logits0_, std::size_t(cfg_.vocab_size) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaMemcpyAsync(out_uncond_f32.data(), dec_logits1_, std::size_t(cfg_.vocab_size) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  gpu::sync_download(stream);
}

}  // namespace h3::acestep
