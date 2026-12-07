#include "models/yue2/mot_model.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/acestep/ops.h"
#include "models/yue2/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace h3::yue2 {

namespace {

void gemm_bf16(const __nv_bfloat16* w, const __nv_bfloat16* x, __nv_bfloat16* y,
               int m, int n, int k, void* ws, std::size_t ws_bytes, cudaStream_t stream) {
  if (m == 1) {
    h3::acestep::ops::bf16_gemv(w, x, nullptr, nullptr, y, n, k, stream);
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

std::uint32_t splitmix64_next(std::uint64_t& s) {
  s += 0x9e3779b97f4a7c15ull;
  std::uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return static_cast<std::uint32_t>((z ^ (z >> 31)) & 0xffffffffu);
}

double rand01(std::uint64_t& rng_state) {
  // Exact 53-bit [0, 1) uniform
  const std::uint64_t hi = splitmix64_next(rng_state);
  const std::uint64_t lo = splitmix64_next(rng_state);
  const std::uint64_t u53 = ((hi << 21) ^ (lo >> 11)) & ((1ull << 53) - 1);
  return static_cast<double>(u53) / static_cast<double>(1ull << 53);
}

}  // namespace

YuE2MotModel::~YuE2MotModel() { release(); }

void YuE2MotModel::release() {
  loaded_ = false;
  layers_.clear();
  k_cache_[0].clear();
  v_cache_[0].clear();
  k_cache_[1].clear();
  v_cache_[1].clear();
  slot_pos_[0] = slot_pos_[1] = 0;
  nar_ar_len_ = nar_t_lat_ = nar_total_len_ = 0;
  prefill_arena_.release();
  decode_arena_.release();
  kv0_arena_.release();
  kv1_arena_.release();
  weights_arena_.release();
  pf_cap_ = 0;
  embed_tokens_ = lm_head_ = final_norm_ = nullptr;
  vae2llm_w_ = vae2llm_b_ = llm2vae_w_ = llm2vae_b_ = nullptr;
  time_mlp0_w_ = time_mlp0_b_ = time_mlp2_w_ = time_mlp2_b_ = nullptr;
  latent_pos_emb_ = nullptr;
  rope_table_ = nullptr;
}

void YuE2MotModel::release_workspace() {
  prefill_arena_.release();
  pf_cap_ = 0;
}

void YuE2MotModel::load(const std::filesystem::path& model_dir, int max_seq, cudaStream_t stream) {
  release();
  cfg_ = load_yue2_config(model_dir / "config.json");
  max_seq_ = std::max(1, std::min(max_seq, cfg_.max_position_embeddings));

  const std::filesystem::path idx_path = model_dir / "model.safetensors.index.json";
  const std::filesystem::path sf_path = model_dir / "model.safetensors";
  const ShardedSafetensors sf(std::filesystem::exists(idx_path) ? idx_path : sf_path);

  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int L = cfg_.num_hidden_layers;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int qkv_dim = q_dim + 2 * kv_dim;

  auto layout_w = [&](Bump& b) {
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.vocab_size) * H);  // embed_tokens
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.vocab_size) * H);  // lm_head
    b.alloc<__nv_bfloat16>(H);                                  // model.norm
    b.alloc<__nv_bfloat16>(std::size_t(H) * cfg_.latent_dim);  // vae2llm.weight
    b.alloc<__nv_bfloat16>(H);                                  // vae2llm.bias
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.latent_dim) * H);  // llm2vae.weight
    b.alloc<__nv_bfloat16>(cfg_.latent_dim);                    // llm2vae.bias
    b.alloc<__nv_bfloat16>(std::size_t(H) * 256);              // time_embedder.mlp.0.weight
    b.alloc<__nv_bfloat16>(H);                                  // time_embedder.mlp.0.bias
    b.alloc<__nv_bfloat16>(std::size_t(H) * H);                // time_embedder.mlp.2.weight
    b.alloc<__nv_bfloat16>(H);                                  // time_embedder.mlp.2.bias
    b.alloc<__nv_bfloat16>(std::size_t(cfg_.max_latent_frames) * H);  // latent_pos_embed.pe
    for (int l = 0; l < L; ++l) {
      for (int p = 0; p < 2; ++p) {  // AR & NAR
        b.alloc<__nv_bfloat16>(H);
        b.alloc<__nv_bfloat16>(std::size_t(qkv_dim) * H);
        b.alloc<__nv_bfloat16>(D);
        b.alloc<__nv_bfloat16>(D);
        b.alloc<__nv_bfloat16>(std::size_t(H) * q_dim);
        b.alloc<__nv_bfloat16>(H);
        b.alloc<__nv_bfloat16>(std::size_t(2 * I) * H);
        b.alloc<__nv_bfloat16>(std::size_t(H) * I);
      }
    }
  };
  Bump bm = Bump::measure();
  layout_w(bm);
  weights_arena_.resize(bm.bytes());

  Bump wb = Bump::over(weights_arena_.at(0), weights_arena_.capacity());
  auto* w_emb = wb.alloc<__nv_bfloat16>(std::size_t(cfg_.vocab_size) * H);
  auto* w_head = wb.alloc<__nv_bfloat16>(std::size_t(cfg_.vocab_size) * H);
  auto* w_norm = wb.alloc<__nv_bfloat16>(H);
  auto* w_v2l = wb.alloc<__nv_bfloat16>(std::size_t(H) * cfg_.latent_dim);
  auto* b_v2l = wb.alloc<__nv_bfloat16>(H);
  auto* w_l2v = wb.alloc<__nv_bfloat16>(std::size_t(cfg_.latent_dim) * H);
  auto* b_l2v = wb.alloc<__nv_bfloat16>(cfg_.latent_dim);
  auto* w_t0 = wb.alloc<__nv_bfloat16>(std::size_t(H) * 256);
  auto* b_t0 = wb.alloc<__nv_bfloat16>(H);
  auto* w_t2 = wb.alloc<__nv_bfloat16>(std::size_t(H) * H);
  auto* b_t2 = wb.alloc<__nv_bfloat16>(H);
  auto* w_lpe = wb.alloc<__nv_bfloat16>(std::size_t(cfg_.max_latent_frames) * H);

  std::vector<__nv_bfloat16> host_stage;
  auto upload = [&](const std::string& name, __nv_bfloat16* dst, std::size_t expected_elems) {
    const TensorView& tv = sf.at(name);
    const std::size_t n = tv_elems(tv);
    if (n != expected_elems) {
      throw std::runtime_error("yue2: shape mismatch at " + name + " (got " + std::to_string(n) +
                               ", expected " + std::to_string(expected_elems) + ")");
    }
    if (tv.dtype == Dtype::bf16 && tv.data != nullptr) {
      CUDA_CHECK(cudaMemcpyAsync(dst, tv.data, n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    } else {
      host_stage.resize(n);
      read_into(sf, name, host_stage.data(), n);
      CUDA_CHECK(cudaMemcpyAsync(dst, host_stage.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    }
  };

  upload("model.embed_tokens.weight", w_emb, std::size_t(cfg_.vocab_size) * H);
  upload("lm_head.weight", w_head, std::size_t(cfg_.vocab_size) * H);
  upload("model.norm.weight", w_norm, H);
  upload("vae2llm.weight", w_v2l, std::size_t(H) * cfg_.latent_dim);
  upload("vae2llm.bias", b_v2l, H);
  upload("llm2vae.weight", w_l2v, std::size_t(cfg_.latent_dim) * H);
  upload("llm2vae.bias", b_l2v, cfg_.latent_dim);
  upload("time_embedder.mlp.0.weight", w_t0, std::size_t(H) * 256);
  upload("time_embedder.mlp.0.bias", b_t0, H);
  upload("time_embedder.mlp.2.weight", w_t2, std::size_t(H) * H);
  upload("time_embedder.mlp.2.bias", b_t2, H);
  upload("latent_pos_embed.pe", w_lpe, std::size_t(cfg_.max_latent_frames) * H);

  layers_.resize(L);
  for (int l = 0; l < L; ++l) {
    const std::string lp = "model.layers." + std::to_string(l) + ".";
    auto& lw = layers_[l];

    auto* a_in = wb.alloc<__nv_bfloat16>(H);
    auto* a_qkv = wb.alloc<__nv_bfloat16>(std::size_t(qkv_dim) * H);
    auto* a_qn = wb.alloc<__nv_bfloat16>(D);
    auto* a_kn = wb.alloc<__nv_bfloat16>(D);
    auto* a_o = wb.alloc<__nv_bfloat16>(std::size_t(H) * q_dim);
    auto* a_post = wb.alloc<__nv_bfloat16>(H);
    auto* a_gu = wb.alloc<__nv_bfloat16>(std::size_t(2 * I) * H);
    auto* a_dn = wb.alloc<__nv_bfloat16>(std::size_t(H) * I);

    upload(lp + "input_layernorm.weight", a_in, H);
    upload(lp + "self_attn.q_proj.weight", a_qkv, std::size_t(q_dim) * H);
    upload(lp + "self_attn.k_proj.weight", a_qkv + std::size_t(q_dim) * H, std::size_t(kv_dim) * H);
    upload(lp + "self_attn.v_proj.weight", a_qkv + std::size_t(q_dim + kv_dim) * H, std::size_t(kv_dim) * H);
    upload(lp + "self_attn.q_norm.weight", a_qn, D);
    upload(lp + "self_attn.k_norm.weight", a_kn, D);
    upload(lp + "self_attn.o_proj.weight", a_o, std::size_t(H) * q_dim);
    upload(lp + "post_attention_layernorm.weight", a_post, H);
    upload(lp + "mlp.gate_proj.weight", a_gu, std::size_t(I) * H);
    upload(lp + "mlp.up_proj.weight", a_gu + std::size_t(I) * H, std::size_t(I) * H);
    upload(lp + "mlp.down_proj.weight", a_dn, std::size_t(H) * I);

    lw.input_norm = a_in;
    lw.qkv = a_qkv;
    lw.q_norm = a_qn;
    lw.k_norm = a_kn;
    lw.o_proj = a_o;
    lw.post_norm = a_post;
    lw.gate_up = a_gu;
    lw.down_proj = a_dn;

    auto* n_in = wb.alloc<__nv_bfloat16>(H);
    auto* n_qkv = wb.alloc<__nv_bfloat16>(std::size_t(qkv_dim) * H);
    auto* n_qn = wb.alloc<__nv_bfloat16>(D);
    auto* n_kn = wb.alloc<__nv_bfloat16>(D);
    auto* n_o = wb.alloc<__nv_bfloat16>(std::size_t(H) * q_dim);
    auto* n_pre = wb.alloc<__nv_bfloat16>(H);
    auto* n_gu = wb.alloc<__nv_bfloat16>(std::size_t(2 * I) * H);
    auto* n_dn = wb.alloc<__nv_bfloat16>(std::size_t(H) * I);

    upload(lp + "nar_input_layernorm.weight", n_in, H);
    upload(lp + "nar_self_attn.q_proj.weight", n_qkv, std::size_t(q_dim) * H);
    upload(lp + "nar_self_attn.k_proj.weight", n_qkv + std::size_t(q_dim) * H, std::size_t(kv_dim) * H);
    upload(lp + "nar_self_attn.v_proj.weight", n_qkv + std::size_t(q_dim + kv_dim) * H, std::size_t(kv_dim) * H);
    upload(lp + "nar_self_attn.q_norm.weight", n_qn, D);
    upload(lp + "nar_self_attn.k_norm.weight", n_kn, D);
    upload(lp + "nar_self_attn.o_proj.weight", n_o, std::size_t(H) * q_dim);
    upload(lp + "nar_pre_mlp_layernorm.weight", n_pre, H);
    upload(lp + "nar_mlp.gate_proj.weight", n_gu, std::size_t(I) * H);
    upload(lp + "nar_mlp.up_proj.weight", n_gu + std::size_t(I) * H, std::size_t(I) * H);
    upload(lp + "nar_mlp.down_proj.weight", n_dn, std::size_t(H) * I);

    lw.nar_input_norm = n_in;
    lw.nar_qkv = n_qkv;
    lw.nar_q_norm = n_qn;
    lw.nar_k_norm = n_kn;
    lw.nar_o_proj = n_o;
    lw.nar_pre_mlp_norm = n_pre;
    lw.nar_gate_up = n_gu;
    lw.nar_down_proj = n_dn;
  }

  embed_tokens_ = w_emb;
  lm_head_ = w_head;
  final_norm_ = w_norm;
  vae2llm_w_ = w_v2l;
  vae2llm_b_ = b_v2l;
  llm2vae_w_ = w_l2v;
  llm2vae_b_ = b_l2v;
  time_mlp0_w_ = w_t0;
  time_mlp0_b_ = b_t0;
  time_mlp2_w_ = w_t2;
  time_mlp2_b_ = b_t2;
  latent_pos_emb_ = w_lpe;

  // Allocate decode arena + RoPE table
  auto dec_layout = [&](Bump& b) {
    b.alloc<float2>(std::size_t(max_seq_) * (D / 2));
    b.alloc<__nv_bfloat16>(std::size_t(2) * H);
    b.alloc<__nv_bfloat16>(std::size_t(2) * H);
    b.alloc<__nv_bfloat16>(std::size_t(2) * qkv_dim);
    b.alloc<__nv_bfloat16>(std::size_t(2) * q_dim);
    b.alloc<__nv_bfloat16>(std::size_t(2) * q_dim);
    b.alloc<__nv_bfloat16>(std::size_t(2) * H);
    b.alloc<__nv_bfloat16>(std::size_t(2) * 2 * I);
    b.alloc<__nv_bfloat16>(std::size_t(2) * I);
    b.alloc<__nv_bfloat16>(256);
    b.alloc<__nv_bfloat16>(H);
    b.alloc<__nv_bfloat16>(H);
    b.alloc<float>(std::size_t(Q) * h3::acestep::ops::k_gqa_splits * 2);
    b.alloc<float>(std::size_t(Q) * h3::acestep::ops::k_gqa_splits * D);
    b.alloc<float>(cfg_.vocab_size);
    b.alloc<float>(cfg_.vocab_size);
    b.alloc<std::int32_t>(4);
    b.alloc<std::byte>(k_blas_ws_bytes);
  };
  Bump dbm = Bump::measure();
  dec_layout(dbm);
  decode_arena_.resize(dbm.bytes());
  Bump db = Bump::over(decode_arena_.at(0), decode_arena_.capacity());
  rope_table_ = db.alloc<float2>(std::size_t(max_seq_) * (D / 2));
  dec_h_ = db.alloc<__nv_bfloat16>(std::size_t(2) * H);
  dec_normed_ = db.alloc<__nv_bfloat16>(std::size_t(2) * H);
  dec_qkv_ = db.alloc<__nv_bfloat16>(std::size_t(2) * qkv_dim);
  dec_q_ = db.alloc<__nv_bfloat16>(std::size_t(2) * q_dim);
  dec_attn_ = db.alloc<__nv_bfloat16>(std::size_t(2) * q_dim);
  dec_proj_ = db.alloc<__nv_bfloat16>(std::size_t(2) * H);
  dec_gate_up_ = db.alloc<__nv_bfloat16>(std::size_t(2) * 2 * I);
  dec_mlp_ = db.alloc<__nv_bfloat16>(std::size_t(2) * I);
  dec_time_sin_ = db.alloc<__nv_bfloat16>(256);
  dec_time_hid_ = db.alloc<__nv_bfloat16>(H);
  dec_time_emb_ = db.alloc<__nv_bfloat16>(H);
  dec_partial_ml_ = db.alloc<float>(std::size_t(Q) * h3::acestep::ops::k_gqa_splits * 2);
  dec_partial_o_ = db.alloc<float>(std::size_t(Q) * h3::acestep::ops::k_gqa_splits * D);
  dec_logits0_ = db.alloc<float>(cfg_.vocab_size);
  dec_logits1_ = db.alloc<float>(cfg_.vocab_size);
  dec_ids_ = db.alloc<std::int32_t>(4);
  blas_ws_ = db.alloc<std::byte>(k_blas_ws_bytes);

  h3::acestep::ops::bf16_build_rope_table(rope_table_, max_seq_, D / 2, cfg_.rope_theta, stream);

  // Pre-allocate Slot 0 KV cache (Slot 1 is allocated lazily on demand for CFG)
  ensure_kv_slots(1, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  loaded_ = true;
}

void YuE2MotModel::ensure_kv_slots(int slots_needed, cudaStream_t stream) {
  (void)stream;
  const int L = cfg_.num_hidden_layers;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const std::size_t kv_per_layer = std::size_t(KV) * max_seq_ * D;
  auto alloc_slot = [&](int s, Arena& arena) {
    if (!k_cache_[s].empty()) return;
    Bump bm = Bump::measure();
    for (int l = 0; l < L; ++l) {
      bm.alloc<__nv_bfloat16>(kv_per_layer);
      bm.alloc<__nv_bfloat16>(kv_per_layer);
    }
    arena.resize(bm.bytes());
    Bump kb = Bump::over(arena.at(0), arena.capacity());
    k_cache_[s].resize(L);
    v_cache_[s].resize(L);
    for (int l = 0; l < L; ++l) {
      k_cache_[s][l] = kb.alloc<__nv_bfloat16>(kv_per_layer);
      v_cache_[s][l] = kb.alloc<__nv_bfloat16>(kv_per_layer);
    }
    slot_pos_[s] = 0;
  };
  if (slots_needed >= 1) alloc_slot(0, kv0_arena_);
  if (slots_needed >= 2) alloc_slot(1, kv1_arena_);
}

void YuE2MotModel::reset_kv(int slot) {
  if (slot < 0 || slot >= 2) throw std::out_of_range("yue2: invalid kv slot");
  slot_pos_[slot] = 0;
}

void YuE2MotModel::ensure_prefill_scratch(int rows) {
  if (rows <= pf_cap_) return;
  pf_cap_ = std::max(rows, 512);
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int qkv_dim = q_dim + 2 * kv_dim;

  auto layout = [&](Bump& b) {
    b.alloc<std::int32_t>(pf_cap_);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * cfg_.latent_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * qkv_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * q_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * kv_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * kv_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * q_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * 2 * I);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * I);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * cfg_.latent_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * cfg_.latent_dim);
    b.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * cfg_.latent_dim);
    b.alloc<float>(std::size_t(pf_cap_) * cfg_.latent_dim);
    b.alloc<std::byte>(k_blas_ws_bytes);
  };
  Bump bm = Bump::measure();
  layout(bm);
  prefill_arena_.resize(bm.bytes());
  Bump bp = Bump::over(prefill_arena_.at(0), prefill_arena_.capacity());
  pf_ids_ = bp.alloc<std::int32_t>(pf_cap_);
  pf_x_nar_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * cfg_.latent_dim);
  pf_h_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
  pf_normed_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
  pf_qkv_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * qkv_dim);
  pf_q_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * q_dim);
  pf_k_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * kv_dim);
  pf_v_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * kv_dim);
  pf_attn_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * q_dim);
  pf_proj_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * H);
  pf_gate_up_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * 2 * I);
  pf_mlp_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * I);
  pf_ode_state_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * cfg_.latent_dim);
  pf_ode_mid_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * cfg_.latent_dim);
  pf_ode_vel_ = bp.alloc<__nv_bfloat16>(std::size_t(pf_cap_) * cfg_.latent_dim);
  pf_f32_ = bp.alloc<float>(std::size_t(pf_cap_) * cfg_.latent_dim);
  pf_blas_ws_ = bp.alloc<std::byte>(k_blas_ws_bytes);
}

void YuE2MotModel::run_ar_prefill_internal(std::span<const std::int32_t> token_ids, int kv_stride,
                                           std::vector<__nv_bfloat16*>* opt_k,
                                           std::vector<__nv_bfloat16*>* opt_v,
                                           __nv_bfloat16* d_final_row_out, cudaStream_t stream) {
  const int rows = static_cast<int>(token_ids.size());
  if (rows <= 0 || kv_stride < rows || kv_stride > max_seq_) {
    throw std::invalid_argument("yue2: invalid prefill length / kv_stride");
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
  const int cache_stride = (opt_k != nullptr) ? kv_stride : rows;

  CUDA_CHECK(cudaMemcpyAsync(pf_ids_, token_ids.data(), std::size_t(rows) * sizeof(std::int32_t),
                             cudaMemcpyHostToDevice, stream));
  h3::acestep::ops::bf16_embed_lookup(embed_tokens_, pf_ids_, rows, H, pf_h_, stream);
  h3::acestep::ops::bf16_rms_norm(pf_h_, layers_[0].input_norm, pf_normed_, rows, H, cfg_.rms_norm_eps, stream);

  for (int l = 0; l < L; ++l) {
    const auto& lw = layers_[l];
    __nv_bfloat16* k_dst = opt_k ? (*opt_k)[l] : pf_k_;
    __nv_bfloat16* v_dst = opt_v ? (*opt_v)[l] : pf_v_;

    gemm_bf16(lw.qkv, pf_normed_, pf_qkv_, rows, qkv_dim, H, pf_blas_ws_, k_blas_ws_bytes, stream);
    h3::acestep::ops::qk_norm_rope_kv_write(pf_qkv_, lw.q_norm, lw.k_norm, rope_table_, 0, rows,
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
                      .kv_rows = rows,
                      .kv_row_stride = D,
                      .kv_head_stride = static_cast<long long>(cache_stride) * D,
                      .norm = flash::Norm::none,
                      .mask = flash::Mask::causal,
                      .out = pf_attn_,
                  },
                  stream);

    gemm_bf16(lw.o_proj, pf_attn_, pf_proj_, rows, H, q_dim, pf_blas_ws_, k_blas_ws_bytes, stream);
    h3::acestep::ops::bf16_add_rms_norm(pf_h_, pf_proj_, lw.post_norm, pf_normed_, rows, H, cfg_.rms_norm_eps, stream);
    gemm_bf16(lw.gate_up, pf_normed_, pf_gate_up_, rows, 2 * I, H, pf_blas_ws_, k_blas_ws_bytes, stream);
    h3::acestep::ops::bf16_swiglu(pf_gate_up_, pf_mlp_, rows, I, stream);
    gemm_bf16(lw.down_proj, pf_mlp_, pf_proj_, rows, H, I, pf_blas_ws_, k_blas_ws_bytes, stream);

    // Note: if d_final_row_out is null (CachedNAR prefill only populates K/V), we don't need final_norm on layer L-1
    if (l + 1 < L || d_final_row_out != nullptr) {
      const __nv_bfloat16* next_nw = (l + 1 < L) ? layers_[l + 1].input_norm : final_norm_;
      h3::acestep::ops::bf16_add_rms_norm(pf_h_, pf_proj_, next_nw, pf_normed_, rows, H, cfg_.rms_norm_eps, stream);
    }
  }

  if (d_final_row_out != nullptr) {
    CUDA_CHECK(cudaMemcpyAsync(d_final_row_out, pf_normed_ + std::size_t(rows - 1) * H,
                               std::size_t(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
  }
}

void YuE2MotModel::prefill_ar_logits(int slot, std::span<const std::int32_t> prompt_ids,
                                     std::vector<float>& out_logits_f32, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("yue2: model not loaded");
  if (slot < 0 || slot >= 2) throw std::out_of_range("yue2: invalid kv slot");
  ensure_kv_slots(slot + 1, stream);

  run_ar_prefill_internal(prompt_ids, max_seq_, &k_cache_[slot], &v_cache_[slot], dec_normed_, stream);
  slot_pos_[slot] = static_cast<int>(prompt_ids.size());

  h3::acestep::ops::bf16_gemv_f32(lm_head_, dec_normed_, nullptr, dec_logits0_, cfg_.vocab_size, cfg_.hidden_size, stream);
  out_logits_f32.resize(cfg_.vocab_size);
  CUDA_CHECK(cudaMemcpyAsync(out_logits_f32.data(), dec_logits0_, std::size_t(cfg_.vocab_size) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void YuE2MotModel::step_ar_logits(int slot, std::int32_t token_id, std::vector<float>& out_logits_f32,
                                  cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("yue2: model not loaded");
  if (slot < 0 || slot >= 2 || k_cache_[slot].empty()) throw std::runtime_error("yue2: kv slot not allocated");
  const int pos = slot_pos_[slot];
  if (pos >= max_seq_) throw std::runtime_error("yue2: exceeded max_seq KV length");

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
  h3::acestep::ops::bf16_embed_lookup(embed_tokens_, dec_ids_, 1, H, dec_h_, stream);
  h3::acestep::ops::bf16_rms_norm(dec_h_, layers_[0].input_norm, dec_normed_, 1, H, cfg_.rms_norm_eps, stream);

  for (int l = 0; l < L; ++l) {
    const auto& lw = layers_[l];
    h3::acestep::ops::bf16_gemv(lw.qkv, dec_normed_, nullptr, nullptr, dec_qkv_, qkv_dim, H, stream);
    h3::acestep::ops::qk_norm_rope_kv_write(dec_qkv_, lw.q_norm, lw.k_norm, rope_table_, pos, 1,
                                            Q, KV, D, cfg_.rms_norm_eps, dec_q_, k_cache_[slot][l], v_cache_[slot][l],
                                            max_seq_, stream);
    h3::acestep::ops::gqa_decode_attn(dec_q_, k_cache_[slot][l], v_cache_[slot][l], pos, max_seq_,
                                      Q, KV, D, dec_partial_ml_, dec_partial_o_, dec_attn_, stream);
    h3::acestep::ops::bf16_gemv(lw.o_proj, dec_attn_, nullptr, nullptr, dec_proj_, H, q_dim, stream);
    h3::acestep::ops::bf16_add_rms_norm(dec_h_, dec_proj_, lw.post_norm, dec_normed_, 1, H, cfg_.rms_norm_eps, stream);
    h3::acestep::ops::bf16_gemv(lw.gate_up, dec_normed_, nullptr, nullptr, dec_gate_up_, 2 * I, H, stream);
    h3::acestep::ops::bf16_swiglu(dec_gate_up_, dec_mlp_, 1, I, stream);
    h3::acestep::ops::bf16_gemv(lw.down_proj, dec_mlp_, nullptr, nullptr, dec_proj_, H, I, stream);
    const __nv_bfloat16* next_nw = (l + 1 < L) ? layers_[l + 1].input_norm : final_norm_;
    h3::acestep::ops::bf16_add_rms_norm(dec_h_, dec_proj_, next_nw, dec_normed_, 1, H, cfg_.rms_norm_eps, stream);
  }

  slot_pos_[slot] = pos + 1;
  h3::acestep::ops::bf16_gemv_f32(lm_head_, dec_normed_, nullptr, dec_logits0_, cfg_.vocab_size, H, stream);
  out_logits_f32.resize(cfg_.vocab_size);
  CUDA_CHECK(cudaMemcpyAsync(out_logits_f32.data(), dec_logits0_, std::size_t(cfg_.vocab_size) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

void YuE2MotModel::step_ar_logits_cfg(int slot_cond, int slot_uncond, std::int32_t token_id,
                                      float cfg_scale, bool legacy_off,
                                      std::vector<float>& out_combined_f32, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("yue2: model not loaded");
  ensure_kv_slots(2, stream);
  const int pos0 = slot_pos_[slot_cond];
  const int pos1 = slot_pos_[slot_uncond];
  if (pos0 >= max_seq_ || pos1 >= max_seq_) throw std::runtime_error("yue2: exceeded max_seq KV length");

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
  h3::acestep::ops::bf16_embed_lookup(embed_tokens_, dec_ids_, 2, H, dec_h_, stream);
  h3::acestep::ops::bf16_rms_norm(dec_h_, layers_[0].input_norm, dec_normed_, 2, H, cfg_.rms_norm_eps, stream);

  for (int l = 0; l < L; ++l) {
    const auto& lw = layers_[l];
    gemm_bf16(lw.qkv, dec_normed_, dec_qkv_, 2, qkv_dim, H, blas_ws_, k_blas_ws_bytes, stream);

    h3::acestep::ops::qk_norm_rope_kv_write(dec_qkv_, lw.q_norm, lw.k_norm, rope_table_, pos0, 1,
                                            Q, KV, D, cfg_.rms_norm_eps, dec_q_, k_cache_[slot_cond][l],
                                            v_cache_[slot_cond][l], max_seq_, stream);
    h3::acestep::ops::qk_norm_rope_kv_write(dec_qkv_ + qkv_dim, lw.q_norm, lw.k_norm, rope_table_, pos1, 1,
                                            Q, KV, D, cfg_.rms_norm_eps, dec_q_ + q_dim, k_cache_[slot_uncond][l],
                                            v_cache_[slot_uncond][l], max_seq_, stream);

    h3::acestep::ops::gqa_decode_attn(dec_q_, k_cache_[slot_cond][l], v_cache_[slot_cond][l], pos0, max_seq_,
                                      Q, KV, D, dec_partial_ml_, dec_partial_o_, dec_attn_, stream);
    h3::acestep::ops::gqa_decode_attn(dec_q_ + q_dim, k_cache_[slot_uncond][l], v_cache_[slot_uncond][l], pos1,
                                      max_seq_, Q, KV, D, dec_partial_ml_, dec_partial_o_, dec_attn_ + q_dim, stream);

    gemm_bf16(lw.o_proj, dec_attn_, dec_proj_, 2, H, q_dim, blas_ws_, k_blas_ws_bytes, stream);
    h3::acestep::ops::bf16_add_rms_norm(dec_h_, dec_proj_, lw.post_norm, dec_normed_, 2, H, cfg_.rms_norm_eps, stream);
    gemm_bf16(lw.gate_up, dec_normed_, dec_gate_up_, 2, 2 * I, H, blas_ws_, k_blas_ws_bytes, stream);
    h3::acestep::ops::bf16_swiglu(dec_gate_up_, dec_mlp_, 2, I, stream);
    gemm_bf16(lw.down_proj, dec_mlp_, dec_proj_, 2, H, I, blas_ws_, k_blas_ws_bytes, stream);
    const __nv_bfloat16* next_nw = (l + 1 < L) ? layers_[l + 1].input_norm : final_norm_;
    h3::acestep::ops::bf16_add_rms_norm(dec_h_, dec_proj_, next_nw, dec_normed_, 2, H, cfg_.rms_norm_eps, stream);
  }

  slot_pos_[slot_cond] = pos0 + 1;
  slot_pos_[slot_uncond] = pos1 + 1;
  h3::acestep::ops::bf16_gemv2_f32(lm_head_, dec_normed_, dec_normed_ + H, dec_logits0_, dec_logits1_,
                                   cfg_.vocab_size, H, stream);
  ops::yue2_cfg_combine_f32(dec_logits0_, dec_logits1_, cfg_scale, legacy_off, dec_logits0_, cfg_.vocab_size, stream);
  out_combined_f32.resize(cfg_.vocab_size);
  CUDA_CHECK(cudaMemcpyAsync(out_combined_f32.data(), dec_logits0_, std::size_t(cfg_.vocab_size) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::int32_t YuE2MotModel::sample_token(std::span<float> logits_f32, const SamplingConfig& cfg,
                                        std::span<const std::int32_t> history, int step, bool is_abc,
                                        bool legacy_off, std::uint64_t& rng_state) {
  const int V = static_cast<int>(logits_f32.size());
  const std::int32_t end_id = is_abc ? kAbcEnd : kMusicEnd;
  const int lo = is_abc ? 0 : kCodecOffset;
  const int hi = is_abc ? kEod : (kCodecOffset + kCodecSize);
  const float neg_inf = -std::numeric_limits<float>::infinity();

  for (int i = 0; i < lo; ++i) {
    if (i != end_id) logits_f32[i] = neg_inf;
  }
  for (int i = hi; i < V; ++i) {
    if (i != end_id) logits_f32[i] = neg_inf;
  }
  if (step < cfg.min_tokens && end_id >= 0 && end_id < V) {
    logits_f32[end_id] = neg_inf;
  }

  // Exact repetition window penalty over history[-penalty_window:]
  if (cfg.repetition_penalty != 1.0f && !history.empty()) {
    const int win_start = std::max(0, static_cast<int>(history.size()) - cfg.penalty_window);
    std::vector<std::int32_t> uniq_ids;
    std::vector<int> uniq_cnt;
    uniq_ids.reserve(cfg.penalty_window);
    uniq_cnt.reserve(cfg.penalty_window);
    for (int j = win_start; j < static_cast<int>(history.size()); ++j) {
      const std::int32_t tok = history[j];
      if (tok < 0 || tok >= V) continue;
      bool found = false;
      for (std::size_t u = 0; u < uniq_ids.size(); ++u) {
        if (uniq_ids[u] == tok) {
          ++uniq_cnt[u];
          found = true;
          break;
        }
      }
      if (!found) {
        uniq_ids.push_back(tok);
        uniq_cnt.push_back(1);
      }
    }
    for (std::size_t u = 0; u < uniq_ids.size(); ++u) {
      const std::int32_t tok = uniq_ids[u];
      const float alpha = std::pow(cfg.repetition_penalty, static_cast<float>(uniq_cnt[u]));
      const float v = logits_f32[tok];
      if (std::isfinite(v)) {
        logits_f32[tok] = (v < 0.0f) ? (v * alpha) : (v / alpha);
      }
    }
  }

  if (cfg.temperature == 0.0f) {
    std::int32_t best_id = lo;
    float best_v = neg_inf;
    for (int i = lo; i < hi; ++i) {
      if (logits_f32[i] > best_v) { best_v = logits_f32[i]; best_id = i; }
    }
    if (end_id >= 0 && end_id < V && logits_f32[end_id] > best_v) best_id = end_id;
    return best_id;
  }

  // Collect candidate active IDs: [lo, hi) + end_id
  std::vector<std::pair<float, std::int32_t>> cands;
  cands.reserve((hi - lo) + 1);
  const float inv_t = (cfg.temperature != 1.0f) ? (1.0f / cfg.temperature) : 1.0f;
  for (int i = lo; i < hi; ++i) {
    float v = logits_f32[i];
    if (inv_t != 1.0f && std::isfinite(v)) v *= inv_t;
    logits_f32[i] = v;
    if (std::isfinite(v)) cands.emplace_back(v, i);
  }
  if (end_id >= 0 && end_id < V && !(end_id >= lo && end_id < hi)) {
    float v = logits_f32[end_id];
    if (inv_t != 1.0f && std::isfinite(v)) v *= inv_t;
    logits_f32[end_id] = v;
    if (std::isfinite(v)) cands.emplace_back(v, end_id);
  }
  if (cands.empty()) return end_id;

  // Apply exact top_k mask on logits_f32 too (so unit tests inspecting logits_f32 see masked values!)
  const int k = std::min(cfg.top_k, static_cast<int>(cands.size()));
  std::nth_element(cands.begin(), cands.begin() + (k - 1), cands.end(),
                   [](const auto& a, const auto& b) { return a.first > b.first; });
  const float kth_val = cands[k - 1].first;
  // Match PyTorch masked_fill(scores < threshold, -inf): retain all candidates >= kth_val.
  cands.erase(std::remove_if(cands.begin(), cands.end(),
                             [kth_val](const auto& x) { return x.first < kth_val; }),
              cands.end());
  std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
    return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
  });

  // Softmax over top_k candidates and apply top_p (FP32 cumsum matching PyTorch)
  const float max_v = cands[0].first;
  std::vector<float> probs(cands.size());
  float sum_p = 0.0f;
  for (std::size_t i = 0; i < cands.size(); ++i) {
    probs[i] = std::exp(cands[i].first - max_v);
    sum_p += probs[i];
  }
  for (std::size_t i = 0; i < cands.size(); ++i) probs[i] /= sum_p;
  float cum = 0.0f;
  std::size_t keep_n = cands.size();
  const std::size_t min_keep = legacy_off ? 3u : 1u;
  if (cfg.top_p < 1.0f) {
    for (std::size_t i = 0; i < cands.size(); ++i) {
      const float p = probs[i];
      cum += p;
      const bool remove = (cum - p) > cfg.top_p;
      if (i >= min_keep && remove) {
        keep_n = i;
        break;
      }
    }
  }

  // Mask out discarded tokens in logits_f32 when needed
  for (int i = lo; i < hi; ++i) {
    if (logits_f32[i] < kth_val) logits_f32[i] = neg_inf;
  }
  if (end_id >= 0 && end_id < V && !(end_id >= lo && end_id < hi) && logits_f32[end_id] < kth_val) {
    logits_f32[end_id] = neg_inf;
  }
  for (std::size_t i = keep_n; i < cands.size(); ++i) {
    logits_f32[cands[i].second] = neg_inf;
  }

  double keep_sum = 0.0;
  for (std::size_t i = 0; i < keep_n; ++i) keep_sum += probs[i];
  const double u = rand01(rng_state) * keep_sum;
  double acc = 0.0;
  for (std::size_t i = 0; i < keep_n; ++i) {
    acc += probs[i];
    if (u <= acc) return cands[i].second;
  }
  return cands[keep_n - 1].second;
}

void YuE2MotModel::nar_prefill_ar(std::span<const std::int32_t> ar_tokens, int t_lat, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("yue2: model not loaded");
  if (t_lat <= 0 || ar_tokens.empty()) throw std::invalid_argument("yue2: invalid NAR chunk dims");
  const int ar_len = static_cast<int>(ar_tokens.size());
  const int nar_len = t_lat + 2;
  const int total_len = ar_len + nar_len;
  if (total_len > max_seq_) throw std::invalid_argument("yue2: NAR chunk exceeds max_seq");

  ensure_kv_slots(1, stream);
  ensure_prefill_scratch(std::max(ar_len, nar_len));
  run_ar_prefill_internal(ar_tokens, total_len, &k_cache_[0], &v_cache_[0], nullptr, stream);
  nar_ar_len_ = ar_len;
  nar_t_lat_ = t_lat;
  nar_total_len_ = total_len;
}

void YuE2MotModel::run_nar_velocity_bf16(const __nv_bfloat16* d_state_bf16, int t_lat, float raw_t,
                                         __nv_bfloat16* d_vel_bf16, cudaStream_t stream) {
  const int H = cfg_.hidden_size;
  const int I = cfg_.intermediate_size;
  const int Q = cfg_.num_attention_heads;
  const int KV = cfg_.num_key_value_heads;
  const int D = cfg_.head_dim;
  const int L = cfg_.num_hidden_layers;
  const int q_dim = Q * D;
  const int kv_dim = KV * D;
  const int qkv_dim = q_dim + 2 * kv_dim;
  const int nar_len = t_lat + 2;

  const double sig = 1.0 / (1.0 + std::exp(-static_cast<double>(raw_t)));
  const double shift = static_cast<double>(cfg_.timestep_shift);
  const float t_shifted = static_cast<float>(shift * sig / (1.0 + (shift - 1.0) * sig));

  // Time embedding
  ops::yue2_timestep_sinusoid_bf16(t_shifted, dec_time_sin_, 256, stream);
  h3::acestep::ops::bf16_gemv(time_mlp0_w_, dec_time_sin_, time_mlp0_b_, nullptr, dec_time_hid_, H, 256, stream);
  h3::acestep::ops::bf16_silu_inplace(dec_time_hid_, H, stream);
  h3::acestep::ops::bf16_gemv(time_mlp2_w_, dec_time_hid_, time_mlp2_b_, nullptr, dec_time_emb_, H, H, stream);

  // Pad state [T_lat, 64] -> [nar_len, 64] + project vae2llm + bias + time_emb + pos_emb
  ops::yue2_pad_latent_bf16(d_state_bf16, pf_x_nar_, t_lat, cfg_.latent_dim, stream);
  gemm_bf16(vae2llm_w_, pf_x_nar_, pf_h_, nar_len, H, cfg_.latent_dim, pf_blas_ws_, k_blas_ws_bytes, stream);
  ops::yue2_add_bias_time_pos_bf16(pf_h_, vae2llm_b_, dec_time_emb_, latent_pos_emb_,
                                   nar_len, H, cfg_.max_latent_frames, stream);

  h3::acestep::ops::bf16_rms_norm(pf_h_, layers_[0].nar_input_norm, pf_normed_, nar_len, H, cfg_.rms_norm_eps, stream);

  for (int l = 0; l < L; ++l) {
    const auto& lw = layers_[l];
    gemm_bf16(lw.nar_qkv, pf_normed_, pf_qkv_, nar_len, qkv_dim, H, pf_blas_ws_, k_blas_ws_bytes, stream);
    h3::acestep::ops::qk_norm_rope_kv_write(pf_qkv_, lw.nar_q_norm, lw.nar_k_norm, rope_table_,
                                            nar_ar_len_, nar_len, Q, KV, D, cfg_.rms_norm_eps,
                                            pf_q_, k_cache_[0][l], v_cache_[0][l], nar_total_len_, stream);

    flash::attend(flash::Args{
                      .q = pf_q_,
                      .k = k_cache_[0][l],
                      .v = v_cache_[0][l],
                      .row_stride = q_dim,
                      .head_stride = D,
                      .rows = nar_len,
                      .q_heads = Q,
                      .kv_heads = KV,
                      .head_dim = D,
                      .kv_rows = nar_total_len_,
                      .kv_row_stride = D,
                      .kv_head_stride = static_cast<long long>(nar_total_len_) * D,
                      .norm = flash::Norm::none,
                      .mask = flash::Mask::full,
                      .out = pf_attn_,
                  },
                  stream);

    gemm_bf16(lw.nar_o_proj, pf_attn_, pf_proj_, nar_len, H, q_dim, pf_blas_ws_, k_blas_ws_bytes, stream);
    h3::acestep::ops::bf16_add_rms_norm(pf_h_, pf_proj_, lw.nar_pre_mlp_norm, pf_normed_,
                                        nar_len, H, cfg_.rms_norm_eps, stream);
    gemm_bf16(lw.nar_gate_up, pf_normed_, pf_gate_up_, nar_len, 2 * I, H, pf_blas_ws_, k_blas_ws_bytes, stream);
    h3::acestep::ops::bf16_swiglu(pf_gate_up_, pf_mlp_, nar_len, I, stream);
    gemm_bf16(lw.nar_down_proj, pf_mlp_, pf_proj_, nar_len, H, I, pf_blas_ws_, k_blas_ws_bytes, stream);

    const __nv_bfloat16* next_nw = (l + 1 < L) ? layers_[l + 1].nar_input_norm : final_norm_;
    h3::acestep::ops::bf16_add_rms_norm(pf_h_, pf_proj_, next_nw, pf_normed_, nar_len, H, cfg_.rms_norm_eps, stream);
  }

  // Project content slice [1 .. t_lat] -> [t_lat, 64] + bias
  gemm_bf16(llm2vae_w_, pf_normed_ + H, d_vel_bf16, t_lat, cfg_.latent_dim, H, pf_blas_ws_, k_blas_ws_bytes, stream);
  h3::acestep::ops::bf16_add_bias_inplace(d_vel_bf16, llm2vae_b_, t_lat, cfg_.latent_dim, stream);
}

void YuE2MotModel::nar_velocity_f32(std::span<const float> state_f32, float raw_t,
                                    std::vector<float>& out_vel_f32, cudaStream_t stream) {
  if (!loaded_ || nar_t_lat_ <= 0) throw std::runtime_error("yue2: NAR prefill must run before velocity");
  const int elems = nar_t_lat_ * cfg_.latent_dim;
  if (static_cast<int>(state_f32.size()) != elems) {
    throw std::invalid_argument("yue2: NAR velocity state size mismatch");
  }
  CUDA_CHECK(cudaMemcpyAsync(pf_f32_, state_f32.data(), std::size_t(elems) * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  h3::acestep::ops::f32_to_bf16(pf_f32_, pf_ode_state_, elems, stream);
  run_nar_velocity_bf16(pf_ode_state_, nar_t_lat_, raw_t, pf_ode_vel_, stream);
  h3::acestep::ops::bf16_to_f32(pf_ode_vel_, pf_f32_, elems, stream);
  out_vel_f32.resize(elems);
  CUDA_CHECK(cudaMemcpyAsync(out_vel_f32.data(), pf_f32_, std::size_t(elems) * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<float> YuE2MotModel::nar_solve_chunk(std::span<const std::int32_t> ar_tokens,
                                                 std::span<const float> init_noise_f32,
                                                 int steps, cudaStream_t stream) {
  if (!loaded_) throw std::runtime_error("yue2: model not loaded");
  if (steps < 1) throw std::invalid_argument("yue2: steps must be >= 1");
  const int t_lat = static_cast<int>(init_noise_f32.size() / cfg_.latent_dim);
  if (t_lat <= 0 || static_cast<int>(init_noise_f32.size()) != t_lat * cfg_.latent_dim) {
    throw std::invalid_argument("yue2: invalid init_noise_f32 shape");
  }

  nar_prefill_ar(ar_tokens, t_lat, stream);
  const std::size_t elems = std::size_t(t_lat) * cfg_.latent_dim;
  CUDA_CHECK(cudaMemcpyAsync(pf_f32_, init_noise_f32.data(), elems * sizeof(float), cudaMemcpyHostToDevice, stream));
  h3::acestep::ops::f32_to_bf16(pf_f32_, pf_ode_state_, elems, stream);

  const double dt = 1.0 / static_cast<double>(steps);
  auto clamp_logit = [](double t) -> float {
    const double clamped_t = std::clamp(t, 1e-9, 1.0 - 1e-9);
    return static_cast<float>(std::clamp(std::log(clamped_t / (1.0 - clamped_t)), -20.0, 20.0));
  };

  for (int step = 0; step < steps; ++step) {
    const double t = 1.0 - step * dt;
    const float raw = clamp_logit(t);
    run_nar_velocity_bf16(pf_ode_state_, t_lat, raw, pf_ode_vel_, stream);
    ops::yue2_euler_sub_bf16(pf_ode_mid_, pf_ode_state_, pf_ode_vel_, static_cast<float>(dt * 0.5), elems, stream);

    const float raw_mid = clamp_logit(t - dt * 0.5);
    run_nar_velocity_bf16(pf_ode_mid_, t_lat, raw_mid, pf_ode_vel_, stream);
    ops::yue2_euler_sub_bf16(pf_ode_state_, pf_ode_state_, pf_ode_vel_, static_cast<float>(dt), elems, stream);
  }

  h3::acestep::ops::bf16_to_f32(pf_ode_state_, pf_f32_, elems, stream);
  std::vector<float> out(elems);
  CUDA_CHECK(cudaMemcpyAsync(out.data(), pf_f32_, elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace h3::yue2
