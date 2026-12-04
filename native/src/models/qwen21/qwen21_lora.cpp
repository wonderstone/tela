#include "models/qwen21/qwen21_lora.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/safetensors.h"
#include "gpu/profile.h"
#include "kernels/linear/blas.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>

namespace h3::qwen21_dit {
namespace {

__nv_bfloat16 f32_to_bf16_h(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, sizeof(bits));
  bits += 0x7fffu + ((bits >> 16) & 1u);
  const std::uint16_t h = static_cast<std::uint16_t>(bits >> 16);
  __nv_bfloat16 out;
  std::memcpy(&out, &h, sizeof(out));
  return out;
}

float f16_to_f32_h(std::uint16_t h) {
  const std::uint32_t sign = (static_cast<std::uint32_t>(h & 0x8000u)) << 16;
  std::uint32_t exp = (h >> 10) & 0x1fu;
  std::uint32_t mant = h & 0x03ffu;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (mant != 0) {
      exp = 127 - 14;
      while ((mant & 0x0400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x03ffu;
      bits = sign | (exp << 23) | (mant << 13);
    } else {
      bits = sign;
    }
  } else if (exp == 31) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f = 0.f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

std::vector<__nv_bfloat16> to_bf16_host(const TensorView& tv) {
  std::size_t n = 1;
  for (auto d : tv.shape) n *= static_cast<std::size_t>(d);
  std::vector<__nv_bfloat16> out(n);
  if (tv.dtype == Dtype::bf16) {
    std::memcpy(out.data(), tv.data, n * sizeof(__nv_bfloat16));
  } else if (tv.dtype == Dtype::f16) {
    const auto* src = reinterpret_cast<const std::uint16_t*>(tv.data);
    for (std::size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_h(f16_to_f32_h(src[i]));
  } else if (tv.dtype == Dtype::f32) {
    const auto* src = reinterpret_cast<const float*>(tv.data);
    for (std::size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_h(src[i]);
  } else {
    throw std::runtime_error("qwen21_lora: unsupported LoRA weight dtype");
  }
  return out;
}

float read_scalar_f32(const TensorView& tv) {
  if (tv.dtype == Dtype::f32) {
    float v = 0.f;
    std::memcpy(&v, tv.data, sizeof(float));
    return v;
  }
  if (tv.dtype == Dtype::f16) {
    std::uint16_t h = 0;
    std::memcpy(&h, tv.data, sizeof(h));
    return f16_to_f32_h(h);
  }
  if (tv.dtype == Dtype::bf16) {
    std::uint16_t h = 0;
    std::memcpy(&h, tv.data, sizeof(h));
    const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
    float v = 0.f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  }
  throw std::runtime_error("qwen21_lora: unsupported alpha dtype");
}

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

}  // namespace

bool parse_lora_key(const std::string& raw_key, int& block_idx, LoraTarget& target,
                    int& out_col_offset, bool& is_a, bool& is_b, bool& is_alpha) {
  is_a = is_b = is_alpha = false;
  out_col_offset = 0;
  block_idx = -1;

  std::string k = raw_key;
  bool stripped = true;
  while (stripped) {
    stripped = false;
    for (const char* pfx : {"base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer."}) {
      const std::size_t len = std::strlen(pfx);
      if (k.compare(0, len, pfx) == 0) {
        k.erase(0, len);
        stripped = true;
        break;
      }
    }
  }

  std::string base;
  if (ends_with(k, ".lora_A.weight")) {
    is_a = true;
    base = k.substr(0, k.size() - 14);
  } else if (ends_with(k, ".lora_down.weight")) {
    is_a = true;
    base = k.substr(0, k.size() - 17);
  } else if (ends_with(k, ".lora_B.weight")) {
    is_b = true;
    base = k.substr(0, k.size() - 14);
  } else if (ends_with(k, ".lora_up.weight")) {
    is_b = true;
    base = k.substr(0, k.size() - 15);
  } else if (ends_with(k, ".alpha")) {
    is_alpha = true;
    base = k.substr(0, k.size() - 6);
  } else {
    return false;
  }

  const std::string tb = "transformer_blocks.";
  if (base.compare(0, tb.size(), tb) != 0) return false;
  const std::size_t dot = base.find('.', tb.size());
  if (dot == std::string::npos) return false;
  try {
    block_idx = std::stoi(base.substr(tb.size(), dot - tb.size()));
  } catch (...) {
    return false;
  }
  if (block_idx < 0 || block_idx >= LoraStack::k_num_layers) return false;

  const std::string sub = base.substr(dot + 1);
  if (sub == "attn.to_q") {
    target = LoraTarget::to_q;
    return true;
  }
  if (sub == "attn.to_k") {
    target = LoraTarget::to_k;
    return true;
  }
  if (sub == "attn.to_v") {
    target = LoraTarget::to_v;
    return true;
  }
  if (sub == "attn.to_out.0" || sub == "attn.to_out") {
    target = LoraTarget::to_out;
    return true;
  }
  if (sub == "img_mlp.gate_up") {
    target = LoraTarget::gate_up;
    out_col_offset = 0;
    return true;
  }
  if (sub == "img_mlp.gate_layer") {
    target = LoraTarget::gate_up;
    out_col_offset = 0;
    return true;
  }
  if (sub == "img_mlp.proj") {
    target = LoraTarget::gate_up;
    out_col_offset = 12288;
    return true;
  }
  if (sub == "img_mlp.out") {
    target = LoraTarget::mlp_out;
    return true;
  }
  return false;
}

void LoraStack::clear() {
  for (auto& layer : branches) {
    for (auto& vec : layer) vec.clear();
  }
  report = {};
  storage.release();
  scratch.release();
}

bool LoraStack::has_block_qkv(int li) const {
  const auto& b = branches[static_cast<std::size_t>(li)];
  return !b[static_cast<std::size_t>(LoraTarget::to_q)].empty() ||
         !b[static_cast<std::size_t>(LoraTarget::to_k)].empty() ||
         !b[static_cast<std::size_t>(LoraTarget::to_v)].empty();
}

bool LoraStack::has_block_target(int li, LoraTarget t) const {
  return !branches[static_cast<std::size_t>(li)][static_cast<std::size_t>(t)].empty();
}

bool LoraStack::has_any_gate_up() const {
  for (int li = 0; li < k_num_layers; ++li) {
    if (has_block_target(li, LoraTarget::gate_up)) return true;
  }
  return false;
}

LoraLoadReport LoraStack::load(const std::vector<LoraSpec>& specs, cudaStream_t stream) {
  clear();
  if (specs.empty()) return report;

  struct Pending {
    int block_idx = 0;
    LoraTarget target = LoraTarget::to_q;
    int out_col_offset = 0;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float scale = 1.0f;
    std::vector<__nv_bfloat16> a_host;
    std::vector<__nv_bfloat16> b_host;
  };
  std::vector<Pending> pending;

  for (const auto& spec : specs) {
    if (std::fabs(spec.strength) < 1e-7f) continue;
    const Safetensors st(spec.path);
    report.total_tensors += static_cast<int>(st.names().size());

    using KeyId = std::tuple<int, int, int>;  // (block_idx, target, out_col_offset)
    struct Pair {
      const TensorView* a = nullptr;
      const TensorView* b = nullptr;
      const TensorView* alpha = nullptr;
    };
    std::map<KeyId, Pair> pairs;

    for (const std::string& name : st.names()) {
      int bi = -1, off = 0;
      LoraTarget tgt = LoraTarget::to_q;
      bool is_a = false, is_b = false, is_alpha = false;
      if (!parse_lora_key(name, bi, tgt, off, is_a, is_b, is_alpha)) {
        report.unmapped_keys.push_back(name);
        continue;
      }
      auto& p = pairs[{bi, static_cast<int>(tgt), off}];
      const TensorView& tv = st.at(name);
      if (is_a) p.a = &tv;
      else if (is_b) p.b = &tv;
      else if (is_alpha) p.alpha = &tv;
    }

    for (const auto& [kid, p] : pairs) {
      if (!p.a || !p.b) continue;
      if (p.a->shape.size() != 2 || p.b->shape.size() != 2) {
        throw std::runtime_error("qwen21_lora: expected 2D LoRA weights");
      }
      const int rank = static_cast<int>(p.a->shape[0]);
      const int in_dim = static_cast<int>(p.a->shape[1]);
      const int out_dim = static_cast<int>(p.b->shape[0]);
      if (rank <= 0 || in_dim <= 0 || out_dim <= 0) {
        throw std::invalid_argument("qwen21_lora: non-positive LoRA tensor dimension");
      }
      if (static_cast<int>(p.b->shape[1]) != rank) {
        throw std::invalid_argument("qwen21_lora: rank mismatch between lora_A and lora_B");
      }
      const auto tgt_e = static_cast<LoraTarget>(std::get<1>(kid));
      const int col_off = std::get<2>(kid);
      const int exp_in = (tgt_e == LoraTarget::mlp_out) ? 12288 : 4096;
      const int exp_out = (tgt_e == LoraTarget::gate_up) ? 24576 : 4096;
      if (in_dim != exp_in || col_off < 0 || col_off + out_dim > exp_out) {
        throw std::invalid_argument("qwen21_lora: LoRA shape out of bounds for target projection");
      }
      const float alpha = p.alpha ? read_scalar_f32(*p.alpha) : static_cast<float>(rank);
      const float scale = spec.strength * (alpha / static_cast<float>(rank));

      Pending item;
      item.block_idx = std::get<0>(kid);
      item.target = static_cast<LoraTarget>(std::get<1>(kid));
      item.out_col_offset = std::get<2>(kid);
      item.rank = rank;
      item.in_dim = in_dim;
      item.out_dim = out_dim;
      item.scale = scale;
      item.a_host = to_bf16_host(*p.a);
      item.b_host = to_bf16_host(*p.b);
      pending.push_back(std::move(item));

      report.loaded_tensors += 2 + (p.alpha ? 1 : 0);
      report.branch_count += 1;
      report.max_rank = std::max(report.max_rank, rank);
    }
  }

  if (pending.empty()) return report;

  Bump sz = Bump::measure();
  for (const auto& it : pending) {
    (void)sz.alloc<__nv_bfloat16>(it.a_host.size());
    (void)sz.alloc<__nv_bfloat16>(it.b_host.size());
  }
  storage.resize(sz.bytes());
  Bump alloc = Bump::over(storage.at(0), storage.capacity());

  for (const auto& it : pending) {
    auto* da = alloc.alloc<__nv_bfloat16>(it.a_host.size());
    auto* db = alloc.alloc<__nv_bfloat16>(it.b_host.size());
    CUDA_CHECK(cudaMemcpyAsync(da, it.a_host.data(), it.a_host.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(db, it.b_host.data(), it.b_host.size() * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream));
    LoraBranch br{};
    br.a = da;
    br.b = db;
    br.rank = it.rank;
    br.in_dim = it.in_dim;
    br.out_dim = it.out_dim;
    br.out_col_offset = it.out_col_offset;
    br.scale = it.scale;
    branches[static_cast<std::size_t>(it.block_idx)][static_cast<std::size_t>(it.target)].push_back(br);
  }

  gpu::sync_download(stream);
  return report;
}

void LoraStack::apply(int li, LoraTarget t, const __nv_bfloat16* x, __nv_bfloat16* y,
                      int rows, int y_stride, cudaStream_t stream) const {
  const auto& vec = branches[static_cast<std::size_t>(li)][static_cast<std::size_t>(t)];
  if (vec.empty() || rows <= 0) return;

  int max_r = 0;
  for (const auto& br : vec) max_r = std::max(max_r, br.rank);
  const std::size_t mid_bytes = static_cast<std::size_t>(rows) * static_cast<std::size_t>(max_r) * sizeof(__nv_bfloat16);
  auto& sc_mut = const_cast<Arena&>(scratch);
  if (sc_mut.capacity() < mid_bytes + 256) {
    if (sc_mut.capacity() > 0) gpu::sync_download(stream);
    sc_mut.resize(mid_bytes + 256);
  }
  auto* mid = reinterpret_cast<__nv_bfloat16*>(sc_mut.at(0));

  for (const auto& br : vec) {
    // Step 1: mid [rows, rank] = x [rows, in_dim] @ A^T [in_dim, rank]
    linear::DenseGemm g1{};
    g1.w = br.a;
    g1.x = x;
    g1.y = mid;
    g1.m = rows;
    g1.n = br.rank;
    g1.k = br.in_dim;
    g1.ab_type = CUDA_R_16BF;
    g1.cd_type = CUDA_R_16BF;
    g1.compute = CUBLAS_COMPUTE_32F;
    g1.alpha = 1.0f;
    g1.beta = 0.0f;
    g1.min_align = ((br.rank % 8) == 0 && (br.in_dim % 8) == 0) ? 16u : 0u;
    linear::dense_gemm(g1, stream);

    // Step 2: y[:, off : off + out_dim] += scale * (mid [rows, rank] @ B^T [rank, out_dim])
    linear::DenseGemm g2{};
    g2.w = br.b;
    g2.x = mid;
    g2.y = y + br.out_col_offset;
    g2.m = rows;
    g2.n = br.out_dim;
    g2.k = br.rank;
    g2.ab_type = CUDA_R_16BF;
    g2.cd_type = CUDA_R_16BF;
    g2.compute = CUBLAS_COMPUTE_32F;
    g2.ldy = y_stride;
    g2.alpha = br.scale;
    g2.beta = 1.0f;
    g2.min_align = ((br.rank % 8) == 0 && (br.out_dim % 8) == 0 && (br.out_col_offset % 8) == 0) ? 16u : 0u;
    linear::dense_gemm(g2, stream);
  }
}

}  // namespace h3::qwen21_dit
