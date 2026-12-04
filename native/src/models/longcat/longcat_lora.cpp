#include "models/longcat/longcat_lora.h"

#include "core/check.h"
#include "core/log.h"
#include "kernels/linear/blas.h"
#include "models/longcat/longcat_ops.h"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace h3::longcat {
namespace {

std::string strip_lora_prefix(std::string_view key) {
  for (std::string_view pfx : {"diffusion_model.", "model.diffusion_model.", "transformer.", "base_model.model."}) {
    if (key.starts_with(pfx)) key.remove_prefix(pfx.size());
  }
  return std::string(key);
}

std::size_t tensor_elems(const TensorView& v) {
  std::size_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::size_t>(d);
  return n;
}

}  // namespace

LoRAWeightSet load_lora_bf16(const std::filesystem::path& path, cudaStream_t stream) {
  LoRAWeightSet out;
  out.path = path;
  Safetensors sf(path);

  // Discover all unique module prefixes having .lora_down.weight
  struct RawMod {
    std::string raw_prefix;
    std::string down_key;
    std::string alpha_key;
    std::vector<std::string> up_keys;
  };
  std::unordered_map<std::string, RawMod> mods;

  for (const std::string& raw_name : sf.names()) {
    const std::string norm = strip_lora_prefix(raw_name);
    if (norm.ends_with(".lora_down.weight")) {
      const std::string mod = norm.substr(0, norm.size() - std::string_view(".lora_down.weight").size());
      auto& m = mods[mod];
      m.down_key = raw_name;
    } else if (norm.ends_with(".alpha_scale")) {
      const std::string mod = norm.substr(0, norm.size() - std::string_view(".alpha_scale").size());
      mods[mod].alpha_key = raw_name;
    } else if (norm.ends_with(".lora_up.weight")) {
      const std::string mod = norm.substr(0, norm.size() - std::string_view(".lora_up.weight").size());
      auto& m = mods[mod];
      if (m.up_keys.empty()) m.up_keys.resize(1);
      m.up_keys[0] = raw_name;
    } else if (const auto pos = norm.find(".lora_up.blocks."); pos != std::string::npos && norm.ends_with(".weight")) {
      const std::string mod = norm.substr(0, pos);
      const std::string idx_str = norm.substr(pos + 16, norm.size() - (pos + 16) - 7);
      const int bi = std::stoi(idx_str);
      auto& m = mods[mod];
      if (static_cast<int>(m.up_keys.size()) <= bi) m.up_keys.resize(static_cast<std::size_t>(bi + 1));
      m.up_keys[static_cast<std::size_t>(bi)] = raw_name;
    }
  }

  // First pass: calculate total BF16 GPU bytes
  std::size_t total_bytes = 0;
  for (const auto& [mod, m] : mods) {
    if (m.down_key.empty() || m.up_keys.empty()) continue;
    total_bytes += ((tensor_elems(sf.at(m.down_key)) * 2 + 255) / 256) * 256;
    for (const std::string& uk : m.up_keys) {
      if (uk.empty()) throw std::runtime_error("longcat lora: missing parallel lora_up block for " + mod);
      total_bytes += ((tensor_elems(sf.at(uk)) * 2 + 255) / 256) * 256;
    }
  }
  out.storage->reserve(total_bytes + 4096);

  std::vector<__nv_bfloat16> host_buf;
  for (const auto& [mod, m] : mods) {
    if (m.down_key.empty() || m.up_keys.empty()) continue;
    const TensorView& dv = sf.at(m.down_key);
    if (dv.shape.size() != 2) throw std::runtime_error("longcat lora: expected 2D lora_down for " + mod);

    LoRABranch br;
    br.num_blocks = static_cast<int>(m.up_keys.size());
    const int total_rank = static_cast<int>(dv.shape[0]);
    if (total_rank % br.num_blocks != 0)
      throw std::runtime_error("longcat lora: rank not divisible by num_blocks for " + mod);
    br.rank = total_rank / br.num_blocks;
    br.in_features = static_cast<int>(dv.shape[1]);

    if (!m.alpha_key.empty()) {
      float s = 0.5f;
      read_into(sf, m.alpha_key, &s, 1);
      br.alpha_scale = s;
    }

    const std::size_t d_elems = tensor_elems(dv);
    host_buf.resize(d_elems);
    read_into(sf, m.down_key, host_buf.data(), d_elems);
    br.down = static_cast<__nv_bfloat16*>(out.storage->alloc(d_elems * 2, 256));
    CUDA_CHECK(cudaMemcpyAsync(br.down, host_buf.data(), d_elems * 2, cudaMemcpyHostToDevice, stream));

    int total_out = 0;
    br.up.resize(static_cast<std::size_t>(br.num_blocks));
    for (int b = 0; b < br.num_blocks; ++b) {
      const TensorView& uv = sf.at(m.up_keys[static_cast<std::size_t>(b)]);
      if (uv.shape.size() != 2 || uv.shape[1] != br.rank)
        throw std::runtime_error("longcat lora: bad lora_up shape for " + mod);
      total_out += static_cast<int>(uv.shape[0]);
      const std::size_t u_elems = tensor_elems(uv);
      host_buf.resize(u_elems);
      read_into(sf, m.up_keys[static_cast<std::size_t>(b)], host_buf.data(), u_elems);
      br.up[static_cast<std::size_t>(b)] = static_cast<__nv_bfloat16*>(out.storage->alloc(u_elems * 2, 256));
      CUDA_CHECK(cudaMemcpyAsync(br.up[static_cast<std::size_t>(b)], host_buf.data(), u_elems * 2,
                                 cudaMemcpyHostToDevice, stream));
    }
    br.out_features = total_out;
    out.branches.emplace(mod, std::move(br));
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  sf.advise_dontneed();
  log("longcat", "loaded lora " + path.filename().string() + " modules=" + std::to_string(out.branches.size()) +
                     " vram_mb=" + std::to_string(total_bytes / (1024 * 1024)));
  return out;
}

void fold_lora_branch_into_f32(const LoRABranch& br, float* w_f32, int rows, int cols, float extra_scale,
                               float* scratch_f32, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  if (rows != br.out_features || cols != br.in_features)
    throw std::runtime_error("fold_lora_branch_into_f32: shape mismatch");
  const int blk_out = rows / br.num_blocks;
  const float scale = br.alpha_scale * extra_scale;
  float* u_f32 = scratch_f32;
  float* d_f32 = u_f32 + std::size_t(blk_out) * br.rank;

  for (int b = 0; b < br.num_blocks; ++b) {
    bf16_to_f32(br.up[static_cast<std::size_t>(b)], u_f32, std::size_t(blk_out) * br.rank, stream);
    bf16_to_f32(br.down + std::size_t(b) * br.rank * cols, d_f32, std::size_t(br.rank) * cols, stream);
    // W_block[blk_out, cols] += scale * U_b[blk_out, rank] @ D_b[rank, cols]
    linear::sgemm_rm(false, false, blk_out, cols, br.rank, scale, u_f32, br.rank, d_f32, cols, 1.0f,
                     w_f32 + std::size_t(b) * blk_out * cols, cols, false, blas_ws, blas_ws_bytes, stream);
  }
}

void apply_lora_branch_bf16(const LoRABranch& br, const __nv_bfloat16* x, __nv_bfloat16* y, int m,
                            float extra_scale, __nv_bfloat16* scratch_bf16, void* blas_ws,
                            std::size_t blas_ws_bytes, cudaStream_t stream) {
  if (m <= 0) return;
  const int total_rank = br.num_blocks * br.rank;
  const float scale = br.alpha_scale * extra_scale;

  // Step 1: h[m, total_rank] = x[m, in_features] @ down[total_rank, in_features]^T
  linear::DenseGemm g1;
  g1.w = br.down;
  g1.x = x;
  g1.y = scratch_bf16;
  g1.m = m;
  g1.n = total_rank;
  g1.k = br.in_features;
  g1.ab_type = CUDA_R_16BF;
  g1.cd_type = CUDA_R_16BF;
  g1.compute = CUBLAS_COMPUTE_32F;
  g1.alpha = 1.0f;
  g1.beta = 0.0f;
  g1.workspace = blas_ws;
  g1.workspace_bytes = blas_ws_bytes;
  linear::dense_gemm(g1, stream);

  // Step 2: for each block b: y[:, b*blk_out..] += scale * h[:, b*rank..] @ U_b[blk_out, rank]^T
  const int blk_out = br.out_features / br.num_blocks;
  for (int b = 0; b < br.num_blocks; ++b) {
    linear::DenseGemm g2;
    g2.w = br.up[static_cast<std::size_t>(b)];
    g2.x = scratch_bf16 + std::size_t(b) * br.rank;
    g2.y = y + std::size_t(b) * blk_out;
    g2.m = m;
    g2.n = blk_out;
    g2.k = br.rank;
    g2.ldx = total_rank;
    g2.ldy = br.out_features;
    g2.ab_type = CUDA_R_16BF;
    g2.cd_type = CUDA_R_16BF;
    g2.compute = CUBLAS_COMPUTE_32F;
    g2.alpha = scale;
    g2.beta = 1.0f;
    g2.workspace = blas_ws;
    g2.workspace_bytes = blas_ws_bytes;
    linear::dense_gemm(g2, stream);
  }
}

}  // namespace h3::longcat
