#include "models/ltx23/ltx23_dit.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/gguf.h"
#include "core/math.h"
#include "core/os.h"
#include "core/ring.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::ltx23 {
namespace {

struct TensorSpec {
  std::size_t offset = 0;
  std::size_t bytes = 0;
  std::size_t scale_offset = 0;  // Used only for INT8 ConvRot scales
  ops::WeightFormat format = ops::WeightFormat::bf16;
  float weight_scale = 1.0f;
  int rows = 0;
  int cols = 0;
};

struct LinearSpec {
  TensorSpec weight;
  TensorSpec bias;
  bool has_bias = false;
  std::string canonical_name;
};

struct AttnBlockSpec {
  LinearSpec q, k, v, out, gate;
  TensorSpec q_norm, k_norm;
  bool has_gate = false;
};

struct FfnBlockSpec {
  LinearSpec fc1, fc2;
};

struct TransformerBlockSpec {
  int index = 0;
  TensorSpec scale_shift_table;          // F32 [9, 4096]
  TensorSpec prompt_scale_shift_table;   // F32 [2, 4096]
  TensorSpec audio_scale_shift_table;    // F32 [9, 2048]
  TensorSpec audio_prompt_table;         // F32 [2, 2048]
  TensorSpec ca_video_table;             // F32 [5, 4096]
  TensorSpec ca_audio_table;             // F32 [5, 2048]
  AttnBlockSpec attn1, attn2;
  AttnBlockSpec audio_attn1, audio_attn2;
  AttnBlockSpec a2v_attn, v2a_attn;
  FfnBlockSpec ff, audio_ff;
  std::size_t total_bytes = 0;
  bool resident = false;
  std::size_t resident_offset = 0;
  int stream_index = -1;
};

struct AdalnSpec {
  LinearSpec lin1, lin2, proj;
};

class WeightReader {
 public:
  WeightReader(const std::filesystem::path& path) {
    const std::string ext = path.extension().string();
    if (ext == ".gguf" || ext == ".GGUF") {
      gf_ = std::make_unique<gguf::GgufFile>(path);
    } else {
      st_ = std::make_unique<Safetensors>(path);
    }
  }

  bool is_gguf() const noexcept { return gf_ != nullptr; }

  std::string resolve(std::string_view canonical) const {
    const std::string p1 = "model.diffusion_model." + std::string(canonical);
    const std::string p2 = "diffusion_model." + std::string(canonical);
    const std::string p3(canonical);
    for (const std::string& cand : {p1, p2, p3}) {
      if (has_raw(cand)) return cand;
    }
    throw std::runtime_error("ltx23 dit: missing tensor '" + std::string(canonical) + "'");
  }

  bool has_canon(std::string_view canonical) const {
    const std::string p1 = "model.diffusion_model." + std::string(canonical);
    const std::string p2 = "diffusion_model." + std::string(canonical);
    return has_raw(p1) || has_raw(p2) || has_raw(std::string(canonical));
  }

  static std::size_t tv_numel(const TensorView& tv) {
    std::size_t n = 1;
    for (std::int64_t d : tv.shape) n *= static_cast<std::size_t>(d);
    return n;
  }

  TensorSpec inspect(const std::string& raw_key, bool force_f32, DitPrecision requested_prec,
                     bool quantizable_2d, int exp_rows = -1, int exp_cols = -1) const {
    TensorSpec s;
    if (st_) {
      const auto& tv = st_->at(raw_key);
      if (tv.shape.size() == 2) {
        s.rows = static_cast<int>(tv.shape[0]);
        s.cols = static_cast<int>(tv.shape[1]);
      } else if (tv.shape.size() == 1) {
        s.rows = static_cast<int>(tv.shape[0]);
        s.cols = 1;
      } else {
        throw std::runtime_error("ltx23 dit: expected 1D or 2D tensor '" + raw_key + "'");
      }
      if ((exp_rows > 0 && s.rows != exp_rows) || (exp_cols > 0 && s.cols != exp_cols) || s.rows <= 0 || s.cols <= 0) {
        throw std::runtime_error("ltx23 dit: tensor '" + raw_key + "' shape mismatch (got " + std::to_string(s.rows) +
                                 "x" + std::to_string(s.cols) + ")");
      }
      if (tv.dtype == Dtype::f8_e4m3) {
        std::string scale_k = raw_key;
        if (scale_k.size() > 7 && scale_k.ends_with(".weight")) {
          scale_k.replace(scale_k.size() - 7, 7, ".weight_scale");
          if (st_->has(scale_k)) {
            const auto& sw = st_->at(scale_k);
            const std::size_t s_numel = tv_numel(sw);
            if (s_numel != 1 || !(sw.shape.empty() || (sw.shape.size() == 1 && sw.shape[0] == 1))) {
              throw std::runtime_error("ltx23 dit: expected scalar weight_scale for '" + raw_key + "'");
            }
            const auto sv = read_as<float>(*st_, scale_k);
            if (sv.size() != 1 || !std::isfinite(sv[0]) || sv[0] <= 0.0f) {
              throw std::runtime_error("ltx23 dit: invalid weight_scale for '" + raw_key + "'");
            }
            s.weight_scale = sv[0];
          }
        }
      }
      if (force_f32) {
        s.bytes = tv_numel(tv) * sizeof(float);
        return s;
      }
      if (quantizable_2d && requested_prec == DitPrecision::int8_convrot && tv.shape.size() == 2) {
        s.format = ops::WeightFormat::i8_convrot;
        s.bytes = static_cast<std::size_t>(s.rows) * s.cols;
        return s;
      }
      if (tv.dtype == Dtype::f8_e4m3 && requested_prec != DitPrecision::bf16) {
        s.format = ops::WeightFormat::f8_e4m3;
        s.bytes = tv.bytes;
        return s;
      }
      s.format = ops::WeightFormat::bf16;
      s.bytes = tv_numel(tv) * sizeof(__nv_bfloat16);
      return s;
    }

    if (requested_prec == DitPrecision::fp8) {
      throw std::invalid_argument("ltx23 dit: precision=fp8 is unsupported for GGUF checkpoints");
    }
    const auto& ti = gf_->tensor(raw_key);
    if (ti.shape.size() == 2) {
      s.rows = static_cast<int>(ti.shape[0]);
      s.cols = static_cast<int>(ti.shape[1]);
    } else if (ti.shape.size() == 1) {
      s.rows = static_cast<int>(ti.shape[0]);
      s.cols = 1;
    } else {
      throw std::runtime_error("ltx23 dit: expected 1D or 2D GGUF tensor '" + raw_key + "'");
    }
    if ((exp_rows > 0 && s.rows != exp_rows) || (exp_cols > 0 && s.cols != exp_cols) || s.rows <= 0 || s.cols <= 0) {
      throw std::runtime_error("ltx23 dit: GGUF tensor '" + raw_key + "' shape mismatch (got " +
                               std::to_string(s.rows) + "x" + std::to_string(s.cols) + ")");
    }
    if (force_f32) {
      s.bytes = std::size_t(ti.numel()) * sizeof(float);
      return s;
    }
    if (quantizable_2d && requested_prec == DitPrecision::int8_convrot && ti.shape.size() == 2) {
      s.format = ops::WeightFormat::i8_convrot;
      s.bytes = static_cast<std::size_t>(s.rows) * s.cols;
      return s;
    }
    switch (ti.raw_type) {
      case static_cast<std::uint32_t>(gguf::TensorType::q8_0):
        s.format = ops::WeightFormat::gguf_q8_0;
        s.bytes = ti.bytes;
        return s;
      case static_cast<std::uint32_t>(gguf::TensorType::q4_k):
        s.format = ops::WeightFormat::gguf_q4_k;
        s.bytes = ti.bytes;
        return s;
      case static_cast<std::uint32_t>(gguf::TensorType::q5_k):
        s.format = ops::WeightFormat::gguf_q5_k;
        s.bytes = ti.bytes;
        return s;
      case static_cast<std::uint32_t>(gguf::TensorType::q6_k):
        s.format = ops::WeightFormat::gguf_q6_k;
        s.bytes = ti.bytes;
        return s;
      default:
        s.format = ops::WeightFormat::bf16;
        s.bytes = std::size_t(ti.numel()) * sizeof(__nv_bfloat16);
        return s;
    }
  }

  void copy_f32(const std::string& raw_key, std::byte* dst) const {
    if (st_) {
      const auto& tv = st_->at(raw_key);
      read_into(*st_, raw_key, reinterpret_cast<float*>(dst), tv_numel(tv));
    } else {
      const auto vec = gf_->read_f32(raw_key);
      std::memcpy(dst, vec.data(), vec.size() * sizeof(float));
    }
  }

  void copy_weight_native(const std::string& raw_key, const TensorSpec& s, std::byte* dst, Arena& quant_tmp,
                          cudaStream_t stream) const {
    if (s.format == ops::WeightFormat::i8_convrot) {
      // Quantize via H2D temporary buffer + linear::int8::quantize_weight -> D2H or direct GPU!
      std::vector<float> host_f32(std::size_t(s.rows) * s.cols);
      copy_f32_dequant(raw_key, s.weight_scale, host_f32);
      const std::size_t need = round_up(host_f32.size() * sizeof(float), std::size_t(256)) +
                               round_up(std::size_t(s.rows) * s.cols, std::size_t(256)) +
                               round_up(std::size_t(s.rows) * sizeof(float), std::size_t(256));
      if (quant_tmp.capacity() < need) quant_tmp.resize(need);
      auto* d_f32 = reinterpret_cast<float*>(quant_tmp.at(0));
      auto* d_codes = quant_tmp.at(round_up(host_f32.size() * sizeof(float), std::size_t(256)));
      auto* d_scale = reinterpret_cast<float*>(quant_tmp.at(
          round_up(host_f32.size() * sizeof(float), std::size_t(256)) +
          round_up(std::size_t(s.rows) * s.cols, std::size_t(256))));
      CUDA_CHECK(cudaMemcpyAsync(d_f32, host_f32.data(), host_f32.size() * sizeof(float), cudaMemcpyHostToDevice,
                                 stream));
      linear::Weight lw;
      lw.codes = d_codes;
      lw.scale = d_scale;
      lw.rows = s.rows;
      lw.cols = s.cols;
      linear::int8::quantize_weight(d_f32, std::nullopt, lw, stream);
      CUDA_CHECK(cudaMemcpyAsync(dst, d_codes, std::size_t(s.rows) * s.cols, cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(dst + (s.scale_offset - s.offset), d_scale, std::size_t(s.rows) * sizeof(float),
                                 cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      return;
    }

    if (st_) {
      const auto& tv = st_->at(raw_key);
      if ((s.format == ops::WeightFormat::f8_e4m3 && tv.dtype == Dtype::f8_e4m3) ||
          (s.format == ops::WeightFormat::bf16 && tv.dtype == Dtype::bf16)) {
        std::memcpy(dst, tv.data, s.bytes);
        return;
      }
      std::vector<float> tmp(tv_numel(tv));
      read_into(*st_, raw_key, tmp.data(), tmp.size());
      if (s.weight_scale != 1.0f) {
        for (float& v : tmp) v *= s.weight_scale;
      }
      auto* d16 = reinterpret_cast<__nv_bfloat16*>(dst);
      for (std::size_t i = 0; i < tmp.size(); ++i) d16[i] = __float2bfloat16_rn(tmp[i]);
      return;
    }

    const auto& ti = gf_->tensor(raw_key);
    if (s.format == ops::WeightFormat::gguf_q8_0 || s.format == ops::WeightFormat::gguf_q4_k ||
        s.format == ops::WeightFormat::gguf_q5_k || s.format == ops::WeightFormat::gguf_q6_k) {
      std::memcpy(dst, ti.data, s.bytes);
      return;
    }
    if (ti.raw_type == static_cast<std::uint32_t>(gguf::TensorType::bf16)) {
      std::memcpy(dst, ti.data, s.bytes);
      return;
    }
    const auto vec = gf_->read_f32(raw_key);
    auto* d16 = reinterpret_cast<__nv_bfloat16*>(dst);
    for (std::size_t i = 0; i < vec.size(); ++i) d16[i] = __float2bfloat16_rn(vec[i]);
  }

  void advise_dontneed() const noexcept {
    if (st_) st_->advise_dontneed();
  }

 private:
  bool has_raw(const std::string& key) const { return st_ ? st_->has(key) : gf_->has_tensor(key); }

  void copy_f32_dequant(const std::string& raw_key, float scale, std::vector<float>& out) const {
    if (st_) {
      read_into(*st_, raw_key, out.data(), out.size());
      if (scale != 1.0f) {
        for (float& v : out) v *= scale;
      }
    } else {
      out = gf_->read_f32(raw_key);
    }
  }

  std::unique_ptr<Safetensors> st_;
  std::unique_ptr<gguf::GgufFile> gf_;
};

template <class Fn>
void for_each_block_tensor(TransformerBlockSpec& blk, const DitConfig& dc, Fn&& fn) {
  const std::string b = "transformer_blocks." + std::to_string(blk.index) + ".";
  const int vdim = dc.video_dim;
  const int adim = dc.audio_dim;
  const int ca_dim = dc.audio_cross_attention_dim;
  auto visit_lin = [&](LinearSpec& l, std::string_view sub, bool quant, int r, int c) {
    l.canonical_name = b + std::string(sub);
    fn(l.weight, l.canonical_name + ".weight", false, quant, nullptr, r, c);
    fn(l.bias, l.canonical_name + ".bias", false, false, &l.has_bias, r, 1);
  };
  auto visit_attn = [&](AttnBlockSpec& a, std::string_view sub, int q_r, int q_c, int kv_r, int kv_c, int o_r, int o_c,
                        int n_heads) {
    const std::string ap = std::string(sub) + ".";
    visit_lin(a.q, ap + "to_q", true, q_r, q_c);
    visit_lin(a.k, ap + "to_k", true, kv_r, kv_c);
    visit_lin(a.v, ap + "to_v", true, kv_r, kv_c);
    visit_lin(a.out, ap + "to_out.0", true, o_r, o_c);
    fn(a.q_norm, b + ap + "q_norm.weight", false, false, nullptr, q_r, 1);
    fn(a.k_norm, b + ap + "k_norm.weight", false, false, nullptr, kv_r, 1);
    if (a.has_gate) visit_lin(a.gate, ap + "to_gate_logits", false, n_heads, q_c);
  };

  fn(blk.scale_shift_table, b + "scale_shift_table", true, false, nullptr, 9, vdim);
  fn(blk.prompt_scale_shift_table, b + "prompt_scale_shift_table", true, false, nullptr, 2, vdim);
  fn(blk.audio_scale_shift_table, b + "audio_scale_shift_table", true, false, nullptr, 9, adim);
  fn(blk.audio_prompt_table, b + "audio_prompt_scale_shift_table", true, false, nullptr, 2, adim);
  fn(blk.ca_video_table, b + "scale_shift_table_a2v_ca_video", true, false, nullptr, 5, vdim);
  fn(blk.ca_audio_table, b + "scale_shift_table_a2v_ca_audio", true, false, nullptr, 5, adim);

  visit_attn(blk.attn1, "attn1", vdim, vdim, vdim, vdim, vdim, vdim, dc.video_heads);
  visit_attn(blk.attn2, "attn2", vdim, vdim, vdim, vdim, vdim, vdim, dc.video_heads);
  visit_attn(blk.audio_attn1, "audio_attn1", adim, adim, adim, adim, adim, adim, dc.audio_heads);
  visit_attn(blk.audio_attn2, "audio_attn2", adim, adim, adim, adim, adim, adim, dc.audio_heads);
  visit_attn(blk.a2v_attn, "audio_to_video_attn", ca_dim, vdim, ca_dim, adim, vdim, ca_dim, dc.audio_heads);
  visit_attn(blk.v2a_attn, "video_to_audio_attn", ca_dim, adim, ca_dim, vdim, adim, ca_dim, dc.audio_heads);

  visit_lin(blk.ff.fc1, "ff.net.0.proj", true, vdim * 4, vdim);
  visit_lin(blk.ff.fc2, "ff.net.2", true, vdim, vdim * 4);
  visit_lin(blk.audio_ff.fc1, "audio_ff.net.0.proj", true, adim * 4, adim);
  visit_lin(blk.audio_ff.fc2, "audio_ff.net.2", true, adim, adim * 4);
}

ops::LinearWeight make_lw(const std::byte* base, const LinearSpec& spec) {
  ops::LinearWeight lw;
  lw.data = base + spec.weight.offset;
  lw.bias = spec.has_bias ? reinterpret_cast<const __nv_bfloat16*>(base + spec.bias.offset) : nullptr;
  lw.format = spec.weight.format;
  lw.weight_scale = spec.weight.weight_scale;
  lw.rows = spec.weight.rows;
  lw.cols = spec.weight.cols;
  if (lw.format == ops::WeightFormat::i8_convrot) {
    lw.i8_w.codes = const_cast<std::byte*>(base + spec.weight.offset);
    lw.i8_w.scale = reinterpret_cast<float*>(const_cast<std::byte*>(base + spec.weight.scale_offset));
    lw.i8_w.bias = lw.bias;
    lw.i8_w.rows = lw.rows;
    lw.i8_w.cols = lw.cols;
  }
  return lw;
}

std::span<const ops::LoraDelta> get_loras(const LoraDeviceStack* st, const std::string& canon) {
  return st ? st->deltas_for(canon) : std::span<const ops::LoraDelta>{};
}

}  // namespace

struct AvDitModel::Impl {
  Ltx23ModelConfig cfg;
  DitPrecision active_prec = DitPrecision::bf16;

  // Outer fixed weights (always GPU resident in outer_arena).
  Arena outer_arena;
  LinearSpec patchify_proj, proj_out, audio_patchify_proj, audio_proj_out;
  TensorSpec scale_shift_table, audio_scale_shift_table;  // F32 [2, 4096], [2, 2048]
  AdalnSpec adaln_v, adaln_a, adaln_vp, adaln_ap, adaln_ca_v, adaln_ca_a, adaln_a2v_gate, adaln_v2a_gate;

  // Transformer blocks: first `resident_count` reside on GPU; remainder stream from Pinned host via 2-slot Ring.
  std::vector<TransformerBlockSpec> blocks;
  int resident_count = 0;
  std::size_t resident_vram = 0;
  Arena resident_arena;
  std::unique_ptr<Pinned> stream_pinned;
  Pieces stream_pieces;
  Arena scratch_arena;
  std::unordered_map<std::string, std::pair<int, int>> linear_shapes;

  void record_linear_shape(const std::string& canon, const TensorSpec& s) {
    constexpr std::string_view k_sfx = ".weight";
    if (canon.size() > k_sfx.size() && canon.ends_with(k_sfx)) {
      linear_shapes.emplace(canon.substr(0, canon.size() - k_sfx.size()), std::pair<int, int>{s.rows, s.cols});
    }
  }

  void load(const std::filesystem::path& path, const Ltx23ModelConfig& c, DitPrecision requested_prec,
            std::size_t vram_budget_bytes) {
    cfg = c;
    WeightReader wr(path);
    Arena q_tmp;
    cudaStream_t stream = nullptr;

    auto inspect_opt_lin = [&](LinearSpec& ls, const std::string& canon, std::size_t& off, bool quant, int exp_r,
                               int exp_c) {
      ls.canonical_name = canon;
      const std::string wk = wr.resolve(canon + ".weight");
      ls.weight = wr.inspect(wk, false, requested_prec, quant, exp_r, exp_c);
      linear_shapes.emplace(canon, std::pair<int, int>{ls.weight.rows, ls.weight.cols});
      off = round_up(off, std::size_t(256));
      ls.weight.offset = off;
      off += ls.weight.bytes;
      if (ls.weight.format == ops::WeightFormat::i8_convrot) {
        off = round_up(off, std::size_t(256));
        ls.weight.scale_offset = off;
        off += static_cast<std::size_t>(ls.weight.rows) * sizeof(float);
      }
      if (wr.has_canon(canon + ".bias")) {
        const std::string bk = wr.resolve(canon + ".bias");
        ls.bias = wr.inspect(bk, false, DitPrecision::bf16, false, exp_r, 1);
        off = round_up(off, std::size_t(256));
        ls.bias.offset = off;
        off += ls.bias.bytes;
        ls.has_bias = true;
      }
    };
    auto inspect_adaln = [&](AdalnSpec& ad, const std::string& pfx, int dim, int mult, std::size_t& off) {
      inspect_opt_lin(ad.lin1, pfx + ".emb.timestep_embedder.linear_1", off, false, dim, 256);
      inspect_opt_lin(ad.lin2, pfx + ".emb.timestep_embedder.linear_2", off, false, dim, dim);
      inspect_opt_lin(ad.proj, pfx + ".linear", off, false, dim * mult, dim);
    };

    const int vdim_c = cfg.dit.video_dim;
    const int adim_c = cfg.dit.audio_dim;
    std::size_t outer_bytes = 0;
    inspect_opt_lin(patchify_proj, "patchify_proj", outer_bytes, false, vdim_c, cfg.dit.in_channels);
    inspect_opt_lin(proj_out, "proj_out", outer_bytes, false, cfg.dit.in_channels, vdim_c);
    inspect_opt_lin(audio_patchify_proj, "audio_patchify_proj", outer_bytes, false, adim_c, cfg.dit.audio_in_channels);
    inspect_opt_lin(audio_proj_out, "audio_proj_out", outer_bytes, false, cfg.dit.audio_in_channels, adim_c);
    {
      const std::string sk = wr.resolve("scale_shift_table");
      scale_shift_table = wr.inspect(sk, true, DitPrecision::bf16, false, 2, vdim_c);
      outer_bytes = round_up(outer_bytes, std::size_t(256));
      scale_shift_table.offset = outer_bytes;
      outer_bytes += scale_shift_table.bytes;

      const std::string ask = wr.resolve("audio_scale_shift_table");
      audio_scale_shift_table = wr.inspect(ask, true, DitPrecision::bf16, false, 2, adim_c);
      outer_bytes = round_up(outer_bytes, std::size_t(256));
      audio_scale_shift_table.offset = outer_bytes;
      outer_bytes += audio_scale_shift_table.bytes;
    }
    inspect_adaln(adaln_v, "adaln_single", vdim_c, 9, outer_bytes);
    inspect_adaln(adaln_a, "audio_adaln_single", adim_c, 9, outer_bytes);
    inspect_adaln(adaln_vp, "prompt_adaln_single", vdim_c, 2, outer_bytes);
    inspect_adaln(adaln_ap, "audio_prompt_adaln_single", adim_c, 2, outer_bytes);
    inspect_adaln(adaln_ca_v, "av_ca_video_scale_shift_adaln_single", vdim_c, 4, outer_bytes);
    inspect_adaln(adaln_ca_a, "av_ca_audio_scale_shift_adaln_single", adim_c, 4, outer_bytes);
    inspect_adaln(adaln_a2v_gate, "av_ca_a2v_gate_adaln_single", vdim_c, 1, outer_bytes);
    inspect_adaln(adaln_v2a_gate, "av_ca_v2a_gate_adaln_single", adim_c, 1, outer_bytes);
    outer_bytes = round_up(outer_bytes + 4096u, std::size_t(256));

    std::vector<std::byte> outer_host(outer_bytes, std::byte{0});
    auto stage_lin = [&](const LinearSpec& ls, std::byte* base) {
      wr.copy_weight_native(wr.resolve(ls.canonical_name + ".weight"), ls.weight, base + ls.weight.offset, q_tmp, stream);
      if (ls.has_bias) {
        wr.copy_weight_native(wr.resolve(ls.canonical_name + ".bias"), ls.bias, base + ls.bias.offset, q_tmp, stream);
      }
    };
    auto stage_adaln = [&](const AdalnSpec& ad, std::byte* base) {
      stage_lin(ad.lin1, base);
      stage_lin(ad.lin2, base);
      stage_lin(ad.proj, base);
    };
    stage_lin(patchify_proj, outer_host.data());
    stage_lin(proj_out, outer_host.data());
    stage_lin(audio_patchify_proj, outer_host.data());
    stage_lin(audio_proj_out, outer_host.data());
    wr.copy_f32(wr.resolve("scale_shift_table"), outer_host.data() + scale_shift_table.offset);
    wr.copy_f32(wr.resolve("audio_scale_shift_table"), outer_host.data() + audio_scale_shift_table.offset);
    stage_adaln(adaln_v, outer_host.data());
    stage_adaln(adaln_a, outer_host.data());
    stage_adaln(adaln_vp, outer_host.data());
    stage_adaln(adaln_ap, outer_host.data());
    stage_adaln(adaln_ca_v, outer_host.data());
    stage_adaln(adaln_ca_a, outer_host.data());
    stage_adaln(adaln_a2v_gate, outer_host.data());
    stage_adaln(adaln_v2a_gate, outer_host.data());

    outer_arena.resize(outer_bytes);
    CUDA_CHECK(cudaMemcpyAsync(outer_arena.at(0), outer_host.data(), outer_bytes, cudaMemcpyHostToDevice, stream));
    gpu::sync_setup(stream);

    // Inspect all 48 blocks to measure exact residency split.
    blocks.resize(static_cast<std::size_t>(cfg.dit.num_layers));
    std::size_t max_blk_bytes = 0;
    for (int i = 0; i < cfg.dit.num_layers; ++i) {
      auto& blk = blocks[static_cast<std::size_t>(i)];
      blk.index = i;
      blk.attn1.has_gate = cfg.dit.gated_attention;
      blk.attn2.has_gate = cfg.dit.gated_attention;
      blk.audio_attn1.has_gate = cfg.dit.gated_attention;
      blk.audio_attn2.has_gate = cfg.dit.gated_attention;
      blk.a2v_attn.has_gate = cfg.dit.gated_attention;
      blk.v2a_attn.has_gate = cfg.dit.gated_attention;
      std::size_t off = 0;
      for_each_block_tensor(blk, cfg.dit,
                            [&](TensorSpec& t, const std::string& canon, bool f32, bool quant,
                                bool* present_flag, int exp_r, int exp_c) {
                              if (present_flag != nullptr) {
                                if (!wr.has_canon(canon)) {
                                  *present_flag = false;
                                  return;
                                }
                                *present_flag = true;
                              }
                              t = wr.inspect(wr.resolve(canon), f32, requested_prec, quant, exp_r, exp_c);
                              record_linear_shape(canon, t);
                              off = round_up(off, std::size_t(256));
                              t.offset = off;
                              off += t.bytes;
                              if (t.format == ops::WeightFormat::i8_convrot) {
                                off = round_up(off, std::size_t(256));
                                t.scale_offset = off;
                                off += static_cast<std::size_t>(t.rows) * sizeof(float);
                              }
                            });
      blk.total_bytes = round_up(off, std::size_t(256));
      max_blk_bytes = std::max(max_blk_bytes, blk.total_bytes);
    }

    if (requested_prec != DitPrecision::auto_detect) active_prec = requested_prec;
    else if (wr.is_gguf()) active_prec = DitPrecision::gguf_native;
    else {
      const bool has_fp8 = std::any_of(blocks.begin(), blocks.end(), [](const TransformerBlockSpec& b) {
        return b.attn1.q.weight.format == ops::WeightFormat::f8_e4m3;
      });
      active_prec = has_fp8 ? DitPrecision::fp8 : DitPrecision::bf16;
    }

    // Query free VRAM cleanly and reserve headroom for activations + LoRAs + ring slots.
    std::size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    if (vram_budget_bytes > 0) {
      free_vram = std::min(free_vram, vram_budget_bytes > outer_bytes ? (vram_budget_bytes - outer_bytes) : 0);
    }
    constexpr std::size_t k_act_headroom = std::size_t(3600) << 20;  // 3.6 GiB headroom for activations/LoRAs
    std::size_t total_all_blocks = 0;
    for (const auto& b : blocks) total_all_blocks += b.total_bytes;

    std::size_t avail_for_resident = 0;
    if (free_vram > total_all_blocks + k_act_headroom) {
      avail_for_resident = total_all_blocks;
    } else if (free_vram > k_act_headroom + max_blk_bytes * 2u) {
      avail_for_resident = free_vram - k_act_headroom - max_blk_bytes * 2u;
    }

    resident_count = 0;
    resident_vram = 0;
    bool admit_resident = true;
    int next_stream_idx = 0;
    for (auto& b : blocks) {
      if (admit_resident && resident_vram + b.total_bytes <= avail_for_resident) {
        b.resident = true;
        b.resident_offset = resident_vram;
        b.stream_index = -1;
        resident_vram += b.total_bytes;
        ++resident_count;
      } else {
        admit_resident = false;
        b.resident = false;
        b.stream_index = next_stream_idx++;
      }
    }

    const int streamed_count = cfg.dit.num_layers - resident_count;
    if (next_stream_idx != streamed_count) {
      throw std::runtime_error("ltx23 dit: internal Ring index mismatch");
    }
    if (resident_vram > 0) {
      resident_arena.resize(resident_vram);
      std::vector<std::byte> host_stage(max_blk_bytes);
      for (int i = 0; i < resident_count; ++i) {
        auto& blk = blocks[static_cast<std::size_t>(i)];
        for_each_block_tensor(blk, cfg.dit,
                              [&](const TensorSpec& t, const std::string& canon, bool f32, bool,
                                  bool* present_flag, int, int) {
                                if (present_flag != nullptr && !*present_flag) return;
                                if (f32) wr.copy_f32(wr.resolve(canon), host_stage.data() + t.offset);
                                else wr.copy_weight_native(wr.resolve(canon), t, host_stage.data() + t.offset, q_tmp,
                                                           stream);
                              });
        CUDA_CHECK(cudaMemcpyAsync(resident_arena.at(blk.resident_offset), host_stage.data(), blk.total_bytes,
                                   cudaMemcpyHostToDevice, stream));
        gpu::sync_setup(stream);
      }
    }

    stream_pieces.copies.clear();
    stream_pieces.slot_bytes = 0;
    if (streamed_count > 0) {
      wr.advise_dontneed();
      stream_pieces.slot_bytes = max_blk_bytes;
      const std::size_t total_pinned = max_blk_bytes * static_cast<std::size_t>(streamed_count);
      const std::size_t host_avail = os::host_mem_available_bytes();
      if (host_avail > 0 && host_avail < total_pinned + (std::size_t(512) << 20)) {
        throw std::runtime_error("ltx23 dit: insufficient host RAM for streamed blocks (" +
                                 std::to_string(total_pinned >> 20) + " MiB)");
      }
      stream_pinned = try_pin(total_pinned);
      stream_pieces.copies.resize(static_cast<std::size_t>(streamed_count));
      for (int s_idx = 0; s_idx < streamed_count; ++s_idx) {
        auto& blk = blocks[static_cast<std::size_t>(resident_count + s_idx)];
        if (blk.resident || blk.stream_index != s_idx) {
          throw std::runtime_error("ltx23 dit: streamed block prefix invariant violated");
        }
        std::byte* blk_host = stream_pinned->data() + std::size_t(s_idx) * max_blk_bytes;
        for_each_block_tensor(blk, cfg.dit,
                              [&](const TensorSpec& t, const std::string& canon, bool f32, bool,
                                  bool* present_flag, int, int) {
                                if (present_flag != nullptr && !*present_flag) return;
                                if (f32) wr.copy_f32(wr.resolve(canon), blk_host + t.offset);
                                else wr.copy_weight_native(wr.resolve(canon), t, blk_host + t.offset, q_tmp, stream);
                              });
        stream_pieces.copies[static_cast<std::size_t>(s_idx)].push_back(Copy{blk_host, 0, blk.total_bytes});
      }
    }
  }

  DitForwardOutput forward(const DitForwardInput& in, const LoraDeviceStack* loras, cudaStream_t stream) {
    const int vt = in.v_tokens;
    const int at = in.a_tokens;
    const int vdim = cfg.dit.video_dim;
    const int adim = cfg.dit.audio_dim;
    const int ca_dim = cfg.dit.audio_cross_attention_dim;
    const int v_ff = vdim * 4;
    const int a_ff = adim * 4;
    const int v_ctx_len = std::max(1, in.v_context_len);
    const int a_ctx_len = std::max(1, in.a_context_len);
    const int max_tok = std::max({vt, at, v_ctx_len, a_ctx_len});

    // Check CompressedTimestep eligibility (when all token timesteps match, AdaLN computes m=1 instead of m=N).
    auto check_uniform = [](const float* ts, int count, float& val_max) -> bool {
      if (count <= 0) {
        val_max = 0.0f;
        return true;
      }
      float vmin = ts[0], vmax = ts[0];
      for (int i = 1; i < count; ++i) {
        vmin = std::min(vmin, ts[i]);
        vmax = std::max(vmax, ts[i]);
      }
      val_max = vmax;
      return (vmax - vmin) <= 1e-6f;
    };
    float v_max_t = 0.0f, a_max_t = 0.0f;
    const bool v_uniform = check_uniform(in.video_timesteps, vt, v_max_t);
    const bool a_uniform = check_uniform(in.audio_timesteps, at, a_max_t);
    const int v_mod_rows = v_uniform ? 1 : vt;
    const int a_mod_rows = a_uniform ? 1 : at;

    const std::size_t attn_v_ws = ops::attention_scratch_bytes(vt, vt, cfg.dit.video_heads, cfg.dit.video_head_dim);
    const std::size_t attn_vp_ws =
        ops::attention_scratch_bytes(vt, v_ctx_len, cfg.dit.video_heads, cfg.dit.video_head_dim);
    const std::size_t attn_a_ws = ops::attention_scratch_bytes(at, at, cfg.dit.audio_heads, cfg.dit.audio_head_dim);
    const std::size_t attn_ap_ws =
        ops::attention_scratch_bytes(at, a_ctx_len, cfg.dit.audio_heads, cfg.dit.audio_head_dim);
    const std::size_t attn_ca_ws =
        ops::attention_scratch_bytes(std::max(vt, at), std::max(vt, at), cfg.dit.audio_heads,
                                     cfg.dit.audio_cross_attention_dim / cfg.dit.audio_heads);
    const std::size_t max_attn_ws = std::max({attn_v_ws, attn_vp_ws, attn_a_ws, attn_ap_ws, attn_ca_ws});
    const std::size_t max_w_elems =
        (loras && !loras->empty()) ? std::max(std::size_t(v_ff) * vdim, std::size_t(9) * vdim * vdim)
                                   : std::size_t(v_ff) * vdim;  // 128 MiB default, 288 MiB when merging adaln_v LoRA
    const std::size_t ring_bytes = stream_pieces.slot_bytes * 2u;
    const std::size_t blas_ws_bytes = std::size_t(32) << 20;
    const int max_lora_rank = loras ? std::max(1, loras->max_rank()) : 1;
    const std::size_t f32_out_elems = std::size_t(512) * 1024u;  // 2 MiB: covers m=1 AdaLN & small-M parity without BF16 epilogue drift
    const std::size_t lora_f32_elems = (loras && !loras->empty()) ? (std::size_t(8) << 20) : 0u;
    const std::size_t i8_act_bytes =
        (active_prec == DitPrecision::int8_convrot)
            ? std::max({
                  linear::int8::coded_bytes(linear::Input::plain, vt, v_ff),
                  linear::int8::coded_bytes(linear::Input::plain, vt, vdim),
                  linear::int8::coded_bytes(linear::Input::plain, v_ctx_len, vdim),
                  linear::int8::coded_bytes(linear::Input::plain, at, a_ff),
                  linear::int8::coded_bytes(linear::Input::plain, at, adim),
                  linear::int8::coded_bytes(linear::Input::plain, a_ctx_len, adim),
                  linear::int8::coded_bytes(linear::Input::plain, std::max(vt, at), ca_dim),
                  linear::int8::coded_bytes(linear::Input::plain, vt, cfg.dit.in_channels),
                  linear::int8::coded_bytes(linear::Input::plain, at, cfg.dit.audio_in_channels),
              })
            : 0u;

    const std::size_t v_kv_elems = std::size_t(std::max(vt, v_ctx_len)) * vdim;
    const std::size_t a_kv_elems = std::size_t(std::max(at, a_ctx_len)) * adim;
    const std::size_t adaln_tmp_elems = std::max(std::size_t(vt) * vdim, std::size_t(a_mod_rows) * adim);
    const int max_heads = std::max(cfg.dit.video_heads, cfg.dit.audio_heads);

    Bump ssz = Bump::measure();
    if (ring_bytes > 0) (void)ssz.alloc<std::byte>(ring_bytes);
    (void)ssz.alloc<std::byte>(blas_ws_bytes);
    (void)ssz.alloc<__nv_bfloat16>(max_w_elems);                       // w_scratch
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(max_tok) * max_lora_rank);
    (void)ssz.alloc<float>(f32_out_elems);                             // lin_f32
    if (lora_f32_elems > 0) (void)ssz.alloc<float>(lora_f32_elems);    // lora_f32
    if (i8_act_bytes > 0) (void)ssz.alloc<std::byte>(i8_act_bytes);    // i8_act_sc
    (void)ssz.alloc<std::byte>(max_attn_ws);
    (void)ssz.alloc<float>(std::size_t(vt) * cfg.dit.in_channels);     // lat_v_f32
    (void)ssz.alloc<float>(std::size_t(at) * cfg.dit.audio_in_channels);
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(vt) * cfg.dit.in_channels);
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(at) * cfg.dit.audio_in_channels);
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(vt) * vdim);            // vx
    (void)ssz.alloc<__nv_bfloat16>(adaln_tmp_elems);                   // vh
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(vt) * vdim);            // vq
    (void)ssz.alloc<__nv_bfloat16>(v_kv_elems * 2u);                   // vk, vv (sized for v_ctx_len)
    (void)ssz.alloc<__nv_bfloat16>(adaln_tmp_elems);                   // vo
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(at) * adim);            // ax
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(at) * adim);            // ah
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(at) * adim);            // aq
    (void)ssz.alloc<__nv_bfloat16>(a_kv_elems * 2u);                   // ak, av (sized for a_ctx_len)
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(at) * adim);            // ao
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(v_ctx_len) * vdim * 2u);  // v_ctx, v_ctx_mod
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(a_ctx_len) * adim * 2u);
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(std::max(vt, at)) * ca_dim * 4u);  // ca q/k/v/out scratch
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(vt) * v_ff);            // ffn_v
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(at) * a_ff);            // ffn_a
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(max_tok) * max_heads);  // gate_logits
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(max_tok) * 256u);       // t_emb
    (void)ssz.alloc<float>(std::size_t(std::max(v_mod_rows, a_mod_rows)));  // ts_scaled_f32
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(v_mod_rows) * 9u * vdim);    // v_ts
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(a_mod_rows) * 9u * adim);    // a_ts
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(v_mod_rows) * vdim);         // v_emb
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(a_mod_rows) * adim);         // a_emb
    (void)ssz.alloc<__nv_bfloat16>(2u * vdim);                              // vp_ts
    (void)ssz.alloc<__nv_bfloat16>(2u * adim);                              // ap_ts
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(v_mod_rows) * 4u * vdim);    // ca_v_ts
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(a_mod_rows) * 4u * adim);    // ca_a_ts
    (void)ssz.alloc<__nv_bfloat16>(vdim);                                   // a2v_gate_ts
    (void)ssz.alloc<__nv_bfloat16>(adim);                                   // v2a_gate_ts
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(max_tok) * vdim * 3u);       // mod_chunk_v (3*D)
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(max_tok) * vdim * 2u);       // ca_kv_mod_v (2*D)
    // Per-head RoPE tables ([tokens, heads, head_dim/2] = tokens * dim / 2)
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(vt) * (vdim / 2) * 2u);
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(at) * (adim / 2) * 2u);
    const int ca_hd = cfg.dit.audio_cross_attention_dim / cfg.dit.audio_heads;
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(vt) * (ca_dim / 2) * 2u);
    (void)ssz.alloc<__nv_bfloat16>(std::size_t(at) * (ca_dim / 2) * 2u);
    (void)ssz.alloc<float>(std::max<std::size_t>(1u, in.v_guide_log_weights.size()));

    if (scratch_arena.capacity() < ssz.bytes()) {
      if (scratch_arena.capacity() > 0) gpu::sync_setup(stream);
      scratch_arena.resize(ssz.bytes());
    }
    Bump b = Bump::over(scratch_arena.at(0), scratch_arena.capacity());

    auto* ring_dev = ring_bytes > 0 ? b.alloc<std::byte>(ring_bytes) : nullptr;
    void* blas_ws = b.alloc<std::byte>(blas_ws_bytes);
    auto* w_sc = b.alloc<__nv_bfloat16>(max_w_elems);
    auto* lora_sc = b.alloc<__nv_bfloat16>(std::size_t(max_tok) * max_lora_rank);
    auto* d_lin_f32 = b.alloc<float>(f32_out_elems);
    auto* d_lora_f32 = lora_f32_elems > 0 ? b.alloc<float>(lora_f32_elems) : nullptr;
    void* d_i8_act_sc = i8_act_bytes > 0 ? b.alloc<std::byte>(i8_act_bytes) : nullptr;
    void* attn_ws = b.alloc<std::byte>(max_attn_ws);
    auto* d_v_lat_f = b.alloc<float>(std::size_t(vt) * cfg.dit.in_channels);
    auto* d_a_lat_f = b.alloc<float>(std::size_t(at) * cfg.dit.audio_in_channels);
    auto* d_v_in = b.alloc<__nv_bfloat16>(std::size_t(vt) * cfg.dit.in_channels);
    auto* d_a_in = b.alloc<__nv_bfloat16>(std::size_t(at) * cfg.dit.audio_in_channels);
    auto* d_vx = b.alloc<__nv_bfloat16>(std::size_t(vt) * vdim);
    auto* d_vh = b.alloc<__nv_bfloat16>(adaln_tmp_elems);
    auto* d_vq = b.alloc<__nv_bfloat16>(std::size_t(vt) * vdim);
    auto* d_vk = b.alloc<__nv_bfloat16>(v_kv_elems);
    auto* d_vv = b.alloc<__nv_bfloat16>(v_kv_elems);
    auto* d_vo = b.alloc<__nv_bfloat16>(adaln_tmp_elems);
    auto* d_ax = b.alloc<__nv_bfloat16>(std::size_t(at) * adim);
    auto* d_ah = b.alloc<__nv_bfloat16>(std::size_t(at) * adim);
    auto* d_aq = b.alloc<__nv_bfloat16>(std::size_t(at) * adim);
    auto* d_ak = b.alloc<__nv_bfloat16>(a_kv_elems);
    auto* d_av = b.alloc<__nv_bfloat16>(a_kv_elems);
    auto* d_ao = b.alloc<__nv_bfloat16>(std::size_t(at) * adim);
    auto* d_vctx = b.alloc<__nv_bfloat16>(std::size_t(v_ctx_len) * vdim);
    auto* d_vctx_m = b.alloc<__nv_bfloat16>(std::size_t(v_ctx_len) * vdim);
    auto* d_actx = b.alloc<__nv_bfloat16>(std::size_t(a_ctx_len) * adim);
    auto* d_actx_m = b.alloc<__nv_bfloat16>(std::size_t(a_ctx_len) * adim);
    auto* d_ca_q = b.alloc<__nv_bfloat16>(std::size_t(std::max(vt, at)) * ca_dim);
    auto* d_ca_k = b.alloc<__nv_bfloat16>(std::size_t(std::max(vt, at)) * ca_dim);
    auto* d_ca_v = b.alloc<__nv_bfloat16>(std::size_t(std::max(vt, at)) * ca_dim);
    auto* d_ca_o = b.alloc<__nv_bfloat16>(std::size_t(std::max(vt, at)) * ca_dim);
    auto* d_v_ff = b.alloc<__nv_bfloat16>(std::size_t(vt) * v_ff);
    auto* d_a_ff = b.alloc<__nv_bfloat16>(std::size_t(at) * a_ff);
    auto* d_glog = b.alloc<__nv_bfloat16>(std::size_t(max_tok) * max_heads);
    auto* d_temb = b.alloc<__nv_bfloat16>(std::size_t(max_tok) * 256u);
    auto* d_ts_f = b.alloc<float>(std::size_t(std::max(v_mod_rows, a_mod_rows)));
    auto* d_v_ts = b.alloc<__nv_bfloat16>(std::size_t(v_mod_rows) * 9u * vdim);
    auto* d_a_ts = b.alloc<__nv_bfloat16>(std::size_t(a_mod_rows) * 9u * adim);
    auto* d_v_emb = b.alloc<__nv_bfloat16>(std::size_t(v_mod_rows) * vdim);
    auto* d_a_emb = b.alloc<__nv_bfloat16>(std::size_t(a_mod_rows) * adim);
    auto* d_vp_ts = b.alloc<__nv_bfloat16>(2u * vdim);
    auto* d_ap_ts = b.alloc<__nv_bfloat16>(2u * adim);
    auto* d_cav_ts = b.alloc<__nv_bfloat16>(std::size_t(v_mod_rows) * 4u * vdim);
    auto* d_caa_ts = b.alloc<__nv_bfloat16>(std::size_t(a_mod_rows) * 4u * adim);
    auto* d_a2vg = b.alloc<__nv_bfloat16>(vdim);
    auto* d_v2ag = b.alloc<__nv_bfloat16>(adim);
    auto* d_mod3 = b.alloc<__nv_bfloat16>(std::size_t(max_tok) * vdim * 3u);
    auto* d_mod2 = b.alloc<__nv_bfloat16>(std::size_t(max_tok) * vdim * 2u);

    auto* d_v_cos = b.alloc<__nv_bfloat16>(std::size_t(vt) * (vdim / 2));
    auto* d_v_sin = b.alloc<__nv_bfloat16>(std::size_t(vt) * (vdim / 2));
    auto* d_a_cos = b.alloc<__nv_bfloat16>(std::size_t(at) * (adim / 2));
    auto* d_a_sin = b.alloc<__nv_bfloat16>(std::size_t(at) * (adim / 2));
    auto* d_cav_cos = b.alloc<__nv_bfloat16>(std::size_t(vt) * (ca_dim / 2));
    auto* d_cav_sin = b.alloc<__nv_bfloat16>(std::size_t(vt) * (ca_dim / 2));
    auto* d_caa_cos = b.alloc<__nv_bfloat16>(std::size_t(at) * (ca_dim / 2));
    auto* d_caa_sin = b.alloc<__nv_bfloat16>(std::size_t(at) * (ca_dim / 2));
    auto* d_guide_w = b.alloc<float>(std::max<std::size_t>(1u, in.v_guide_log_weights.size()));

    // Upload inputs & precompute float64 RoPE tables cleanly on host.
    CUDA_CHECK(cudaMemcpyAsync(d_v_lat_f, in.video_latents_f32, std::size_t(vt) * cfg.dit.in_channels * 4u,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_a_lat_f, in.audio_latents_f32, std::size_t(at) * cfg.dit.audio_in_channels * 4u,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_vctx, in.video_context_bf16, std::size_t(v_ctx_len) * vdim * 2u,
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_actx, in.audio_context_bf16, std::size_t(a_ctx_len) * adim * 2u,
                               cudaMemcpyHostToDevice, stream));
    if (!in.v_guide_log_weights.empty()) {
      CUDA_CHECK(cudaMemcpyAsync(d_guide_w, in.v_guide_log_weights.data(), in.v_guide_log_weights.size() * 4u,
                                 cudaMemcpyHostToDevice, stream));
    }
    ops::f32_to_bf16(d_v_lat_f, d_v_in, std::size_t(vt) * cfg.dit.in_channels, stream);
    ops::f32_to_bf16(d_a_lat_f, d_a_in, std::size_t(at) * cfg.dit.audio_in_channels, stream);

    const ops::RopeTables v_rope = ops::build_ltx_rope(
        3, vt, in.video_coords_start, cfg.dit.use_middle_indices_grid ? in.video_coords_end : nullptr,
        cfg.dit.video_max_pos, vdim, cfg.dit.rope_theta, cfg.dit.split_rope, false);
    const ops::RopeTables a_rope = ops::build_ltx_rope(
        1, at, in.audio_coords_start, cfg.dit.use_middle_indices_grid ? in.audio_coords_end : nullptr,
        &cfg.dit.audio_max_pos, adim, cfg.dit.rope_theta, cfg.dit.split_rope, false);
    const double ca_max_pos = std::max(cfg.dit.video_max_pos[0], cfg.dit.audio_max_pos);
    const ops::RopeTables ca_v_rope = ops::build_ltx_rope(
        1, vt, in.video_coords_start, in.video_coords_end, &ca_max_pos, ca_dim, cfg.dit.rope_theta,
        cfg.dit.split_rope, false);
    const ops::RopeTables ca_a_rope = ops::build_ltx_rope(
        1, at, in.audio_coords_start, in.audio_coords_end, &ca_max_pos, ca_dim, cfg.dit.rope_theta,
        cfg.dit.split_rope, false);

    CUDA_CHECK(cudaMemcpyAsync(d_v_cos, v_rope.cos_half.data(), v_rope.cos_half.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_v_sin, v_rope.sin_half.data(), v_rope.sin_half.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_a_cos, a_rope.cos_half.data(), a_rope.cos_half.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_a_sin, a_rope.sin_half.data(), a_rope.sin_half.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_cav_cos, ca_v_rope.cos_half.data(), ca_v_rope.cos_half.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_cav_sin, ca_v_rope.sin_half.data(), ca_v_rope.sin_half.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_caa_cos, ca_a_rope.cos_half.data(), ca_a_rope.cos_half.size() * 2u, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(
        cudaMemcpyAsync(d_caa_sin, ca_a_rope.sin_half.data(), ca_a_rope.sin_half.size() * 2u, cudaMemcpyHostToDevice, stream));

    const std::byte* outer_base = outer_arena.at(0);
    auto run_lin = [&](const std::byte* base, const LinearSpec& sp, const __nv_bfloat16* x, int m, __nv_bfloat16* y) {
      ops::run_linear(x, m, make_lw(base, sp), y, w_sc, get_loras(loras, sp.canonical_name), lora_sc, blas_ws,
                      blas_ws_bytes, stream, d_lin_f32, f32_out_elems, d_lora_f32, lora_f32_elems, d_i8_act_sc,
                      i8_act_bytes);
    };
    auto run_adaln_batch = [&](const AdalnSpec& ad, const float* ts_host, int rows, float t_scale, __nv_bfloat16* out_proj,
                               __nv_bfloat16* out_emb) {
      std::vector<float> scaled(static_cast<std::size_t>(rows));
      for (int i = 0; i < rows; ++i) scaled[i] = ts_host[i] * t_scale;
      CUDA_CHECK(cudaMemcpyAsync(d_ts_f, scaled.data(), scaled.size() * 4u, cudaMemcpyHostToDevice, stream));
      gpu::sync_setup(stream);
      ops::sinusoidal_t_emb_batch_bf16(d_ts_f, rows, 256, d_temb, stream);
      __nv_bfloat16* emb_dst = out_emb ? out_emb : d_vh;
      run_lin(outer_base, ad.lin1, d_temb, rows, d_vo);
      ops::silu_inplace_bf16(d_vo, std::size_t(rows) * ad.lin1.weight.rows, stream);
      run_lin(outer_base, ad.lin2, d_vo, rows, emb_dst);
      // Note: copy emb_dst before SiLU so returned embedded_timestep stays linear-2 output?
      // ComfyUI AdaLayerNormSingle applies SiLU(emb) BEFORE adaln.linear, while returning un-silu'd `emb` for scale_shift_out!
      CUDA_CHECK(cudaMemcpyAsync(d_vo, emb_dst, std::size_t(rows) * ad.lin2.weight.rows * 2u, cudaMemcpyDeviceToDevice,
                                 stream));
      ops::silu_inplace_bf16(d_vo, std::size_t(rows) * ad.lin2.weight.rows, stream);
      run_lin(outer_base, ad.proj, d_vo, rows, out_proj);
    };

    // Patchify input latents & compute timestep conditionings.
    run_lin(outer_base, patchify_proj, d_v_in, vt, d_vx);
    run_lin(outer_base, audio_patchify_proj, d_a_in, at, d_ax);

    run_adaln_batch(adaln_v, v_uniform ? &v_max_t : in.video_timesteps, v_mod_rows, cfg.dit.timestep_scale_multiplier,
                    d_v_ts, d_v_emb);
    run_adaln_batch(adaln_a, a_uniform ? &a_max_t : in.audio_timesteps, a_mod_rows, cfg.dit.timestep_scale_multiplier,
                    d_a_ts, d_a_emb);
    run_adaln_batch(adaln_vp, &v_max_t, 1, cfg.dit.timestep_scale_multiplier, d_vp_ts, nullptr);
    run_adaln_batch(adaln_ap, &a_max_t, 1, cfg.dit.timestep_scale_multiplier, d_ap_ts, nullptr);
    run_adaln_batch(adaln_ca_v, v_uniform ? &v_max_t : in.video_timesteps, v_mod_rows,
                    cfg.dit.timestep_scale_multiplier, d_cav_ts, nullptr);
    run_adaln_batch(adaln_ca_a, a_uniform ? &a_max_t : in.audio_timesteps, a_mod_rows,
                    cfg.dit.timestep_scale_multiplier, d_caa_ts, nullptr);
    run_adaln_batch(adaln_a2v_gate, &a_max_t, 1, cfg.dit.av_ca_timestep_scale_multiplier, d_a2vg, nullptr);
    run_adaln_batch(adaln_v2a_gate, &v_max_t, 1, cfg.dit.av_ca_timestep_scale_multiplier, d_v2ag, nullptr);

    // Connector outputs are passed directly into cross-attention ADaLN without extra pre-normalization.

    const std::byte* ring_base_dummy = nullptr;
    std::unique_ptr<Ring> ring;
    if (ring_dev != nullptr && !stream_pieces.copies.empty()) {
      ring = std::make_unique<Ring>(stream_pieces, 2, ring_dev, stream);
      ring->prefetch();
    }
    (void)ring_base_dummy;

    const ops::GuideAttnBias v_guide{in.v_guide_start, static_cast<int>(in.v_guide_log_weights.size()),
                                     in.v_guide_log_weights.empty() ? nullptr : d_guide_w};

    for (int bi = 0; bi < cfg.dit.num_layers; ++bi) {
      const auto& blk = blocks[static_cast<std::size_t>(bi)];
      const std::byte* base = blk.resident ? resident_arena.at(blk.resident_offset)
                                           : ring->acquire(blk.stream_index);
      const float* t_v = reinterpret_cast<const float*>(base + blk.scale_shift_table.offset);
      const float* t_vp = reinterpret_cast<const float*>(base + blk.prompt_scale_shift_table.offset);
      const float* t_a = reinterpret_cast<const float*>(base + blk.audio_scale_shift_table.offset);
      const float* t_ap = reinterpret_cast<const float*>(base + blk.audio_prompt_table.offset);
      const float* t_cav = reinterpret_cast<const float*>(base + blk.ca_video_table.offset);
      const float* t_caa = reinterpret_cast<const float*>(base + blk.ca_audio_table.offset);

      const bool stg_skip =
          std::find(in.skip_stg_blocks.begin(), in.skip_stg_blocks.end(), bi) != in.skip_stg_blocks.end();

      auto run_self_or_prompt_attn = [&](const AttnBlockSpec& as, __nv_bfloat16* x, __nv_bfloat16* h, __nv_bfloat16* q,
                                         __nv_bfloat16* k, __nv_bfloat16* v, __nv_bfloat16* o, const float* tbl,
                                         const __nv_bfloat16* ts, int mod_rows, int tbl_offset, int tokens,
                                         const __nv_bfloat16* ctx, int ctx_len, const float* p_tbl,
                                         const __nv_bfloat16* p_ts, int heads, int hdim, int dim,
                                         const __nv_bfloat16* rcos, const __nv_bfloat16* rsin, bool is_self,
                                         const ops::GuideAttnBias& guide) {
        ops::gather_adaln_params_bf16(tbl, 9, ts, mod_rows, 9, tbl_offset, 3, dim, d_mod3, stream);
        const __nv_bfloat16* shift = d_mod3;
        const __nv_bfloat16* scale = d_mod3 + std::size_t(mod_rows) * dim;
        const __nv_bfloat16* gate = d_mod3 + std::size_t(mod_rows) * 2u * dim;

        ops::rms_adaln_bf16(x, shift, scale, tokens, dim, cfg.dit.norm_eps, mod_rows, 1, h, stream);
        const __nv_bfloat16* kv_in = h;
        if (!is_self) {
          ops::gather_adaln_params_bf16(p_tbl, 2, p_ts, 1, 2, 0, 2, dim, d_mod2, stream);
          ops::apply_shift_scale_bf16(ctx, d_mod2, d_mod2 + dim, ctx_len, dim, 1,
                                      (dim == vdim) ? d_vctx_m : d_actx_m, stream);
          kv_in = (dim == vdim) ? d_vctx_m : d_actx_m;
        }
        const int kv_len = is_self ? tokens : ctx_len;

        run_lin(base, as.q, h, tokens, q);
        run_lin(base, as.k, kv_in, kv_len, k);
        run_lin(base, as.v, kv_in, kv_len, v);
        // ComfyUI CrossAttention hardcodes q_norm/k_norm eps=1e-5 (unlike AdaLN 1e-6).
        ops::rms_norm_bf16(q, tokens, dim, 1e-5f,
                           reinterpret_cast<const __nv_bfloat16*>(base + as.q_norm.offset), false, q, stream);
        ops::rms_norm_bf16(k, kv_len, dim, 1e-5f,
                           reinterpret_cast<const __nv_bfloat16*>(base + as.k_norm.offset), false, k, stream);
        if (is_self) {
          ops::apply_rope_bf16(q, rcos, rsin, tokens, heads, hdim, true, cfg.dit.split_rope, stream);
          ops::apply_rope_bf16(k, rcos, rsin, kv_len, heads, hdim, true, cfg.dit.split_rope, stream);
        }

        ops::AttentionArgs aa{q, k, v, o, tokens, kv_len, heads, heads, hdim, false, 0, nullptr, guide, attn_ws,
                              max_attn_ws, blas_ws, blas_ws_bytes};
        ops::run_attention_bf16(aa, stream);
        if (as.has_gate) {
          run_lin(base, as.gate, h, tokens, d_glog);
          ops::apply_head_gates_bf16(o, d_glog, tokens, heads, hdim, stream);
        }
        run_lin(base, as.out, o, tokens, h);
        ops::residual_gate_add_bf16(x, h, gate, tokens, dim, mod_rows, 1, stream);
      };

      // 1. Video Self-Attention & Prompt Cross-Attention
      if (!stg_skip) {
        run_self_or_prompt_attn(blk.attn1, d_vx, d_vh, d_vq, d_vk, d_vv, d_vo, t_v, d_v_ts, v_mod_rows, 0, vt, nullptr,
                                0, nullptr, nullptr, cfg.dit.video_heads, cfg.dit.video_head_dim, vdim, d_v_cos, d_v_sin,
                                true, v_guide);
      }
      run_self_or_prompt_attn(blk.attn2, d_vx, d_vh, d_vq, d_vk, d_vv, d_vo, t_v, d_v_ts, v_mod_rows, 6, vt, d_vctx,
                              v_ctx_len, t_vp, d_vp_ts, cfg.dit.video_heads, cfg.dit.video_head_dim, vdim, nullptr,
                              nullptr, false, {});

      // 2. Audio Self-Attention & Prompt Cross-Attention
      if (!stg_skip) {
        run_self_or_prompt_attn(blk.audio_attn1, d_ax, d_ah, d_aq, d_ak, d_av, d_ao, t_a, d_a_ts, a_mod_rows, 0, at,
                                nullptr, 0, nullptr, nullptr, cfg.dit.audio_heads, cfg.dit.audio_head_dim, adim, d_a_cos,
                                d_a_sin, true, {});
      }
      run_self_or_prompt_attn(blk.audio_attn2, d_ax, d_ah, d_aq, d_ak, d_av, d_ao, t_a, d_a_ts, a_mod_rows, 6, at,
                              d_actx, a_ctx_len, t_ap, d_ap_ts, cfg.dit.audio_heads, cfg.dit.audio_head_dim, adim,
                              nullptr, nullptr, false, {});

      // 3. Bidirectional Audio<->Video Cross-Attention (prepared synchronously before either residual write!)
      if (in.run_a2v_cross_attn) {
        ops::rms_norm_bf16(d_vx, vt, vdim, cfg.dit.norm_eps, nullptr, false, d_vh, stream);
        ops::rms_norm_bf16(d_ax, at, adim, cfg.dit.norm_eps, nullptr, false, d_ah, stream);

        // scale_shift_table_a2v_ca rows: [0]=scale_a2v, [1]=shift_a2v, [2]=scale_v2a, [3]=shift_v2a.
        ops::gather_adaln_params_bf16(t_cav, 5, d_cav_ts, v_mod_rows, 4, 0, 2, vdim, d_mod2, stream);
        ops::apply_shift_scale_bf16(d_vh, d_mod2 + std::size_t(v_mod_rows) * vdim, d_mod2, vt, vdim, v_mod_rows, d_vq,
                                    stream);
        ops::gather_adaln_params_bf16(t_cav, 5, d_cav_ts, v_mod_rows, 4, 2, 2, vdim, d_mod2, stream);
        ops::apply_shift_scale_bf16(d_vh, d_mod2 + std::size_t(v_mod_rows) * vdim, d_mod2, vt, vdim, v_mod_rows, d_vk,
                                    stream);

        ops::gather_adaln_params_bf16(t_caa, 5, d_caa_ts, a_mod_rows, 4, 2, 2, adim, d_mod2, stream);
        ops::apply_shift_scale_bf16(d_ah, d_mod2 + std::size_t(a_mod_rows) * adim, d_mod2, at, adim, a_mod_rows, d_aq,
                                    stream);
        ops::gather_adaln_params_bf16(t_caa, 5, d_caa_ts, a_mod_rows, 4, 0, 2, adim, d_mod2, stream);
        ops::apply_shift_scale_bf16(d_ah, d_mod2 + std::size_t(a_mod_rows) * adim, d_mod2, at, adim, a_mod_rows, d_ak,
                                    stream);

        // A2V attention (Q=video, K/V=audio) -> residual in d_vo (do NOT modify d_vx yet!)
        run_lin(base, blk.a2v_attn.q, d_vq, vt, d_ca_q);
        run_lin(base, blk.a2v_attn.k, d_ak, at, d_ca_k);
        run_lin(base, blk.a2v_attn.v, d_ak, at, d_ca_v);
        ops::rms_norm_bf16(d_ca_q, vt, ca_dim, 1e-5f,
                           reinterpret_cast<const __nv_bfloat16*>(base + blk.a2v_attn.q_norm.offset), false, d_ca_q,
                           stream);
        ops::rms_norm_bf16(d_ca_k, at, ca_dim, 1e-5f,
                           reinterpret_cast<const __nv_bfloat16*>(base + blk.a2v_attn.k_norm.offset), false, d_ca_k,
                           stream);
        ops::apply_rope_bf16(d_ca_q, d_cav_cos, d_cav_sin, vt, cfg.dit.audio_heads, ca_hd, true, cfg.dit.split_rope,
                             stream);
        ops::apply_rope_bf16(d_ca_k, d_caa_cos, d_caa_sin, at, cfg.dit.audio_heads, ca_hd, true, cfg.dit.split_rope,
                             stream);
        ops::run_attention_bf16(ops::AttentionArgs{d_ca_q, d_ca_k, d_ca_v, d_ca_o, vt, at, cfg.dit.audio_heads,
                                                   cfg.dit.audio_heads, ca_hd, false, 0, nullptr, {}, attn_ws,
                                                   max_attn_ws, blas_ws, blas_ws_bytes},
                                stream);
        if (blk.a2v_attn.has_gate) {
          run_lin(base, blk.a2v_attn.gate, d_vq, vt, d_glog);
          ops::apply_head_gates_bf16(d_ca_o, d_glog, vt, cfg.dit.audio_heads, ca_hd, stream);
        }
        run_lin(base, blk.a2v_attn.out, d_ca_o, vt, d_vo);

        // V2A attention (Q=audio, K/V=video) -> residual in d_ao
        run_lin(base, blk.v2a_attn.q, d_aq, at, d_ca_q);
        run_lin(base, blk.v2a_attn.k, d_vk, vt, d_ca_k);
        run_lin(base, blk.v2a_attn.v, d_vk, vt, d_ca_v);
        ops::rms_norm_bf16(d_ca_q, at, ca_dim, 1e-5f,
                           reinterpret_cast<const __nv_bfloat16*>(base + blk.v2a_attn.q_norm.offset), false, d_ca_q,
                           stream);
        ops::rms_norm_bf16(d_ca_k, vt, ca_dim, 1e-5f,
                           reinterpret_cast<const __nv_bfloat16*>(base + blk.v2a_attn.k_norm.offset), false, d_ca_k,
                           stream);
        ops::apply_rope_bf16(d_ca_q, d_caa_cos, d_caa_sin, at, cfg.dit.audio_heads, ca_hd, true, cfg.dit.split_rope,
                             stream);
        ops::apply_rope_bf16(d_ca_k, d_cav_cos, d_cav_sin, vt, cfg.dit.audio_heads, ca_hd, true, cfg.dit.split_rope,
                             stream);
        ops::run_attention_bf16(ops::AttentionArgs{d_ca_q, d_ca_k, d_ca_v, d_ca_o, at, vt, cfg.dit.audio_heads,
                                                   cfg.dit.audio_heads, ca_hd, false, 0, nullptr, {}, attn_ws,
                                                   max_attn_ws, blas_ws, blas_ws_bytes},
                                stream);
        if (blk.v2a_attn.has_gate) {
          run_lin(base, blk.v2a_attn.gate, d_aq, at, d_glog);
          ops::apply_head_gates_bf16(d_ca_o, d_glog, at, cfg.dit.audio_heads, ca_hd, stream);
        }
        run_lin(base, blk.v2a_attn.out, d_ca_o, at, d_ao);

        // Apply both gated residuals synchronously.
        ops::gather_adaln_params_bf16(t_cav, 5, d_a2vg, 1, 1, 4, 1, vdim, d_mod3, stream);
        ops::residual_gate_add_bf16(d_vx, d_vo, d_mod3, vt, vdim, 1, 1, stream);
        ops::gather_adaln_params_bf16(t_caa, 5, d_v2ag, 1, 1, 4, 1, adim, d_mod3, stream);
        ops::residual_gate_add_bf16(d_ax, d_ao, d_mod3, at, adim, 1, 1, stream);
      }

      // 4. Video & Audio FeedForward (GELU-approx MLP)
      auto run_ffn = [&](const FfnBlockSpec& ff, __nv_bfloat16* x, __nv_bfloat16* h, __nv_bfloat16* o,
                         __nv_bfloat16* ffn_buf, const float* tbl, const __nv_bfloat16* ts, int mod_rows, int tokens,
                         int dim, int ff_dim) {
        ops::gather_adaln_params_bf16(tbl, 9, ts, mod_rows, 9, 3, 3, dim, d_mod3, stream);
        const __nv_bfloat16* shift = d_mod3;
        const __nv_bfloat16* scale = d_mod3 + std::size_t(mod_rows) * dim;
        const __nv_bfloat16* gate = d_mod3 + std::size_t(mod_rows) * 2u * dim;
        ops::rms_adaln_bf16(x, shift, scale, tokens, dim, cfg.dit.norm_eps, mod_rows, 1, h, stream);
        run_lin(base, ff.fc1, h, tokens, ffn_buf);
        ops::gelu_tanh_inplace_bf16(ffn_buf, std::size_t(tokens) * ff_dim, stream);
        run_lin(base, ff.fc2, ffn_buf, tokens, o);
        ops::residual_gate_add_bf16(x, o, gate, tokens, dim, mod_rows, 1, stream);
      };

      run_ffn(blk.ff, d_vx, d_vh, d_vo, d_v_ff, t_v, d_v_ts, v_mod_rows, vt, vdim, v_ff);
      run_ffn(blk.audio_ff, d_ax, d_ah, d_ao, d_a_ff, t_a, d_a_ts, a_mod_rows, at, adim, a_ff);

      if (!blk.resident) ring->release(blk.stream_index);
    }

    // Final LayerNorm (no affine) + scale_shift modulation + unpatchify projection.
    const float* out_tbl_v = reinterpret_cast<const float*>(outer_base + scale_shift_table.offset);
    ops::gather_adaln_params_bf16(out_tbl_v, 2, d_v_emb, v_mod_rows, 1, 0, 2, vdim, d_mod2, stream);
    ops::layer_norm_noaffine_bf16(d_vx, vt, vdim, cfg.dit.norm_eps, d_vx, stream);
    ops::apply_shift_scale_bf16(d_vx, d_mod2, d_mod2 + std::size_t(v_mod_rows) * vdim, vt, vdim, v_mod_rows, d_vx,
                                stream);
    run_lin(outer_base, proj_out, d_vx, vt, d_v_in);
    ops::bf16_to_f32(d_v_in, d_v_lat_f, std::size_t(vt) * cfg.dit.in_channels, stream);

    const float* out_tbl_a = reinterpret_cast<const float*>(outer_base + audio_scale_shift_table.offset);
    ops::gather_adaln_params_bf16(out_tbl_a, 2, d_a_emb, a_mod_rows, 1, 0, 2, adim, d_mod2, stream);
    ops::layer_norm_noaffine_bf16(d_ax, at, adim, cfg.dit.norm_eps, d_ax, stream);
    ops::apply_shift_scale_bf16(d_ax, d_mod2, d_mod2 + std::size_t(a_mod_rows) * adim, at, adim, a_mod_rows, d_ax,
                                stream);
    run_lin(outer_base, audio_proj_out, d_ax, at, d_a_in);
    ops::bf16_to_f32(d_a_in, d_a_lat_f, std::size_t(at) * cfg.dit.audio_in_channels, stream);

    DitForwardOutput out;
    out.video_vel_f32.resize(std::size_t(vt) * cfg.dit.in_channels);
    out.audio_vel_f32.resize(std::size_t(at) * cfg.dit.audio_in_channels);
    CUDA_CHECK(cudaMemcpyAsync(out.video_vel_f32.data(), d_v_lat_f, out.video_vel_f32.size() * 4u,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out.audio_vel_f32.data(), d_a_lat_f, out.audio_vel_f32.size() * 4u,
                               cudaMemcpyDeviceToHost, stream));
    gpu::sync_download(stream);
    return out;
  }
};

AvDitModel::AvDitModel() = default;
AvDitModel::~AvDitModel() = default;

void AvDitModel::load(const std::filesystem::path& dit_path, const Ltx23ModelConfig& cfg, DitPrecision precision,
                      std::size_t vram_budget_bytes) {
  auto imp = std::make_unique<Impl>();
  imp->load(dit_path, cfg, precision, vram_budget_bytes);
  impl_ = std::move(imp);
}

bool AvDitModel::is_loaded() const noexcept { return impl_ != nullptr; }
void AvDitModel::release() noexcept { impl_.reset(); }
int AvDitModel::resident_block_count() const noexcept { return impl_ ? impl_->resident_count : 0; }
int AvDitModel::streamed_block_count() const noexcept {
  return impl_ ? (impl_->cfg.dit.num_layers - impl_->resident_count) : 0;
}
DitPrecision AvDitModel::active_precision() const noexcept { return impl_ ? impl_->active_prec : DitPrecision::bf16; }
std::size_t AvDitModel::resident_vram_bytes() const noexcept { return impl_ ? impl_->resident_vram : 0; }

void AvDitModel::validate_lora_stack(const LoraHostStack& loras) const {
  if (!impl_) throw std::runtime_error("ltx23 dit: model not loaded");
  for (const auto& entry : loras.entries()) {
    const auto& lt = entry.tensor;
    const auto it = impl_->linear_shapes.find(lt.canonical_target);
    if (it == impl_->linear_shapes.end()) {
      throw std::runtime_error("ltx23 lora: target '" + lt.canonical_target + "' not present in loaded DiT");
    }
    if (lt.rows != it->second.first || lt.cols != it->second.second) {
      throw std::runtime_error("ltx23 lora: target '" + lt.canonical_target + "' shape " +
                               std::to_string(lt.rows) + "x" + std::to_string(lt.cols) + " disagrees with DiT " +
                               std::to_string(it->second.first) + "x" + std::to_string(it->second.second));
    }
  }
}

DitForwardOutput AvDitModel::forward(const DitForwardInput& in, const LoraDeviceStack* loras, cudaStream_t stream) {
  if (!impl_) throw std::runtime_error("ltx23 dit: model not loaded");
  return impl_->forward(in, loras, stream);
}

}  // namespace h3::ltx23
