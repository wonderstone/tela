#include "core/check.h"
#include "core/log.h"
#include "core/math.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/dit/weights_internal.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::model {

namespace {

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;
using linear::Format;

std::optional<std::string_view> w4a4_block_prefix(const Safetensors& file) {
  if (file.has("blocks.0.attn.qkv_proj.q_weight")) return std::string_view("");
  if (file.has("model.diffusion_model.blocks.0.attn.qkv_proj.q_weight")) return detail::root;
  return std::nullopt;
}

using detail::strip_diffusion_prefix;

struct W4LayerViews {
  const TensorView* qw = nullptr;
  const TensorView* ws = nullptr;
  const TensorView* lu = nullptr;
  const TensorView* ld = nullptr;
  const TensorView* sm = nullptr;
  int rank = 0;
  int grp = 0;
};

W4LayerViews inspect_w4_layer(const Safetensors& w4_file, const std::filesystem::path& w4_path,
                              std::string_view w4_prefix, const linear::int4::LayerSpec& sp) {
  const std::string pfx = std::string(w4_prefix) + sp.prefix;
  const TensorView& qw_v = w4_file.at(pfx + ".q_weight");
  const TensorView& ws_v = w4_file.at(pfx + ".w_scale");
  const TensorView& lu_v = w4_file.at(pfx + ".lora_up");
  const TensorView& ld_v = w4_file.at(pfx + ".lora_down");
  const TensorView& sm_v = w4_file.at(pfx + ".smooth_scale");
  if (qw_v.dtype != Dtype::u8 || ws_v.dtype != Dtype::f16 || lu_v.dtype != Dtype::bf16 ||
      ld_v.dtype != Dtype::bf16 || sm_v.dtype != Dtype::bf16)
    throw std::runtime_error(w4_path.string() + ": unexpected dtype on " + pfx);
  if (lu_v.shape.size() != 2 || ld_v.shape.size() != 2 || qw_v.shape.size() != 2 ||
      ws_v.shape.size() != 2 || sm_v.shape.size() != 1)
    throw std::runtime_error(w4_path.string() + ": unexpected tensor rank on " + pfx);
  const std::int64_t rank64 = lu_v.shape[1];
  if (rank64 <= 0 || rank64 > linear::int4::max_rank || (rank64 % 8) != 0)
    throw std::runtime_error(w4_path.string() + ": invalid W4A4 rank " + std::to_string(rank64) + " on " + pfx +
                             " (must be 8..64, multiple of 8)");
  const int rank = int(rank64);
  const int grp = (ws_v.shape[1] > 0 && sp.k % ws_v.shape[1] == 0) ? int(sp.k / ws_v.shape[1]) : 0;
  if (grp != 64 && grp != 128 && grp != 256)
    throw std::runtime_error(w4_path.string() + ": unsupported w_scale group size on " + pfx);
  if (qw_v.shape[0] != sp.n || qw_v.shape[1] != sp.k / 2 ||
      ws_v.shape[0] != sp.n || ws_v.shape[1] != sp.k / grp ||
      lu_v.shape[0] != sp.n || ld_v.shape[0] != rank || ld_v.shape[1] != sp.k ||
      sm_v.shape[0] != sp.k)
    throw std::runtime_error(w4_path.string() + ": tensor shape mismatch on " + pfx);
  return {&qw_v, &ws_v, &lu_v, &ld_v, &sm_v, rank, grp};
}

const TensorView& expect_act_scale(const Safetensors& act_file, const std::filesystem::path& act_path,
                                   const linear::int4::LayerSpec& sp) {
  const TensorView& act_v = act_file.at(sp.prefix);
  if (act_v.dtype != Dtype::bf16 || act_v.shape.size() != 1 || act_v.shape[0] != sp.k)
    throw std::runtime_error(act_path.string() + ": unexpected shape/dtype for " + sp.prefix);
  return act_v;
}

std::vector<linear::int4::LayerSpec> build_calib_specs(const std::vector<lora::Linear>& linears, int& max_n, int& max_k,
                                                       int& max_rank) {
  const std::size_t count = std::size_t(block_count) * 4;
  std::vector<linear::int4::LayerSpec> specs;
  specs.reserve(count);
  for (std::size_t idx = 0; idx < count; ++idx) {
    const int r = linear::int4::calibration_rank_for_block(int(idx / 4), block_count);
    max_n = std::max(max_n, linears[idx].rows);
    max_k = std::max(max_k, linears[idx].cols);
    max_rank = std::max(max_rank, r);
    specs.push_back({strip_diffusion_prefix(linears[idx].key), linears[idx].rows, linears[idx].cols, r});
  }
  return specs;
}

std::vector<std::string> verbatim_non_block_rel_names() {
  std::vector<std::string> names = {
      "adaln_t_table",
      "rope.inv_freq",
      "video_patch_proj.weight",
      "video_patch_proj.bias",
      "audio_patch_proj.weight",
      "audio_patch_proj.bias",
      "final_layer.norm.weight",
      "final_layer.adaln_proj.linear.weight",
      "final_layer.adaln_proj.linear.bias",
      "final_layer.video_out.weight",
      "final_layer.video_out.bias",
      "final_layer.audio_out.weight",
      "final_layer.audio_out.bias",
      "token_refiner.final_norm.weight",
      "condition_proj.bias",
  };
  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    names.push_back(at + "norm1.weight");
    names.push_back(at + "norm2.weight");
    names.push_back(at + "attn.q_norm.weight");
    names.push_back(at + "attn.k_norm.weight");
  }
  for (int i = 0; i < block_count; ++i) {
    const std::string at = "blocks." + std::to_string(i) + ".";
    names.push_back(at + "norm1.weight");
    names.push_back(at + "norm2.weight");
    names.push_back(at + "attn.q_norm.weight");
    names.push_back(at + "attn.k_norm.weight");
    names.push_back(at + "adaln_proj.linear.weight");
    names.push_back(at + "adaln_proj.linear.bias");
  }
  return names;
}

struct W4CacheTarget {
  std::filesystem::path cache_path, act_scales_path;
  std::string cache_key;
  bool load_from_self = false;
};

W4CacheTarget resolve_w4_cache_target(const std::filesystem::path& checkpoint, bool self_contained,
                                      const W4A4LoadOptions& w4a4, const lora::Stack& stack) {
  W4CacheTarget out;
  out.load_from_self = self_contained && w4a4.w4a4_weights.empty();
  out.cache_key = out.load_from_self ? "self_contained" : "explicit";
  if (!w4a4.w4a4_weights.empty() && !w4a4.adapter_overlay.empty()) {
    throw std::runtime_error(
        "w4a4: --w4a4-weights cannot be combined with an adapter overlay (--dwd-adapter); "
        "omit --w4a4-weights to auto-calibrate with the overlay");
  }
  if (out.load_from_self) {
    out.cache_path = checkpoint;
  } else if (!w4a4.w4a4_weights.empty()) {
    out.cache_path = w4a4.w4a4_weights;
    if (!std::filesystem::exists(out.cache_path))
      throw std::runtime_error("w4a4 weights not found: " + out.cache_path.string());
    const bool has_fold = std::any_of(stack.files.begin(), stack.files.end(),
                                      [](const lora::File& lf) { return lf.apply == lora::Apply::fold; });
    if (has_fold || !w4a4.fold_loras.empty())
      log("w4a4", "note: using explicit --w4a4-weights; fold --lora entries are not re-applied");
  } else {
    out.act_scales_path = linear::int4::find_act_scales(w4a4.act_scales);
    linear::int4::CacheKeyInputs kin{
        .checkpoint = checkpoint, .fold_loras = {}, .act_scales = out.act_scales_path, .adapter_overlay = w4a4.adapter_overlay};
    for (const lora::File& lf : stack.files) {
      if (lf.apply != lora::Apply::fold) continue;
      const std::uint64_t fsz = std::filesystem::exists(lf.path) ? std::filesystem::file_size(lf.path) : 0;
      kin.fold_loras.push_back({lf.path.filename().string(), lf.strength, fsz, lf.path});
    }
    out.cache_key = linear::int4::compute_cache_key(kin);
    out.cache_path = linear::int4::default_cache_path(out.cache_key);
  }
  return out;
}

linear::Weight calibrate_and_pack_layer(detail::Load& l, const lora::Linear& lin, const linear::int4::LayerSpec& sp,
                                        int layer_idx, int group_size, const Safetensors& act_file,
                                        const std::filesystem::path& act_scales_path, bf16* d_x_rms, void* out_mem,
                                        linear::int4::Calibrator& calibrator, linear::int4::W4A4StreamWriter& writer) {
  detail::load_folded_fp32(l, lin);
  const TensorView& act_v = expect_act_scale(act_file, act_scales_path, sp);
  detail::upload(l, d_x_rms, act_v.data, act_v.bytes);
  linear::Weight out = linear::int4::place_weight(out_mem, sp.n, sp.k, sp.rank, group_size);
  const auto raw = calibrator.calibrate_layer(l.values, d_x_rms, sp.n, sp.k, layer_idx, out, l.stream);
  writer.write_layer(sp, raw, l.stream);
  return out;
}

void calibrate_and_pack_block(detail::Load& l, int block_idx, int group_size, const std::vector<lora::Linear>& linears,
                              const std::vector<linear::int4::LayerSpec>& specs, const Safetensors& act_file,
                              const std::filesystem::path& act_scales_path, bf16* d_x_rms, void* d_w4_layer,
                              linear::int4::Calibrator& calibrator, linear::int4::W4A4StreamWriter& writer) {
  for (int j = 0; j < 4; ++j) {
    const std::size_t idx = std::size_t(block_idx) * 4 + j;
    calibrate_and_pack_layer(l, linears[idx], specs[idx], int(idx), group_size, act_file, act_scales_path, d_x_rms,
                             d_w4_layer, calibrator, writer);
  }
}

int load_cached_w4a4_blocks(Model& model, detail::Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                            const W4CacheTarget& target, const std::vector<linear::int4::LayerSpec>& specs,
                            std::size_t effective_budget_bytes, int max_n, int max_k, Clock::time_point t_load_start,
                            Clock::time_point t_w4) {
  std::optional<Safetensors> sidecar_owner;
  if (!target.load_from_self) sidecar_owner.emplace(target.cache_path);
  const Safetensors& w4_file = target.load_from_self ? l.file : *sidecar_owner;
  const auto w4_pfx_opt = w4a4_block_prefix(w4_file);
  if (!w4_pfx_opt)
    throw std::runtime_error(target.cache_path.string() + ": missing W4A4 block tensors (blocks.0.attn.qkv_proj.q_weight)");

  std::vector<W4LayerViews> views;
  views.reserve(specs.size());
  for (const auto& sp : specs) views.push_back(inspect_w4_layer(w4_file, target.cache_path, *w4_pfx_opt, sp));

  const std::size_t tmp_bytes = std::size_t(max_n) * (max_k / 64) * sizeof(__half) +
                                std::size_t(linear::int4::max_rank) * max_k * sizeof(bf16) +
                                std::size_t(max_k) * sizeof(bf16) + (std::size_t(8) << 20);
  __half* d_wscale_tmp = nullptr;
  bf16 *d_dn_tmp = nullptr, *d_sm_tmp = nullptr;
  const int resident = detail::load_dit_blocks(
      model, l, scratch, effective_budget_bytes, tmp_bytes,
      [&](int i, int j) {
        const std::size_t idx = std::size_t(i) * 4 + j;
        return linear::int4::weight_bytes(specs[idx].n, specs[idx].k, views[idx].rank, views[idx].grp);
      },
      [&](int) {
        d_wscale_tmp = static_cast<__half*>(scratch.alloc(std::size_t(max_n) * (max_k / 64) * sizeof(__half)));
        d_dn_tmp = static_cast<bf16*>(scratch.alloc(std::size_t(linear::int4::max_rank) * max_k * sizeof(bf16)));
        d_sm_tmp = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
      },
      [&](int, int, std::size_t idx) {
        const auto& sp = specs[idx];
        const W4LayerViews& v = views[idx];
        linear::Weight out = linear::int4::place_weight(
            l.alloc(linear::int4::weight_bytes(sp.n, sp.k, v.rank, v.grp)), sp.n, sp.k, v.rank, v.grp);
        detail::upload(l, out.codes, v.qw->data, v.qw->bytes);
        detail::upload(l, const_cast<bf16*>(out.lora_up), v.lu->data, v.lu->bytes);
        detail::upload(l, d_wscale_tmp, v.ws->data, v.ws->bytes);
        detail::upload(l, d_dn_tmp, v.ld->data, v.ld->bytes);
        detail::upload(l, d_sm_tmp, v.sm->data, v.sm->bytes);
        linear::int4::prepare_weight(d_wscale_tmp, d_dn_tmp, d_sm_tmp, out, l.stream);
        return out;
      },
      [](int) {});
  detail::drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - (target.load_from_self ? t_load_start : t_w4)).count();
  const double gb = double(std::filesystem::file_size(target.cache_path)) / 1e9;
  log("w4a4", target.load_from_self
                  ? std::format("self-contained ({:.1f} GB · loaded in {:.2f} s · {})", gb, secs, checkpoint.filename().string())
                  : std::format("cache hit (key={} · {:.1f} GB · loaded in {:.2f} s · {})", target.cache_key, gb, secs, target.cache_path.filename().string()));
  return resident;
}

void write_export_refiner_linears(detail::Load& l, const lora::Stack& stack, const std::vector<lora::Linear>& linears,
                                  std::size_t block_linear_count, void* d_ref_out, std::vector<std::byte>& host_ref_buf,
                                  linear::int4::W4A4StreamWriter& writer) {
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    const Format stored = detail::check_linear(l, lin);
    const std::string rel = strip_diffusion_prefix(lin.key);
    const bool is_patched = lora::factor_bytes(stack, lora::Apply::fold, lin.key) > 0;
    if (!is_patched && stored == Format::bf16) {
      const detail::ResolvedTensor res = detail::resolve_tensor(l, rel + ".weight");
      const TensorView& v = res.file->at(res.name);
      if (v.dtype == Dtype::bf16) {
        writer.write_host(v.data, v.bytes);
      } else {
        const std::size_t count = std::size_t(lin.rows) * lin.cols;
        std::vector<bf16> conv(count);
        read_into(*res.file, res.name, conv.data(), count);
        writer.write_host(conv.data(), count * sizeof(bf16));
      }
    } else {
      detail::load_folded_fp32(l, lin);
      const linear::Weight dev_out = detail::wrap_weight(d_ref_out, Format::bf16, lin.rows, lin.cols);
      linear::quantize_weight(Format::bf16, l.values,
                              is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                              dev_out, l.stream);
      const std::size_t bytes = std::size_t(lin.rows) * lin.cols * sizeof(bf16);
      CUDA_CHECK(cudaMemcpyAsync(host_ref_buf.data(), dev_out.codes, bytes, cudaMemcpyDeviceToHost, l.stream));
      gpu::sync_download(l.stream);
      writer.write_host(host_ref_buf.data(), bytes);
    }
  }
}

}

bool has_w4a4_blocks(const Safetensors& file) { return w4a4_block_prefix(file).has_value(); }

bool is_self_contained_w4a4(const Safetensors& file) {
  const std::string r(detail::detect_root(file));
  return has_w4a4_blocks(file) && file.has(r + "adaln_t_table") &&
         file.has(r + "token_refiner.final_norm.weight") &&
         file.has(r + "condition_proj.weight");
}

namespace detail {

int load_w4a4_blocks(Model& model, Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                     bool self_contained, const W4A4LoadOptions& w4a4, const std::vector<lora::Linear>& linears,
                     std::size_t effective_budget_bytes, std::size_t blk_value_bytes, std::size_t blk_stage_bytes,
                     std::size_t blk_factor_bytes, Clock::time_point t_load_start) {
  const auto t_w4 = Clock::now();
  const W4CacheTarget target = resolve_w4_cache_target(checkpoint, self_contained, w4a4, l.stack);
  int max_n = 0, max_k = 0, max_rank = 0;
  const std::vector<linear::int4::LayerSpec> specs = build_calib_specs(linears, max_n, max_k, max_rank);

  if (target.load_from_self || std::filesystem::exists(target.cache_path)) {
    return load_cached_w4a4_blocks(model, l, scratch, checkpoint, target, specs, effective_budget_bytes, max_n, max_k,
                                   t_load_start, t_w4);
  }

  const int calib_grp = linear::int4::calibration_group_size();
  const std::size_t calib_scratch = blk_value_bytes + blk_stage_bytes + blk_factor_bytes + (std::size_t(128) << 20);
  const Safetensors act_file(target.act_scales_path);
  bf16* d_x_rms = nullptr;
  linear::int4::Calibrator calibrator(max_n, max_k, max_rank);
  linear::int4::W4A4StreamWriter writer(target.cache_path, specs, max_rank);

  const int resident = load_dit_blocks(
      model, l, scratch, effective_budget_bytes, calib_scratch,
      [&](int i, int j) {
        const auto& sp = specs[std::size_t(i) * 4 + j];
        return linear::int4::weight_bytes(sp.n, sp.k, sp.rank, calib_grp);
      },
      [&](int r) {
        if (!w4a4.on_calibrate) {
          log("w4a4", std::format("cache miss (key={}) · calibrating {} blocks (HSVDQuant r={} + Walsh-Had H_{} + group-{} INT4 · resident={}/{})...",
                                  target.cache_key, block_count, max_rank, calib_grp, calib_grp, r, block_count));
        }
        l.values = static_cast<float*>(scratch.alloc(blk_value_bytes));
        l.stage = scratch.alloc(blk_stage_bytes);
        if (blk_factor_bytes > 0) l.factors = scratch.alloc(blk_factor_bytes);
        d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
      },
      [&](int, int, std::size_t idx) {
        const auto& sp = specs[idx];
        void* out_mem = l.alloc(linear::int4::weight_bytes(sp.n, sp.k, sp.rank, calib_grp));
        return calibrate_and_pack_layer(l, linears[idx], sp, int(idx), calib_grp, act_file, target.act_scales_path,
                                        d_x_rms, out_mem, calibrator, writer);
      },
      [&](int i) {
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_w4).count();
        if (w4a4.on_calibrate) w4a4.on_calibrate(i + 1, block_count, elapsed_ms, target.cache_key);
        else if ((i + 1) % 10 == 0) log("w4a4", std::format("calibrating [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
      });
  writer.finish();
  drain_uploader(l);
  gpu::sync_setup(l.stream);
  const double secs = std::chrono::duration<double>(Clock::now() - t_w4).count();
  const double gb = double(std::filesystem::file_size(target.cache_path)) / 1e9;
  log("w4a4", std::format("calibrated & cached (key={} · {:.1f} GB · {:.2f} s · {})", target.cache_key, gb, secs, target.cache_path.string()));
  return resident;
}

}

void export_self_contained_w4a4(const std::filesystem::path& checkpoint, const lora::Stack& stack,
                                const std::filesystem::path& out_path, cudaStream_t stream,
                                const W4A4LoadOptions& w4a4) {
  for (const lora::Linear& projection : adaln_linears()) {
    if (lora::factor_bytes(stack, lora::Apply::fold, projection.key) > 0)
      throw std::runtime_error("W4A4 export does not support LoRA folding for " + projection.key);
  }
  const auto t0 = Clock::now();
  const Safetensors file(checkpoint);
  const bool file_self_contained = is_self_contained_w4a4(file);
  if (has_w4a4_blocks(file) && !file_self_contained)
    throw std::runtime_error(checkpoint.string() + ": cannot export from a W4A4 sidecar; pass the base INT8/BF16 checkpoint");
  if (file_self_contained && w4a4.w4a4_weights.empty())
    throw std::runtime_error(checkpoint.string() + ": checkpoint is already a self-contained W4A4 model");

  std::optional<Safetensors> overlay_owner;
  if (!w4a4.adapter_overlay.empty()) overlay_owner.emplace(w4a4.adapter_overlay);

  Heap dummy_heap;
  detail::Load l{
      .path = checkpoint,
      .file = file,
      .stack = stack,
      .heap = dummy_heap,
      .stream = stream,
      .root = detail::detect_root(file),
      .overlay_path = overlay_owner ? &w4a4.adapter_overlay : nullptr,
      .overlay = overlay_owner ? &*overlay_owner : nullptr,
      .overlay_root = overlay_owner ? detail::detect_overlay_root(*overlay_owner) : std::string_view(""),
  };
  detail::check_counts(l);

  const std::vector<lora::Linear> linears = model::linears();
  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  const bool use_sidecar = !w4a4.w4a4_weights.empty();

  std::size_t max_value_bytes = 0, max_stage_bytes = 0, max_factor_bytes = 0, max_ref_bf16_bytes = 0;
  bool needs_ref_gpu = false;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    if (use_sidecar && i < block_linear_count) continue;
    const lora::Linear& lin = linears[i];
    const Format stored = detail::check_linear(l, lin);
    const std::size_t vbytes = std::size_t(lin.rows) * lin.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, lin.rows, lin.cols);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, lin.key);
    if (i < block_linear_count) {
      max_value_bytes = std::max(max_value_bytes, vbytes);
      max_stage_bytes = std::max(max_stage_bytes, sbytes);
      max_factor_bytes = std::max(max_factor_bytes, fbytes);
    } else if (fbytes > 0 || stored != Format::bf16) {
      needs_ref_gpu = true;
      max_value_bytes = std::max(max_value_bytes, vbytes);
      max_stage_bytes = std::max(max_stage_bytes, sbytes);
      max_factor_bytes = std::max(max_factor_bytes, fbytes);
      max_ref_bf16_bytes = std::max(max_ref_bf16_bytes, std::size_t(lin.rows) * lin.cols * sizeof(bf16));
    }
  }

  const std::vector<std::string> verbatim_rel = verbatim_non_block_rel_names();
  std::vector<detail::ResolvedTensor> verbatim_resolved;
  verbatim_resolved.reserve(verbatim_rel.size());
  std::vector<linear::int4::RawTensorSpec> prefix_specs;
  prefix_specs.reserve(verbatim_rel.size() + (linears.size() - block_linear_count));
  for (const std::string& rel : verbatim_rel) {
    detail::ResolvedTensor res = detail::resolve_tensor(l, rel);
    if (!res.file->has(res.name) &&
        (rel.starts_with("audio_patch_proj.") || rel.starts_with("final_layer.audio_out.")))
      continue;
    const TensorView& v = res.file->at(res.name);
    prefix_specs.push_back({std::string(detail::root) + rel, dtype_name(v.dtype), v.shape, v.bytes});
    verbatim_resolved.push_back(std::move(res));
  }
  for (std::size_t i = block_linear_count; i < linears.size(); ++i) {
    const lora::Linear& lin = linears[i];
    prefix_specs.push_back({"model." + lin.key + ".weight", "BF16", {lin.rows, lin.cols},
                            std::uint64_t(lin.rows) * lin.cols * sizeof(bf16)});
  }

  std::optional<Safetensors> sidecar_owner;
  std::vector<W4LayerViews> sidecar_views;
  std::vector<linear::int4::LayerSpec> specs;
  int max_n = 0, max_k = 0, max_rank = 0;
  int group_size = linear::int4::calibration_group_size();

  if (use_sidecar) {
    if (!w4a4.adapter_overlay.empty())
      throw std::runtime_error("export_self_contained_w4a4: --w4a4-weights sidecar cannot be combined with an adapter overlay (--dwd-adapter)");
    if (!std::filesystem::exists(w4a4.w4a4_weights))
      throw std::runtime_error("export_self_contained_w4a4: w4a4 weights not found: " + w4a4.w4a4_weights.string());
    sidecar_owner.emplace(w4a4.w4a4_weights);
    const auto pfx_opt = w4a4_block_prefix(*sidecar_owner);
    if (!pfx_opt) throw std::runtime_error(w4a4.w4a4_weights.string() + ": missing W4A4 block tensors");
    specs.reserve(block_linear_count);
    sidecar_views.reserve(block_linear_count);
    group_size = 0;
    for (std::size_t idx = 0; idx < block_linear_count; ++idx) {
      linear::int4::LayerSpec sp{strip_diffusion_prefix(linears[idx].key), linears[idx].rows, linears[idx].cols, 0};
      const W4LayerViews v = inspect_w4_layer(*sidecar_owner, w4a4.w4a4_weights, *pfx_opt, sp);
      if (group_size == 0) group_size = v.grp;
      else if (v.grp != group_size)
        throw std::runtime_error(w4a4.w4a4_weights.string() + ": mixed W4A4 group sizes (" +
                                 std::to_string(group_size) + " vs " + std::to_string(v.grp) + ")");
      sp.rank = v.rank;
      max_n = std::max(max_n, sp.n);
      max_k = std::max(max_k, sp.k);
      max_rank = std::max(max_rank, v.rank);
      specs.push_back(std::move(sp));
      sidecar_views.push_back(v);
    }
  } else {
    specs = build_calib_specs(linears, max_n, max_k, max_rank);
  }

  std::vector<std::pair<std::string, std::string>> extra_meta;
  if (const auto it = file.metadata().find("config"); it != file.metadata().end())
    extra_meta.emplace_back("config", it->second);
  linear::int4::W4A4StreamWriter writer(out_path, prefix_specs, specs, max_rank, group_size, "tela_w4a4_v1", true,
                                        extra_meta);

  for (const detail::ResolvedTensor& res : verbatim_resolved) {
    const TensorView& v = res.file->at(res.name);
    writer.write_host(v.data, v.bytes);
  }

  Heap scratch;
  if (needs_ref_gpu || !use_sidecar) {
    l.values = static_cast<float*>(scratch.alloc(max_value_bytes));
    l.stage = scratch.alloc(max_stage_bytes);
    if (max_factor_bytes > 0) l.factors = scratch.alloc(max_factor_bytes);
  }
  void* d_ref_out = needs_ref_gpu ? scratch.alloc(max_ref_bf16_bytes) : nullptr;
  std::vector<std::byte> host_ref_buf(needs_ref_gpu ? max_ref_bf16_bytes : 0);
  write_export_refiner_linears(l, stack, linears, block_linear_count, d_ref_out, host_ref_buf, writer);

  const std::string label = out_path.filename().string();
  if (use_sidecar) {
    for (int i = 0; i < block_count; ++i) {
      for (int j = 0; j < 4; ++j) {
        const W4LayerViews& v = sidecar_views[std::size_t(i) * 4 + j];
        writer.write_host(v.qw->data, v.qw->bytes);
        writer.write_host(v.ws->data, v.ws->bytes);
        writer.write_host(v.lu->data, v.lu->bytes);
        writer.write_host(v.ld->data, v.ld->bytes);
        writer.write_host(v.sm->data, v.sm->bytes);
      }
      const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      if (w4a4.on_calibrate) w4a4.on_calibrate(i + 1, block_count, elapsed_ms, label);
    }
  } else {
    const std::filesystem::path act_scales_path = linear::int4::find_act_scales(w4a4.act_scales);
    const Safetensors act_file(act_scales_path);
    auto* d_x_rms = static_cast<bf16*>(scratch.alloc(std::size_t(max_k) * sizeof(bf16)));
    std::size_t max_w4_bytes = 0;
    for (const auto& sp : specs)
      max_w4_bytes = std::max(max_w4_bytes, linear::int4::weight_bytes(sp.n, sp.k, sp.rank, group_size));
    void* d_w4_layer = scratch.alloc(max_w4_bytes, 256);
    linear::int4::Calibrator calibrator(max_n, max_k, max_rank);

    for (int i = 0; i < block_count; ++i) {
      calibrate_and_pack_block(l, i, group_size, linears, specs, act_file, act_scales_path, d_x_rms, d_w4_layer,
                               calibrator, writer);
      const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
      if (w4a4.on_calibrate) {
        w4a4.on_calibrate(i + 1, block_count, elapsed_ms, label);
      } else if ((i + 1) % 10 == 0) {
        log("w4a4", std::format("exporting [{}/{}] ({:.1f} s)", i + 1, block_count, elapsed_ms / 1000.0));
      }
    }
    gpu::sync_setup(stream);
  }

  writer.finish();
  const double secs = std::chrono::duration<double>(Clock::now() - t0).count();
  const double gb = double(std::filesystem::file_size(out_path)) / 1e9;
  log("w4a4", std::format("exported self-contained ({:.2f} GB · g={} · r={} · {:.2f} s · {})", gb, group_size,
                          max_rank, secs, out_path.string()));
}

}
