#include "models/longcat/longcat_dit.h"

#include "core/check.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/phases.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/longcat/longcat_ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace h3::longcat {
namespace {

std::size_t align256(std::size_t n) { return (n + 255) & ~std::size_t(255); }

std::size_t tensor_elems(const TensorView& v) {
  std::size_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::size_t>(d);
  return n;
}

__nv_bfloat16* upload_bf16(Heap& heap, const ShardedSafetensors& sf, const std::string& name, cudaStream_t stream) {
  const TensorView& v = sf.at(name);
  const std::size_t n = tensor_elems(v);
  std::vector<__nv_bfloat16> host(n);
  read_into(sf, name, host.data(), n);
  auto* dev = static_cast<__nv_bfloat16*>(heap.alloc(n * 2, 256));
  CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), n * 2, cudaMemcpyHostToDevice, stream));
  return dev;
}

__nv_bfloat16* upload_optional_bias(Heap& heap, const ShardedSafetensors& sf, const std::string& prefix,
                                    cudaStream_t stream) {
  const std::string bname = prefix + ".bias";
  if (!sf.has(bname)) return nullptr;
  return upload_bf16(heap, sf, bname, stream);
}

// Load a BF16 linear weight (e.g. x_embedder.proj, t_embedder, final_layer.linear).
// Also supports dequantizing small .weight_int8 + .weight_scale tensors to BF16 once at load time.
linear::Weight load_bf16_linear(Heap& heap, const ShardedSafetensors& sf, const std::string& prefix,
                                int rows, int cols, cudaStream_t stream) {
  linear::Weight w;
  w.rows = rows;
  w.cols = cols;
  const std::string wname_i8 = prefix + ".weight_int8";
  const std::string wname = prefix + ".weight";
  const std::size_t n = std::size_t(rows) * cols;
  std::vector<__nv_bfloat16> host(n);
  if (sf.has(wname_i8)) {
    const TensorView& v = sf.at(wname_i8);
    if (tensor_elems(v) != n) throw std::runtime_error("longcat load_bf16_linear: shape mismatch for " + wname_i8);
    std::vector<std::int8_t> qi(n);
    std::vector<float> sc(static_cast<std::size_t>(rows));
    read_into(sf, wname_i8, qi.data(), n);
    read_into(sf, prefix + ".weight_scale", sc.data(), static_cast<std::size_t>(rows));
    for (int r = 0; r < rows; ++r) {
      const float s = sc[static_cast<std::size_t>(r)];
      for (int c = 0; c < cols; ++c)
        host[std::size_t(r) * cols + c] = __float2bfloat16_rn(float(qi[std::size_t(r) * cols + c]) * s);
    }
  } else {
    const TensorView& v = sf.at(wname);
    if (tensor_elems(v) != n) throw std::runtime_error("longcat load_bf16_linear: shape mismatch for " + wname);
    read_into(sf, wname, host.data(), n);
  }
  w.codes = heap.alloc(n * 2, 256);
  CUDA_CHECK(cudaMemcpyAsync(w.codes, host.data(), n * 2, cudaMemcpyHostToDevice, stream));
  w.bias = upload_optional_bias(heap, sf, prefix, stream);
  return w;
}

struct QuantScratch {
  std::int8_t* i8_dev = nullptr;
  float* scale_dev = nullptr;
  float* f32_dev = nullptr;
  float* lora_f32_dev = nullptr;
  void* blas_ws = nullptr;
  std::size_t blas_ws_bytes = 0;
  std::size_t max_elems = 0;
};

// Dequantize plain per-channel INT8 weight (or read BF16/F32 weight) into scratch.f32_dev [rows, cols],
// optionally fold LoRA, and quantize into ConvRot-256 INT8 in `heap`.
void load_weight_to_f32(const ShardedSafetensors& sf, const std::string& prefix, int rows, int cols,
                        const LoRAWeightSet* fold_lora, float fold_scale, const QuantScratch& sc,
                        float* dst_f32, cudaStream_t stream) {
  const std::string wname_i8 = prefix + ".weight_int8";
  const std::string wname = sf.has(wname_i8) ? wname_i8 : (prefix + ".weight");
  const std::string sname = prefix + ".weight_scale";
  const TensorView& v = sf.at(wname);
  const std::size_t n = std::size_t(rows) * cols;
  if (tensor_elems(v) != n) throw std::runtime_error("longcat: shape mismatch for " + wname);

  if (v.dtype == Dtype::i8) {
    const TensorView& sv = sf.at(sname);
    if (tensor_elems(sv) != static_cast<std::size_t>(rows))
      throw std::runtime_error("longcat: scale shape mismatch for " + sname);
    CUDA_CHECK(cudaMemcpyAsync(sc.i8_dev, v.data, n, cudaMemcpyHostToDevice, stream));
    std::vector<float> host_scale(static_cast<std::size_t>(rows));
    read_into(sf, sname, host_scale.data(), static_cast<std::size_t>(rows));
    CUDA_CHECK(cudaMemcpyAsync(sc.scale_dev, host_scale.data(), std::size_t(rows) * 4, cudaMemcpyHostToDevice, stream));
    dequant_i8_per_channel_to_f32(sc.i8_dev, sc.scale_dev, dst_f32, rows, cols, stream);
  } else {
    std::vector<float> host_f32(n);
    read_into(sf, wname, host_f32.data(), n);
    CUDA_CHECK(cudaMemcpyAsync(dst_f32, host_f32.data(), n * 4, cudaMemcpyHostToDevice, stream));
  }

  if (fold_lora != nullptr) {
    if (const LoRABranch* br = fold_lora->find(prefix); br != nullptr) {
      fold_lora_branch_into_f32(*br, dst_f32, rows, cols, fold_scale, sc.lora_f32_dev,
                                sc.blas_ws, sc.blas_ws_bytes, stream);
    }
  }
}

linear::Weight load_int8_convrot(Heap& heap, const ShardedSafetensors& sf, const std::string& prefix,
                                 int rows, int cols, const LoRAWeightSet* fold_lora, float fold_scale,
                                 const QuantScratch& sc, cudaStream_t stream) {
  load_weight_to_f32(sf, prefix, rows, cols, fold_lora, fold_scale, sc, sc.f32_dev, stream);
  linear::Weight w;
  w.rows = rows;
  w.cols = cols;
  w.codes = heap.alloc(std::size_t(rows) * cols, 256);
  w.scale = static_cast<float*>(heap.alloc(std::size_t(rows) * 4, 256));
  linear::int8::quantize_weight(sc.f32_dev, std::nullopt, w, stream);
  w.bias = upload_optional_bias(heap, sf, prefix, stream);
  return w;
}

linear::Weight load_fused_gate_up_convrot(Heap& heap, const ShardedSafetensors& sf,
                                          const std::string& w1_prefix, const std::string& w3_prefix,
                                          int hidden, int cols, const LoRAWeightSet* fold_lora, float fold_scale,
                                          const QuantScratch& sc, cudaStream_t stream) {
  const std::size_t half_elems = std::size_t(hidden) * cols;
  load_weight_to_f32(sf, w1_prefix, hidden, cols, fold_lora, fold_scale, sc, sc.f32_dev, stream);
  load_weight_to_f32(sf, w3_prefix, hidden, cols, fold_lora, fold_scale, sc, sc.f32_dev + half_elems, stream);
  linear::Weight w;
  w.rows = 2 * hidden;
  w.cols = cols;
  w.codes = heap.alloc(std::size_t(w.rows) * cols, 256);
  w.scale = static_cast<float*>(heap.alloc(std::size_t(w.rows) * 4, 256));
  linear::int8::quantize_weight(sc.f32_dev, std::nullopt, w, stream);
  return w;
}

void run_bf16_linear(const linear::Weight& w, const __nv_bfloat16* x, int m, __nv_bfloat16* y,
                     void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  if (m <= 0) return;
  linear::DenseGemm g;
  g.w = w.codes;
  g.x = x;
  g.y = y;
  g.bias = nullptr;
  g.m = m;
  g.n = w.rows;
  g.k = w.cols;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_16BF;
  g.compute = CUBLAS_COMPUTE_32F;
  g.workspace = blas_ws;
  g.workspace_bytes = blas_ws_bytes;
  linear::dense_gemm(g, stream);
  if (w.bias != nullptr) add_bias_bf16(y, w.bias, m, w.rows, stream);
}

void run_int8_linear(const linear::Weight& w, const __nv_bfloat16* x, int m, __nv_bfloat16* y,
                     void* coded_mem, const LoRABranch* lora_a, float scale_a,
                     const LoRABranch* lora_b, float scale_b, __nv_bfloat16* lora_scratch,
                     void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  if (m <= 0) return;
  const linear::Coded cx = linear::int8::quantize(linear::Input::plain, x, m, w.cols, coded_mem, stream);
  linear::int8::multiply(cx, w, y, stream);
  if (lora_a != nullptr && scale_a != 0.f)
    apply_lora_branch_bf16(*lora_a, x, y, m, scale_a, lora_scratch, blas_ws, blas_ws_bytes, stream);
  if (lora_b != nullptr && scale_b != 0.f)
    apply_lora_branch_bf16(*lora_b, x, y, m, scale_b, lora_scratch, blas_ws, blas_ws_bytes, stream);
}

struct Timer {
  cudaEvent_t a = nullptr, b = nullptr;
  bool enabled = false;
  explicit Timer(bool en) : enabled(en) {
    if (enabled) {
      CUDA_CHECK(cudaEventCreate(&a));
      CUDA_CHECK(cudaEventCreate(&b));
    }
  }
  ~Timer() {
    if (a) cudaEventDestroy(a);
    if (b) cudaEventDestroy(b);
  }
  void start(cudaStream_t s) { if (enabled) CUDA_CHECK(cudaEventRecord(a, s)); }
  double stop(cudaStream_t s) {
    if (!enabled) return 0.0;
    CUDA_CHECK(cudaEventRecord(b, s));
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
    return double(ms);
  }
};

}  // namespace

std::vector<float2> build_rope_3d_cos_sin(int T_lat, int N_h, int N_w, int head_dim,
                                          int frame_index, int num_ref_latents) {
  const int dim_t = head_dim - 4 * (head_dim / 6);  // 44
  const int dim_h = 2 * (head_dim / 6);             // 42
  const int dim_w = 2 * (head_dim / 6);             // 42
  const int pairs_t = dim_t / 2;                    // 22
  const int pairs_h = dim_h / 2;                    // 21
  const int pairs_w = dim_w / 2;                    // 21
  const int total_pairs = head_dim / 2;             // 64
  constexpr double kBase = 10000.0;

  std::vector<double> ft(pairs_t), fh(pairs_h), fw(pairs_w);
  for (int i = 0; i < pairs_t; ++i) ft[i] = 1.0 / std::pow(kBase, double(2 * i) / double(dim_t));
  for (int i = 0; i < pairs_h; ++i) fh[i] = 1.0 / std::pow(kBase, double(2 * i) / double(dim_h));
  for (int i = 0; i < pairs_w; ++i) fw[i] = 1.0 / std::pow(kBase, double(2 * i) / double(dim_w));

  std::vector<float> grid_t(static_cast<std::size_t>(T_lat));
  if (frame_index >= 0 && num_ref_latents > 0) {
    grid_t[0] = float(frame_index);
    for (int t = 1; t < T_lat; ++t) grid_t[static_cast<std::size_t>(t)] = float(t - num_ref_latents);
  } else {
    for (int t = 0; t < T_lat; ++t) grid_t[static_cast<std::size_t>(t)] = float(t);
  }

  const std::size_t n_tok = std::size_t(T_lat) * N_h * N_w;
  std::vector<float2> out(n_tok * total_pairs);
  std::size_t tok = 0;
  for (int t = 0; t < T_lat; ++t) {
    const double gt = double(grid_t[static_cast<std::size_t>(t)]);
    for (int h = 0; h < N_h; ++h) {
      for (int w = 0; w < N_w; ++w, ++tok) {
        float2* row = out.data() + tok * total_pairs;
        int p = 0;
        for (int i = 0; i < pairs_t; ++i, ++p) {
          const double ang = gt * ft[i];
          row[p] = make_float2(float(std::cos(ang)), float(std::sin(ang)));
        }
        for (int i = 0; i < pairs_h; ++i, ++p) {
          const double ang = double(h) * fh[i];
          row[p] = make_float2(float(std::cos(ang)), float(std::sin(ang)));
        }
        for (int i = 0; i < pairs_w; ++i, ++p) {
          const double ang = double(w) * fw[i];
          row[p] = make_float2(float(std::cos(ang)), float(std::sin(ang)));
        }
      }
    }
  }
  return out;
}

std::vector<float> timestep_embedding_cpu(float t, int dim, float max_period) {
  const int half = dim / 2;
  std::vector<float> out(static_cast<std::size_t>(dim), 0.f);
  const double log_max = std::log(double(max_period));
  for (int i = 0; i < half; ++i) {
    const double freq = std::exp(-log_max * double(i) / double(half));
    const double arg = double(t) * freq;
    out[static_cast<std::size_t>(i)] = float(std::cos(arg));
    out[static_cast<std::size_t>(half + i)] = float(std::sin(arg));
  }
  return out;
}

std::vector<float> build_sigmas(int steps, bool use_distill, bool is_v16, float shift, int num_train_timesteps) {
  std::vector<float> raw;
  raw.reserve(static_cast<std::size_t>(steps));
  if (use_distill) {
    if (!is_v16) {
      // Matches pipeline_longcat_video_avatar.py:567-572 (avatar-v1.5)
      // sigmas_full = flip(linspace(0, 1, N)) -> sigmas_full[idx] = 1 - idx / (N - 1)
      // distill_indices = N - round([1..steps] * (N // steps))
      // flipped -> ascending in original order, descending sigmas!
      const int step_stride = num_train_timesteps / steps;
      std::vector<int> idx(static_cast<std::size_t>(steps));
      for (int i = 0; i < steps; ++i) {
        const int v = static_cast<int>(std::llround(double(i + 1) * double(step_stride)));
        idx[static_cast<std::size_t>(i)] = std::clamp(num_train_timesteps - v, 0, num_train_timesteps - 1);
      }
      // flip(sigmas_full[distill_indices])
      for (int i = steps - 1; i >= 0; --i) {
        const int k = idx[static_cast<std::size_t>(i)];
        const float s = 1.0f - float(k) / float(num_train_timesteps - 1);
        raw.push_back(s);
      }
    } else {
      // Matches 1.6 / general distill schedule: linspace from 1.0 down to 1/steps
      const int step_stride = num_train_timesteps / steps;
      for (int i = steps; i >= 1; --i) {
        raw.push_back(float(i * step_stride) / float(num_train_timesteps));
      }
    }
  } else {
    for (int i = 0; i < steps; ++i) {
      const float t = (steps > 1) ? float(i) / float(steps - 1) : 0.f;
      raw.push_back(1.0f * (1.0f - t) + 0.001f * t);
    }
  }

  // FlowMatchEulerDiscreteScheduler shift: sigma' = shift * sigma / (1 + (shift - 1) * sigma)
  std::vector<float> sigmas;
  sigmas.reserve(static_cast<std::size_t>(steps + 1));
  for (float s : raw) {
    const float shifted = (shift * s) / (1.0f + (shift - 1.0f) * s);
    sigmas.push_back(shifted);
  }
  sigmas.push_back(0.0f);
  return sigmas;
}

void LongCatDiT::unload() {
  blocks.clear();
  if (blas_ws != nullptr) {
    cudaFree(blas_ws);
    blas_ws = nullptr;
  }
  scratch_arena.release();
  weights_heap.reset();
  loaded = false;
}

void LongCatDiT::load(const std::filesystem::path& model_dir, const LoadOptions& opts, cudaStream_t stream) {
  unload();
  const auto t0 = std::chrono::steady_clock::now();

  ShardedSafetensors sf(model_dir);
  LoRAWeightSet fold_lora;
  const LoRAWeightSet* fold_ptr = nullptr;
  if (!opts.fold_lora_path.empty()) {
    fold_lora = load_lora_bf16(opts.fold_lora_path, stream);
    fold_ptr = &fold_lora;
  }

  CUDA_CHECK(cudaMalloc(&blas_ws, blas_ws_bytes));

  // Allocate temporary GPU scratch for ConvRot-256 conversion (largest weight is fused gate_up [22016, 4096] = 90.2M elems)
  constexpr std::size_t kMaxElems = std::size_t(22016) * 4096;
  QuantScratch sc;
  sc.max_elems = kMaxElems;
  sc.blas_ws = blas_ws;
  sc.blas_ws_bytes = blas_ws_bytes;
  CUDA_CHECK(cudaMalloc(&sc.i8_dev, std::size_t(12288) * 4096));
  CUDA_CHECK(cudaMalloc(&sc.scale_dev, 24576 * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&sc.f32_dev, kMaxElems * sizeof(float)));
  if (fold_ptr != nullptr) {
    // Max single block LoRA: blk_out=11008, rank=128, cols=11008 -> ~2.9M floats (~11.6 MB)
    CUDA_CHECK(cudaMalloc(&sc.lora_f32_dev, std::size_t(11008 * 128 + 128 * 11008) * sizeof(float)));
  }

  // Heap auto-reserves VA and grows on demand via alloc()
  weights_heap.reset();

  // Non-block weights
  x_embedder = load_bf16_linear(weights_heap, sf, "x_embedder.proj", cfg.hidden_size, 64, stream);
  t_mlp0 = load_bf16_linear(weights_heap, sf, "t_embedder.mlp.0", cfg.adaln_tembed_dim, cfg.frequency_embedding_size, stream);
  t_mlp2 = load_bf16_linear(weights_heap, sf, "t_embedder.mlp.2", cfg.adaln_tembed_dim, cfg.adaln_tembed_dim, stream);
  y_proj0 = load_int8_convrot(weights_heap, sf, "y_embedder.y_proj.0", cfg.hidden_size, cfg.caption_channels, nullptr, 1.f, sc, stream);
  y_proj2 = load_int8_convrot(weights_heap, sf, "y_embedder.y_proj.2", cfg.hidden_size, cfg.hidden_size, nullptr, 1.f, sc, stream);

  audio_proj1 = load_bf16_linear(weights_heap, sf, "audio_proj.proj1", 512, 32000, stream);
  audio_proj1_vf = load_bf16_linear(weights_heap, sf, "audio_proj.proj1_vf", 512, 51200, stream);
  audio_proj2 = load_int8_convrot(weights_heap, sf, "audio_proj.proj2", 512, 512, nullptr, 1.f, sc, stream);
  audio_proj3 = load_int8_convrot(weights_heap, sf, "audio_proj.proj3", cfg.audio_context_tokens * cfg.audio_out_dim, 512, nullptr, 1.f, sc, stream);
  audio_norm_w = upload_bf16(weights_heap, sf, "audio_proj.norm.weight", stream);
  audio_norm_b = upload_bf16(weights_heap, sf, "audio_proj.norm.bias", stream);

  final_adaln = load_int8_convrot(weights_heap, sf, "final_layer.adaLN_modulation.1", 2 * cfg.hidden_size, cfg.adaln_tembed_dim, nullptr, 1.f, sc, stream);
  final_linear = load_bf16_linear(weights_heap, sf, "final_layer.linear", 64, cfg.hidden_size, stream);

  blocks.resize(static_cast<std::size_t>(cfg.depth));
  for (int i = 0; i < cfg.depth; ++i) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    BlockWeights& b = blocks[static_cast<std::size_t>(i)];
    b.adaln_mod = load_int8_convrot(weights_heap, sf, p + "adaLN_modulation.1", 6 * cfg.hidden_size, cfg.adaln_tembed_dim, nullptr, 1.f, sc, stream);
    b.audio_adaln_mod = load_int8_convrot(weights_heap, sf, p + "audio_adaLN_modulation.1", 3 * cfg.hidden_size, cfg.adaln_tembed_dim, nullptr, 1.f, sc, stream);

    b.attn_qkv = load_int8_convrot(weights_heap, sf, p + "attn.qkv", 3 * cfg.hidden_size, cfg.hidden_size, fold_ptr, opts.fold_lora_scale, sc, stream);
    b.attn_q_norm = upload_bf16(weights_heap, sf, p + "attn.q_norm.weight", stream);
    b.attn_k_norm = upload_bf16(weights_heap, sf, p + "attn.k_norm.weight", stream);
    b.attn_proj = load_int8_convrot(weights_heap, sf, p + "attn.proj", cfg.hidden_size, cfg.hidden_size, fold_ptr, opts.fold_lora_scale, sc, stream);

    b.pre_crs_norm_w = upload_bf16(weights_heap, sf, p + "pre_crs_attn_norm.weight", stream);
    b.pre_crs_norm_b = upload_bf16(weights_heap, sf, p + "pre_crs_attn_norm.bias", stream);
    b.cross_q = load_int8_convrot(weights_heap, sf, p + "cross_attn.q_linear", cfg.hidden_size, cfg.hidden_size, fold_ptr, opts.fold_lora_scale, sc, stream);
    b.cross_kv = load_int8_convrot(weights_heap, sf, p + "cross_attn.kv_linear", 2 * cfg.hidden_size, cfg.hidden_size, fold_ptr, opts.fold_lora_scale, sc, stream);
    b.cross_q_norm = upload_bf16(weights_heap, sf, p + "cross_attn.q_norm.weight", stream);
    b.cross_k_norm = upload_bf16(weights_heap, sf, p + "cross_attn.k_norm.weight", stream);
    b.cross_proj = load_int8_convrot(weights_heap, sf, p + "cross_attn.proj", cfg.hidden_size, cfg.hidden_size, fold_ptr, opts.fold_lora_scale, sc, stream);

    b.pre_vid_norm_w = upload_bf16(weights_heap, sf, p + "pre_video_crs_attn_norm.weight", stream);
    b.pre_vid_norm_b = upload_bf16(weights_heap, sf, p + "pre_video_crs_attn_norm.bias", stream);
    b.audio_q = load_int8_convrot(weights_heap, sf, p + "audio_cross_attn.q_linear", cfg.hidden_size, cfg.hidden_size, nullptr, 1.f, sc, stream);
    b.audio_kv = load_int8_convrot(weights_heap, sf, p + "audio_cross_attn.kv_linear", 2 * cfg.hidden_size, cfg.audio_out_dim, nullptr, 1.f, sc, stream);
    b.audio_q_norm = upload_bf16(weights_heap, sf, p + "audio_cross_attn.q_norm.weight", stream);
    b.audio_k_norm = upload_bf16(weights_heap, sf, p + "audio_cross_attn.k_norm.weight", stream);
    b.audio_proj = load_int8_convrot(weights_heap, sf, p + "audio_cross_attn.proj", cfg.hidden_size, cfg.hidden_size, nullptr, 1.f, sc, stream);

    b.ffn_fused = opts.fuse_ffn;
    if (b.ffn_fused) {
      b.ffn_gate_up = load_fused_gate_up_convrot(weights_heap, sf, p + "ffn.w1", p + "ffn.w3", cfg.mlp_hidden, cfg.hidden_size, fold_ptr, opts.fold_lora_scale, sc, stream);
    } else {
      b.ffn_w1 = load_int8_convrot(weights_heap, sf, p + "ffn.w1", cfg.mlp_hidden, cfg.hidden_size, fold_ptr, opts.fold_lora_scale, sc, stream);
      b.ffn_w3 = load_int8_convrot(weights_heap, sf, p + "ffn.w3", cfg.mlp_hidden, cfg.hidden_size, fold_ptr, opts.fold_lora_scale, sc, stream);
    }
    b.ffn_w2 = load_int8_convrot(weights_heap, sf, p + "ffn.w2", cfg.hidden_size, cfg.mlp_hidden, fold_ptr, opts.fold_lora_scale, sc, stream);
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaFree(sc.i8_dev);
  cudaFree(sc.scale_dev);
  cudaFree(sc.f32_dev);
  if (sc.lora_f32_dev) cudaFree(sc.lora_f32_dev);
  sf.advise_dontneed();

  loaded = true;
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  log("longcat", "loaded 48-block ConvRot-256 DiT in " + std::to_string(sec) + "s, fold_lora=" +
                     std::string(fold_ptr ? "yes" : "no") + ", fuse_ffn=" + std::string(opts.fuse_ffn ? "yes" : "no") +
                     ", vram_used_mb=" + std::to_string((total_b - free_b) / (1024 * 1024)));
}

void LongCatDiT::encode_caption(const __nv_bfloat16* raw_text, const std::int32_t* text_mask,
                                __nv_bfloat16* out_text, cudaStream_t stream) {
  const int rows = cfg.model_max_length;
  const int dim = cfg.hidden_size;
  const std::size_t cbytes = linear::int8::coded_bytes(linear::Input::plain, rows, dim);
  const std::size_t mid_bytes = std::size_t(rows) * dim * 2;
  const std::size_t need = align256(cbytes) + align256(mid_bytes);
  scratch_arena.reserve(need);
  scratch_arena.reset();
  void* coded = scratch_arena.alloc(cbytes, 256);
  auto* mid = static_cast<__nv_bfloat16*>(scratch_arena.alloc(mid_bytes, 256));

  run_int8_linear(y_proj0, raw_text, rows, mid, coded, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
  gelu_tanh_bf16(mid, mid, std::size_t(rows) * dim, stream);
  run_int8_linear(y_proj2, mid, rows, out_text, coded, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
  if (text_mask != nullptr) {
    zero_masked_rows_bf16(out_text, text_mask, rows, dim, stream);
  }
}

void LongCatDiT::encode_audio(const __nv_bfloat16* audio_embs, int T_vid, int T_lat,
                              __nv_bfloat16* out_audio, cudaStream_t stream) {
  const std::size_t f0_bytes = 32000 * 2;
  const std::size_t vf_bytes = std::size_t(std::max(1, T_lat - 1)) * 51200 * 2;
  const std::size_t h512_bytes = std::size_t(T_lat) * 512 * 2;
  const std::size_t cbytes = linear::int8::coded_bytes(linear::Input::plain, T_lat, 512);
  const std::size_t need = align256(f0_bytes) + align256(vf_bytes) + align256(h512_bytes) * 2 + align256(cbytes);
  scratch_arena.reserve(need);
  scratch_arena.reset();
  auto* f0_in = static_cast<__nv_bfloat16*>(scratch_arena.alloc(f0_bytes, 256));
  auto* vf_in = static_cast<__nv_bfloat16*>(scratch_arena.alloc(vf_bytes, 256));
  auto* h512 = static_cast<__nv_bfloat16*>(scratch_arena.alloc(h512_bytes, 256));
  auto* h512_2 = static_cast<__nv_bfloat16*>(scratch_arena.alloc(h512_bytes, 256));
  void* coded = scratch_arena.alloc(cbytes, 256);

  slice_audio_windows_bf16(audio_embs, f0_in, vf_in, T_vid, T_lat, stream);
  run_bf16_linear(audio_proj1, f0_in, 1, h512, blas_ws, blas_ws_bytes, stream);
  if (T_lat > 1) {
    run_bf16_linear(audio_proj1_vf, vf_in, T_lat - 1, h512 + 512, blas_ws, blas_ws_bytes, stream);
  }
  silu_bf16(h512, h512, std::size_t(T_lat) * 512, stream);
  run_int8_linear(audio_proj2, h512, T_lat, h512_2, coded, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
  silu_bf16(h512_2, h512_2, std::size_t(T_lat) * 512, stream);
  run_int8_linear(audio_proj3, h512_2, T_lat, out_audio, coded, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
  layernorm_bf16(out_audio, audio_norm_w, audio_norm_b, out_audio,
                 T_lat * cfg.audio_context_tokens, cfg.audio_out_dim, cfg.eps, stream);
}

void LongCatDiT::forward_step(const float* latents_f32, float timestep, const __nv_bfloat16* text_proj,
                              const __nv_bfloat16* audio_proj, const float2* rope_cos_sin,
                              const std::int32_t* attn_order, void* attn_ws,
                              const SampleRequest& req, int step_idx, float* v_pred_f32,
                              ProfileStats* prof, cudaStream_t stream) {
  const int T = req.T_lat;
  const int N_h = req.H_lat / 2;
  const int N_w = req.W_lat / 2;
  const int HW = N_h * N_w;
  const int N_tot = T * HW;
  const int T_cond = req.num_cond_latents;
  const int T_noise = T - T_cond;
  const int N_cond = T_cond * HW;
  const int N_noise = T_noise * HW;
  const int D = cfg.hidden_size;
  const int H_ffn = cfg.mlp_hidden;

  // Determine active runtime LoRA weights for this step (supports 1.5 single LoRA and 1.6 mix_steps scheduling)
  const LoRAWeightSet* active_a = nullptr;
  const LoRAWeightSet* active_b = nullptr;
  float scale_a = 0.f, scale_b = 0.f;
  if (req.lora_a != nullptr && req.lora_b != nullptr) {
    // 1.6 dual LoRA: loraA for step < mix_steps, loraB for step >= mix_steps (with mix_alpha)
    if (step_idx < req.mix_steps) {
      active_a = req.lora_a;
      scale_a = req.mix_alpha;
    } else {
      active_b = req.lora_b;
      scale_b = 1.0f;
    }
  } else if (req.lora_a != nullptr) {
    active_a = req.lora_a;
    scale_a = 1.0f;
  } else if (req.lora_b != nullptr) {
    active_b = req.lora_b;
    scale_b = 1.0f;
  }

  // Reserve & lay out single shared scratch Arena (peak ~1.8-2.5 GiB)
  const std::size_t x_bytes = align256(std::size_t(N_tot) * D * 2);
  const std::size_t qkv_bytes = align256(std::size_t(N_tot) * 3 * D * 2);
  const std::size_t ffn_bytes = align256(std::size_t(N_tot) * (blocks[0].ffn_fused ? H_ffn : 2 * H_ffn) * 2);
  const std::size_t coded_bytes = align256(std::max(
      linear::int8::coded_bytes(linear::Input::plain, N_tot, D),
      linear::int8::coded_bytes(linear::Input::plain, N_tot, H_ffn)));
  const std::size_t lora_scratch_bytes = align256(std::size_t(N_tot) * 384 * 2);  // max rank 3*128
  const std::size_t mod_bytes = align256(std::size_t(T) * 6 * D * 4);
  const std::size_t amod_bytes = align256(std::size_t(std::max(1, T_noise)) * 3 * D * 4);
  const std::size_t shared_big_bytes = std::max(qkv_bytes, ffn_bytes);

  const std::size_t mod_bf16_bytes = align256(std::size_t(T) * 6 * D * 2);
  const std::size_t t_freq_bytes = align256(std::size_t(T) * 256 * 2);
  const std::size_t t_emb_bytes = align256(std::size_t(T) * 512 * 2);
  const std::size_t patches_bytes = align256(std::size_t(N_tot) * 64 * 2);
  const std::size_t text_kv_bytes = align256(std::size_t(cfg.model_max_length) * 2 * D * 2);
  const std::size_t aud_kv_bytes = align256(std::size_t(std::max(1, T_noise)) * cfg.audio_context_tokens * 2 * D * 2);

  const std::size_t need_arena = x_bytes * 3 + shared_big_bytes + coded_bytes + lora_scratch_bytes +
                                 mod_bytes + amod_bytes + mod_bf16_bytes + t_freq_bytes +
                                 t_emb_bytes * 2 + patches_bytes + text_kv_bytes + aud_kv_bytes;
  scratch_arena.reserve(need_arena);
  scratch_arena.reset();

  auto* x = static_cast<__nv_bfloat16*>(scratch_arena.alloc(x_bytes, 256));
  auto* h_norm = static_cast<__nv_bfloat16*>(scratch_arena.alloc(x_bytes, 256));
  auto* h_out = static_cast<__nv_bfloat16*>(scratch_arena.alloc(x_bytes, 256));
  auto* big_buf = static_cast<__nv_bfloat16*>(scratch_arena.alloc(shared_big_bytes, 256));
  void* coded_mem = scratch_arena.alloc(coded_bytes, 256);
  auto* lora_scratch = static_cast<__nv_bfloat16*>(scratch_arena.alloc(lora_scratch_bytes, 256));
  auto* mod_f32 = static_cast<float*>(scratch_arena.alloc(mod_bytes, 256));
  auto* amod_f32 = static_cast<float*>(scratch_arena.alloc(amod_bytes, 256));
  auto* mod_bf16 = static_cast<__nv_bfloat16*>(scratch_arena.alloc(mod_bf16_bytes, 256));
  auto* t_freq_bf16 = static_cast<__nv_bfloat16*>(scratch_arena.alloc(t_freq_bytes, 256));
  auto* t_emb_bf16 = static_cast<__nv_bfloat16*>(scratch_arena.alloc(t_emb_bytes, 256));
  auto* t_emb_silu = static_cast<__nv_bfloat16*>(scratch_arena.alloc(t_emb_bytes, 256));
  auto* patches_64 = static_cast<__nv_bfloat16*>(scratch_arena.alloc(patches_bytes, 256));
  auto* text_kv = static_cast<__nv_bfloat16*>(scratch_arena.alloc(text_kv_bytes, 256));
  auto* aud_kv = static_cast<__nv_bfloat16*>(scratch_arena.alloc(aud_kv_bytes, 256));

  Timer tm(prof != nullptr && req.profile);
  const auto step_t0 = std::chrono::steady_clock::now();

  // 1. Patchify + x_embedder
  tm.start(stream);
  patchify_3d_f32_to_bf16(latents_f32, patches_64, cfg.in_channels, T, req.H_lat, req.W_lat, stream);
  run_bf16_linear(x_embedder, patches_64, N_tot, x, blas_ws, blas_ws_bytes, stream);

  // 2. Per-frame timestep embedding: cond frames = 0, noise frames = timestep
  std::vector<__nv_bfloat16> host_tfreq(static_cast<std::size_t>(T) * 256);
  const std::vector<float> emb0 = timestep_embedding_cpu(0.f, 256, 10000.f);
  const std::vector<float> embt = timestep_embedding_cpu(timestep, 256, 10000.f);
  for (int t = 0; t < T; ++t) {
    const auto& src = (t < T_cond) ? emb0 : embt;
    for (int i = 0; i < 256; ++i)
      host_tfreq[std::size_t(t) * 256 + i] = __float2bfloat16_rn(src[static_cast<std::size_t>(i)]);
  }
  CUDA_CHECK(cudaMemcpyAsync(t_freq_bf16, host_tfreq.data(), host_tfreq.size() * 2, cudaMemcpyHostToDevice, stream));
  run_bf16_linear(t_mlp0, t_freq_bf16, T, t_emb_bf16, blas_ws, blas_ws_bytes, stream);
  silu_bf16(t_emb_bf16, t_emb_bf16, std::size_t(T) * 512, stream);
  run_bf16_linear(t_mlp2, t_emb_bf16, T, t_emb_silu, blas_ws, blas_ws_bytes, stream);
  silu_bf16(t_emb_silu, t_emb_silu, std::size_t(T) * 512, stream);
  if (prof) prof->other_ms += tm.stop(stream);

  auto find_lora = [](const LoRAWeightSet* ws, const std::string& key) -> const LoRABranch* {
    return ws ? ws->find(key) : nullptr;
  };

  // 3. 48 Transformer blocks
  for (int i = 0; i < cfg.depth; ++i) {
    const BlockWeights& b = blocks[static_cast<std::size_t>(i)];
    const std::string p = "blocks." + std::to_string(i) + ".";

    // 3a. AdaLN modulations
    tm.start(stream);
    run_int8_linear(b.adaln_mod, t_emb_silu, T, mod_bf16, coded_mem, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
    bf16_to_f32(mod_bf16, mod_f32, std::size_t(T) * 6 * D, stream);
    if (T_noise > 0) {
      run_int8_linear(b.audio_adaln_mod, t_emb_silu + std::size_t(T_cond) * 512, T_noise, mod_bf16, coded_mem,
                      nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
      bf16_to_f32(mod_bf16, amod_f32, std::size_t(T_noise) * 3 * D, stream);
    }
    if (prof) prof->other_ms += tm.stop(stream);

    // 3b. Self-Attention
    tm.start(stream);
    adaln_mod_bf16(x, mod_f32, 6 * D, 0, D, h_norm, T, HW, D, cfg.eps, stream);
    run_int8_linear(b.attn_qkv, h_norm, N_tot, big_buf, coded_mem,
                    find_lora(active_a, p + "attn.qkv"), scale_a,
                    find_lora(active_b, p + "attn.qkv"), scale_b,
                    lora_scratch, blas_ws, blas_ws_bytes, stream);
    __nv_bfloat16* q_ptr = big_buf;
    __nv_bfloat16* k_ptr = big_buf + D;
    __nv_bfloat16* v_ptr = big_buf + 2 * D;
    rms_norm_heads_bf16(q_ptr, b.attn_q_norm, N_tot, cfg.num_heads, cfg.head_dim, 3 * D, cfg.eps, stream);
    rms_norm_heads_bf16(k_ptr, b.attn_k_norm, N_tot, cfg.num_heads, cfg.head_dim, 3 * D, cfg.eps, stream);
    apply_rope_3d_interleaved_bf16(q_ptr, k_ptr, rope_cos_sin, N_tot, cfg.num_heads, cfg.head_dim, 3 * D, stream);

    if (req.attn_mode != AttnMode::bf16 && attn_order != nullptr && attn_ws != nullptr) {
      // M3 SM86 Fast Attention: INT8 QK (284 TOPS) + FP16-accum PV (142 TFLOPS) or U8S8 PV (284 TOPS)!
      const attn::Path apath = (req.attn_mode == AttnMode::int8) ? attn::Path::mma_int8 : attn::Path::mma_int8_f16;
      attn::Source src;
      src.q = q_ptr;
      src.k = k_ptr;
      src.v = v_ptr;
      src.row_stride = 3 * D;
      src.head_stride = cfg.head_dim;
      src.input = attn::Input::normed;
      src.queries = N_tot;
      const attn::DenseOperands ops = attn::carve_dense(apath, attn_ws, N_tot, cfg.num_heads);
      attn::Device dev{};
      cudaDeviceGetAttribute(&dev.sms, cudaDevAttrMultiProcessorCount, 0);
      int smem_attr = 0;
      cudaDeviceGetAttribute(&smem_attr, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
      dev.smem_per_sm = static_cast<std::size_t>(smem_attr);
      dev.l2 = linear::device_l2_bytes(0);
      attn::prepare_dense(apath, src, attn_order, N_tot, cfg.num_heads, ops, stream);
      attn::run_dense(apath, src, attn_order, N_tot, cfg.num_heads, ops, attn::pick_shape(apath, dev), h_out, stream);
      // Overwrite cond frames [0..N_cond-1] with cond-only self-attention (<0.2ms) so cond never attends to noise!
      if (N_cond > 0) {
        flash::Args fa_c;
        fa_c.q = q_ptr;
        fa_c.k = k_ptr;
        fa_c.v = v_ptr;
        fa_c.row_stride = 3 * D;
        fa_c.head_stride = cfg.head_dim;
        fa_c.rows = N_cond;
        fa_c.q_heads = cfg.num_heads;
        fa_c.kv_heads = cfg.num_heads;
        fa_c.head_dim = cfg.head_dim;
        fa_c.mask = flash::Mask::full;
        fa_c.out = h_out;
        flash::attend(fa_c, stream);
      }
    } else if (N_cond > 0) {
      // Cond tokens attend only to cond tokens
      flash::Args fa_c;
      fa_c.q = q_ptr;
      fa_c.k = k_ptr;
      fa_c.v = v_ptr;
      fa_c.row_stride = 3 * D;
      fa_c.head_stride = cfg.head_dim;
      fa_c.rows = N_cond;
      fa_c.q_heads = cfg.num_heads;
      fa_c.kv_heads = cfg.num_heads;
      fa_c.head_dim = cfg.head_dim;
      fa_c.mask = flash::Mask::full;
      fa_c.out = h_out;
      flash::attend(fa_c, stream);

      // Noise tokens attend to ALL tokens (cond + noise)
      if (N_noise > 0) {
        flash::Args fa_n;
        fa_n.q = q_ptr + std::size_t(N_cond) * 3 * D;
        fa_n.k = k_ptr;
        fa_n.v = v_ptr;
        fa_n.row_stride = 3 * D;
        fa_n.head_stride = cfg.head_dim;
        fa_n.rows = N_noise;
        fa_n.kv_rows = N_tot;
        fa_n.kv_row_stride = 3 * D;
        fa_n.kv_head_stride = cfg.head_dim;
        fa_n.q_heads = cfg.num_heads;
        fa_n.kv_heads = cfg.num_heads;
        fa_n.head_dim = cfg.head_dim;
        fa_n.mask = flash::Mask::full;
        fa_n.out = h_out + std::size_t(N_cond) * D;
        flash::attend(fa_n, stream);
      }
    } else {
      flash::Args fa;
      fa.q = q_ptr;
      fa.k = k_ptr;
      fa.v = v_ptr;
      fa.row_stride = 3 * D;
      fa.head_stride = cfg.head_dim;
      fa.rows = N_tot;
      fa.q_heads = cfg.num_heads;
      fa.kv_heads = cfg.num_heads;
      fa.head_dim = cfg.head_dim;
      fa.mask = flash::Mask::full;
      fa.out = h_out;
      flash::attend(fa, stream);
    }

    run_int8_linear(b.attn_proj, h_out, N_tot, h_norm, coded_mem,
                    find_lora(active_a, p + "attn.proj"), scale_a,
                    find_lora(active_b, p + "attn.proj"), scale_b,
                    lora_scratch, blas_ws, blas_ws_bytes, stream);
    gated_residual_add_bf16(x, h_norm, mod_f32, 6 * D, 2 * D, T, HW, D, stream);
    if (prof) prof->self_attn_ms += tm.stop(stream);

    // 3c. Text Cross-Attention (noise tokens only)
    if (N_noise > 0) {
      tm.start(stream);
      __nv_bfloat16* x_noise = x + std::size_t(N_cond) * D;
      layernorm_bf16(x_noise, b.pre_crs_norm_w, b.pre_crs_norm_b, h_norm, N_noise, D, cfg.eps, stream);
      run_int8_linear(b.cross_q, h_norm, N_noise, big_buf, coded_mem,
                      find_lora(active_a, p + "cross_attn.q_linear"), scale_a,
                      find_lora(active_b, p + "cross_attn.q_linear"), scale_b,
                      lora_scratch, blas_ws, blas_ws_bytes, stream);
      run_int8_linear(b.cross_kv, text_proj, cfg.model_max_length, text_kv, coded_mem,
                      find_lora(active_a, p + "cross_attn.kv_linear"), scale_a,
                      find_lora(active_b, p + "cross_attn.kv_linear"), scale_b,
                      lora_scratch, blas_ws, blas_ws_bytes, stream);
      rms_norm_heads_bf16(big_buf, b.cross_q_norm, N_noise, cfg.num_heads, cfg.head_dim, D, cfg.eps, stream);
      rms_norm_heads_bf16(text_kv, b.cross_k_norm, cfg.model_max_length, cfg.num_heads, cfg.head_dim, 2 * D, cfg.eps, stream);

      flash::Args fa_txt;
      fa_txt.q = big_buf;
      fa_txt.k = text_kv;
      fa_txt.v = text_kv + D;
      fa_txt.row_stride = D;
      fa_txt.head_stride = cfg.head_dim;
      fa_txt.rows = N_noise;
      fa_txt.kv_rows = cfg.model_max_length;
      fa_txt.kv_row_stride = 2 * D;
      fa_txt.kv_head_stride = cfg.head_dim;
      fa_txt.q_heads = cfg.num_heads;
      fa_txt.kv_heads = cfg.num_heads;
      fa_txt.head_dim = cfg.head_dim;
      fa_txt.mask = flash::Mask::full;
      fa_txt.out = h_out;
      flash::attend(fa_txt, stream);

      run_int8_linear(b.cross_proj, h_out, N_noise, h_norm, coded_mem,
                      find_lora(active_a, p + "cross_attn.proj"), scale_a,
                      find_lora(active_b, p + "cross_attn.proj"), scale_b,
                      lora_scratch, blas_ws, blas_ws_bytes, stream);
      residual_add_bf16(x_noise, h_norm, std::size_t(N_noise) * D, stream);
      if (prof) prof->text_cross_ms += tm.stop(stream);

      // 3d. Per-Frame Audio Cross-Attention (noise tokens only) + post-modulate + audio gate
      tm.start(stream);
      layernorm_bf16(x_noise, b.pre_vid_norm_w, b.pre_vid_norm_b, h_norm, N_noise, D, cfg.eps, stream);
      run_int8_linear(b.audio_q, h_norm, N_noise, big_buf, coded_mem, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
      const __nv_bfloat16* aud_noise = audio_proj + std::size_t(T_cond) * cfg.audio_context_tokens * cfg.audio_out_dim;
      const int aud_rows = T_noise * cfg.audio_context_tokens;
      run_int8_linear(b.audio_kv, aud_noise, aud_rows, aud_kv, coded_mem, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
      rms_norm_heads_bf16(big_buf, b.audio_q_norm, N_noise, cfg.num_heads, cfg.head_dim, D, cfg.eps, stream);
      rms_norm_heads_bf16(aud_kv, b.audio_k_norm, aud_rows, cfg.num_heads, cfg.head_dim, 2 * D, cfg.eps, stream);

      for (int tf = 0; tf < T_noise; ++tf) {
        flash::Args fa_a;
        fa_a.q = big_buf + std::size_t(tf) * HW * D;
        fa_a.k = aud_kv + std::size_t(tf) * cfg.audio_context_tokens * 2 * D;
        fa_a.v = fa_a.k + D;
        fa_a.row_stride = D;
        fa_a.head_stride = cfg.head_dim;
        fa_a.rows = HW;
        fa_a.kv_rows = cfg.audio_context_tokens;
        fa_a.kv_row_stride = 2 * D;
        fa_a.kv_head_stride = cfg.head_dim;
        fa_a.q_heads = cfg.num_heads;
        fa_a.kv_heads = cfg.num_heads;
        fa_a.head_dim = cfg.head_dim;
        fa_a.mask = flash::Mask::full;
        fa_a.out = h_out + std::size_t(tf) * HW * D;
        flash::attend(fa_a, stream);
      }
      run_int8_linear(b.audio_proj, h_out, N_noise, h_norm, coded_mem, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
      // Post-attention modulate_fp32(mod_norm_attn, audio_output_noise, shift, scale) then gate!
      adaln_mod_bf16(h_norm, amod_f32, 3 * D, 0, D, h_out, T_noise, HW, D, cfg.eps, stream);
      gated_residual_add_bf16(x_noise, h_out, amod_f32, 3 * D, 2 * D, T_noise, HW, D, stream);
      if (prof) prof->audio_cross_ms += tm.stop(stream);
    }

    // 3e. FFN SwiGLU with modulation
    tm.start(stream);
    adaln_mod_bf16(x, mod_f32, 6 * D, 3 * D, 4 * D, h_norm, T, HW, D, cfg.eps, stream);
    if (b.ffn_fused) {
      const linear::Coded cx = linear::int8::quantize(linear::Input::plain, h_norm, N_tot, D, coded_mem, stream);
      linear::int8::multiply_swiglu(cx, b.ffn_gate_up, big_buf, stream);
    } else {
      __nv_bfloat16* gate_buf = big_buf;
      __nv_bfloat16* up_buf = big_buf + std::size_t(N_tot) * H_ffn;
      run_int8_linear(b.ffn_w1, h_norm, N_tot, gate_buf, coded_mem,
                      find_lora(active_a, p + "ffn.w1"), scale_a,
                      find_lora(active_b, p + "ffn.w1"), scale_b,
                      lora_scratch, blas_ws, blas_ws_bytes, stream);
      run_int8_linear(b.ffn_w3, h_norm, N_tot, up_buf, coded_mem,
                      find_lora(active_a, p + "ffn.w3"), scale_a,
                      find_lora(active_b, p + "ffn.w3"), scale_b,
                      lora_scratch, blas_ws, blas_ws_bytes, stream);
      swiglu_bf16(gate_buf, up_buf, gate_buf, std::size_t(N_tot) * H_ffn, stream);
    }
    run_int8_linear(b.ffn_w2, big_buf, N_tot, h_out, coded_mem,
                    find_lora(active_a, p + "ffn.w2"), scale_a,
                    find_lora(active_b, p + "ffn.w2"), scale_b,
                    lora_scratch, blas_ws, blas_ws_bytes, stream);
    gated_residual_add_bf16(x, h_out, mod_f32, 6 * D, 5 * D, T, HW, D, stream);
    if (prof) prof->ffn_ms += tm.stop(stream);
  }

  // 4. Final layer + unpatchify
  tm.start(stream);
  run_int8_linear(final_adaln, t_emb_silu, T, mod_bf16, coded_mem, nullptr, 0.f, nullptr, 0.f, nullptr, blas_ws, blas_ws_bytes, stream);
  bf16_to_f32(mod_bf16, mod_f32, std::size_t(T) * 2 * D, stream);
  adaln_mod_bf16(x, mod_f32, 2 * D, 0, D, h_norm, T, HW, D, cfg.eps, stream);
  run_bf16_linear(final_linear, h_norm, N_tot, patches_64, blas_ws, blas_ws_bytes, stream);
  unpatchify_3d_bf16_to_f32(patches_64, v_pred_f32, cfg.out_channels, T, req.H_lat, req.W_lat, stream);
  if (prof) {
    prof->other_ms += tm.stop(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    prof->total_dit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
  }
}

ProfileStats LongCatDiT::sample(float* latents_f32, const __nv_bfloat16* raw_text, const std::int32_t* text_mask,
                                const __nv_bfloat16* audio_embs, int T_vid, const SampleRequest& req,
                                cudaStream_t stream) {
  if (!loaded) throw std::runtime_error("LongCatDiT::sample called before load()");

  const int N_h = req.H_lat / 2;
  const int N_w = req.W_lat / 2;
  const int N_tot = req.T_lat * N_h * N_w;

  // Allocate persistent sampling buffers (outside scratch_arena)
  __nv_bfloat16* text_proj = nullptr;
  __nv_bfloat16* audio_proj = nullptr;
  float2* rope_dev = nullptr;
  float* v_pred = nullptr;
  std::int32_t* attn_order = nullptr;
  void* attn_ws = nullptr;

  const std::size_t lat_elems = std::size_t(cfg.out_channels) * req.T_lat * req.H_lat * req.W_lat;
  CUDA_CHECK(cudaMalloc(&text_proj, std::size_t(cfg.model_max_length) * cfg.hidden_size * 2));
  CUDA_CHECK(cudaMalloc(&audio_proj, std::size_t(req.T_lat) * cfg.audio_context_tokens * cfg.audio_out_dim * 2));
  CUDA_CHECK(cudaMalloc(&rope_dev, std::size_t(N_tot) * (cfg.head_dim / 2) * sizeof(float2)));
  CUDA_CHECK(cudaMalloc(&v_pred, lat_elems * sizeof(float)));

  if (req.attn_mode != AttnMode::bf16) {
    const attn::Path apath = (req.attn_mode == AttnMode::int8) ? attn::Path::mma_int8 : attn::Path::mma_int8_f16;
    const std::size_t ws_bytes = attn::dense_bytes(apath, N_tot, cfg.num_heads);
    CUDA_CHECK(cudaMalloc(&attn_ws, ws_bytes));
    std::vector<std::int32_t> order_host(std::size_t(cfg.num_heads) * N_tot);
    for (int h = 0; h < cfg.num_heads; ++h)
      for (int r = 0; r < N_tot; ++r)
        order_host[std::size_t(h) * N_tot + r] = r;
    CUDA_CHECK(cudaMalloc(&attn_order, order_host.size() * sizeof(std::int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(attn_order, order_host.data(), order_host.size() * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, stream));
  }

  try {
    encode_caption(raw_text, text_mask, text_proj, stream);
    encode_audio(audio_embs, T_vid, req.T_lat, audio_proj, stream);

    const std::vector<float2> rope_host =
        build_rope_3d_cos_sin(req.T_lat, N_h, N_w, cfg.head_dim, req.ref_img_index, req.num_ref_latents);
    CUDA_CHECK(cudaMemcpyAsync(rope_dev, rope_host.data(), rope_host.size() * sizeof(float2), cudaMemcpyHostToDevice, stream));

    const std::vector<float> sigmas = build_sigmas(req.steps, req.use_distill, req.is_v16, req.shift, cfg.num_train_timesteps);

    ProfileStats stats;
    for (int step = 0; step < req.steps; ++step) {
      const float sigma = sigmas[static_cast<std::size_t>(step)];
      const float sigma_next = sigmas[static_cast<std::size_t>(step + 1)];
      const float timestep = sigma * float(cfg.num_train_timesteps);
      const auto st0 = std::chrono::steady_clock::now();

      forward_step(latents_f32, timestep, text_proj, audio_proj, rope_dev, attn_order, attn_ws,
                   req, step, v_pred, req.profile ? &stats : nullptr, stream);
      // LongCat DiT predicts -v_flow (pipeline_longcat_video_avatar.py:1048: noise_pred = -noise_pred),
      // so Euler step is latents += (sigma_next - sigma) * (-v_pred) = (sigma - sigma_next) * v_pred.
      euler_step_latents_f32(latents_f32, v_pred, sigma - sigma_next, cfg.out_channels, req.T_lat,
                             req.H_lat, req.W_lat, req.num_cond_latents, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));

      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - st0).count();
      if (!req.profile) stats.total_dit_ms += ms;
      log("longcat", "step " + std::to_string(step + 1) + "/" + std::to_string(req.steps) +
                         " sigma=" + std::to_string(sigma) + " ms=" + std::to_string(ms));
    }

    std::size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    stats.vram_used_mb = double(total_b - free_b) / (1024.0 * 1024.0);

    cudaFree(text_proj);
    cudaFree(audio_proj);
    cudaFree(rope_dev);
    cudaFree(v_pred);
    if (attn_order) cudaFree(attn_order);
    if (attn_ws) cudaFree(attn_ws);
    return stats;
  } catch (...) {
    cudaFree(text_proj);
    cudaFree(audio_proj);
    cudaFree(rope_dev);
    cudaFree(v_pred);
    if (attn_order) cudaFree(attn_order);
    if (attn_ws) cudaFree(attn_ws);
    throw;
  }
}

}  // namespace h3::longcat
