#include "models/vae/longcat/wan_vae.h"

#include "core/check.h"
#include "core/log.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <string>

namespace h3::longcat_vae {
namespace {

std::size_t tensor_elems(const TensorView& v) {
  std::size_t n = 1;
  for (std::int64_t d : v.shape) n *= static_cast<std::size_t>(d);
  return n;
}

float* upload_f32(Heap& heap, const Safetensors& sf, const std::string& name, cudaStream_t stream) {
  const TensorView& v = sf.at(name);
  const std::size_t n = tensor_elems(v);
  std::vector<float> host(n);
  read_into(sf, name, host.data(), n);
  auto* dev = static_cast<float*>(heap.alloc(n * sizeof(float), 256));
  CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), n * sizeof(float), cudaMemcpyHostToDevice, stream));
  return dev;
}

__nv_bfloat16* upload_bf16(Heap& heap, const Safetensors& sf, const std::string& name, cudaStream_t stream) {
  const TensorView& v = sf.at(name);
  const std::size_t n = tensor_elems(v);
  std::vector<__nv_bfloat16> host(n);
  read_into(sf, name, host.data(), n);
  auto* dev = static_cast<__nv_bfloat16*>(heap.alloc(n * 2, 256));
  CUDA_CHECK(cudaMemcpyAsync(dev, host.data(), n * 2, cudaMemcpyHostToDevice, stream));
  return dev;
}

Conv3dW load_conv3d(Heap& heap, const Safetensors& sf, const std::string& prefix, cudaStream_t stream) {
  const TensorView& v = sf.at(prefix + ".weight");
  if (v.shape.size() != 5) throw std::runtime_error("wan_vae: expected 5D conv3d " + prefix);
  Conv3dW w;
  w.out_c = static_cast<int>(v.shape[0]);
  w.in_c = static_cast<int>(v.shape[1]);
  w.kt = static_cast<int>(v.shape[2]);
  w.kh = static_cast<int>(v.shape[3]);
  w.kw = static_cast<int>(v.shape[4]);
  w.weight = upload_bf16(heap, sf, prefix + ".weight", stream);
  w.bias = sf.has(prefix + ".bias") ? upload_f32(heap, sf, prefix + ".bias", stream) : nullptr;
  return w;
}

Conv2dW load_conv2d(Heap& heap, const Safetensors& sf, const std::string& prefix, cudaStream_t stream) {
  const TensorView& v = sf.at(prefix + ".weight");
  if (v.shape.size() != 4) throw std::runtime_error("wan_vae: expected 4D conv2d " + prefix);
  Conv2dW w;
  w.out_c = static_cast<int>(v.shape[0]);
  w.in_c = static_cast<int>(v.shape[1]);
  w.kh = static_cast<int>(v.shape[2]);
  w.kw = static_cast<int>(v.shape[3]);
  w.weight = upload_bf16(heap, sf, prefix + ".weight", stream);
  w.bias = sf.has(prefix + ".bias") ? upload_f32(heap, sf, prefix + ".bias", stream) : nullptr;
  return w;
}

ResBlockW load_resblock(Heap& heap, const Safetensors& sf, const std::string& prefix, cudaStream_t stream) {
  ResBlockW r;
  r.norm1_gamma = upload_f32(heap, sf, prefix + ".norm1.gamma", stream);
  r.conv1 = load_conv3d(heap, sf, prefix + ".conv1", stream);
  r.norm2_gamma = upload_f32(heap, sf, prefix + ".norm2.gamma", stream);
  r.conv2 = load_conv3d(heap, sf, prefix + ".conv2", stream);
  if (sf.has(prefix + ".conv_shortcut.weight")) {
    r.shortcut = load_conv3d(heap, sf, prefix + ".conv_shortcut", stream);
  }
  return r;
}

AttnBlockW load_attn(Heap& heap, const Safetensors& sf, const std::string& prefix, cudaStream_t stream) {
  AttnBlockW a;
  a.norm_gamma = upload_f32(heap, sf, prefix + ".norm.gamma", stream);
  a.to_qkv = load_conv2d(heap, sf, prefix + ".to_qkv", stream);
  a.proj = load_conv2d(heap, sf, prefix + ".proj", stream);
  a.dim = a.proj.out_c;
  return a;
}

ResampleW load_resample(Heap& heap, const Safetensors& sf, const std::string& prefix, int mode, cudaStream_t stream) {
  ResampleW r;
  r.mode = mode;
  r.resample = load_conv2d(heap, sf, prefix + ".resample.1", stream);
  if (mode == 2 || mode == 4) {
    r.time_conv = load_conv3d(heap, sf, prefix + ".time_conv", stream);
  }
  return r;
}

struct DevTensor {
  float* ptr = nullptr;
  int C = 0, T = 0, H = 0, W = 0;

  DevTensor() = default;
  DevTensor(int c, int t, int h, int w) : C(c), T(t), H(h), W(w) {
    CUDA_CHECK(cudaMalloc(&ptr, elems() * sizeof(float)));
  }
  ~DevTensor() { if (ptr) cudaFree(ptr); }
  DevTensor(const DevTensor&) = delete;
  DevTensor& operator=(const DevTensor&) = delete;
  DevTensor(DevTensor&& o) noexcept : ptr(o.ptr), C(o.C), T(o.T), H(o.H), W(o.W) { o.ptr = nullptr; }
  DevTensor& operator=(DevTensor&& o) noexcept {
    if (this != &o) {
      if (ptr) cudaFree(ptr);
      ptr = o.ptr; C = o.C; T = o.T; H = o.H; W = o.W;
      o.ptr = nullptr;
    }
    return *this;
  }
  std::size_t elems() const { return std::size_t(C) * T * H * W; }
};

struct FeatCacheSlot {
  DevTensor buf;
  bool has_data = false;
  bool is_rep = false;
};

struct ColBuf {
  float* ptr = nullptr;
  std::size_t cap_elems = 0;
  ~ColBuf() { if (ptr) cudaFree(ptr); }
  float* ensure(std::size_t need) {
    if (need > cap_elems) {
      if (ptr) cudaFree(ptr);
      cap_elems = std::max(need, cap_elems * 3 / 2);
      CUDA_CHECK(cudaMalloc(&ptr, cap_elems * sizeof(float)));
    }
    return ptr;
  }
};

// Copy last `take_t` frames of [C, T, H, W] into dst [C, dst_T, H, W] at frame offset `dst_off`
void copy_t_slice(const float* src, int C, int src_T, int src_off, float* dst, int dst_T, int dst_off,
                  int count_t, int HW, cudaStream_t stream) {
  if (count_t <= 0) return;
  const std::size_t row_bytes = std::size_t(count_t) * HW * sizeof(float);
  const std::size_t src_pitch = std::size_t(src_T) * HW * sizeof(float);
  const std::size_t dst_pitch = std::size_t(dst_T) * HW * sizeof(float);
  CUDA_CHECK(cudaMemcpy2DAsync(dst + std::size_t(dst_off) * HW, dst_pitch,
                               src + std::size_t(src_off) * HW, src_pitch,
                               row_bytes, static_cast<std::size_t>(C), cudaMemcpyDeviceToDevice, stream));
}

DevTensor make_next_cache(const DevTensor& x, const FeatCacheSlot& prev, int max_cache_t, cudaStream_t stream) {
  const int HW = x.H * x.W;
  if (x.T >= max_cache_t) {
    DevTensor out(x.C, max_cache_t, x.H, x.W);
    copy_t_slice(x.ptr, x.C, x.T, x.T - max_cache_t, out.ptr, max_cache_t, 0, max_cache_t, HW, stream);
    return out;
  }
  // x.T < max_cache_t (e.g. x.T == 1, max_cache_t == 2)
  if (prev.has_data && !prev.is_rep) {
    DevTensor out(x.C, 2, x.H, x.W);
    copy_t_slice(prev.buf.ptr, x.C, prev.buf.T, prev.buf.T - 1, out.ptr, 2, 0, 1, HW, stream);
    copy_t_slice(x.ptr, x.C, x.T, 0, out.ptr, 2, 1, 1, HW, stream);
    return out;
  }
  if (prev.is_rep) {
    DevTensor out(x.C, 2, x.H, x.W);
    CUDA_CHECK(cudaMemsetAsync(out.ptr, 0, out.elems() * sizeof(float), stream));
    copy_t_slice(x.ptr, x.C, x.T, 0, out.ptr, 2, 1, 1, HW, stream);
    return out;
  }
  DevTensor out(x.C, x.T, x.H, x.W);
  CUDA_CHECK(cudaMemcpyAsync(out.ptr, x.ptr, out.elems() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  return out;
}

// Row-major BF16 GEMM into FP32 output: Y[M, N] (ldy) = W[M, K] (BF16) @ X[K, N] (BF16)
void bf16_gemm_rm_to_f32(const __nv_bfloat16* W, const __nv_bfloat16* X, float* Y,
                         int M, int N, int K, int ldy, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  // In column-major cuBLASLt: Y^T[N, M] = X^T[N, K] @ W^T[K, M]
  // DenseGemm computes row-major out[m, n] = x[m, k] @ w[n, k]^T when trans_w=true, trans_x=false.
  // Passing x=X (row-major [K, N] -> col-major [N, K], trans_x=true gives [N, K]), w=W (row-major [M, K], trans_w=true):
  // Let's use cublasLt directly via DenseGemm with m=M, n=N? No, DenseGemm has fixed trans_w/trans_x!
  // DenseGemm: C_cm[n, m] = op(W)_cm @ op(X)_cm where W_rm[n, k] (trans_w=true => op(W)=W_rm^T[k, n]? No: C_rm[m, n] = X_rm[m, k] @ W_rm[n, k]^T).
  // Here we want Y_rm[M, N] = W_rm[M, K] @ X_rm[K, N]!
  // Transpose both sides: Y_rm^T[N, M] = X_rm^T[N, K] @ W_rm^T[K, M].
  // Since Y_rm has ldy = N_total, we want op(A) = X_rm [N, K]^T (trans_x=true, ldx=N), op(B) = W_rm [M, K] (trans_w=true, ldw=K),
  // Wait: in DenseGemm (blas.cpp), C_rm[m, n] has stride ldy = n. So let's call cublasLt directly?
  // Even simpler: W is [M, K], X is [K, N]: use cublasLtMatmul directly (12 lines, zero ambiguity)!
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
  const cublasOperation_t no_t = CUBLAS_OP_N;
  linear::check_blas(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "wan_bf16 desc");
  linear::check_blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &no_t, sizeof(no_t)), "ta");
  linear::check_blas(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &no_t, sizeof(no_t)), "tb");
  // Column-major: C[N, M] (ldc=ldy) = A[N, K] (X, lda=N) @ B[K, M] (W, ldb=K)
  linear::check_blas(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, N, K, N), "a_desc");
  linear::check_blas(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K), "b_desc");
  linear::check_blas(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F, N, M, ldy), "c_desc");
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulHeuristicResult_t res{};
  int found = 0;
  linear::check_blas(cublasLtMatmulPreferenceCreate(&pref), "pref");
  linear::check_blas(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                          &blas_ws_bytes, sizeof(blas_ws_bytes)), "ws");
  linear::check_blas(cublasLtMatmulAlgoGetHeuristic(linear::blas_handle(), op, a_desc, b_desc, c_desc, c_desc,
                                                   pref, 1, &res, &found), "heur");
  const float alpha = 1.f, beta = 0.f;
  linear::check_blas(cublasLtMatmul(linear::blas_handle(), op, &alpha, X, a_desc, W, b_desc, &beta, Y, c_desc,
                                    Y, c_desc, found > 0 ? &res.algo : nullptr, blas_ws, blas_ws_bytes, stream), "matmul");
  cublasLtMatmulPreferenceDestroy(pref);
  cublasLtMatrixLayoutDestroy(a_desc);
  cublasLtMatrixLayoutDestroy(b_desc);
  cublasLtMatrixLayoutDestroy(c_desc);
  cublasLtMatmulDescDestroy(op);
}

DevTensor run_conv3d(const Conv3dW& w, const DevTensor& x, FeatCacheSlot* cache_slot,
                     int pad_t_left, int pad_h, int pad_w, int stride_t,
                     ColBuf& col_buf, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  const int T_out = (x.T + pad_t_left - w.kt) / stride_t + 1;
  DevTensor y(w.out_c, T_out, x.H, x.W);
  const int K = w.in_c * w.kt * w.kh * w.kw;
  const int N = T_out * x.H * x.W;

  if (w.kt == 1 && w.kh == 1 && w.kw == 1 && stride_t == 1) {
    auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(col_buf.ensure((std::size_t(K) * N + 1) / 2));
    wan_f32_to_bf16(x.ptr, x_bf16, std::size_t(K) * N, stream);
    bf16_gemm_rm_to_f32(w.weight, x_bf16, y.ptr, w.out_c, N, K, N, blas_ws, blas_ws_bytes, stream);
  } else {
    const float* cache_ptr = (cache_slot && cache_slot->has_data && !cache_slot->is_rep) ? cache_slot->buf.ptr : nullptr;
    const int cache_t = cache_ptr ? cache_slot->buf.T : 0;
    constexpr std::size_t kMaxColElems = 32 * 1024 * 1024;  // 64 MiB BF16 cap -> 100% VRAM resident
    const int chunk_n = std::max(1, std::min(N, int(kMaxColElems / std::max(1, K))));
    auto* col = reinterpret_cast<__nv_bfloat16*>(col_buf.ensure((std::size_t(K) * chunk_n + 1) / 2));
    for (int n0 = 0; n0 < N; n0 += chunk_n) {
      const int cn = std::min(chunk_n, N - n0);
      wan_im2col_3d_causal_bf16(x.ptr, cache_ptr, cache_t, col, x.C, x.T, x.H, x.W,
                                w.kt, w.kh, w.kw, pad_t_left, pad_h, pad_w, stride_t, n0, cn, stream);
      bf16_gemm_rm_to_f32(w.weight, col, y.ptr + n0, w.out_c, cn, K, N, blas_ws, blas_ws_bytes, stream);
    }
  }
  if (w.bias != nullptr) wan_add_bias_f32(y.ptr, w.bias, w.out_c, N, stream);
  return y;
}

DevTensor run_conv2d(const Conv2dW& w, const DevTensor& x, int pad_l, int pad_r, int pad_t, int pad_b, int stride,
                     ColBuf& col_buf, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  const int H_out = (x.H + pad_t + pad_b - w.kh) / stride + 1;
  const int W_out = (x.W + pad_l + pad_r - w.kw) / stride + 1;
  DevTensor y(w.out_c, x.T, H_out, W_out);
  const int K = w.in_c * w.kh * w.kw;
  const int N = x.T * H_out * W_out;

  if (w.kh == 1 && w.kw == 1 && stride == 1 && pad_l == 0 && pad_t == 0) {
    auto* x_bf16 = reinterpret_cast<__nv_bfloat16*>(col_buf.ensure((std::size_t(K) * N + 1) / 2));
    wan_f32_to_bf16(x.ptr, x_bf16, std::size_t(K) * N, stream);
    bf16_gemm_rm_to_f32(w.weight, x_bf16, y.ptr, w.out_c, N, K, N, blas_ws, blas_ws_bytes, stream);
  } else {
    constexpr std::size_t kMaxColElems = 32 * 1024 * 1024;  // 64 MiB BF16 cap
    const int chunk_n = std::max(1, std::min(N, int(kMaxColElems / std::max(1, K))));
    auto* col = reinterpret_cast<__nv_bfloat16*>(col_buf.ensure((std::size_t(K) * chunk_n + 1) / 2));
    for (int n0 = 0; n0 < N; n0 += chunk_n) {
      const int cn = std::min(chunk_n, N - n0);
      wan_im2col_2d_bf16(x.ptr, col, x.C, x.T, x.H, x.W, w.kh, w.kw, pad_l, pad_r, pad_t, pad_b, stride, n0, cn, stream);
      bf16_gemm_rm_to_f32(w.weight, col, y.ptr + n0, w.out_c, cn, K, N, blas_ws, blas_ws_bytes, stream);
    }
  }
  if (w.bias != nullptr) wan_add_bias_f32(y.ptr, w.bias, w.out_c, N, stream);
  return y;
}

DevTensor run_resblock(const ResBlockW& r, const DevTensor& x, std::vector<FeatCacheSlot>& cache, int& idx,
                       ColBuf& col_buf, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  DevTensor h = (r.shortcut.weight != nullptr)
                    ? run_conv3d(r.shortcut, x, nullptr, 0, 0, 0, 1, col_buf, blas_ws, blas_ws_bytes, stream)
                    : DevTensor{};
  const float* skip_ptr = (r.shortcut.weight != nullptr) ? h.ptr : x.ptr;

  DevTensor t1(x.C, x.T, x.H, x.W);
  wan_rms_norm_silu_f32(x.ptr, r.norm1_gamma, t1.ptr, x.C, x.T, x.H, x.W, true, stream);
  DevTensor next_c1 = make_next_cache(t1, cache[static_cast<std::size_t>(idx)], 2, stream);
  DevTensor t2 = run_conv3d(r.conv1, t1, &cache[static_cast<std::size_t>(idx)], 2, 1, 1, 1, col_buf, blas_ws, blas_ws_bytes, stream);
  cache[static_cast<std::size_t>(idx)].buf = std::move(next_c1);
  cache[static_cast<std::size_t>(idx)].has_data = true;
  cache[static_cast<std::size_t>(idx)].is_rep = false;
  ++idx;

  wan_rms_norm_silu_f32(t2.ptr, r.norm2_gamma, t2.ptr, t2.C, t2.T, t2.H, t2.W, true, stream);
  DevTensor next_c2 = make_next_cache(t2, cache[static_cast<std::size_t>(idx)], 2, stream);
  DevTensor out = run_conv3d(r.conv2, t2, &cache[static_cast<std::size_t>(idx)], 2, 1, 1, 1, col_buf, blas_ws, blas_ws_bytes, stream);
  cache[static_cast<std::size_t>(idx)].buf = std::move(next_c2);
  cache[static_cast<std::size_t>(idx)].has_data = true;
  cache[static_cast<std::size_t>(idx)].is_rep = false;
  ++idx;

  wan_add_f32(out.ptr, skip_ptr, out.elems(), stream);
  return out;
}

DevTensor run_attnblock(const AttnBlockW& a, const DevTensor& x, ColBuf& col_buf,
                        void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  DevTensor norm_x(x.C, x.T, x.H, x.W);
  wan_rms_norm_silu_f32(x.ptr, a.norm_gamma, norm_x.ptr, x.C, x.T, x.H, x.W, false, stream);
  DevTensor qkv = run_conv2d(a.to_qkv, norm_x, 0, 0, 0, 0, 1, col_buf, blas_ws, blas_ws_bytes, stream);
  DevTensor attn_out(x.C, x.T, x.H, x.W);
  const int HW = x.H * x.W;
  const int THW = x.T * HW;
  const float scale = 1.0f / std::sqrt(float(x.C));
  float* scores = col_buf.ensure(std::size_t(HW) * HW);
  for (int t = 0; t < x.T; ++t) {
    // Q_t, K_t, V_t are [C, HW] with row stride THW
    const float* Q = qkv.ptr + std::size_t(t) * HW;
    const float* K = qkv.ptr + std::size_t(x.C) * THW + std::size_t(t) * HW;
    const float* V = qkv.ptr + std::size_t(2 * x.C) * THW + std::size_t(t) * HW;
    float* O = attn_out.ptr + std::size_t(t) * HW;
    // scores[HW, HW] = scale * Q^T @ K
    linear::sgemm_rm(true, false, HW, HW, x.C, scale, Q, THW, K, THW, 0.f, scores, HW, true, blas_ws, blas_ws_bytes, stream);
    wan_softmax_rows_f32(scores, HW, HW, stream);
    // O[C, HW] = V[C, HW] @ scores^T[HW, HW]
    linear::sgemm_rm(false, true, x.C, HW, HW, 1.f, V, THW, scores, HW, 0.f, O, THW, true, blas_ws, blas_ws_bytes, stream);
  }
  DevTensor proj = run_conv2d(a.proj, attn_out, 0, 0, 0, 0, 1, col_buf, blas_ws, blas_ws_bytes, stream);
  wan_add_f32(proj.ptr, x.ptr, proj.elems(), stream);
  return proj;
}

DevTensor run_resample(const ResampleW& r, DevTensor x, std::vector<FeatCacheSlot>& cache, int& idx,
                       ColBuf& col_buf, void* blas_ws, std::size_t blas_ws_bytes, cudaStream_t stream) {
  if (r.mode == 2) {  // upsample3d
    auto& slot = cache[static_cast<std::size_t>(idx)];
    if (!slot.has_data && !slot.is_rep) {
      slot.is_rep = true;
      ++idx;
    } else {
      DevTensor next_c = make_next_cache(x, slot, 2, stream);
      DevTensor tc = run_conv3d(r.time_conv, x, &slot, 2, 0, 0, 1, col_buf, blas_ws, blas_ws_bytes, stream);
      slot.buf = std::move(next_c);
      slot.has_data = true;
      slot.is_rep = false;
      ++idx;
      DevTensor up_t(x.C, x.T * 2, x.H, x.W);
      wan_time_upsample_interleave_f32(tc.ptr, up_t.ptr, x.C, x.T, x.H, x.W, stream);
      x = std::move(up_t);
    }
  }

  if (r.mode == 1 || r.mode == 2) {  // upsample2d / upsample3d spatial
    DevTensor up2(x.C, x.T, x.H * 2, x.W * 2);
    wan_upsample_2d_nearest_f32(x.ptr, up2.ptr, x.C, x.T, x.H, x.W, stream);
    return run_conv2d(r.resample, up2, 1, 1, 1, 1, 1, col_buf, blas_ws, blas_ws_bytes, stream);
  }

  if (r.mode == 3 || r.mode == 4) {  // downsample2d / downsample3d spatial
    x = run_conv2d(r.resample, x, 0, 1, 0, 1, 2, col_buf, blas_ws, blas_ws_bytes, stream);
    if (r.mode == 4) {
      auto& slot = cache[static_cast<std::size_t>(idx)];
      if (!slot.has_data) {
        DevTensor c0(x.C, x.T, x.H, x.W);
        CUDA_CHECK(cudaMemcpyAsync(c0.ptr, x.ptr, c0.elems() * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        slot.buf = std::move(c0);
        slot.has_data = true;
        ++idx;
      } else {
        DevTensor next_c(x.C, 1, x.H, x.W);
        copy_t_slice(x.ptr, x.C, x.T, x.T - 1, next_c.ptr, 1, 0, 1, x.H * x.W, stream);
        // Concat [slot.buf (last 1 frame), x] -> causal pad_t_left=1, kt=3, stride_t=2!
        x = run_conv3d(r.time_conv, x, &slot, 1, 0, 0, 2, col_buf, blas_ws, blas_ws_bytes, stream);
        slot.buf = std::move(next_c);
        slot.has_data = true;
        ++idx;
      }
    }
    return x;
  }
  return x;
}

}  // namespace

void WanVAE::unload() {
  if (blas_ws != nullptr) {
    cudaFree(blas_ws);
    blas_ws = nullptr;
  }
  weights_heap.reset();
  loaded = false;
}

void WanVAE::load(const std::filesystem::path& safetensors_path, cudaStream_t stream) {
  unload();
  const auto t0 = std::chrono::steady_clock::now();
  Safetensors sf(safetensors_path);
  weights_heap.reset();
  CUDA_CHECK(cudaMalloc(&blas_ws, blas_ws_bytes));

  // Decoder
  post_quant_conv = load_conv3d(weights_heap, sf, "post_quant_conv", stream);
  dec_conv_in = load_conv3d(weights_heap, sf, "decoder.conv_in", stream);
  dec_mid_res0 = load_resblock(weights_heap, sf, "decoder.mid_block.resnets.0", stream);
  dec_mid_attn = load_attn(weights_heap, sf, "decoder.mid_block.attentions.0", stream);
  dec_mid_res1 = load_resblock(weights_heap, sf, "decoder.mid_block.resnets.1", stream);

  const int up_modes[4] = {2, 2, 1, 0};  // upsample3d, upsample3d, upsample2d, none
  for (int i = 0; i < 4; ++i) {
    const std::string p = "decoder.up_blocks." + std::to_string(i);
    for (int j = 0; j < 3; ++j)
      dec_up[i].resnets[j] = load_resblock(weights_heap, sf, p + ".resnets." + std::to_string(j), stream);
    if (up_modes[i] != 0)
      dec_up[i].upsampler = load_resample(weights_heap, sf, p + ".upsamplers.0", up_modes[i], stream);
  }
  dec_norm_out_gamma = upload_f32(weights_heap, sf, "decoder.norm_out.gamma", stream);
  dec_conv_out = load_conv3d(weights_heap, sf, "decoder.conv_out", stream);

  // Encoder
  enc_conv_in = load_conv3d(weights_heap, sf, "encoder.conv_in", stream);
  const int res_ids[8] = {0, 1, 3, 4, 6, 7, 9, 10};
  for (int i = 0; i < 8; ++i)
    enc_down_res[i] = load_resblock(weights_heap, sf, "encoder.down_blocks." + std::to_string(res_ids[i]), stream);
  enc_down_smp[0] = load_resample(weights_heap, sf, "encoder.down_blocks.2", 3, stream);  // downsample2d
  enc_down_smp[1] = load_resample(weights_heap, sf, "encoder.down_blocks.5", 4, stream);  // downsample3d
  enc_down_smp[2] = load_resample(weights_heap, sf, "encoder.down_blocks.8", 4, stream);  // downsample3d
  enc_mid_res0 = load_resblock(weights_heap, sf, "encoder.mid_block.resnets.0", stream);
  enc_mid_attn = load_attn(weights_heap, sf, "encoder.mid_block.attentions.0", stream);
  enc_mid_res1 = load_resblock(weights_heap, sf, "encoder.mid_block.resnets.1", stream);
  enc_norm_out_gamma = upload_f32(weights_heap, sf, "encoder.norm_out.gamma", stream);
  enc_conv_out = load_conv3d(weights_heap, sf, "encoder.conv_out", stream);
  quant_conv = load_conv3d(weights_heap, sf, "quant_conv", stream);

  CUDA_CHECK(cudaStreamSynchronize(stream));
  sf.advise_dontneed();
  loaded = true;
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  log("longcat_vae", "loaded AutoencoderKLWan (enc+dec) in " + std::to_string(sec) + "s");
}

void WanVAE::encode_rgb_u8(const std::uint8_t* rgb_host, int T_vid, int H, int W, float* latents_dev,
                           cudaStream_t stream) {
  if (!loaded) throw std::runtime_error("WanVAE::encode_rgb_u8 called before load()");
  if ((T_vid - 1) % 4 != 0) throw std::invalid_argument("WanVAE::encode_rgb_u8: T_vid must be 1 + 4k");
  const int T_lat = 1 + (T_vid - 1) / 4;
  const int H_lat = H / 8;
  const int W_lat = W / 8;

  std::uint8_t* rgb_dev = nullptr;
  CUDA_CHECK(cudaMalloc(&rgb_dev, std::size_t(T_vid) * H * W * 3));
  CUDA_CHECK(cudaMemcpyAsync(rgb_dev, rgb_host, std::size_t(T_vid) * H * W * 3, cudaMemcpyHostToDevice, stream));
  DevTensor vid_cthw(3, T_vid, H, W);
  wan_rgb_u8_to_f32_cthw(rgb_dev, vid_cthw.ptr, T_vid, H, W, stream);
  cudaFree(rgb_dev);

  // Encoder causal cache slots: conv_in(1) + 8 resnets*2(16) + 2 ds3d(2) + 2 mid resnets*2(4) + conv_out(1) = 24
  std::vector<FeatCacheSlot> cache(24);
  ColBuf col_buf;

  for (int it = 0; it < T_lat; ++it) {
    const int t0 = (it == 0) ? 0 : (1 + (it - 1) * 4);
    const int tc = (it == 0) ? 1 : 4;
    DevTensor x(3, tc, H, W);
    copy_t_slice(vid_cthw.ptr, 3, T_vid, t0, x.ptr, tc, 0, tc, H * W, stream);

    int idx = 0;
    {
      DevTensor nc = make_next_cache(x, cache[idx], 2, stream);
      x = run_conv3d(enc_conv_in, x, &cache[idx], 2, 1, 1, 1, col_buf, blas_ws, blas_ws_bytes, stream);
      cache[idx].buf = std::move(nc);
      cache[idx].has_data = true;
      ++idx;
    }
    x = run_resblock(enc_down_res[0], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(enc_down_res[1], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resample(enc_down_smp[0], std::move(x), cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(enc_down_res[2], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(enc_down_res[3], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resample(enc_down_smp[1], std::move(x), cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(enc_down_res[4], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(enc_down_res[5], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resample(enc_down_smp[2], std::move(x), cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(enc_down_res[6], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(enc_down_res[7], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);

    x = run_resblock(enc_mid_res0, x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_attnblock(enc_mid_attn, x, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(enc_mid_res1, x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);

    wan_rms_norm_silu_f32(x.ptr, enc_norm_out_gamma, x.ptr, x.C, x.T, x.H, x.W, true, stream);
    {
      DevTensor nc = make_next_cache(x, cache[idx], 2, stream);
      x = run_conv3d(enc_conv_out, x, &cache[idx], 2, 1, 1, 1, col_buf, blas_ws, blas_ws_bytes, stream);
      cache[idx].buf = std::move(nc);
      cache[idx].has_data = true;
      ++idx;
    }
    x = run_conv3d(quant_conv, x, nullptr, 0, 0, 0, 1, col_buf, blas_ws, blas_ws_bytes, stream);
    // First 16 channels = mu -> write into latents_dev[:, it, :, :]
    copy_t_slice(x.ptr, 16, 1, 0, latents_dev, T_lat, it, 1, H_lat * W_lat, stream);
  }
  wan_normalize_latents_f32(latents_dev, T_lat, H_lat, W_lat, false, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<std::uint8_t> WanVAE::decode_to_rgb_u8(const float* latents_dev, int T_lat, int H_lat, int W_lat,
                                                   cudaStream_t stream, int max_out_frames) {
  if (!loaded) throw std::runtime_error("WanVAE::decode_to_rgb_u8 called before load()");
  const auto t0 = std::chrono::steady_clock::now();
  const int H = H_lat * 8;
  const int W = W_lat * 8;
  const int eff_T_lat = (max_out_frames > 0) ? std::min(T_lat, 1 + (max_out_frames - 1 + 3) / 4) : T_lat;
  const int T_out = 1 + (eff_T_lat - 1) * 4;

  // Un-normalize a copy + post_quant_conv
  DevTensor z(16, eff_T_lat, H_lat, W_lat);
  copy_t_slice(latents_dev, 16, T_lat, 0, z.ptr, eff_T_lat, 0, eff_T_lat, H_lat * W_lat, stream);
  wan_normalize_latents_f32(z.ptr, eff_T_lat, H_lat, W_lat, true, stream);

  ColBuf col_buf;
  z = run_conv3d(post_quant_conv, z, nullptr, 0, 0, 0, 1, col_buf, blas_ws, blas_ws_bytes, stream);

  // Decoder causal cache slots: conv_in(1) + mid 2*2(4) + 4*(3*2)=24 + 2 up3d(2) + conv_out(1) = 32
  std::vector<FeatCacheSlot> cache(32);
  std::vector<std::uint8_t> out_rgb(std::size_t(T_out) * H * W * 3);
  std::uint8_t* chunk_rgb_dev = nullptr;
  CUDA_CHECK(cudaMalloc(&chunk_rgb_dev, std::size_t(4) * H * W * 3));

  int out_frame = 0;
  for (int it = 0; it < eff_T_lat; ++it) {
    DevTensor x(16, 1, H_lat, W_lat);
    copy_t_slice(z.ptr, 16, eff_T_lat, it, x.ptr, 1, 0, 1, H_lat * W_lat, stream);

    int idx = 0;
    {
      DevTensor nc = make_next_cache(x, cache[idx], 2, stream);
      x = run_conv3d(dec_conv_in, x, &cache[idx], 2, 1, 1, 1, col_buf, blas_ws, blas_ws_bytes, stream);
      cache[idx].buf = std::move(nc);
      cache[idx].has_data = true;
      ++idx;
    }
    x = run_resblock(dec_mid_res0, x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_attnblock(dec_mid_attn, x, col_buf, blas_ws, blas_ws_bytes, stream);
    x = run_resblock(dec_mid_res1, x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);

    for (int u = 0; u < 4; ++u) {
      for (int r = 0; r < 3; ++r)
        x = run_resblock(dec_up[u].resnets[r], x, cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
      if (dec_up[u].upsampler.mode != 0)
        x = run_resample(dec_up[u].upsampler, std::move(x), cache, idx, col_buf, blas_ws, blas_ws_bytes, stream);
    }

    wan_rms_norm_silu_f32(x.ptr, dec_norm_out_gamma, x.ptr, x.C, x.T, x.H, x.W, true, stream);
    {
      DevTensor nc = make_next_cache(x, cache[idx], 2, stream);
      x = run_conv3d(dec_conv_out, x, &cache[idx], 2, 1, 1, 1, col_buf, blas_ws, blas_ws_bytes, stream);
      cache[idx].buf = std::move(nc);
      cache[idx].has_data = true;
      ++idx;
    }

    wan_cthw_f32_to_rgb_u8(x.ptr, chunk_rgb_dev, x.T, H, W, stream);
    const std::size_t chunk_bytes = std::size_t(x.T) * H * W * 3;
    CUDA_CHECK(cudaMemcpyAsync(out_rgb.data() + std::size_t(out_frame) * H * W * 3,
                               chunk_rgb_dev, chunk_bytes, cudaMemcpyDeviceToHost, stream));
    out_frame += x.T;
  }

  CUDA_CHECK(cudaStreamSynchronize(stream));
  cudaFree(chunk_rgb_dev);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  log("longcat_vae", "decoded " + std::to_string(T_lat) + " latents -> " + std::to_string(out_frame) +
                         " frames (" + std::to_string(W) + "x" + std::to_string(H) + ") in " + std::to_string(ms) + "ms");
  return out_rgb;
}

}  // namespace h3::longcat_vae
