#include "core/check.h"
#include "core/hadamard.h"
#include "core/log.h"
#include "core/math.h"
#include "core/os.h"
#include "core/perf.h"
#include "models/dit/weights_internal.h"
#include "models/dit/convrot.h"

#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstring>
#include <format>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace h3::model {

namespace detail {

bool is_convrot(const TensorView& descriptor, int expected_groupsize) {
  if (descriptor.dtype != Dtype::u8 || descriptor.shape.size() != 1 || descriptor.bytes == 0) return false;
  const auto* data = reinterpret_cast<const char*>(descriptor.data);
  const auto j = nlohmann::json::parse(data, data + descriptor.bytes, nullptr, false);
  if (!j.is_object() || !j.contains("format") || j.at("format") != "int8_tensorwise" ||
      !j.contains("convrot") || j.at("convrot") != true || !j.contains("convrot_groupsize")) return false;
  const auto& group = j.at("convrot_groupsize");
  // Physical per-row F32 scale shape is checked alongside the weight.
  return group.is_number_integer() && group == expected_groupsize && (!j.contains("per_row") || j.at("per_row") == true);
}

bool is_convrot256(const TensorView& descriptor) { return is_convrot(descriptor, 256); }


class PinnedUploader {
 public:
  static constexpr std::size_t kSlotBytes = std::size_t(64) << 20;
  static constexpr std::size_t kMinChunk = std::size_t(256) << 10;
  static constexpr std::size_t kParallelMin = std::size_t(4) << 20;
  static constexpr std::size_t kHeadroomBytes = std::size_t(512) << 20;
  static constexpr int kThreads = 4;

  PinnedUploader() {
    const std::size_t avail_bytes = os::host_mem_available_bytes();
    if (avail_bytes > 0 && 2 * kSlotBytes + kHeadroomBytes > avail_bytes) {
      perf::state().note("dit_uploader_unpinned", "low_host_ram");
      return;
    }
    try {
      for (int i = 0; i < 2; ++i) {
        buf_[i] = std::make_unique<Pinned>(kSlotBytes);
        CUDA_CHECK(cudaEventCreateWithFlags(&done_[i], cudaEventDisableTiming));
      }
    } catch (const std::exception&) {
      perf::state().note("dit_uploader_unpinned", "pinned_alloc_failed");
      release();
      return;
    }
    for (int t = 1; t < kThreads; ++t) workers_.emplace_back([this, t] { worker_loop(t); });
    ready_ = true;
  }

  ~PinnedUploader() { release(); }
  PinnedUploader(const PinnedUploader&) = delete;
  PinnedUploader& operator=(const PinnedUploader&) = delete;

  void upload(void* dst_dev, const void* src_host, std::size_t bytes, cudaStream_t stream) {
    if (bytes == 0) return;
    if (!ready_ || bytes < kMinChunk) {
      CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, bytes, cudaMemcpyHostToDevice, stream));
      return;
    }
    const auto* src = static_cast<const std::byte*>(src_host);
    auto* dst = static_cast<std::byte*>(dst_dev);
    std::size_t off = 0;
    while (off < bytes) {
      const std::size_t chunk = std::min(kSlotBytes, bytes - off);
      if (in_flight_[slot_]) CUDA_CHECK(cudaEventSynchronize(done_[slot_]));
      copy_fast(buf_[slot_]->data(), src + off, chunk);
      CUDA_CHECK(cudaMemcpyAsync(dst + off, buf_[slot_]->data(), chunk, cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaEventRecord(done_[slot_], stream));
      in_flight_[slot_] = true;
      slot_ ^= 1;
      off += chunk;
    }
  }

  void drain() {
    for (int i = 0; i < 2; ++i) {
      if (in_flight_[i] && done_[i]) {
        cudaEventSynchronize(done_[i]);
        in_flight_[i] = false;
      }
    }
  }

 private:
  void copy_fast(std::byte* dst, const std::byte* src, std::size_t bytes) {
    if (bytes < kParallelMin || workers_.empty()) {
      std::memcpy(dst, src, bytes);
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      job_dst_ = dst;
      job_src_ = src;
      job_bytes_ = bytes;
      pending_ = kThreads - 1;
      ++gen_;
    }
    cv_.notify_all();
    const std::size_t slice = bytes / kThreads;
    std::memcpy(dst, src, slice);
    std::unique_lock<std::mutex> lock(mu_);
    done_cv_.wait(lock, [this] { return pending_ == 0; });
  }

  void worker_loop(int tid) {
    std::uint64_t seen = 0;
    for (;;) {
      std::byte* dst = nullptr;
      const std::byte* src = nullptr;
      std::size_t bytes = 0;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return stop_ || gen_ != seen; });
        if (stop_) return;
        seen = gen_;
        dst = job_dst_;
        src = job_src_;
        bytes = job_bytes_;
      }
      const std::size_t begin = (bytes * std::size_t(tid)) / kThreads;
      const std::size_t end = (tid + 1 == kThreads) ? bytes : (bytes * std::size_t(tid + 1)) / kThreads;
      std::memcpy(dst + begin, src + begin, end - begin);
      std::lock_guard<std::mutex> lock(mu_);
      if (--pending_ == 0) done_cv_.notify_one();
    }
  }

  void release() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& w : workers_)
      if (w.joinable()) w.join();
    workers_.clear();
    drain();
    for (int i = 0; i < 2; ++i) {
      if (done_[i]) {
        cudaEventDestroy(done_[i]);
        done_[i] = nullptr;
      }
      buf_[i].reset();
    }
    ready_ = false;
  }

  std::unique_ptr<Pinned> buf_[2];
  cudaEvent_t done_[2] = {nullptr, nullptr};
  bool in_flight_[2] = {false, false};
  int slot_ = 0;
  bool ready_ = false;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_, done_cv_;
  std::byte* job_dst_ = nullptr;
  const std::byte* job_src_ = nullptr;
  std::size_t job_bytes_ = 0;
  std::uint64_t gen_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};

namespace {

using linear::Format;

constexpr std::int64_t adaln_rows = 6 * modalities * hidden;

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? ", " : "") + std::to_string(shape[i]);
  return text + "]";
}

void upload_linear_stored(const Load& l, const lora::Linear& linear, Format stored, const linear::Weight& dst) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
  const TensorView& codes = res.file->at(res.name);
  if (stored == Format::bf16 && codes.dtype != Dtype::bf16) {
    const std::size_t count = std::size_t(linear.rows) * linear.cols;
    std::vector<__nv_bfloat16> converted(count);
    read_into(*res.file, res.name, converted.data(), count);
    upload(l, dst.codes, converted.data(), count * sizeof(__nv_bfloat16));
  } else {
    upload(l, dst.codes, codes.data, codes.bytes);
  }
  if (dst.scale) {
    const TensorView& scale = res.file->at(res.name + "_scale");
    upload(l, dst.scale, scale.data, scale.bytes);
  }
}

linear::Weight load_linear(const Load& l, const lora::Linear& linear, Format target) {
  const Format stored = check_linear(l, linear);
  const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, linear.key) > 0;
  const bool is_copy = !is_patched && stored == target;
  const linear::Weight in = wrap_weight(is_copy ? l.alloc(linear::weight_bytes(stored, linear.rows, linear.cols)) : l.stage,
                                  stored, linear.rows, linear.cols);
  upload_linear_stored(l, linear, stored, in);
  if (is_copy) return in;
  linear::dequantize_weight(stored, in, l.values, l.stream);
  const std::vector<lora::Factors> factors = lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream);
  lora::fold(l.values, linear.rows, linear.cols, factors, l.stream);
  const linear::Weight out = wrap_weight(l.alloc(linear::weight_bytes(target, linear.rows, linear.cols)), target, linear.rows, linear.cols);
  linear::quantize_weight(target, l.values, is_patched ? std::optional<std::uint64_t>(lora::seed_of(linear.key)) : std::nullopt, out, l.stream);
  return out;
}

void load_refiner_pinned(Model& model, const Load& l, const std::vector<lora::Linear>& linears,
                         std::size_t& refiner_idx, void* out_stage) {
  using bf16 = __nv_bfloat16;
  std::size_t total_bytes = 0;
  auto reserve = [&](std::size_t b) { total_bytes = round_up(total_bytes, std::size_t(256)) + b; };
  std::size_t idx = refiner_idx;
  for (int i = 0; i < refiner_block_count; ++i) {
    reserve(std::size_t(hidden) * sizeof(bf16));
    reserve(std::size_t(hidden) * sizeof(bf16));
    reserve(std::size_t(head_dim) * sizeof(bf16));
    reserve(std::size_t(head_dim) * sizeof(bf16));
    for (int j = 0; j < 4; ++j, ++idx)
      reserve(linear::weight_bytes(Format::bf16, linears[idx].rows, linears[idx].cols));
  }
  constexpr std::size_t k_pin_headroom_bytes = std::size_t(512) << 20;
  const std::size_t avail_bytes = os::host_mem_available_bytes();
  if (avail_bytes > 0 && total_bytes + k_pin_headroom_bytes > avail_bytes) {
    throw std::runtime_error(std::format(
        "dit_load: pinned refiner needs {:.1f} MiB + {:.0f} MiB headroom, only {:.1f} MiB host RAM available",
        double(total_bytes) / (1024.0 * 1024.0), double(k_pin_headroom_bytes) / (1024.0 * 1024.0),
        double(avail_bytes) / (1024.0 * 1024.0)));
  }
  model.refiner_pinned = std::make_unique<Pinned>(total_bytes);
  std::byte* base = model.refiner_pinned->data();
  std::size_t cursor = 0;
  auto alloc_host = [&](std::size_t b) -> std::byte* {
    cursor = round_up(cursor, std::size_t(256));
    std::byte* p = base + cursor;
    cursor += b;
    return p;
  };
  auto copy_tensor_to_host = [&](const std::string& name, const std::vector<std::int64_t>& shape) -> const bf16* {
    const ResolvedTensor res = resolve_tensor(l, name);
    const TensorView& view = expect_float(*res.file, *res.path, res.name, shape);
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
    const std::size_t bytes = count * sizeof(bf16);
    std::byte* dst = alloc_host(bytes);
    if (view.dtype == Dtype::bf16) std::memcpy(dst, view.data, view.bytes);
    else read_into(*res.file, res.name, reinterpret_cast<bf16*>(dst), count);
    return reinterpret_cast<const bf16*>(dst);
  };

  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    RefinerBlock& block = model.weights.refiner[i];
    block.norm1 = copy_tensor_to_host(at + "norm1.weight", {hidden});
    block.norm2 = copy_tensor_to_host(at + "norm2.weight", {hidden});
    block.q_norm = copy_tensor_to_host(at + "attn.q_norm.weight", {head_dim});
    block.k_norm = copy_tensor_to_host(at + "attn.k_norm.weight", {head_dim});
    for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2}) {
      const lora::Linear& lin = linears[refiner_idx++];
      const Format stored = check_linear(l, lin);
      const std::string rel = strip_diffusion_prefix(lin.key);
      const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key) > 0;
      const std::size_t bytes = linear::weight_bytes(Format::bf16, lin.rows, lin.cols);
      std::byte* dst = alloc_host(bytes);
      if (!is_patched && stored == Format::bf16) {
        const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
        const TensorView& codes = res.file->at(res.name);
        if (codes.dtype == Dtype::bf16) std::memcpy(dst, codes.data, codes.bytes);
        else read_into(*res.file, res.name, reinterpret_cast<bf16*>(dst), std::size_t(lin.rows) * lin.cols);
      } else {
        load_folded_fp32(l, lin);
        const linear::Weight dev_out = wrap_weight(out_stage, Format::bf16, lin.rows, lin.cols);
        linear::quantize_weight(Format::bf16, l.values,
                                is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                                dev_out, l.stream);
        CUDA_CHECK(cudaMemcpyAsync(dst, dev_out.codes, bytes, cudaMemcpyDeviceToHost, l.stream));
        gpu::sync_download(l.stream);
      }
      *weight = wrap_weight(dst, Format::bf16, lin.rows, lin.cols);
    }
  }
}

}

struct AdalnBasis {
  int embed_dim = 0;
  std::vector<float> curve_table;    // [curve_rows * curve_dim]
  std::vector<float> proj_v_raw;     // [embed_dim * curve_dim]
  std::vector<float> proj_v_rot64;   // H64 * proj_v_raw
};

namespace {

template <class Fn>
void parallel_rows(int rows, Fn&& body) {
  const int threads = std::max(1, std::min<int>(rows, int(std::thread::hardware_concurrency())));
  if (threads <= 1) {
    for (int r = 0; r < rows; ++r) body(r);
    return;
  }
  std::vector<std::thread> pool;
  pool.reserve(std::size_t(threads));
  for (int t = 0; t < threads; ++t) {
    pool.emplace_back([&, t] {
      const int begin = int(std::int64_t(rows) * t / threads);
      const int end = int(std::int64_t(rows) * (t + 1) / threads);
      for (int r = begin; r < end; ++r) body(r);
    });
  }
  for (std::thread& th : pool) th.join();
}

void orthonormalize_cols(std::vector<double>& m, int rows, int cols) {
  for (int c = 0; c < cols; ++c) {
    for (int p = 0; p < c; ++p) {
      double dot = 0.0;
      for (int r = 0; r < rows; ++r) dot += m[std::size_t(r) * cols + p] * m[std::size_t(r) * cols + c];
      for (int r = 0; r < rows; ++r) m[std::size_t(r) * cols + c] -= dot * m[std::size_t(r) * cols + p];
    }
    double norm2 = 0.0;
    for (int r = 0; r < rows; ++r) {
      const double v = m[std::size_t(r) * cols + c];
      norm2 += v * v;
    }
    const double inv = norm2 > 1e-24 ? (1.0 / std::sqrt(norm2)) : 0.0;
    for (int r = 0; r < rows; ++r) m[std::size_t(r) * cols + c] *= inv;
  }
}

void jacobi_sym(std::vector<double>& a, int n, std::vector<double>& vecs) {
  vecs.assign(std::size_t(n) * n, 0.0);
  for (int i = 0; i < n; ++i) vecs[std::size_t(i) * n + i] = 1.0;
  for (int sweep = 0; sweep < 40; ++sweep) {
    double off = 0.0;
    for (int p = 0; p < n; ++p)
      for (int q = p + 1; q < n; ++q) off += std::abs(a[std::size_t(p) * n + q]);
    if (off <= 1e-13) break;
    for (int p = 0; p < n; ++p) {
      for (int q = p + 1; q < n; ++q) {
        const double apq = a[std::size_t(p) * n + q];
        if (std::abs(apq) <= 1e-15) continue;
        const double app = a[std::size_t(p) * n + p], aqq = a[std::size_t(q) * n + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t = tau >= 0.0 ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                                    : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
        const double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c;
        a[std::size_t(p) * n + p] = app - t * apq;
        a[std::size_t(q) * n + q] = aqq + t * apq;
        a[std::size_t(p) * n + q] = a[std::size_t(q) * n + p] = 0.0;
        for (int r = 0; r < n; ++r) {
          if (r == p || r == q) continue;
          const double arp = a[std::size_t(r) * n + p], arq = a[std::size_t(r) * n + q];
          a[std::size_t(r) * n + p] = a[std::size_t(p) * n + r] = c * arp - s * arq;
          a[std::size_t(r) * n + q] = a[std::size_t(q) * n + r] = s * arp + c * arq;
        }
        for (int r = 0; r < n; ++r) {
          const double vp = vecs[std::size_t(r) * n + p], vq = vecs[std::size_t(r) * n + q];
          vecs[std::size_t(r) * n + p] = c * vp - s * vq;
          vecs[std::size_t(r) * n + q] = s * vp + c * vq;
        }
      }
    }
  }
}

AdalnBasis build_adaln_basis(const Load& l) {
  constexpr int freq_dim = 256, half_freq = freq_dim / 2, subspace_k = 16;
  const ResolvedTensor r_wi = resolve_tensor(l, "time_embedder.proj_in.weight");
  const ResolvedTensor r_bi = resolve_tensor(l, "time_embedder.proj_in.bias");
  const ResolvedTensor r_wo = resolve_tensor(l, "time_embedder.proj_out.weight");
  const ResolvedTensor r_bo = resolve_tensor(l, "time_embedder.proj_out.bias");

  const TensorView& v_wi = expect_float(*r_wi.file, *r_wi.path, r_wi.name, {hidden, freq_dim});
  expect_float(*r_bi.file, *r_bi.path, r_bi.name, {hidden});
  const std::int64_t embed_dim_i64 = r_wo.file->at(r_wo.name).shape.size() == 2 ? r_wo.file->at(r_wo.name).shape[0] : 0;
  if (embed_dim_i64 <= 0 || embed_dim_i64 < curve_dim || embed_dim_i64 % 64 != 0)
    throw std::runtime_error(r_wo.path->string() + ": invalid time_embedder.proj_out rows " + std::to_string(embed_dim_i64));
  const int embed_dim = int(embed_dim_i64);
  expect_float(*r_wo.file, *r_wo.path, r_wo.name, {embed_dim, hidden});
  expect_float(*r_bo.file, *r_bo.path, r_bo.name, {embed_dim});
  (void)v_wi;

  std::vector<float> wi(std::size_t(hidden) * freq_dim), bi(hidden), wo(std::size_t(embed_dim) * hidden), bo(embed_dim);
  read_into(*r_wi.file, r_wi.name, wi.data(), wi.size());
  read_into(*r_bi.file, r_bi.name, bi.data(), bi.size());
  read_into(*r_wo.file, r_wo.name, wo.data(), wo.size());
  read_into(*r_bo.file, r_bo.name, bo.data(), bo.size());

  std::array<double, half_freq> freqs{};
  const double neg_log_max = -std::log(10000.0);
  for (int j = 0; j < half_freq; ++j) freqs[j] = std::exp(neg_log_max * double(j) / double(half_freq));

  auto silu = [](double x) -> double { return x / (1.0 + std::exp(-x)); };
  std::vector<double> e_silu(std::size_t(curve_rows) * embed_dim);
  parallel_rows(curve_rows, [&](int row) {
    const double t = double(row) / double(curve_rows - 1);
    std::array<float, freq_dim> emb{};
    for (int j = 0; j < half_freq; ++j) {
      const double a = t * freqs[j];
      emb[j] = float(std::cos(a));
      emb[j + half_freq] = float(std::sin(a));
    }
    std::array<float, hidden> mid{};
    for (int h = 0; h < hidden; ++h) {
      const float* wrow = &wi[std::size_t(h) * freq_dim];
      double sum = bi[h];
      for (int j = 0; j < freq_dim; ++j) sum += double(wrow[j]) * emb[j];
      mid[h] = float(silu(sum));
    }
    double* dst = &e_silu[std::size_t(row) * embed_dim];
    for (int o = 0; o < embed_dim; ++o) {
      const float* wrow = &wo[std::size_t(o) * hidden];
      double sum = bo[o];
      for (int h = 0; h < hidden; ++h) sum += double(wrow[h]) * mid[h];
      dst[o] = silu(sum);
    }
  });

  std::vector<double> q(std::size_t(embed_dim) * subspace_k, 0.0);
  for (int c = 0; c < subspace_k; ++c) {
    const int src_row = (c * (curve_rows - 1)) / (subspace_k - 1);
    for (int o = 0; o < embed_dim; ++o) q[std::size_t(o) * subspace_k + c] = e_silu[std::size_t(src_row) * embed_dim + o];
  }
  orthonormalize_cols(q, embed_dim, subspace_k);

  std::vector<double> y(std::size_t(curve_rows) * subspace_k);
  for (int it = 0; it < 6; ++it) {
    parallel_rows(curve_rows, [&](int row) {
      const double* er = &e_silu[std::size_t(row) * embed_dim];
      double* yr = &y[std::size_t(row) * subspace_k];
      for (int c = 0; c < subspace_k; ++c) yr[c] = 0.0;
      for (int o = 0; o < embed_dim; ++o) {
        const double ev = er[o];
        const double* qr = &q[std::size_t(o) * subspace_k];
        for (int c = 0; c < subspace_k; ++c) yr[c] += ev * qr[c];
      }
    });
    q.assign(q.size(), 0.0);
    for (int row = 0; row < curve_rows; ++row) {
      const double* er = &e_silu[std::size_t(row) * embed_dim];
      const double* yr = &y[std::size_t(row) * subspace_k];
      for (int o = 0; o < embed_dim; ++o) {
        const double ev = er[o];
        double* qr = &q[std::size_t(o) * subspace_k];
        for (int c = 0; c < subspace_k; ++c) qr[c] += ev * yr[c];
      }
    }
    orthonormalize_cols(q, embed_dim, subspace_k);
  }

  parallel_rows(curve_rows, [&](int row) {
    const double* er = &e_silu[std::size_t(row) * embed_dim];
    double* yr = &y[std::size_t(row) * subspace_k];
    for (int c = 0; c < subspace_k; ++c) yr[c] = 0.0;
    for (int o = 0; o < embed_dim; ++o) {
      const double ev = er[o];
      const double* qr = &q[std::size_t(o) * subspace_k];
      for (int c = 0; c < subspace_k; ++c) yr[c] += ev * qr[c];
    }
  });
  std::vector<double> gram(std::size_t(subspace_k) * subspace_k, 0.0);
  for (int row = 0; row < curve_rows; ++row) {
    const double* yr = &y[std::size_t(row) * subspace_k];
    for (int i = 0; i < subspace_k; ++i)
      for (int j = 0; j < subspace_k; ++j) gram[std::size_t(i) * subspace_k + j] += yr[i] * yr[j];
  }
  std::vector<double> eigvecs;
  jacobi_sym(gram, subspace_k, eigvecs);
  std::array<int, subspace_k> order{};
  for (int i = 0; i < subspace_k; ++i) order[i] = i;
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return gram[std::size_t(a) * subspace_k + a] > gram[std::size_t(b) * subspace_k + b]; });

  AdalnBasis basis;
  basis.embed_dim = embed_dim;
  basis.curve_table.resize(std::size_t(curve_rows) * curve_dim);
  basis.proj_v_raw.resize(std::size_t(embed_dim) * curve_dim);
  for (int o = 0; o < embed_dim; ++o) {
    for (int d = 0; d < curve_dim; ++d) {
      const int col = order[d];
      double sum = 0.0;
      for (int k = 0; k < subspace_k; ++k) sum += q[std::size_t(o) * subspace_k + k] * eigvecs[std::size_t(k) * subspace_k + col];
      basis.proj_v_raw[std::size_t(o) * curve_dim + d] = float(sum);
    }
  }
  for (int row = 0; row < curve_rows; ++row) {
    const double* er = &e_silu[std::size_t(row) * embed_dim];
    float* tr = &basis.curve_table[std::size_t(row) * curve_dim];
    for (int d = 0; d < curve_dim; ++d) tr[d] = 0.f;
    for (int o = 0; o < embed_dim; ++o) {
      const float ev = float(er[o]);
      const float* vr = &basis.proj_v_raw[std::size_t(o) * curve_dim];
      for (int d = 0; d < curve_dim; ++d) tr[d] += ev * vr[d];
    }
  }
  basis.proj_v_rot64.resize(std::size_t(embed_dim) * curve_dim);
  std::vector<float> col_buf(static_cast<std::size_t>(embed_dim));
  for (int d = 0; d < curve_dim; ++d) {
    for (int o = 0; o < embed_dim; ++o) col_buf[o] = basis.proj_v_raw[std::size_t(o) * curve_dim + d];
    convrot_h64(col_buf.data(), col_buf.size());
    for (int o = 0; o < embed_dim; ++o) basis.proj_v_rot64[std::size_t(o) * curve_dim + d] = col_buf[o];
  }
  log("adaln_curve", std::format("synthesized curve_rows={} curve_dim={} from time_embedder (embed_dim={})",
                                 curve_rows, curve_dim, embed_dim));
  return basis;
}

}  // namespace

std::string_view detect_root(const Safetensors& file) {
  if (file.has("adaln_t_table") || file.has("time_embedder.proj_in.weight")) return "";
  return detail::root;
}

std::string_view detect_overlay_root(const Safetensors& file) {
  for (const std::string& name : file.names()) {
    if (name.starts_with(detail::root)) return detail::root;
    if (name.starts_with("diffusion_model.")) return "diffusion_model.";
  }
  return "";
}

std::string strip_diffusion_prefix(std::string_view key) {
  constexpr std::string_view pfx = "diffusion_model.";
  return std::string(key.starts_with(pfx) ? key.substr(pfx.size()) : key);
}

ResolvedTensor resolve_tensor(const Load& l, std::string_view rel_name, bool count_hit) {
  if (l.overlay != nullptr) {
    std::string oname = std::string(l.overlay_root) + std::string(rel_name);
    if (l.overlay->has(oname)) {
      if (count_hit) ++l.overlay_hits;
      return {l.overlay, l.overlay_path, std::move(oname)};
    }
  }
  return {&l.file, &l.path, std::string(l.root) + std::string(rel_name)};
}

bool has_tensor(const Load& l, std::string_view rel_name) {
  if (l.overlay != nullptr && l.overlay->has(std::string(l.overlay_root) + std::string(rel_name))) return true;
  return l.file.has(std::string(l.root) + std::string(rel_name));
}

const TensorView& expect(const Safetensors& file, const std::filesystem::path& path, const std::string& name,
                         Dtype dtype, const std::vector<std::int64_t>& shape) {
  const TensorView& view = file.at(name);
  if (view.dtype != dtype) throw std::runtime_error(path.string() + ": " + name + " has another dtype than the model reads");
  if (view.shape != shape)
    throw std::runtime_error(path.string() + ": " + name + " is " + shape_text(view.shape) + ", the model needs " + shape_text(shape));
  return view;
}

const TensorView& expect_float(const Safetensors& file, const std::filesystem::path& path, const std::string& name,
                               const std::vector<std::int64_t>& shape) {
  const TensorView& view = file.at(name);
  if (view.dtype != Dtype::f32 && view.dtype != Dtype::bf16 && view.dtype != Dtype::f16)
    throw std::runtime_error(path.string() + ": " + name + " has non-float dtype");
  if (view.shape != shape)
    throw std::runtime_error(path.string() + ": " + name + " is " + shape_text(view.shape) + ", the model needs " + shape_text(shape));
  return view;
}

void upload(const Load& l, void* to, const void* from, std::size_t bytes) {
  if (l.uploader)
    l.uploader->upload(to, from, bytes, l.stream);
  else
    CUDA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, l.stream));
}

void drain_uploader(const Load& l) {
  if (l.uploader) l.uploader->drain();
}

const float* upload_adaln_bias(const Load& l, const std::string& name, std::int64_t count) {
  const ResolvedTensor res = resolve_tensor(l, name);
  expect_float(*res.file, *res.path, res.name, {count});
  std::vector<float> values(static_cast<std::size_t>(count));
  read_into(*res.file, res.name, values.data(), static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) values[i] = __bfloat162float(__float2bfloat16_rn(values[i]));
  void* to = l.alloc(static_cast<std::size_t>(count) * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(to, values.data(), static_cast<std::size_t>(count) * sizeof(float), cudaMemcpyHostToDevice, l.stream));
  return static_cast<const float*>(to);
}

Format check_linear(const Load& l, const lora::Linear& linear) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight",  false);
  const std::string stem = res.name.substr(0, res.name.size() - std::string_view(".weight").size());
  const std::vector<std::int64_t> shape{linear.rows, linear.cols};
  const Dtype dtype = res.file->at(res.name).dtype;
  if (dtype == Dtype::bf16 || dtype == Dtype::f16 || dtype == Dtype::f32) {
    expect_float(*res.file, *res.path, res.name, shape);
    return Format::bf16;
  }
  expect(*res.file, *res.path, res.name, Dtype::i8, shape);
  expect(*res.file, *res.path, stem + ".weight_scale", Dtype::f32, {linear.rows, 1});
  const TensorView& quant = res.file->at(stem + ".comfy_quant");
  if (!is_convrot256(quant))
    throw std::runtime_error(res.path->string() + ": " + stem + ".comfy_quant requires ConvRot-256 int8_tensorwise");
  return Format::int8;
}

linear::Weight wrap_weight(void* memory, Format format, int rows, int cols) {
  const std::size_t scales = linear::weight_bytes(format, rows, 0);
  const std::size_t codes = linear::weight_bytes(format, rows, cols) - scales;
  auto* bytes = static_cast<std::byte*>(memory);
  return {.codes = bytes, .scale = scales ? reinterpret_cast<float*>(bytes + codes) : nullptr, .rows = rows, .cols = cols};
}

void check_counts(const Load& l) {
  const std::pair<std::string_view, int> counts[] = {{"blocks.", block_count}, {"token_refiner.blocks.", refiner_block_count}};
  for (const auto& [name, count] : counts) {
    const std::string extra = std::string(l.root) + std::string(name) + std::to_string(count) + ".";
    for (const std::string& tensor : l.file.names())
      if (tensor.starts_with(extra))
        throw std::runtime_error(l.path.string() + ": " + tensor + ": the model has " + std::to_string(count) + " of '" +
                                 std::string(name) + "'");
  }
}

void load_folded_fp32(const Load& l, const lora::Linear& linear) {
  const Format stored = check_linear(l, linear);
  const linear::Weight in = wrap_weight(l.stage, stored, linear.rows, linear.cols);
  upload_linear_stored(l, linear, stored, in);
  linear::dequantize_weight(stored, in, l.values, l.stream);
  const std::vector<lora::Factors> factors = lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream);
  if (!factors.empty()) lora::fold(l.values, linear.rows, linear.cols, factors, l.stream);
}

int reserve_adaln_fold(Load& l, Arena& scratch) {
  if (l.adaln_basis != nullptr) return 0;
  std::size_t value_bytes = 0, factor_bytes = 0;
  int patched = 0;
  for (const lora::Linear& projection : adaln_linears()) {
    const std::size_t bytes = lora::factor_bytes(l.stack, lora::Apply::fold, projection.key);
    if (bytes == 0) continue;
    ++patched;
    value_bytes = std::max(value_bytes, std::size_t(projection.rows) * projection.cols * sizeof(float));
    factor_bytes = std::max(factor_bytes, bytes);
  }
  if (patched > 0) {
    value_bytes = round_up(value_bytes, std::size_t(256));
    scratch.resize(value_bytes + factor_bytes);
    l.adaln_values = reinterpret_cast<float*>(scratch.at(0));
    l.adaln_factors = scratch.at(value_bytes);
  }
  return patched;
}

const __nv_bfloat16* load_adaln(const Load& l, const lora::Linear& projection) {
  if (l.adaln_basis != nullptr) {
    if (!l.warned_adaln_lora_skip && lora::factor_bytes(l.stack, lora::Apply::fold, projection.key) > 0) {
      l.warned_adaln_lora_skip = true;
      log("lora_skip", "skipping curve_dim=8 adaln_proj LoRAs on unpruned time_embedder checkpoint (matching ComfyUI)");
    }
    const AdalnBasis& basis = *l.adaln_basis;
    const std::string rel = strip_diffusion_prefix(projection.key) + ".weight";
    const ResolvedTensor res = resolve_tensor(l, rel);
    const std::string stem = res.name.substr(0, res.name.size() - std::string_view(".weight").size());
    const TensorView& view = res.file->at(res.name);
    const std::int64_t rows = projection.rows, cols = basis.embed_dim;
    std::vector<__nv_bfloat16> projected(std::size_t(rows) * curve_dim);
    if (view.dtype == Dtype::i8) {
      expect(*res.file, *res.path, res.name, Dtype::i8, {rows, cols});
      expect(*res.file, *res.path, stem + ".weight_scale", Dtype::f32, {rows, 1});
      const TensorView& quant = res.file->at(stem + ".comfy_quant");
      if (!is_convrot(quant, 64))
        throw std::runtime_error(res.path->string() + ": " + stem + ".comfy_quant requires ConvRot-64 int8_tensorwise");
      const auto* q = reinterpret_cast<const std::int8_t*>(view.data);
      std::vector<float> scales(static_cast<std::size_t>(rows));
      read_into(*res.file, stem + ".weight_scale", scales.data(), scales.size());
      const float* v = basis.proj_v_rot64.data();
      parallel_rows(int(rows), [&](int r) {
        const std::int8_t* wr = q + std::size_t(r) * cols;
        const float s = scales[r];
        float acc[curve_dim]{};
        for (std::int64_t c = 0; c < cols; ++c) {
          const float w = float(wr[c]);
          const float* vc = v + std::size_t(c) * curve_dim;
          for (int d = 0; d < curve_dim; ++d) acc[d] += w * vc[d];
        }
        __nv_bfloat16* dst = &projected[std::size_t(r) * curve_dim];
        for (int d = 0; d < curve_dim; ++d) dst[d] = __float2bfloat16_rn(acc[d] * s);
      });
    } else {
      expect_float(*res.file, *res.path, res.name, {rows, cols});
      std::vector<float> full(std::size_t(rows) * cols);
      read_into(*res.file, res.name, full.data(), full.size());
      const float* v = basis.proj_v_raw.data();
      parallel_rows(int(rows), [&](int r) {
        const float* wr = full.data() + std::size_t(r) * cols;
        float acc[curve_dim]{};
        for (std::int64_t c = 0; c < cols; ++c) {
          const float w = wr[c];
          const float* vc = v + std::size_t(c) * curve_dim;
          for (int d = 0; d < curve_dim; ++d) acc[d] += w * vc[d];
        }
        __nv_bfloat16* dst = &projected[std::size_t(r) * curve_dim];
        for (int d = 0; d < curve_dim; ++d) dst[d] = __float2bfloat16_rn(acc[d]);
      });
    }
    const std::size_t out_bytes = projected.size() * sizeof(__nv_bfloat16);
    void* to = l.alloc(out_bytes);
    CUDA_CHECK(cudaMemcpyAsync(to, projected.data(), out_bytes, cudaMemcpyHostToDevice, l.stream));
    gpu::sync_setup(l.stream);
    return static_cast<const __nv_bfloat16*>(to);
  }
  auto* weights = upload<__nv_bfloat16>(l, strip_diffusion_prefix(projection.key) + ".weight",
                                       {projection.rows, projection.cols});
  if (lora::factor_bytes(l.stack, lora::Apply::fold, projection.key) == 0) return weights;
  if (!l.adaln_values || !l.adaln_factors)
    throw std::runtime_error("AdaLN fold scratch unavailable for " + projection.key);
  const linear::Weight weight{.codes = weights, .rows = projection.rows, .cols = projection.cols};
  linear::bf16::dequantize_weight(weight, l.adaln_values, l.stream);
  const auto factors = lora::read_factors(l.stack, lora::Apply::fold, projection.key, l.adaln_factors, l.stream);
  lora::fold(l.adaln_values, projection.rows, projection.cols, factors, l.stream);
  linear::bf16::quantize_weight(l.adaln_values, weight, l.stream);
  return weights;
}

std::size_t block_header_bytes() {
  std::size_t off = 0;
  auto add = [&](std::size_t b) { off = round_up(off, std::size_t(256)) + b; };
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(adaln_rows) * curve_dim * sizeof(__nv_bfloat16));
  add(std::size_t(adaln_rows) * sizeof(float));
  return off;
}

void load_block_header(const Load& l, int i, Block& block) {
  using bf16 = __nv_bfloat16;
  const std::string at = "blocks." + std::to_string(i) + ".";
  block.norm1 = upload<bf16>(l, at + "norm1.weight", {hidden});
  block.norm2 = upload<bf16>(l, at + "norm2.weight", {hidden});
  block.q_norm = upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
  block.k_norm = upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
  block.adaln = load_adaln(l, adaln_linears()[i]);
  block.adaln_bias = upload_adaln_bias(l, at + "adaln_proj.linear.bias", adaln_rows);
}

void finish_block(Model& model, Load& l, int i, std::byte* stage_buf) {
  Weights& w = model.weights;
  w.block_bytes[i] = model.heap.used() - w.block_offset[i];
  if (l.block_stage) {
    CUDA_CHECK(cudaMemcpyAsync(model.heap.host_mut_at(w.block_offset[i]), stage_buf, w.block_bytes[i],
                               cudaMemcpyDeviceToHost, l.stream));
    gpu::sync_download(l.stream);
    w.blocks[i] = rebase_block(w.blocks[i], std::uintptr_t(stage_buf), model.heap.base_address() + w.block_offset[i]);
    l.block_stage = nullptr;
  }
}

int pick_resident_blocks(std::size_t effective_budget_bytes, std::size_t non_block_bytes,
                         const std::array<std::size_t, block_count>& aligned_block_bytes,
                         std::size_t max_block_raw, std::size_t scratch_full, std::size_t scratch_stream) {
  std::size_t total_blocks = 0;
  for (std::size_t b : aligned_block_bytes) total_blocks += b;
  const std::size_t estimated_arena = effective_budget_bytes <= (std::size_t(18) << 30)
                                          ? (std::size_t(3277) << 20)
                                          : (std::size_t(1536) << 20);
  if (non_block_bytes + total_blocks + std::max(estimated_arena, scratch_full) <= effective_budget_bytes)
    return block_count;
  const std::size_t ring_2slot = 2 * round_up(max_block_raw, std::size_t(256));
  const std::size_t reserve = std::max(estimated_arena + ring_2slot, scratch_stream);
  std::size_t acc = non_block_bytes;
  int resident = 0;
  for (int i = 0; i < block_count; ++i) {
    if (acc + aligned_block_bytes[i] + reserve > effective_budget_bytes) break;
    acc += aligned_block_bytes[i];
    resident = i + 1;
  }
  return resident;
}

}

PddConfig parse_pdd_config(std::string_view config_json, std::int64_t video_out_rows) {
  PddConfig out;
  if (!config_json.empty()) {
    const nlohmann::json root = nlohmann::json::parse(config_json);
    const nlohmann::json* node = &root;
    if (root.is_object() && root.contains("transformer") && root.at("transformer").is_object())
      node = &root.at("transformer");
    if (node->is_object()) {
      if (node->contains("pdd_steps") && !node->at("pdd_steps").is_null())
        out.steps = node->at("pdd_steps").get<int>();
      if (node->contains("pdd_sigmas") && node->at("pdd_sigmas").is_array()) {
        for (const auto& v : node->at("pdd_sigmas")) out.sigmas.push_back(v.get<float>());
      }
    }
  }
  if (out.steps < 1) throw std::runtime_error("pdd: pdd_steps must be at least 1");
  if (out.steps == 1 && out.sigmas.size() >= 3) out.steps = int(out.sigmas.size()) - 1;
  if (video_out_rows > 0) {
    if (video_out_rows % video_in != 0)
      throw std::runtime_error("pdd: final_layer.video_out rows (" + std::to_string(video_out_rows) +
                               ") is not a multiple of " + std::to_string(video_in));
    const int inferred = int(video_out_rows / video_in);
    if (out.steps == 1 && inferred > 1) out.steps = inferred;
    else if (inferred != out.steps)
      throw std::runtime_error("pdd: metadata pdd_steps (" + std::to_string(out.steps) +
                               ") disagrees with final_layer.video_out rows (" + std::to_string(video_out_rows) + ")");
  }
  if (!out.sigmas.empty()) {
    if (int(out.sigmas.size()) != out.steps + 1)
      throw std::runtime_error("pdd: pdd_sigmas has " + std::to_string(out.sigmas.size()) +
                               " values, need pdd_steps + 1 (" + std::to_string(out.steps + 1) + ")");
    for (std::size_t i = 1; i < out.sigmas.size(); ++i)
      if (!(out.sigmas[i] < out.sigmas[i - 1]))
        throw std::runtime_error("pdd: pdd_sigmas must strictly decrease");
  }
  return out;
}

PddSpan pdd_span(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next) {
  if (pdd_steps < 1) throw std::runtime_error("pdd_span: pdd_steps must be positive");
  const int gsz = std::min(pdd_steps + 1, int(grid.size()));
  if (gsz < 2) throw std::runtime_error("pdd_span: grid needs at least 2 sigmas");
  auto nearest = [&](float s) {
    int best = 0;
    float best_d = std::fabs(grid[0] - s);
    for (int k = 1; k < gsz; ++k) {
      const float d = std::fabs(grid[k] - s);
      if (d < best_d) { best_d = d; best = k; }
    }
    return best;
  };
  const int start = std::min(nearest(sigma), pdd_steps - 1);
  const int stop = std::min(std::max(nearest(sigma_next), start + 1), pdd_steps);
  return {start, stop};
}

void blend_pdd_head(std::span<const float> raw, std::size_t stride, std::span<const float> grid,
                    int start, int stop, float* out) {
  if (start < 0 || stop <= start || stride == 0 || std::size_t(stop) * stride > raw.size() ||
      std::size_t(stop) >= grid.size())
    throw std::runtime_error("blend_pdd_head: invalid span or buffer size");
  std::vector<float> weights(static_cast<std::size_t>(stop - start));
  float dt_sum = 0.f;
  for (int k = start; k < stop; ++k) {
    const float dt = grid[k] - grid[k + 1];
    weights[std::size_t(k - start)] = dt;
    dt_sum += dt;
  }
  if (!(dt_sum > 0.f)) throw std::runtime_error("blend_pdd_head: non-positive dt span");
  for (float& w : weights) w /= dt_sum;
  const int first = std::max(start, 1);
  for (std::size_t i = 0; i < stride; ++i) {
    float acc = raw[i];
    for (int k = first; k < stop; ++k)
      acc += weights[std::size_t(k - start)] * raw[std::size_t(k) * stride + i];
    out[i] = acc;
  }
}

namespace {

struct ResidencyPlan {
  std::size_t effective_budget_bytes = 0;
  bool offload_refiner = false;
  std::size_t ref_value_bytes = 0, ref_stage_bytes = 0, ref_factor_bytes = 0, ref_out_bytes = 0;
  std::size_t blk_value_bytes = 0, blk_stage_bytes = 0, blk_factor_bytes = 0;
  bool blk_needs_fold_or_convert = false;
};

void validate_w4a4_checkpoint(const std::filesystem::path& checkpoint, const Safetensors& file, const Model& model,
                              const lora::Stack& stack, const W4A4LoadOptions& w4a4, bool self_contained) {
  if (has_w4a4_blocks(file) && !self_contained) {
    throw std::runtime_error(
        checkpoint.string() +
        ": this file is a W4A4 block sidecar (missing non-block tensors such as model.diffusion_model.adaln_t_table); "
        "pass it via --w4a4-weights alongside the base checkpoint, or use a self-contained W4A4 checkpoint");
  }
  if (!self_contained) return;
  if (model.profile.precision.weights != linear::Format::int4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": checkpoint is a pre-quantized self-contained W4A4 model; pass --quant dit=int4");
  }
  std::string fold_name;
  for (const lora::File& lf : stack.files)
    if (lf.apply == lora::Apply::fold) {
      fold_name = lf.path.filename().string();
      break;
    }
  if (fold_name.empty() && !w4a4.fold_loras.empty()) fold_name = w4a4.fold_loras[0].path.filename().string();
  if (!fold_name.empty()) {
    throw std::runtime_error(
        checkpoint.string() +
        ": :fold LoRAs cannot be applied to a pre-quantized self-contained W4A4 checkpoint; "
        "use :branch instead (e.g. --lora " +
        fold_name + ":1.0:branch) or pass an unquantized INT8/BF16 base checkpoint for :fold");
  }
  if (!w4a4.adapter_overlay.empty()) {
    throw std::runtime_error(
        checkpoint.string() +
        ": adapter overlays (e.g. pi-H3 DWD) cannot be applied to a pre-quantized self-contained W4A4 checkpoint; "
        "pass the unquantized INT8/BF16 base checkpoint (e.g. minimax_h3_fl2va_pruned_int8_convrot.safetensors)");
  }
}

void load_non_block_weights(const Safetensors& file, const detail::Load& l, Weights& w) {
  using bf16 = __nv_bfloat16;
  if (l.adaln_basis != nullptr) {
    const std::size_t bytes = l.adaln_basis->curve_table.size() * sizeof(float);
    void* to = l.alloc(bytes);
    detail::upload(l, to, l.adaln_basis->curve_table.data(), bytes);
    w.curve_table = static_cast<const float*>(to);
  } else {
    w.curve_table = detail::upload<float>(l, "adaln_t_table", {curve_rows, curve_dim});
  }
  w.inv_freq = detail::upload<float>(l, "rope.inv_freq", {rope_freqs});
  w.has_audio = detail::has_tensor(l, "audio_patch_proj.weight");
  {
    const auto cfg_it = file.metadata().find("config");
    const std::string_view cfg_json = (cfg_it != file.metadata().end()) ? std::string_view(cfg_it->second) : std::string_view{};
    const detail::ResolvedTensor vh_res = detail::resolve_tensor(l, "final_layer.video_out.weight", false);
    const TensorView& vh_v = vh_res.file->at(vh_res.name);
    const std::int64_t vh_rows = vh_v.shape.size() == 2 ? vh_v.shape[0] : 0;
    const PddConfig pdd = parse_pdd_config(cfg_json, vh_rows);
    w.pdd_steps = pdd.steps;
    w.pdd_sigmas = pdd.sigmas;
  }
  w.video_patch = detail::upload<bf16>(l, "video_patch_proj.weight", {hidden, video_in});
  w.video_patch_bias = detail::upload<float>(l, "video_patch_proj.bias", {hidden});
  if (w.has_audio) {
    w.audio_patch = detail::upload<bf16>(l, "audio_patch_proj.weight", {hidden, audio_in});
    w.audio_patch_bias = detail::upload<float>(l, "audio_patch_proj.bias", {hidden});
  }
  w.head_norm = detail::upload<bf16>(l, "final_layer.norm.weight", {hidden});
  w.head_adaln = detail::load_adaln(l, adaln_linears().back());
  w.head_adaln_bias = detail::upload_adaln_bias(l, "final_layer.adaln_proj.linear.bias", 2 * hidden);
  if (w.pdd_steps <= 1) {
    w.video_head = detail::upload<bf16>(l, "final_layer.video_out.weight", {video_in, hidden});
    w.video_head_bias = detail::upload<float>(l, "final_layer.video_out.bias", {video_in});
  } else {
    const std::size_t one_w = std::size_t(video_in) * hidden, one_b = std::size_t(video_in);
    const std::size_t total_w = std::size_t(w.pdd_steps) * one_w, total_b = std::size_t(w.pdd_steps) * one_b;
    const detail::ResolvedTensor rw = detail::resolve_tensor(l, "final_layer.video_out.weight");
    detail::expect_float(*rw.file, *rw.path, rw.name, {std::int64_t(w.pdd_steps) * video_in, hidden});
    w.video_head_raw_w.resize(total_w);
    read_into(*rw.file, rw.name, w.video_head_raw_w.data(), total_w);
    const detail::ResolvedTensor rb = detail::resolve_tensor(l, "final_layer.video_out.bias");
    detail::expect_float(*rb.file, *rb.path, rb.name, {std::int64_t(w.pdd_steps) * video_in});
    w.video_head_raw_b.resize(total_b);
    read_into(*rb.file, rb.name, w.video_head_raw_b.data(), total_b);

    std::vector<bf16> bank_w(total_w);
    std::vector<float> bank_b(total_b);
    for (int k = 0; k < w.pdd_steps; ++k) {
      for (std::size_t i = 0; i < one_w; ++i) {
        const float val = k == 0 ? w.video_head_raw_w[i] : (w.video_head_raw_w[i] + w.video_head_raw_w[std::size_t(k) * one_w + i]);
        bank_w[std::size_t(k) * one_w + i] = __float2bfloat16_rn(val);
      }
      for (std::size_t i = 0; i < one_b; ++i) {
        bank_b[std::size_t(k) * one_b + i] = k == 0 ? w.video_head_raw_b[i] : (w.video_head_raw_b[i] + w.video_head_raw_b[std::size_t(k) * one_b + i]);
      }
    }
    void* dev_w = l.alloc(total_w * sizeof(bf16));
    void* dev_b = l.alloc(total_b * sizeof(float));
    detail::upload(l, dev_w, bank_w.data(), total_w * sizeof(bf16));
    detail::upload(l, dev_b, bank_b.data(), total_b * sizeof(float));
    w.video_head = static_cast<const bf16*>(dev_w);
    w.video_head_bias = static_cast<const float*>(dev_b);
    w.video_head_dyn = static_cast<bf16*>(l.alloc(one_w * sizeof(bf16)));
    w.video_head_dyn_bias = static_cast<float*>(l.alloc(one_b * sizeof(float)));
    log("pdd", std::format("loaded PDD video head bank: steps={} sigmas={} has_audio={}",
                           w.pdd_steps, w.pdd_sigmas.size(), w.has_audio ? "yes" : "no"));
  }
  if (w.has_audio) {
    w.audio_head = detail::upload<bf16>(l, "final_layer.audio_out.weight", {audio_in, hidden});
    w.audio_head_bias = detail::upload<float>(l, "final_layer.audio_out.bias", {audio_in});
  }
  w.refiner_norm = detail::upload<bf16>(l, "token_refiner.final_norm.weight", {hidden});
}

ResidencyPlan plan_dit_residency(const Model& model, const detail::Load& l, const std::vector<lora::Linear>& linears,
                                 const lora::Stack& stack, const W4A4LoadOptions& w4a4, bool self_contained) {
  using linear::Format;
  ResidencyPlan plan;
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  constexpr std::size_t os_headroom = std::size_t(768) << 20;
  const std::size_t auto_budget_bytes = free_vram > os_headroom ? free_vram - os_headroom : free_vram;
  plan.effective_budget_bytes = w4a4.vram_budget > 0 ? std::min(w4a4.vram_budget, auto_budget_bytes) : auto_budget_bytes;
  plan.offload_refiner = plan.effective_budget_bytes < (std::size_t(18) << 30);

  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    if (self_contained && i < block_linear_count) continue;
    const lora::Linear& linear = linears[i];
    const Format stored = detail::check_linear(l, linear);
    const std::size_t vbytes = std::size_t(linear.rows) * linear.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, linear.rows, linear.cols);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, linear.key);
    if (i < block_linear_count) {
      plan.blk_value_bytes = std::max(plan.blk_value_bytes, vbytes);
      plan.blk_stage_bytes = std::max(plan.blk_stage_bytes, sbytes);
      plan.blk_factor_bytes = std::max(plan.blk_factor_bytes, fbytes);
      if (fbytes > 0 || stored != model.profile.precision.weights) plan.blk_needs_fold_or_convert = true;
    } else if (fbytes > 0 || stored != Format::bf16) {
      plan.ref_value_bytes = std::max(plan.ref_value_bytes, vbytes);
      plan.ref_stage_bytes = std::max(plan.ref_stage_bytes, sbytes);
      plan.ref_factor_bytes = std::max(plan.ref_factor_bytes, fbytes);
      plan.ref_out_bytes = std::max(plan.ref_out_bytes, linear::weight_bytes(Format::bf16, linear.rows, linear.cols));
    }
  }
  return plan;
}

void stream_dit_blocks(Model& model, detail::Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                       bool self_contained, const W4A4LoadOptions& w4a4, const std::vector<lora::Linear>& linears,
                       const ResidencyPlan& plan, std::chrono::steady_clock::time_point t_load_start) {
  using linear::Format;
  Weights& w = model.weights;
  int resident = block_count;
  if (model.profile.precision.weights == Format::int4) {
    resident = detail::load_w4a4_blocks(model, l, scratch, checkpoint, self_contained, w4a4, linears,
                                        plan.effective_budget_bytes, plan.blk_value_bytes, plan.blk_stage_bytes,
                                        plan.blk_factor_bytes, t_load_start);
  } else {
    const Format target = model.profile.precision.weights;
    const std::size_t fold_scratch =
        plan.blk_needs_fold_or_convert ? (plan.blk_value_bytes + plan.blk_stage_bytes + plan.blk_factor_bytes) : 0;
    resident = detail::load_dit_blocks(
        model, l, scratch, plan.effective_budget_bytes, fold_scratch,
        [&](int i, int j) {
          const lora::Linear& lin = linears[std::size_t(i) * 4 + j];
          return linear::weight_bytes(target, lin.rows, lin.cols);
        },
        [&](int) {
          if (plan.blk_needs_fold_or_convert) {
            l.values = static_cast<float*>(scratch.alloc(plan.blk_value_bytes));
            l.stage = scratch.alloc(plan.blk_stage_bytes);
            if (plan.blk_factor_bytes > 0) l.factors = scratch.alloc(plan.blk_factor_bytes);
          }
        },
        [&](int, int, std::size_t idx) { return detail::load_linear(l, linears[idx], target); },
        [](int) {});
  }

  model.resident_blocks = resident;
  model.stream_pieces = {};
  if (resident < block_count) {
    std::size_t max_blk = 0;
    for (int i = 0; i < block_count; ++i) max_blk = std::max(max_blk, w.block_bytes[i]);
    model.stream_pieces.slot_bytes = round_up(max_blk, std::size_t(256));
    model.stream_pieces.copies.reserve(block_count - resident);
    for (int i = resident; i < block_count; ++i)
      model.stream_pieces.copies.push_back({Copy{.host = model.heap.host_at(w.block_offset[i]), .offset = 0, .bytes = w.block_bytes[i]}});
  }
  if (plan.offload_refiner || resident < block_count) {
    log("dit_load",
        std::format("budget_mib={:.0f} refiner={} resident={}/{} heap_mapped_mib={:.1f} heap_used_mib={:.1f}",
                    double(plan.effective_budget_bytes) / (1024.0 * 1024.0), plan.offload_refiner ? "pinned" : "gpu",
                    resident, block_count, double(model.heap.mapped()) / (1024.0 * 1024.0),
                    double(model.heap.used()) / (1024.0 * 1024.0)));
  }
}

}

void load(Model& model, const std::filesystem::path& checkpoint, const lora::Stack& stack, cudaStream_t stream,
          const W4A4LoadOptions& w4a4) {
  using bf16 = __nv_bfloat16;
  using linear::Format;

  const auto t_load_start = std::chrono::steady_clock::now();
  const Safetensors file(checkpoint);
  const bool self_contained = is_self_contained_w4a4(file);
  validate_w4a4_checkpoint(checkpoint, file, model, stack, w4a4, self_contained);

  std::optional<Safetensors> overlay_owner;
  if (!w4a4.adapter_overlay.empty()) overlay_owner.emplace(w4a4.adapter_overlay);

  detail::PinnedUploader uploader;
  detail::Load l{
      .path = checkpoint,
      .file = file,
      .stack = stack,
      .heap = model.heap,
      .stream = stream,
      .uploader = &uploader,
      .root = detail::detect_root(file),
      .overlay_path = overlay_owner ? &w4a4.adapter_overlay : nullptr,
      .overlay = overlay_owner ? &*overlay_owner : nullptr,
      .overlay_root = overlay_owner ? detail::detect_overlay_root(*overlay_owner) : std::string_view(""),
  };
  std::optional<detail::AdalnBasis> adaln_basis_owner;
  if (!detail::has_tensor(l, "adaln_t_table") && detail::has_tensor(l, "time_embedder.proj_in.weight")) {
    adaln_basis_owner = detail::build_adaln_basis(l);
    l.adaln_basis = &*adaln_basis_owner;
  }
  detail::check_counts(l);
  model.heap.reset();
  model.refiner_pinned.reset();
  model.vram_budget = w4a4.vram_budget;
  Weights& w = model.weights = {};

  Arena adaln_scratch;
  const int adaln_patched = detail::reserve_adaln_fold(l, adaln_scratch);
  const std::vector<lora::Linear> linears = model::linears();
  const ResidencyPlan plan = plan_dit_residency(model, l, linears, stack, w4a4, self_contained);
  load_non_block_weights(file, l, w);

  Heap scratch;
  void* ref_out_stage = nullptr;
  if (plan.ref_value_bytes > 0) {
    l.values = static_cast<float*>(scratch.alloc(plan.ref_value_bytes));
    l.stage = scratch.alloc(plan.ref_stage_bytes);
    if (plan.ref_factor_bytes > 0) l.factors = scratch.alloc(plan.ref_factor_bytes);
    if (plan.offload_refiner) ref_out_stage = scratch.alloc(plan.ref_out_bytes);
  }

  std::size_t refiner_idx = std::size_t(block_count) * 4;
  if (plan.offload_refiner) {
    detail::load_refiner_pinned(model, l, linears, refiner_idx, ref_out_stage);
  } else {
    for (int i = 0; i < refiner_block_count; ++i) {
      const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
      RefinerBlock& block = w.refiner[i];
      block.norm1 = detail::upload<bf16>(l, at + "norm1.weight", {hidden});
      block.norm2 = detail::upload<bf16>(l, at + "norm2.weight", {hidden});
      block.q_norm = detail::upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
      block.k_norm = detail::upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
      for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2})
        *weight = detail::load_linear(l, linears[refiner_idx++], Format::bf16);
    }
  }
  w.condition = detail::load_linear(l, linears[refiner_idx++], Format::bf16);
  w.condition.bias = detail::upload<bf16>(l, "condition_proj.bias", {hidden});

  if (scratch.used() > 0) {
    gpu::sync_setup(stream);
    scratch.reset();
    l.values = nullptr, l.stage = nullptr, l.factors = nullptr;
  }

  model.heap.align_granularity();
  w.non_block_bytes = model.heap.used();

  stream_dit_blocks(model, l, scratch, checkpoint, self_contained, w4a4, linears, plan, t_load_start);
  if (overlay_owner && l.overlay_hits > 0) {
    log("adapter_overlay", std::format("applied {} weight overrides from {}", l.overlay_hits,
                                       w4a4.adapter_overlay.filename().string()));
  }
  uploader.drain();
  gpu::sync_setup(stream);
  if (adaln_patched > 0)
    log("lora_fold", std::format("folded {} AdaLN projections", adaln_patched));
}

void attach_branches(Model& model, const lora::Stack& stack, cudaStream_t stream) {
  Weights& w = model.weights;
  w.branch_factors.clear();
  for (Block& blk : w.blocks) blk.branch = {};
  for (RefinerBlock& blk : w.refiner) blk.branch = {};
  w.condition_branch = {};
  model.branch_heap.reset();

  const std::vector<lora::Linear> linears = model::linears();
  struct Slice {
    std::size_t begin = 0, count = 0;
  };
  std::vector<Slice> slices(linears.size());

  std::size_t total_bytes = 0;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::branch, linears[i].key);
    if (bytes == 0) continue;
    void* mem = model.branch_heap.alloc(bytes, 256);
    std::vector<lora::Factors> factors = lora::read_factors(stack, lora::Apply::branch, linears[i].key, mem, stream);
    slices[i] = {w.branch_factors.size(), factors.size()};
    w.branch_factors.insert(w.branch_factors.end(), factors.begin(), factors.end());
    total_bytes += bytes;
  }

  std::size_t idx = 0;
  auto span_at = [&](std::size_t k) -> std::span<const lora::Factors> {
    if (slices[k].count == 0) return {};
    return {w.branch_factors.data() + slices[k].begin, slices[k].count};
  };
  for (int i = 0; i < block_count; ++i)
    for (int j = 0; j < 4; ++j) w.blocks[i].branch[j] = span_at(idx++);
  for (int i = 0; i < refiner_block_count; ++i)
    for (int j = 0; j < 4; ++j) w.refiner[i].branch[j] = span_at(idx++);
  w.condition_branch = span_at(idx++);

  gpu::sync_setup(stream);
  if (!w.branch_factors.empty()) {
    log("lora_branch", std::format("attached {} factor pairs ({:.1f} MiB VRAM)", w.branch_factors.size(),
                                   double(total_bytes) / (1024.0 * 1024.0)));
  }
}

}
