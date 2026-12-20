#include "models/lms_upscaler/lms_upscaler.h"

#include "core/arena.h"
#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/perf.h"
#include "core/safetensors.h"
#include "kernels/linear/blas.h"
#include "models/lms_upscaler/architecture.h"
#include "models/lms_upscaler/math.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace h3::lms_upscaler {
namespace {

constexpr int k_threads = 256, k_tile = 1024, k_stats_span = 4096;
constexpr std::size_t k_gemm_workspace = 4 << 20;

template <class T>
constexpr cudaDataType data_type = std::is_same_v<T, __half> ? CUDA_R_16F :
                                   std::is_same_v<T, __nv_bfloat16> ? CUDA_R_16BF : CUDA_R_32F;

Precision precision_of(Dtype dtype) {
  switch (dtype) {
    case Dtype::f16: return Precision::fp16;
    case Dtype::bf16: return Precision::bf16;
    case Dtype::f32: return Precision::fp32;
    default: return Precision::auto_;
  }
}

const char* label(Precision precision) {
  switch (precision) {
    case Precision::fp16: return "fp16";
    case Precision::bf16: return "bf16";
    case Precision::fp32: return "fp32";
    default: throw std::runtime_error("lms_upscaler: invalid model precision");
  }
}

int grid(std::size_t n) { return int((n + k_threads - 1) / k_threads); }

int checked_spatial(Shape s, int max_channels) {
  constexpr int limit = std::numeric_limits<int>::max() - k_threads;
  if (s.t <= 0 || s.h <= 0 || s.w <= 0 || s.t > limit / s.h / s.w / max_channels)
    throw std::runtime_error("lms_upscaler: unsupported activation geometry");
  return int(s.spatial());
}

Shape output_shape(Shape input, Target target) {
  if (input.c != k_channels || target.width < 16 || target.height < 16 ||
      target.width % 16 != 0 || target.height % 16 != 0 || !(target.scale > 0.f) || !std::isfinite(target.scale))
    throw std::runtime_error("lms_upscaler: invalid H3 relay geometry");
  return {input.c, input.t, target.height / 16, target.width / 16};
}

template <class T>
__global__ void unfold(const float* __restrict__ x, Shape s, int kernel, int spatial, int first, int count,
                       int stride, int elems, T* __restrict__ col) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= elems) return;
  const int lane = idx % stride, filter = idx / stride;
  const int k3 = kernel * kernel * kernel, k2 = kernel * kernel;
  float value = 0.f;
  if (lane < count) {
    const int i = tap(point(first + lane, s), s, filter % k3 / k2, filter % k2 / kernel, filter % kernel,
                      kernel / 2, kernel / 2, kernel / 2);
    if (i >= 0) value = x[(filter / k3) * spatial + i];
  }
  col[idx] = T(value);
}

template <class T>
__global__ void store_tile(const float* __restrict__ tile, const T* __restrict__ bias, int spatial, int first,
                           int stride, int count, int elems, float* __restrict__ y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elems) return;
  const int c = i / count, lane = i % count;
  y[c * spatial + first + lane] = tile[c * stride + lane] + float(bias[c]);
}

template <class T>
__global__ void depthwise(const float* __restrict__ x, Shape s, const T* __restrict__ weights,
                          const T* __restrict__ bias, int kernel, int spatial, int elems, float* __restrict__ y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= elems) return;
  const int c = i / spatial;
  const Point p = point(i % spatial, s);
  float sum = 0.f;
  for (int k = 0; k < kernel; ++k) {
    const int src = tap(p, s, k, 0, 0, kernel / 2, 0, 0);
    if (src >= 0) sum = fmaf(x[c * spatial + src], float(weights[c * kernel + k]), sum);
  }
  y[i] = sum + float(bias[c]);
}

__device__ Moments reduce(Moments m, Moments* shared) {
  shared[threadIdx.x] = m;
  __syncthreads();
  for (int stride = k_threads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) shared[threadIdx.x].merge(shared[threadIdx.x + stride]);
    __syncthreads();
  }
  return shared[0];
}

__global__ void part_stats(const float* __restrict__ x, int group_elems, int parts, Moments* __restrict__ out) {
  __shared__ Moments shared[k_threads];
  const int group = blockIdx.x / parts, first = (blockIdx.x % parts) * k_stats_span;
  const float* vx = x + group * group_elems;
  const int end = min(first + k_stats_span, group_elems);
  Moments m{};
  for (int i = first + threadIdx.x; i < end; i += blockDim.x) m.add(vx[i]);
  const auto total = reduce(m, shared);
  if (threadIdx.x == 0) out[blockIdx.x] = total;
}

__global__ void group_stats(const Moments* __restrict__ input, int parts, float2* __restrict__ out) {
  __shared__ Moments shared[k_threads];
  Moments m{};
  for (int i = threadIdx.x; i < parts; i += blockDim.x) m.merge(input[blockIdx.x * parts + i]);
  const auto total = reduce(m, shared);
  if (threadIdx.x == 0) out[blockIdx.x] = make_float2(total.mean, rsqrtf(total.variance() + k_norm_eps));
}

template <class T>
__global__ void normalize_activate(const float* x, const T* __restrict__ gamma, const T* __restrict__ beta,
                                   const float2* __restrict__ stats, const float* __restrict__ film,
                                   int spatial, int channels, float* y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= spatial * channels) return;
  const int c = i / spatial;
  const float2 stat = stats[c / (channels / k_groups)];
  float z = ((x[i] - stat.x) * stat.y) * float(gamma[c]) + float(beta[c]);
  if (film) z = z * (1.f + film[c]) + film[channels + c];
  y[i] = silu(z);
}

template <class T>
__global__ void embed(const float* __restrict__ x, int cols, const T* __restrict__ w,
                      const T* __restrict__ b, int rows, bool input_silu, float* __restrict__ y) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float sum = 0.f;
  for (int c = 0; c < cols; ++c) {
    const float in = input_silu ? silu(x[c]) : x[c];
    sum = fmaf(in, float(w[row * cols + c]), sum);
  }
  y[row] = sum + float(b[row]);
}

__global__ void residual(float* __restrict__ x, const float* __restrict__ skip, int elems) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < elems) x[i] += skip[i];
}

__global__ void resize_volume(const float* __restrict__ x, Shape src, Shape dst, int in_spatial, int out_spatial,
                              float* __restrict__ y) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dst.c * out_spatial) return;
  const Point p = point(i % out_spatial, dst);
  y[i] = interpolate(x + (i / out_spatial) * in_spatial, src, sample(p.t, src.t, dst.t),
                     sample(p.h, src.h, dst.h), sample(p.w, src.w, dst.w));
}

template <class T>
struct Scratch {
  float *x, *a, *b, *tile, *scale, *emb_a, *emb_b, *film;
  T* col;
  Moments* partial;
  float2* stats;
  std::byte* gemm;
};

template <class T>
Scratch<T> carve(Bump& b, const Architecture& arch, int spatial) {
  const std::size_t volume = std::size_t(arch.max_channels) * spatial;
  const int stride = std::min(k_tile, (spatial + 15) / 16 * 16);
  const auto stats_parts = (volume / k_groups + k_stats_span - 1) / k_stats_span;
  return {b.alloc<float>(volume), b.alloc<float>(volume), b.alloc<float>(volume),
          b.alloc<float>(std::size_t(arch.max_channels) * stride), b.alloc<float>(1),
          b.alloc<float>(64), b.alloc<float>(64), b.alloc<float>(2 * arch.max_channels),
          b.alloc<T>(std::size_t(arch.max_conv_cols) * stride),
          b.alloc<Moments>(stats_parts * k_groups), b.alloc<float2>(k_groups),
          b.alloc(k_gemm_workspace)};
}

template <class T>
struct Forward {
  Scratch<T> s;
  std::span<const T* const> weights;
  cudaStream_t stream;

  void conv(const float* x, Shape shape, Layer layer, int kernel, int out_channels, float* y) const {
    const int spatial = int(shape.spatial());
    const int cols = shape.c * kernel * kernel * kernel;
    const int stride = std::min(k_tile, (spatial + 15) / 16 * 16);
    for (int first = 0; first < spatial;) {
      const int count = std::min(spatial - first, stride);
      unfold<<<grid(std::size_t(cols) * stride), k_threads, 0, stream>>>(
          x, shape, kernel, spatial, first, count, stride, cols * stride, s.col);
      CUDA_CHECK(cudaGetLastError());
      linear::DenseGemm gemm{};
      gemm.w = s.col;
      gemm.x = weights[layer.weight];
      gemm.y = s.tile;
      gemm.m = out_channels;
      gemm.n = stride;
      gemm.k = cols;
      gemm.ab_type = data_type<T>;
      gemm.cd_type = CUDA_R_32F;
      gemm.workspace = s.gemm;
      gemm.workspace_bytes = k_gemm_workspace;
      gemm.trans_w = false;
      linear::dense_gemm(gemm, stream);
      const int elems = out_channels * count;
      store_tile<<<grid(elems), k_threads, 0, stream>>>(s.tile, weights[layer.bias], spatial, first, stride, count, elems, y);
      CUDA_CHECK(cudaGetLastError());
      first += count;
    }
  }

  void norm(const float* x, Shape shape, Layer layer, const float* film, float* y) const {
    const int spatial = int(shape.spatial()), group_elems = shape.c / k_groups * spatial;
    const int parts = int((std::size_t(group_elems) + k_stats_span - 1) / k_stats_span);
    part_stats<<<k_groups * parts, k_threads, 0, stream>>>(x, group_elems, parts, s.partial);
    CUDA_CHECK(cudaGetLastError());
    group_stats<<<k_groups, k_threads, 0, stream>>>(s.partial, parts, s.stats);
    CUDA_CHECK(cudaGetLastError());
    normalize_activate<<<grid(shape.elems()), k_threads, 0, stream>>>(
        x, weights[layer.weight], weights[layer.bias], s.stats, film, spatial, shape.c, y);
    CUDA_CHECK(cudaGetLastError());
  }

  void linear(const float* x, int cols, Layer layer, int rows, bool input_silu, float* y) const {
    embed<<<grid(rows), k_threads, 0, stream>>>(x, cols, weights[layer.weight], weights[layer.bias], rows, input_silu, y);
    CUDA_CHECK(cudaGetLastError());
  }

  void blocks(const std::vector<Block>& blocks, Shape& shape) {
    for (const auto& b : blocks) {
      norm(s.x, shape, b.norm_in, nullptr, s.a);
      if (b.tk == 0) {
        conv(s.a, shape, b.conv_in, 3, b.out, s.b);
        const Shape out{b.out, shape.t, shape.h, shape.w};
        linear(s.emb_b, 64, b.film, 2 * b.out, true, s.film);
        norm(s.b, out, b.norm_out, s.film, s.b);
        conv(s.b, out, b.conv_out, 3, b.out, s.a);
        if (b.skip.weight >= 0) conv(s.x, shape, b.skip, 1, b.out, s.b);
      } else {
        depthwise<<<grid(shape.elems()), k_threads, 0, stream>>>(
            s.a, shape, weights[b.conv_in.weight], weights[b.conv_in.bias], b.tk, int(shape.spatial()),
            int(shape.elems()), s.b);
        CUDA_CHECK(cudaGetLastError());
        conv(s.b, shape, b.conv_out, 1, b.out, s.a);
      }
      shape.c = b.out;
      residual<<<grid(shape.elems()), k_threads, 0, stream>>>(s.a, b.skip.weight >= 0 ? s.b : s.x, int(shape.elems()));
      CUDA_CHECK(cudaGetLastError());
      std::swap(s.x, s.a);
    }
  }

  const float* run(const Architecture& arch, Shape src, Shape dst) {
    conv(s.x, src, arch.conv_in, 3, arch.channels, s.a);
    std::swap(s.x, s.a);
    src.c = arch.channels;
    blocks(arch.in, src);
    dst.c = arch.mid_channels;
    resize_volume<<<grid(dst.elems()), k_threads, 0, stream>>>(
        s.x, src, dst, int(src.spatial()), int(dst.spatial()), s.a);
    CUDA_CHECK(cudaGetLastError());
    std::swap(s.x, s.a);
    blocks(arch.out, dst);
    norm(s.x, dst, arch.norm_out, nullptr, s.a);
    conv(s.a, dst, arch.conv_out, 3, k_channels, s.b);
    return s.b;
  }
};

}

struct Model::Impl {
  Safetensors file;
  Architecture arch;
  Precision precision;
  std::vector<std::size_t> counts;

  Impl(const std::filesystem::path& path, Precision requested) : file(path) {
    const bool prefixed = std::ranges::any_of(file.names(), [](const auto& name) { return name.starts_with("upscaler."); });
    std::vector<Tensor> meta;
    for (const auto& name : file.names()) {
      if (prefixed && !name.starts_with("upscaler.")) continue;
      const auto& tensor = file.at(name);
      const auto dtype = precision_of(tensor.dtype);
      meta.push_back({name, tensor.shape, dtype});
      counts.push_back(dtype == Precision::fp32 ? tensor.bytes / sizeof(float) : tensor.bytes / sizeof(__half));
    }
    arch = detect(meta);
    if (arch.max_conv_cols > (std::numeric_limits<int>::max() - k_threads) / k_tile)
      throw std::runtime_error("lms_upscaler: unsupported convolution width");
    precision = requested == Precision::auto_ ? meta[arch.conv_in.weight].dtype : requested;
    names.reserve(meta.size());
    for (auto& tensor : meta) names.push_back(std::move(tensor.key));
  }

  std::vector<std::string> names;

  template <class T>
  std::size_t measure(int spatial) const {
    Bump b = Bump::measure();
    for (const auto n : counts) {
      if (n > (std::numeric_limits<std::size_t>::max() - b.offset - 256) / sizeof(T))
        throw std::runtime_error("lms_upscaler: weight allocation overflow");
      b.alloc<T>(n);
    }
    carve<T>(b, arch, spatial);
    return b.bytes();
  }

  template <class T>
  std::vector<const T*> upload(Bump& b, cudaStream_t stream) const {
    std::vector<const T*> weights;
    weights.reserve(counts.size());
    std::vector<T> converted;
    for (std::size_t i = 0; i < counts.size(); ++i) {
      const auto& view = file.at(names[i]);
      T* dest = b.alloc<T>(counts[i]);
      const bool convert = precision_of(view.dtype) != precision;
      const void* src = view.data;
      if (convert) {
        converted.resize(counts[i]);
        read_into(file, names[i], converted.data(), counts[i]);
        src = converted.data();
      }
      CUDA_CHECK(cudaMemcpyAsync(dest, src, counts[i] * sizeof(T), cudaMemcpyHostToDevice, stream));
      if (convert) gpu::sync_setup(stream);
      weights.push_back(dest);
    }
    gpu::sync_setup(stream);
    return weights;
  }

  template <class T>
  std::vector<float> run(std::span<const float> latent, Shape src, Shape dst, Target target,
                         std::span<const Segment> plan, Domain domain, cudaStream_t stream) const {
    const int spatial = max_spatial(src, dst, plan);
    const auto bytes = measure<T>(spatial);
    Arena arena;
    arena.resize(bytes);
    Bump b = Bump::over(arena.at(0), arena.capacity());
    const auto weights = upload<T>(b, stream);
    Forward<T> forward{carve<T>(b, arch, spatial), weights, stream};
    const float scale_delta = float(target.scale - 1.0);
    CUDA_CHECK(cudaMemcpyAsync(forward.s.scale, &scale_delta, sizeof(float), cudaMemcpyHostToDevice, stream));
    forward.linear(forward.s.scale, 1, arch.embed_in, 64, false, forward.s.emb_a);
    forward.linear(forward.s.emb_a, 64, arch.embed_out, 64, true, forward.s.emb_b);

    perf::Range range("lms_upscale");
    log("lms_upscaler", std::format("latent={}x{}x{}->{}x{}x{} scale={:.4f} format={} segments={} overlap={} vram_mib={:.1f}",
                                  src.t, src.h, src.w, dst.t, dst.h, dst.w, target.scale, label(precision), plan.size(),
                                  plan.front().overlap, double(bytes) / (1024 * 1024)));
    std::vector<float> output(dst.elems(), 0.f), frame_weights(dst.t, 0.f);
    std::vector<float> seg_input, seg_output;
    for (const Segment& seg : plan) {
      const Shape a{src.c, seg.frames(), src.h, src.w}, z{dst.c, seg.frames(), dst.h, dst.w};
      seg.extract(latent, src, domain, seg_input);
      seg_output.resize(z.elems());
      CUDA_CHECK(cudaMemcpyAsync(forward.s.x, seg_input.data(), a.elems() * sizeof(float), cudaMemcpyHostToDevice, stream));
      const float* dev = forward.run(arch, a, z);
      CUDA_CHECK(cudaMemcpyAsync(seg_output.data(), dev, z.elems() * sizeof(float), cudaMemcpyDeviceToHost, stream));
      gpu::sync_download(stream);
      seg.accumulate(seg_output, dst, frame_weights, output);
    }
    finish(frame_weights, dst, domain, output);
    return output;
  }

  int max_spatial(Shape input, Shape dst, std::span<const Segment> plan) const {
    int frames = 0;
    for (const auto& seg : plan) frames = std::max(frames, seg.frames());
    input.t = dst.t = frames;
    return std::max(checked_spatial(input, arch.max_channels), checked_spatial(dst, arch.max_channels));
  }

};

Model::Model(const std::filesystem::path& path, Precision precision) : impl_(std::make_unique<Impl>(path, precision)) {}
Model::~Model() = default;

std::size_t Model::vram_bytes(Shape input, Target target, bool chunking) const {
  const Shape dst = output_shape(input, target);
  checked_spatial(input, k_channels);
  checked_spatial(dst, k_channels);
  if (dst.h == input.h && dst.w == input.w) return 0;
  const auto plan = segments(input.t, impl_->arch.overlap, chunking);
  const int spatial = impl_->max_spatial(input, dst, plan);
  return impl_->precision == Precision::fp32 ? impl_->measure<float>(spatial) : impl_->measure<__half>(spatial);
}

std::vector<float> Model::upscale(std::span<const float> latent, Shape input, Target target, bool chunking,
                                 cudaStream_t stream, Domain domain) const {
  const Shape dst = output_shape(input, target);
  checked_spatial(input, k_channels);
  checked_spatial(dst, k_channels);
  if (latent.size() != input.elems()) throw std::runtime_error("lms_upscaler: source latent size mismatch");
  if (dst.h == input.h && dst.w == input.w) return {latent.begin(), latent.end()};
  const auto plan = segments(input.t, impl_->arch.overlap, chunking);
  switch (impl_->precision) {
    case Precision::fp16: return impl_->run<__half>(latent, input, dst, target, plan, domain, stream);
    case Precision::bf16: return impl_->run<__nv_bfloat16>(latent, input, dst, target, plan, domain, stream);
    case Precision::fp32: return impl_->run<float>(latent, input, dst, target, plan, domain, stream);
    default: throw std::runtime_error("lms_upscaler: invalid model precision");
  }
}

}
