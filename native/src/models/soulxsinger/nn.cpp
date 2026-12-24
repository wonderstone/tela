#include "models/soulxsinger/nn.h"

#include "core/bump.h"
#include "core/check.h"
#include "kernels/linear/blas.h"
#include "models/qwen35/ops.h"
#include "models/soulxsinger/ops.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace h3::soulxsinger::nn {

namespace {

namespace fs = std::filesystem;

std::string shape_text(const Shape& shape) {
  std::string text = "[";
  for (std::size_t i = 0; i < shape.size(); ++i) text += (i ? "," : "") + std::to_string(shape[i]);
  return text + "]";
}

std::size_t elems(const Shape& shape) {
  std::size_t n = 1;
  for (const std::int64_t d : shape) n *= std::size_t(d);
  return n;
}

std::uint32_t alignment_of(const void* p) {
  const auto bits = reinterpret_cast<std::uintptr_t>(p);
  const std::uintptr_t low = bits & (~bits + 1);
  return std::uint32_t(std::min<std::uintptr_t>(low ? low : 256, 256));
}

std::uint32_t stride_alignment(std::int64_t ld, std::int64_t elem_bytes = 4) {
  return alignment_of(reinterpret_cast<const void*>(ld * elem_bytes));
}

constexpr std::size_t k_narrow_chunk = 8u << 20;  // host BF16 staging elements per upload copy

// Round to nearest even, NaN kept quiet.
std::uint16_t bf16_bits(float f) {
  std::uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  if ((u & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return std::uint16_t(u >> 16);
}

void run(const Gemm& g, const float* x, int ldx, const float* w, int ldw, bool trans_w, int m, int n, int k, float* y,
         int ldy, float beta, float alpha) {
  // Rows start at ld-strided offsets too, so the leading dimensions bound the alignment.
  const std::uint32_t align = std::min({alignment_of(x), alignment_of(w), alignment_of(y), stride_alignment(ldx),
                                        stride_alignment(ldw), stride_alignment(ldy)});
  h3::linear::DenseGemm d;
  d.w = w;
  d.x = x;
  d.y = y;
  d.m = m;
  d.n = n;
  d.k = k;
  d.ldx = ldx;
  d.ldy = ldy;
  d.alpha = alpha;
  d.beta = beta;
  d.min_align = align;
  d.workspace = g.workspace;
  d.workspace_bytes = g.workspace_bytes;
  d.ldw = ldw;
  d.trans_w = trans_w;
  d.trans_x = false;
  h3::linear::dense_gemm(d, g.stream);
}

}  // namespace

void fail(const std::string& scope, const std::string& what) { throw std::runtime_error("soulxsinger " + scope + ": " + what); }

const TensorView& tensor(const Safetensors& sf, const std::string& scope, const std::string& name, const Shape& shape) {
  if (!sf.has(name)) fail(scope, "missing tensor " + name);
  const TensorView& view = sf.at(name);
  if (view.shape != shape) fail(scope, name + " has shape " + shape_text(view.shape) + ", expected " + shape_text(shape));
  if (view.dtype != Dtype::f32) fail(scope, name + " must be F32 (tools/convert_soulxsinger_weights.py convert)");
  if (view.bytes != elems(shape) * sizeof(float)) fail(scope, name + " byte size disagrees with its shape");
  return view;
}

Files component(const fs::path& path, const std::string& scope) {
  const bool is_dir = fs::is_directory(path);
  Files f{is_dir ? path / "weights.safetensors" : path, (is_dir ? path : path.parent_path()) / "config.json"};
  if (!fs::exists(f.weights)) fail(scope, "missing " + f.weights.string());
  if (!fs::exists(f.config)) fail(scope, "missing " + f.config.string());
  return f;
}

int Staging::block(std::size_t floats, const float** target) {
  if (floats == 0 || !target) fail(scope_, "empty weight block");
  blocks_.push_back({floats, target, nullptr, false});
  return int(blocks_.size()) - 1;
}

int Staging::block(std::size_t elems, Weight* target, bool bf16) {
  if (elems == 0 || !target) fail(scope_, "empty weight block");
  blocks_.push_back({elems, nullptr, target, bf16});
  return int(blocks_.size()) - 1;
}

void Staging::check(int block, std::size_t offset, std::size_t floats) const {
  if (block < 0 || block >= int(blocks_.size())) fail(scope_, "fill of an unknown block");
  if (offset + floats > blocks_[std::size_t(block)].floats) fail(scope_, "fill past the end of its block");
}

void Staging::fill(int block, std::size_t offset, const TensorView& view) {
  check(block, offset, view.bytes / sizeof(float));
  pieces_.push_back({block, offset, &view, {}});
}

void Staging::fill(int block, std::size_t offset, std::vector<float> host) {
  check(block, offset, host.size());
  pieces_.push_back({block, offset, nullptr, std::move(host)});
}

void Staging::whole(const TensorView& view, const float** target) { fill(block(view.bytes / sizeof(float), target), 0, view); }

void Staging::whole(const TensorView& view, Weight* target, bool bf16) {
  fill(block(view.bytes / sizeof(float), target, bf16), 0, view);
}

void Staging::upload(Arena& params, std::size_t workspace_bytes, void** workspace, cudaStream_t stream) {
  Bump m = Bump::measure();
  for (const Block& b : blocks_) {
    if (b.bf16) m.alloc<std::uint16_t>(b.floats);
    else m.alloc<float>(b.floats);
  }
  m.alloc<std::byte>(workspace_bytes);
  params.resize(m.bytes());
  Bump bump = Bump::over(params.at(0), params.capacity());
  std::vector<void*> base;
  base.reserve(blocks_.size());
  for (const Block& b : blocks_) {
    void* dst = b.bf16 ? static_cast<void*>(bump.alloc<std::uint16_t>(b.floats))
                       : static_cast<void*>(bump.alloc<float>(b.floats));
    if (b.target) *b.target = static_cast<const float*>(dst);
    if (b.weight) *b.weight = Weight{dst, b.bf16};
    base.push_back(dst);
  }
  *workspace = bump.alloc<std::byte>(workspace_bytes);
  std::vector<std::uint16_t> narrow;
  for (const Piece& p : pieces_) {
    const Block& b = blocks_[std::size_t(p.block)];
    const float* src = p.view ? reinterpret_cast<const float*>(p.view->data) : p.host.data();
    const std::size_t count = p.view ? p.view->bytes / sizeof(float) : p.host.size();
    if (!b.bf16) {
      float* dst = static_cast<float*>(base[std::size_t(p.block)]) + p.offset;
      CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(float), cudaMemcpyHostToDevice, stream));
      continue;
    }
    std::uint16_t* dst = static_cast<std::uint16_t*>(base[std::size_t(p.block)]) + p.offset;
    for (std::size_t at = 0; at < count; at += k_narrow_chunk) {
      const std::size_t n = std::min(k_narrow_chunk, count - at);
      gpu::sync_setup(stream);  // the previous chunk's copy still reads `narrow`
      narrow.resize(n);
      for (std::size_t i = 0; i < n; ++i) narrow[i] = bf16_bits(src[at + i]);
      CUDA_CHECK(cudaMemcpyAsync(dst + at, narrow.data(), n * sizeof(std::uint16_t), cudaMemcpyHostToDevice, stream));
    }
  }
  gpu::sync_setup(stream);  // the host vectors and the mapping must outlive the copies
  pieces_.clear();
}

void Gemm::linear(const float* x, int ldx, const float* w, int ldw, int m, int n, int k, float* y, int ldy, float beta,
                  float alpha) const {
  run(*this, x, ldx, w, ldw, true, m, n, k, y, ldy, beta, alpha);
}

void Gemm::plain(const float* x, int ldx, const float* w, int ldw, int m, int n, int k, float* y, int ldy, float beta,
                 float alpha) const {
  run(*this, x, ldx, w, ldw, false, m, n, k, y, ldy, beta, alpha);
}

void Gemm::linear(const float* x, int ldx, const Weight& w, int ldw, int m, int n, int k, float* y, int ldy, float beta,
                  float alpha) const {
  if (!w.data) fail("gemm", "null weight");
  if (!w.bf16) {
    run(*this, x, ldx, static_cast<const float*>(w.data), ldw, true, m, n, k, y, ldy, beta, alpha);
    return;
  }
  const std::size_t need = std::size_t(m) * std::size_t(k);
  if (!narrow || need > narrow_elems)
    fail("gemm", "BF16 activation scratch holds " + std::to_string(narrow_elems) + " elements, need " +
                     std::to_string(need));
  ops::narrow(x, ldx, m, k, narrow, stream);
  const std::uint32_t align = std::min({alignment_of(w.data), alignment_of(narrow), alignment_of(y),
                                        stride_alignment(ldw, 2), stride_alignment(k, 2), stride_alignment(ldy)});
  h3::linear::DenseGemm d;
  d.w = w.data;
  d.x = narrow;
  d.y = y;
  d.m = m;
  d.n = n;
  d.k = k;
  d.ab_type = CUDA_R_16BF;
  d.cd_type = CUDA_R_32F;
  d.compute = CUBLAS_COMPUTE_32F;
  d.ldx = k;
  d.ldy = ldy;
  d.alpha = alpha;
  d.beta = beta;
  d.min_align = align;
  d.workspace = workspace;
  d.workspace_bytes = workspace_bytes;
  d.ldw = ldw;
  d.trans_w = true;
  d.trans_x = false;
  h3::linear::dense_gemm(d, stream);
}

int score_ld(int rows) { return (rows + 31) / 32 * 32; }

void attention(const Gemm& g, const float* q, const float* k, const float* v, int ld, int rows, int heads, int dim,
               float scale, float* scores, float* out, int ld_out) {
  const int lds = score_ld(rows);
  for (int h = 0; h < heads; ++h) {
    const std::size_t col = std::size_t(h) * dim;
    g.linear(q + col, ld, k + col, ld, rows, rows, dim, scores, lds, 0.0f, scale);
    qwen35::ops::softmax(scores, lds, rows, rows, false, 0, g.stream);
    g.plain(scores, lds, v + col, ld, rows, dim, rows, out + col, ld_out);
  }
}

std::vector<float> dft_basis(int n_fft) {
  const int bins = n_fft / 2 + 1;
  std::vector<float> basis(std::size_t(n_fft) * 2 * bins);
  const double tau = 2.0 * 3.14159265358979323846;
  for (int n = 0; n < n_fft; ++n) {
    const double w = 0.5 - 0.5 * std::cos(tau * n / n_fft);
    for (int k = 0; k < bins; ++k) {
      const double angle = tau * double((std::int64_t(n) * k) % n_fft) / n_fft;
      basis[std::size_t(n) * 2 * bins + k] = float(w * std::cos(angle));
      basis[std::size_t(n) * 2 * bins + bins + k] = float(-w * std::sin(angle));
    }
  }
  return basis;
}

}  // namespace h3::soulxsinger::nn
