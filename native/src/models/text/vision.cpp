#include "models/text/vision.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/math.h"
#include "kernels/flash/flash.h"
#include "kernels/linear/blas.h"
#include "models/text/config.h"
#include "models/text/layer.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace h3::text_encoder {

namespace vision_ops {
void patchify_span(const std::uint8_t* rgb0, int h0, int w0, const std::uint8_t* rgb1, int h1, int w1, int grid_h,
                   int grid_w, float* out, cudaStream_t stream);
void build_rope(const std::int32_t* segs, const int2* grids, int span_count, int patches, float2* rope, cudaStream_t stream);
void add_pos_embed(const float* patch_out, const __nv_bfloat16* pos_table, const std::int32_t* segs,
                   const int2* grids, int span_count, int patches, float* x, cudaStream_t stream);
void layer_norm(const float* x, const __nv_bfloat16* weight, const __nv_bfloat16* bias, int rows, int cols, float eps,
                float* out, cudaStream_t stream);
void gelu_tanh(float* x, std::size_t n, cudaStream_t stream);
void gelu_exact(float* x, std::size_t n, cudaStream_t stream);
void add_residual(float* x, const float* y, std::size_t n, cudaStream_t stream);
void widen_bf16(const __nv_bfloat16* src, float* dst, std::size_t n, cudaStream_t stream);
}

namespace {

constexpr std::size_t align = 256;
constexpr std::size_t cublas_workspace = 4 << 20;

std::size_t rgb_bytes(const Picture& p) { return std::size_t(p.h) * p.w * 3; }

bool same_picture(const Picture& a, const Picture& b) { return a.rgb == b.rgb && a.h == b.h && a.w == b.w; }

std::size_t max_rgb_stage(std::span<const Span> spans) {
  std::size_t peak = 0;
  for (const Span& s : spans) {
    const std::size_t bytes =
        round_up(rgb_bytes(s.first), align) + (same_picture(s.first, s.second) ? 0 : round_up(rgb_bytes(s.second), align));
    peak = std::max(peak, bytes);
  }
  return peak;
}

struct SpanChunk {
  std::size_t span_begin = 0, span_count = 0;
  int patch_begin = 0, patches = 0;
  int merged_begin = 0;
  std::size_t seg_offset = 0;
};

std::vector<SpanChunk> partition_spans(std::span<const Span> spans, int max_chunk_patches) {
  std::vector<SpanChunk> chunks;
  std::size_t seg_off = 0;
  int patch_off = 0;
  std::size_t i = 0;
  while (i < spans.size()) {
    SpanChunk c;
    c.span_begin = i;
    c.patch_begin = patch_off;
    c.merged_begin = patch_off / (merge * merge);
    c.seg_offset = seg_off;
    while (i < spans.size()) {
      const int p = spans[i].grid.h * spans[i].grid.w;
      if (c.span_count > 0 && max_chunk_patches > 0 && c.patches + p > max_chunk_patches) break;
      c.patches += p;
      ++c.span_count;
      ++i;
    }
    patch_off += c.patches;
    seg_off += c.span_count + 1;
    chunks.push_back(c);
  }
  return chunks;
}

struct Buffers {
  float *x = nullptr, *buf_a = nullptr, *buf_b = nullptr, *w_fp32 = nullptr, *b_fp32 = nullptr;
  __nv_bfloat16 *qkv_bf16 = nullptr, *attn_bf16 = nullptr;
  void* ws = nullptr;
  float2* rope = nullptr;
  std::int32_t* segs = nullptr;
  int2* grids = nullptr;
  std::uint8_t* rgb = nullptr;
  int patches = 0;
};

Buffers carve_scratch(std::span<const Span> spans, std::span<const SpanChunk> chunks, Bump& bump) {
  Buffers b;
  int total_patches = 0, work_patches = 0;
  for (const SpanChunk& c : chunks) {
    total_patches += c.patches;
    work_patches = std::max(work_patches, c.patches);
  }
  b.patches = work_patches;
  const int merged_rows = work_patches / (merge * merge);
  b.x = bump.alloc<float>(std::size_t(total_patches) * vision_hidden);

  b.buf_a = bump.alloc<float>(std::size_t(work_patches) * vision_ffn);

  b.buf_b = bump.alloc<float>(std::max(std::size_t(work_patches) * vision_hidden, std::size_t(merged_rows) * hidden));
  b.qkv_bf16 = bump.alloc<__nv_bfloat16>(std::size_t(work_patches) * 3 * vision_hidden);
  b.attn_bf16 = bump.alloc<__nv_bfloat16>(std::size_t(work_patches) * vision_hidden);
  b.w_fp32 = bump.alloc<float>(std::size_t(hidden) * merged_cols);
  b.b_fp32 = bump.alloc<float>(hidden);
  b.ws = bump.alloc<std::byte>(cublas_workspace);
  b.rope = bump.alloc<float2>(std::size_t(work_patches) * (vision_head_dim / 2));
  b.segs = bump.alloc<std::int32_t>(spans.size() + chunks.size());
  b.grids = bump.alloc<int2>(spans.size());
  b.rgb = bump.alloc<std::uint8_t>(max_rgb_stage(spans));
  return b;
}

void tf32_linear(const float* x, int m, const linear::Weight& weight, float* y, const Buffers& b, cudaStream_t stream) {
  if (m == 0) return;
  const int n = weight.rows, k = weight.cols;
  vision_ops::widen_bf16(static_cast<const __nv_bfloat16*>(weight.codes), b.w_fp32, std::size_t(n) * k, stream);
  if (weight.bias) vision_ops::widen_bf16(weight.bias, b.b_fp32, std::size_t(n), stream);
  linear::dense_gemm({.w = b.w_fp32,
                      .x = x,
                      .y = y,
                      .bias = weight.bias ? b.b_fp32 : nullptr,
                      .m = m,
                      .n = n,
                      .k = k,
                      .ab_type = CUDA_R_32F,
                      .cd_type = CUDA_R_32F,
                      .compute = CUBLAS_COMPUTE_32F_FAST_TF32,
                      .workspace = b.ws,
                      .workspace_bytes = cublas_workspace},
                     stream);
}

void run_block(const VisionBlock& blk, const Buffers& b, int span_count, cudaStream_t stream) {
  const int rows = b.patches;
  vision_ops::layer_norm(b.x, blk.norm1_w, blk.norm1_b, rows, vision_hidden, vision_eps, b.buf_b, stream);
  tf32_linear(b.buf_b, rows, blk.qkv, b.buf_a, b, stream);
  to_bf16(b.buf_a, b.qkv_bf16, std::size_t(rows) * 3 * vision_hidden, stream);

  flash::attend({.q = b.qkv_bf16,
                 .k = b.qkv_bf16 + vision_hidden,
                 .v = b.qkv_bf16 + 2 * vision_hidden,
                 .row_stride = 3 * vision_hidden,
                 .head_stride = vision_head_dim,
                 .rows = rows,
                 .q_heads = vision_heads,
                 .kv_heads = vision_heads,
                 .head_dim = vision_head_dim,
                 .norm = flash::Norm::none,
                 .rope = b.rope,
                 .rope_pairs = vision_head_dim / 2,
                 .mask = flash::Mask::full,
                 .segments = b.segs,
                 .segment_count = span_count,
                 .out = b.attn_bf16},
                stream);

  vision_ops::widen_bf16(b.attn_bf16, b.buf_b, std::size_t(rows) * vision_hidden, stream);
  tf32_linear(b.buf_b, rows, blk.proj, b.buf_a, b, stream);
  vision_ops::add_residual(b.x, b.buf_a, std::size_t(rows) * vision_hidden, stream);

  vision_ops::layer_norm(b.x, blk.norm2_w, blk.norm2_b, rows, vision_hidden, vision_eps, b.buf_b, stream);
  tf32_linear(b.buf_b, rows, blk.fc1, b.buf_a, b, stream);
  vision_ops::gelu_tanh(b.buf_a, std::size_t(rows) * vision_ffn, stream);
  tf32_linear(b.buf_a, rows, blk.fc2, b.buf_b, b, stream);
  vision_ops::add_residual(b.x, b.buf_b, std::size_t(rows) * vision_hidden, stream);
}

void run_merger(const Merger& m, const Buffers& b, int norm_width, __nv_bfloat16* out, int out_hidden, cudaStream_t stream) {
  const int merged_rows = b.patches / (merge * merge);
  const int norm_rows = (norm_width == merged_cols) ? merged_rows : b.patches;
  vision_ops::layer_norm(b.x, m.norm_w, m.norm_b, norm_rows, norm_width, vision_eps, b.buf_b, stream);
  tf32_linear(b.buf_b, merged_rows, m.fc1, b.buf_a, b, stream);
  vision_ops::gelu_exact(b.buf_a, std::size_t(merged_rows) * merged_cols, stream);
  tf32_linear(b.buf_a, merged_rows, m.fc2, b.buf_b, b, stream);
  to_bf16(b.buf_b, out, std::size_t(merged_rows) * out_hidden, stream);
}

Buffers chunk_view(const Buffers& base, const SpanChunk& c) {
  Buffers bc = base;
  bc.x = base.x + std::size_t(c.patch_begin) * vision_hidden;
  bc.segs = base.segs + c.seg_offset;
  bc.grids = base.grids + c.span_begin;
  bc.patches = c.patches;
  return bc;
}

template <class RunChunkFn>
void run_vision_piece(Ring& ring, int piece, std::span<const Span> spans, std::span<const SpanChunk> chunks,
                      const Buffers& b, bool single_chunk, bool need_patch, cudaStream_t stream, RunChunkFn&& fn) {
  ring.acquire(piece);
  for (const SpanChunk& c : chunks) {
    const Buffers bc = chunk_view(b, c);
    if (!single_chunk) {
      if (need_patch) patchify(spans.subspan(c.span_begin, c.span_count), bc.rgb, bc.buf_a, stream);
      vision_ops::build_rope(bc.segs, bc.grids, int(c.span_count), bc.patches, bc.rope, stream);
    }
    fn(c, bc);
  }
  ring.release(piece);
}

void run_vision_block(const Vision& v, const SpanChunk& c, const Buffers& bc, int block_begin, int block_end,
                      cudaStream_t stream) {
  for (int i = block_begin; i < block_end; ++i) run_block(v.blocks[i], bc, int(c.span_count), stream);
}

}

std::size_t vision_bytes_budgeted(std::span<const Span> spans, int max_chunk_patches) {
  if (spans.empty()) return 0;
  const std::vector<SpanChunk> chunks = partition_spans(spans, max_chunk_patches);
  Bump bump = Bump::measure();
  carve_scratch(spans, chunks, bump);
  return bump.bytes();
}

std::size_t vision_bytes(std::span<const Span> spans) { return vision_bytes_budgeted(spans, 0); }

void patchify(std::span<const Span> spans, void* rgb_scratch, float* out, cudaStream_t stream) {
  auto* stage = static_cast<std::uint8_t*>(rgb_scratch);
  int offset = 0;
  for (const Span& s : spans) {
    const std::size_t bytes0 = rgb_bytes(s.first);
    CUDA_CHECK(cudaMemcpyAsync(stage, s.first.rgb, bytes0, cudaMemcpyHostToDevice, stream));
    const std::uint8_t* rgb1 = stage;
    if (!same_picture(s.first, s.second)) {
      std::uint8_t* stage1 = stage + round_up(bytes0, align);
      CUDA_CHECK(cudaMemcpyAsync(stage1, s.second.rgb, rgb_bytes(s.second), cudaMemcpyHostToDevice, stream));
      rgb1 = stage1;
    }
    vision_ops::patchify_span(stage, s.first.h, s.first.w, rgb1, s.second.h, s.second.w, s.grid.h, s.grid.w,
                              out + std::size_t(offset) * patch_cols, stream);
    offset += s.grid.h * s.grid.w;
  }
}

void run_vision_pieces(Ring& ring, int v_pieces, std::span<const Span> spans, void* scratch, const VisionOut& out,
                       int max_chunk_patches, cudaStream_t stream, const Config& cfg = qwen3_vl_32b()) {
  if (v_pieces != vision_pieces && v_pieces != vision_pieces_w4)
    throw std::invalid_argument("run_vision_pieces: unsupported vision piece count " + std::to_string(v_pieces));
  if (spans.empty()) {
    for (int p = 0; p < v_pieces; ++p) {
      ring.acquire(p);
      ring.release(p);
    }
    return;
  }

  const std::vector<SpanChunk> chunks = partition_spans(spans, max_chunk_patches);
  Bump bump = Bump::over(scratch, vision_bytes_budgeted(spans, max_chunk_patches));
  const Buffers b = carve_scratch(spans, chunks, bump);

  std::vector<std::int32_t> all_segs;
  all_segs.reserve(spans.size() + chunks.size());
  std::vector<int2> all_grids(spans.size());
  for (const SpanChunk& c : chunks) {
    std::int32_t off = 0;
    all_segs.push_back(0);
    for (std::size_t j = 0; j < c.span_count; ++j) {
      const Span& s = spans[c.span_begin + j];
      off += s.grid.h * s.grid.w;
      all_segs.push_back(off);
      all_grids[c.span_begin + j] = make_int2(s.grid.h, s.grid.w);
    }
  }
  CUDA_CHECK(cudaMemcpyAsync(b.segs, all_segs.data(), all_segs.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(b.grids, all_grids.data(), all_grids.size() * sizeof(int2), cudaMemcpyHostToDevice, stream));

  const bool single_chunk = chunks.size() == 1;
  if (single_chunk) {
    patchify(spans, b.rgb, b.buf_a, stream);
    vision_ops::build_rope(b.segs, b.grids, int(spans.size()), b.patches, b.rope, stream);
  }

  std::vector<const std::byte*> slot_ptrs(v_pieces);
  for (int p = 0; p < v_pieces; ++p) slot_ptrs[p] = ring.slot(p);
  const Vision v = vision_at(slot_ptrs, cfg);

  auto stage = [&](int piece, bool need_patch, auto&& fn) {
    run_vision_piece(ring, piece, spans, chunks, b, single_chunk, need_patch, stream, fn);
  };
  auto embed_patches = [&](const SpanChunk& c, const Buffers& bc) {
    tf32_linear(bc.buf_a, bc.patches, v.patch, bc.buf_b, bc, stream);
    vision_ops::add_pos_embed(bc.buf_b, v.pos, bc.segs, bc.grids, int(c.span_count), bc.patches, bc.x, stream);
  };
  auto emit_ds = [&](int tap, const SpanChunk& c, const Buffers& bc) {
    run_merger(v.deepstack[tap], bc, merged_cols, out.deepstack[tap] + std::size_t(c.merged_begin) * cfg.hidden, cfg.hidden, stream);
  };

  if (v_pieces == vision_pieces) {
    stage(0, true, [&](const SpanChunk& c, const Buffers& bc) {
      embed_patches(c, bc);
      run_vision_block(v, c, bc, 0, deepstack_blocks[0] + 1, stream);
      emit_ds(0, c, bc);
    });
    stage(1, false, [&](const SpanChunk& c, const Buffers& bc) {
      run_vision_block(v, c, bc, deepstack_blocks[0] + 1, deepstack_blocks[1] + 1, stream);
      emit_ds(1, c, bc);
    });
    stage(2, false, [&](const SpanChunk& c, const Buffers& bc) {
      run_vision_block(v, c, bc, deepstack_blocks[1] + 1, deepstack_blocks[2] + 1, stream);
      emit_ds(2, c, bc);
      run_vision_block(v, c, bc, deepstack_blocks[2] + 1, vision_blocks, stream);
      run_merger(v.merger, bc, vision_hidden, out.merged + std::size_t(c.merged_begin) * cfg.hidden, cfg.hidden, stream);
    });
  } else {
    stage(0, true, [&](const SpanChunk& c, const Buffers& bc) {
      embed_patches(c, bc);
      run_vision_block(v, c, bc, 0, 8, stream);
    });
    stage(1, false, [&](const SpanChunk& c, const Buffers& bc) {
      run_vision_block(v, c, bc, 8, 9, stream);
      emit_ds(0, c, bc);
      run_vision_block(v, c, bc, 9, 13, stream);
    });
    stage(2, false, [&](const SpanChunk& c, const Buffers& bc) {
      run_vision_block(v, c, bc, 13, 17, stream);
      emit_ds(1, c, bc);
      run_vision_block(v, c, bc, 17, 18, stream);
    });
    stage(3, false, [&](const SpanChunk& c, const Buffers& bc) { run_vision_block(v, c, bc, 18, 25, stream); });
    stage(4, false, [&](const SpanChunk& c, const Buffers& bc) {
      emit_ds(2, c, bc);
      run_vision_block(v, c, bc, 25, vision_blocks, stream);
      run_merger(v.merger, bc, vision_hidden, out.merged + std::size_t(c.merged_begin) * cfg.hidden, cfg.hidden, stream);
    });
  }
}

void run_vision(Ring& ring, std::span<const Span> spans, void* scratch, const VisionOut& out, cudaStream_t stream,
                const Config& cfg) {
  run_vision_pieces(ring, vision_pieces, spans, scratch, out, 0, stream, cfg);
}

}
