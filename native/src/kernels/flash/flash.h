#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::flash {

enum class Mask : std::uint8_t {
  causal,
  full,
};

enum class Norm : std::uint8_t {
  none,
  rms,
  rms_weight,
};

struct Args {

  __nv_bfloat16* q = nullptr;
  __nv_bfloat16* k = nullptr;
  const __nv_bfloat16* v = nullptr;
  long long row_stride = 0, head_stride = 0;
  int rows = 0, q_heads = 0, kv_heads = 0, head_dim = 0;
  // Optional cross-attention KV shape (0 = same as rows/row_stride/head_stride).
  int kv_rows = 0;
  long long kv_row_stride = 0, kv_head_stride = 0;
  Norm norm = Norm::none;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
  float eps = 0;
  const float2* rope = nullptr;
  int rope_pairs = 0;
  Mask mask = Mask::causal;

  const std::int32_t* segments = nullptr;
  int segment_count = 1;
  int uniform_seg_len = 0;  // >0 enables O(1) uniform-segment indexing across `segment_count` segments.
  const __nv_bfloat16* prefix = nullptr;
  int prefix_rows = 0;
  __nv_bfloat16* kv_out = nullptr;

  __nv_bfloat16* out = nullptr;
};

void attend(const Args& args, cudaStream_t stream);

}
