#pragma once

#include "models/text/weights.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::text_encoder {

inline constexpr int mlp_chunk = 4096;

struct Rows {
  int rows = 0;
  int prefix_rows = 0;
  int cached_rows = 0;
  const std::int32_t* segments = nullptr;
  int clips = 0;
  const float2* rope = nullptr;
  Config config = qwen3_vl_32b();
};

struct AttnCapture {
  int prompt_begin = 0;
  int clip_rows = 0;
  float* l24 = nullptr;
  float* l40 = nullptr;
};

struct Scratch {

  float* h;
  __nv_bfloat16 *normed, *qkv, *attn, *out, *gate_up;
  void* coded;
  __nv_bfloat16* prefix_kv;
  std::int8_t* w_unpack = nullptr;
  const AttnCapture* capture = nullptr;
};

enum class Scatter : std::uint8_t { copy, add };
void scatter(Scatter op, float* h, const __nv_bfloat16* features, const std::int32_t* rows, int count,
             cudaStream_t stream, int hidden_dim = hidden);
void rms_norm_bf16(const float* h, const __nv_bfloat16* weight, int rows, float eps, __nv_bfloat16* out,
                   cudaStream_t stream, int hidden_dim = hidden);
void add_residual(float* h, const __nv_bfloat16* delta, std::size_t count, cudaStream_t stream);
void to_bf16(const float* h, __nv_bfloat16* out, std::size_t count, cudaStream_t stream);
void unpack_w4_to_i8(const std::uint8_t* codes, const std::uint16_t* params, int rows, int cols, std::int8_t* out,
                     cudaStream_t stream);
void reduce_prompt_attn(const __nv_bfloat16* clip_qkv, const __nv_bfloat16* prefix_k, int cached_rows, int clip_rows,
                        int prompt_begin, float* out_attn, cudaStream_t stream, const Config& cfg = qwen3_vl_32b());
void run_layer(int index, const Layer& w, const Rows& rows, const Scratch& s, cudaStream_t stream);
void run_layer_w4(int index, const LayerW4& w, const Rows& rows, const Scratch& s, cudaStream_t stream);

}
