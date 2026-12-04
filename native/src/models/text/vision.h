#pragma once

#include "core/ring.h"
#include "models/text/encoder.h"
#include "models/text/tokens.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <span>

namespace h3::text_encoder {

struct Span {
  Picture first, second;
  Grid grid;
};

struct VisionOut {
  __nv_bfloat16* merged = nullptr;
  __nv_bfloat16* deepstack[3] = {};
};

std::size_t vision_bytes(std::span<const Span> spans);
void patchify(std::span<const Span> spans, void* rgb_scratch, float* out, cudaStream_t stream);

void run_vision(Ring& ring, std::span<const Span> spans, void* scratch, const VisionOut& out, cudaStream_t stream,
                const Config& cfg = qwen3_vl_32b());

}
