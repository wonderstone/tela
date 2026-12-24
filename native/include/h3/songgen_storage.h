// Weight storage of the SongGeneration GPU stacks (LeLM Llama layers, Flow1dVAE estimator blocks). f32 keeps every
// weight FP32 on the GPU (the parity tier). bf16 / f16 round the transformer layers' matrices to 16 bits at load (the
// converted checkpoints are FP32) and keep the math FP32: a one-row decode step reads the 16-bit weights directly, a
// multi-row pass widens one layer at a time into a shared FP32 slot first. Norms, biases, embeddings and heads stay
// FP32 in every mode.
#pragma once

#include <cstdint>
#include <string_view>

namespace h3::songgen {

enum class Storage : std::uint8_t { f32, bf16, f16 };

const char* storage_name(Storage storage) noexcept;
// "f32" | "fp32", "bf16", "f16" | "fp16"; anything else throws std::invalid_argument.
Storage parse_storage(std::string_view text);

}  // namespace h3::songgen
