#pragma once

#include "core/safetensors.h"
#include "kernels/linear/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::lora {

enum class Apply : std::uint8_t {
  fold,
  branch,
};
inline constexpr std::pair<std::string_view, Apply> apply_names[] = {{"fold", Apply::fold}, {"branch", Apply::branch}};

struct File {
  std::filesystem::path path;
  float strength = 1.f;
  Apply apply = Apply::fold;
};

struct Factors {
  const __nv_bfloat16* a = nullptr;
  const __nv_bfloat16* b = nullptr;
  int rank = 0;
  int out_rows = 0;
  float scale = 0;
};

struct Linear {
  std::string key;
  int rows = 0, cols = 0;
  bool fold_only = false;
};

struct Stack {
  std::vector<File> files;
  std::vector<Safetensors> maps;
};

Stack open(std::span<const File> files, std::span<const Linear> linears);

std::size_t factor_bytes(const Stack& stack, Apply apply, std::string_view key);
std::vector<Factors> read_factors(const Stack& stack, Apply apply, std::string_view key, void* memory, cudaStream_t stream);

void fold(float* w, int rows, int cols, std::span<const Factors> factors, cudaStream_t stream);
std::uint32_t seed_of(std::string_view key);

void norm_slice(const linear::Norm& norm, __nv_bfloat16* h, int row_begin, int row_count, int width,
                __nv_bfloat16* out, cudaStream_t stream);

void swiglu_strip(const __nv_bfloat16* fc1, int row_begin, int row_count, int cols, __nv_bfloat16* out,
                  cudaStream_t stream);

inline bool active(std::span<const Factors> factors) noexcept { return !factors.empty(); }

std::size_t branch_scratch_bytes(std::span<const Factors> factors, int rows);
void branch(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
            __nv_bfloat16* y, void* scratch, cudaStream_t stream);
void branch_gate(std::span<const Factors> factors, linear::Input input, const __nv_bfloat16* x, int rows, int cols,
                 const linear::Gate& gate, void* scratch, cudaStream_t stream);

}
