#include "check.h"
#include "core/check.h"
#include "models/dit/weights_internal.h"

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace h3;
using check::require;
using bf16 = __nv_bfloat16;
using Tensors = std::vector<std::pair<std::string, TensorView>>;

template <class T>
TensorView view(Dtype dtype, std::vector<std::int64_t> shape, const std::vector<T>& values) {
  return {dtype, std::move(shape), reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(T)};
}

void check_fold(const std::filesystem::path& base_path, const std::filesystem::path& adapter_path,
                const lora::Linear& projection) {
  const auto linears = model::lora_targets();
  const std::vector<lora::File> chain{{adapter_path, 1.f}, {adapter_path, 0.7f}, {adapter_path, 0.3f}};
  const lora::Stack stack = lora::open(chain, linears);
  const std::string branch_error = check::error_of([&] {
    lora::open(std::vector<lora::File>{{adapter_path, 0.7f, lora::Apply::branch}}, linears);
  });
  require(branch_error.find("requires :fold") != std::string::npos, "AdaLN :branch should fail with a :fold diagnostic");

  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) throw check::Skip{"no CUDA device"};
  Heap weights;
  Arena scratch;
  const Safetensors base(base_path);
  model::detail::Load load{.path = base_path, .file = base, .stack = stack, .heap = weights, .stream = nullptr};
  require(model::detail::reserve_adaln_fold(load, scratch) == 1, "expected precisely one targeted projection");
  const bf16* weight = model::detail::load_adaln(load, projection);
  std::vector<bf16> result(std::size_t(projection.rows) * projection.cols);
  CUDA_CHECK(cudaMemcpy(result.data(), weight, result.size() * sizeof(bf16), cudaMemcpyDeviceToHost));
  require(__bfloat162float(result.front()) == 3.f, "expected the three alpha-scaled contributions in the first column");
  require(__bfloat162float(result[1]) == 1.f, "an untargeted column changed");
  require(__bfloat162float(result[result.size() - projection.cols]) == 3.f, "the final row was not folded");
}

}

int main() {
  return check::run("model_adaln_lora", [] {
    const lora::Linear& projection = model::adaln_linears().front();
    require(projection.key == "diffusion_model.blocks.0.adaln_proj.linear" &&
            projection.rows == 96768 && projection.cols == 8, "unexpected H3 block AdaLN layout");
    constexpr int rank = 16;
    std::vector<bf16> weights(std::size_t(projection.rows) * projection.cols, __float2bfloat16_rn(1.f));
    std::vector<bf16> a(rank * projection.cols, __float2bfloat16_rn(0.f));
    std::vector<bf16> b(std::size_t(projection.rows) * rank, __float2bfloat16_rn(0.f));
    a.front() = __float2bfloat16_rn(1.f);
    b.front() = b[b.size() - rank] = __float2bfloat16_rn(2.f);
    const std::vector<float> alpha{8.f};
    const auto base_path = check::scratch("adaln_lora_base.safetensors");
    const auto adapter_path = check::scratch("adaln_lora_factors.safetensors");
    write_safetensors(base_path, Tensors{
        {"model." + projection.key + ".weight", view(Dtype::bf16, {projection.rows, projection.cols}, weights)}});
    write_safetensors(adapter_path, Tensors{
        {projection.key + ".lora_A.weight", view(Dtype::bf16, {rank, projection.cols}, a)},
        {projection.key + ".lora_B.weight", view(Dtype::bf16, {projection.rows, rank}, b)},
        {projection.key + ".alpha", view(Dtype::f32, {}, alpha)}});
    check_fold(base_path, adapter_path, projection);
    std::filesystem::remove(base_path);
    std::filesystem::remove(adapter_path);
  });
}
