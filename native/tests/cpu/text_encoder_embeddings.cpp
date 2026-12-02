#include "check.h"
#include "models/text/embeddings.h"

#include <limits>

int main() {
  return check::run("text_encoder_embeddings", [] {
    using namespace h3;
    using namespace h3::text_encoder;
    std::vector<std::int8_t> codes(2 * hidden);
    for (int i = 0; i < hidden; ++i) codes[hidden + i] = static_cast<std::int8_t>((i % 256) - 128);
    float s = 0.007566437125205994f;
    TensorView weight{Dtype::i8, {2, hidden}, reinterpret_cast<const std::byte*>(codes.data()), codes.size()};
    TensorView scale{Dtype::f32, {}, reinterpret_cast<const std::byte*>(&s), sizeof(s)};
    std::vector<__nv_bfloat16> result;
    Embeddings(weight, &scale).append(1, result);
    for (int i = 0; i < hidden; ++i)
      check::require(__bfloat162float(result[i]) == __bfloat162float(__float2bfloat16_rn(codes[hidden + i] * s)), "I8 dequant mismatch");
    TensorView bf16{Dtype::bf16, {1, hidden}, reinterpret_cast<const std::byte*>(result.data()), result.size() * 2};
    std::vector<__nv_bfloat16> original;
    Embeddings(bf16, nullptr).append(0, original);
    check::require(std::memcmp(original.data(), result.data(), bf16.bytes) == 0, "BF16 row changed");
    auto rejects = [&](const TensorView* v) { return !check::error_of([&] { (void)Embeddings(weight, v); }).empty(); };
    check::require(rejects(nullptr), "missing scale accepted");
    scale.shape = {1};
    check::require(rejects(&scale), "vector scale accepted");
    scale.shape.clear();
    s = std::numeric_limits<float>::quiet_NaN();
    check::require(rejects(&scale), "NaN scale accepted");
  });
}
