#include "check.h"
#include "core/hadamard.h"
#include "models/dit/convrot.h"

#include <cmath>
#include <vector>

int main() {
  return check::run("model_convrot_descriptor", [] {
    auto accepts256 = [](std::string_view raw) {
      return h3::model::detail::is_convrot256({h3::Dtype::u8, {std::int64_t(raw.size())},
                                               reinterpret_cast<const std::byte*>(raw.data()), raw.size()});
    };
    auto accepts64 = [](std::string_view raw) {
      return h3::model::detail::is_convrot({h3::Dtype::u8, {std::int64_t(raw.size())},
                                            reinterpret_cast<const std::byte*>(raw.data()), raw.size()}, 64);
    };
    check::require(accepts256(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})"), "canonical");
    check::require(accepts256(R"({"per_row":true,"convrot_groupsize":256,"orig_dtype":"torch.bfloat16","convrot":true,"format":"int8_tensorwise"})"), "community");
    check::require(accepts64(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":64})"), "convrot64");
    check::require(!accepts64(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})"), "256 != 64");
    for (const auto raw : {R"({"format":"fp8","convrot":true,"convrot_groupsize":256})",
                           R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})",
                           R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":"256"})",
                           R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256})",
                           R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256,"per_row":false})",
                           "[]", "{"}) check::require(!accepts256(raw), raw);

    std::vector<float> orig(256), rot(256);
    for (int i = 0; i < 256; ++i) orig[i] = rot[i] = float((i * 17 % 31) - 15) * 0.25f;
    h3::convrot_h64(rot.data(), rot.size());
    h3::convrot_h64(rot.data(), rot.size());
    for (int i = 0; i < 256; ++i)
      check::require(std::abs(rot[i] - orig[i]) < 1e-5f, "convrot_h64 is self-inverse");
  });
}
