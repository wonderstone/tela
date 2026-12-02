#include "check.h"
#include "models/dit/convrot.h"

int main() {
  return check::run("model_convrot_descriptor", [] {
    auto accepts = [](std::string_view raw) {
      return h3::model::detail::is_convrot256({h3::Dtype::u8, {std::int64_t(raw.size())},
                                               reinterpret_cast<const std::byte*>(raw.data()), raw.size()});
    };
    check::require(accepts(R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256})"), "canonical");
    check::require(accepts(R"({"per_row":true,"convrot_groupsize":256,"orig_dtype":"torch.bfloat16","convrot":true,"format":"int8_tensorwise"})"), "community");
    for (const auto raw : {R"({"format":"fp8","convrot":true,"convrot_groupsize":256})",
                           R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":128})",
                           R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":"256"})",
                           R"({"format":"int8_tensorwise","convrot":false,"convrot_groupsize":256})",
                           R"({"format":"int8_tensorwise","convrot":true,"convrot_groupsize":256,"per_row":false})",
                           "[]", "{"}) check::require(!accepts(raw), raw);
  });
}
