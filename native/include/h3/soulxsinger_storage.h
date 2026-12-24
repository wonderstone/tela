// Resident weight storage of the SoulX-Singer GEMM-heavy modules (flow DiT, Vocos backbone). f32 is the exact path the
// parity bars are calibrated on; bf16 keeps the large Linear weights as BF16 and runs those GEMMs on tensor cores with
// BF16-rounded activations and FP32 accumulation (biases, norms, attention, cond_emb, the ISTFT head stay FP32).
#pragma once

#include <cstdint>
#include <string_view>

namespace h3::soulxsinger {

enum class Storage : std::uint8_t { f32, bf16 };

inline const char* storage_name(Storage s) { return s == Storage::bf16 ? "bf16" : "fp32"; }

// "fp32" / "f32" / "bf16"; anything else returns false.
inline bool parse_storage(std::string_view text, Storage& out) {
  if (text == "fp32" || text == "f32") {
    out = Storage::f32;
    return true;
  }
  if (text == "bf16") {
    out = Storage::bf16;
    return true;
  }
  return false;
}

}  // namespace h3::soulxsinger
