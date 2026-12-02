#include "core/config.h"
#include "models/dit/model.h"

#include <array>
#include <string>

namespace h3::model {

namespace {

void add_block_linears(std::vector<lora::Linear>& out, const std::string& prefix) {
  constexpr int attention = heads * head_dim;
  out.push_back({prefix + "attn.qkv_proj", 3 * attention, hidden});
  out.push_back({prefix + "attn.out_proj", hidden, attention});
  out.push_back({prefix + "mlp.fc1", 2 * ffn, hidden});
  out.push_back({prefix + "mlp.fc2", hidden, ffn});
}

}

std::vector<lora::Linear> linears() {
  std::vector<lora::Linear> out;
  for (int block = 0; block < block_count; ++block) add_block_linears(out, "diffusion_model.blocks." + std::to_string(block) + ".");
  for (int block = 0; block < refiner_block_count; ++block)
    add_block_linears(out, "diffusion_model.token_refiner.blocks." + std::to_string(block) + ".");
  out.push_back({"diffusion_model.condition_proj", hidden, text_dim});
  return out;
}

std::span<const lora::Linear> adaln_linears() {
  static const auto projections = [] {
    std::array<lora::Linear, block_count + 1> out;
    for (int block = 0; block < block_count; ++block) {
      out[block] = {"diffusion_model.blocks." + std::to_string(block) + ".adaln_proj.linear",
                    6 * modalities * hidden, curve_dim, true};
    }
    out.back() = {"diffusion_model.final_layer.adaln_proj.linear", 2 * hidden, curve_dim, true};
    return out;
  }();
  return projections;
}

std::vector<lora::Linear> lora_targets() {
  std::vector<lora::Linear> out = linears();
  const auto projections = adaln_linears();
  out.insert(out.end(), projections.begin(), projections.end());
  return out;
}

}
