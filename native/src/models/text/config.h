#pragma once

namespace h3 {
class Safetensors;
}

namespace h3::text_encoder {

// Legacy 32B constants preserved for backward compatibility with existing H3 code and tests.
inline constexpr int hidden = 5120, layers = 50, q_heads = 64, kv_heads = 8, head_dim = 128, ffn = 25600;
inline constexpr int qkv_rows = (q_heads + 2 * kv_heads) * head_dim;
inline constexpr float eps = 1e-6f, rope_theta = 5e6f;

inline constexpr int mrope_hw_pairs = 60;

inline constexpr int vision_hidden = 1152, vision_heads = 16, vision_head_dim = 72, vision_ffn = 4304, vision_blocks = 27;
inline constexpr int patch = 16, temporal_patch = 2, merge = 2, pos_grid = 48;
inline constexpr int patch_cols = 3 * temporal_patch * patch * patch;
inline constexpr int merged_cols = vision_hidden * merge * merge;
inline constexpr int deepstack_blocks[3] = {8, 16, 24};
inline constexpr float vision_eps = 1e-6f, vision_rope_theta = 10000.f;

inline constexpr int im_start = 151644, im_end = 151645;
inline constexpr int vision_start = 151652, vision_end = 151653, image_pad = 151655;

// Runtime LM configuration supporting both Qwen3-VL-32B (MiniMax-H3) and Qwen3-VL-8B (Qwen-Image-2.1).
struct Config {
  int hidden = 5120;
  int layers = 50;
  int q_heads = 64;
  int kv_heads = 8;
  int head_dim = 128;
  int ffn = 25600;
  float eps = 1e-6f;
  float rope_theta = 5e6f;
  int mrope_hw_pairs = 60;

  constexpr int qkv_rows() const { return (q_heads + 2 * kv_heads) * head_dim; }
  constexpr bool operator==(const Config&) const = default;
};

inline constexpr Config qwen3_vl_32b() { return Config{}; }

inline constexpr Config qwen3_vl_8b() {
  return Config{
      .hidden = 4096,
      .layers = 36,
      .q_heads = 32,
      .kv_heads = 8,
      .head_dim = 128,
      .ffn = 12288,
      .eps = 1e-6f,
      .rope_theta = 5e6f,
      .mrope_hw_pairs = 60,
  };
}

Config detect_config(const Safetensors& checkpoint);

}
