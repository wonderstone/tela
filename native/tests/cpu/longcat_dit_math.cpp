#include "core/safetensors.h"
#include "models/longcat/longcat_dit.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>

using namespace h3;
using namespace h3::longcat;

int main() {
  // 1. Verify 3D RoPE shape & unit norm
  {
    const auto rope = build_rope_3d_cos_sin(24, 30, 52, 128);
    if (rope.size() != std::size_t(24) * 30 * 52 * 64) {
      std::fprintf(stderr, "rope size mismatch\n");
      return 1;
    }
    for (std::size_t i = 0; i < rope.size(); i += 997) {
      const float n2 = rope[i].x * rope[i].x + rope[i].y * rope[i].y;
      if (std::fabs(n2 - 1.0f) > 1e-4f) {
        std::fprintf(stderr, "rope norm2=%f\n", n2);
        return 1;
      }
    }
    // At t=0, h=0, w=0: cos=1, sin=0
    for (int p = 0; p < 64; ++p) {
      if (std::fabs(rope[p].x - 1.0f) > 1e-6f || std::fabs(rope[p].y) > 1e-6f) {
        std::fprintf(stderr, "rope origin mismatch at p=%d\n", p);
        return 1;
      }
    }
  }

  // 2. Verify 1.5 8-step distill sigmas (descending, ending with 0.0, shift=7.0)
  {
    const auto s15 = build_sigmas(8, true, false, 7.0f, 1000);
    if (s15.size() != 9 || s15.back() != 0.0f || s15.front() < 0.99f) {
      std::fprintf(stderr, "v15 sigmas bad: front=%f back=%f\n", s15.front(), s15.back());
      return 1;
    }
    for (int i = 0; i < 8; ++i) {
      if (!(s15[i] > s15[i + 1])) {
        std::fprintf(stderr, "v15 sigmas not strictly descending at %d\n", i);
        return 1;
      }
    }
  }

  // 3. Verify 1.6 4-step distill sigmas
  {
    const auto s16 = build_sigmas(4, true, true, 7.0f, 1000);
    if (s16.size() != 5 || s16.back() != 0.0f || std::fabs(s16.front() - 1.0f) > 1e-5f) {
      std::fprintf(stderr, "v16 sigmas bad\n");
      return 1;
    }
  }

  // 4. Verify ShardedSafetensors round-trip across 2 shards + index.json
  {
    const auto tmp = std::filesystem::temp_directory_path() / "tela_test_sharded_sf";
    std::filesystem::create_directories(tmp);
    std::vector<float> a{1.f, 2.f, 3.f, 4.f}, b{5.f, 6.f};
    {
      TensorView va{Dtype::f32, {2, 2}, reinterpret_cast<const std::byte*>(a.data()), 16};
      std::vector<std::pair<std::string, TensorView>> v{{"alpha", va}};
      write_safetensors(tmp / "shard1.safetensors", v);
    }
    {
      TensorView vb{Dtype::f32, {2}, reinterpret_cast<const std::byte*>(b.data()), 8};
      std::vector<std::pair<std::string, TensorView>> v{{"beta", vb}};
      write_safetensors(tmp / "shard2.safetensors", v);
    }
    {
      std::ofstream idx(tmp / "model.safetensors.index.json");
      idx << R"({"weight_map":{"alpha":"shard1.safetensors","beta":"shard2.safetensors"}})";
    }
    ShardedSafetensors sh(tmp);
    if (!sh.has("alpha") || !sh.has("beta") || sh.has("gamma")) {
      std::fprintf(stderr, "ShardedSafetensors lookup failed\n");
      return 1;
    }
    const auto ra = read_as<float>(sh, "alpha");
    const auto rb = read_as<float>(sh, "beta");
    if (ra != a || rb != b) {
      std::fprintf(stderr, "ShardedSafetensors read values mismatch\n");
      return 1;
    }
    std::filesystem::remove_all(tmp);
  }

  std::printf("longcat_dit_math: OK\n");
  return 0;
}
