#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace h3::vae::crisp {

inline constexpr int k_block = 5, k_window = 16, k_time_shift = 2, k_globals = 5, k_registers = 4, k_ring = 2;
inline constexpr int k_trim = 3, k_rope_freqs = 8, k_rope_axes = 3, k_rope_coords = 16;
inline constexpr int k_rope_table = k_rope_axes * k_rope_coords * k_rope_freqs * 2;

enum class Arch : std::uint8_t { automatic, stock36, crisp };

Arch parse_arch(std::string_view name);
const char* arch_name(Arch arch);

struct Config {
  int layers = 24, tap_at = 20, f_depth = 1;
  bool use_anchor = true, use_detail = true;
  std::vector<int> q_dil = {1, 1, 2, 4};
};

using Metadata = std::unordered_map<std::string, std::string>;

// Throws when a tela.arch tag and the tensor signature disagree.
bool is_crisp(const Metadata& metadata, const std::vector<std::string>& names);
// Strictly parses tela.* metadata and throws unless the declared layers / anchor / detail blocks match the tensors.
Config read_config(const Metadata& metadata, const std::vector<std::string>& names);

struct Step {
  int pack_off = 0, pack_rows = 0;
  int seg_off = 0, segs = 0;
};

// Window tables for one shift parity, in ring-slot space. Per step b (block b's q/k/v just landed in its slot):
// pack rows src[pack_off .. +pack_rows) are gathered window by window (queries, then the touched blocks' globals);
// dst >= 0 marks a query row and its slot, -1 a key-only global. segs holds segs+1 offsets local to the pack.
struct Parity {
  std::vector<std::int32_t> src, dst, segs;
  std::vector<Step> steps;
  std::vector<std::vector<int>> posts;
  std::array<float, k_rope_table> rope{};
  int t_shift = 0, xy_shift = 0;
};

struct Geometry {
  int T = 0, H = 0, W = 0, HW = 0, blocks = 0, rows = 0, slot_rows = 0, max_pack_rows = 0;
  std::vector<int> starts;
  std::array<Parity, 2> parity;

  int block_frames(int b) const { return T - b * k_block < k_block ? T - b * k_block : k_block; }
  int block_tokens(int b) const { return block_frames(b) * HW; }
  int slot_of(int b) const { return (b % k_ring) * slot_rows; }
};

// Throws unless every size derived from a [T, H, W] latent (tokens, rows, ring slots, window tables, output pixels and
// frames) fits the int32 indices and int launch/kernel arguments used downstream. Checked in 64 bits before narrowing.
void check_dims(int T, int H, int W);
std::size_t checked_mul(std::size_t a, std::size_t b, const char* what);

Geometry build_geometry(int T, int H, int W);
int output_frames(int T);
int block_output_frames(int frames);

}
