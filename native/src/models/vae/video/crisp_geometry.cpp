#include "models/vae/video/crisp_geometry.h"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>
#include <utility>

namespace h3::vae::crisp {
namespace {

constexpr std::string_view k_arch_tag = "h3_perceiver_fast_vae";
constexpr std::string_view k_prefix = "decoder.";

std::string_view strip_prefix(std::string_view name) {
  return name.starts_with(k_prefix) ? name.substr(k_prefix.size()) : name;
}

bool has_name(const std::vector<std::string>& names, std::string_view want) {
  return std::any_of(names.begin(), names.end(), [&](const std::string& n) { return strip_prefix(n) == want; });
}

int count_blocks(const std::vector<std::string>& names) {
  std::set<int> ids;
  for (const std::string& raw : names) {
    const std::string_view n = strip_prefix(raw);
    if (!n.starts_with("blocks.")) continue;
    const std::string_view rest = n.substr(7);
    const std::size_t dot = rest.find('.');
    ids.insert(std::stoi(std::string(rest.substr(0, dot))));
  }
  return int(ids.size());
}

int meta_int(const Metadata& m, const char* key, int fallback) {
  const auto it = m.find(key);
  return it == m.end() ? fallback : std::stoi(it->second);
}

bool meta_flag(const Metadata& m, const char* key, bool fallback) {
  const auto it = m.find(key);
  return it == m.end() ? fallback : it->second == "1";
}

std::vector<int> parse_ints(const std::string& csv) {
  std::vector<int> out;
  std::size_t at = 0;
  while (at < csv.size()) {
    const std::size_t comma = std::min(csv.find(',', at), csv.size());
    out.push_back(std::stoi(csv.substr(at, comma - at)));
    at = comma + 1;
  }
  return out;
}

std::vector<std::pair<int, int>> spans(int n, int shift, int size) {
  std::vector<std::pair<int, int>> out;
  const int count = (n + shift + size - 1) / size;
  for (int i = 0; i < count; ++i) {
    const int lo = std::max(i * size - shift, 0), hi = std::min((i + 1) * size - shift, n);
    if (hi > lo) out.emplace_back(lo, hi);
  }
  return out;
}

void fill_rope(Parity& p) {
  const int mods[k_rope_axes] = {k_block, k_window, k_window};
  float inv_freq[k_rope_freqs];
  for (int f = 0; f < k_rope_freqs; ++f) inv_freq[f] = 1.0f / std::pow(100.0f, float(f) * 0.125f);
  for (int axis = 0; axis < k_rope_axes; ++axis) {
    const int m = mods[axis];
    for (int r = 0; r < m; ++r) {
      const float id = (float(r) + 0.5f) / float(m) * 2.0f - 1.0f;
      for (int f = 0; f < k_rope_freqs; ++f) {
        const float ang = (id * 6.2831855f) * inv_freq[f];
        const std::size_t at = (std::size_t(axis * k_rope_coords + r) * k_rope_freqs + f) * 2;
        p.rope[at] = std::cos(ang);
        p.rope[at + 1] = std::sin(ang);
      }
    }
  }
}

struct Window {
  std::vector<std::int32_t> q, k;
};

void build_parity(const Geometry& g, Parity& p, int xy_shift, int t_shift) {
  p.xy_shift = xy_shift, p.t_shift = t_shift;
  fill_rope(p);
  auto slot = [&](int t, int y, int x) {
    const int b = t / k_block;
    return std::int32_t(g.slot_of(b) + (t - b * k_block) * g.HW + y * g.W + x);
  };
  std::vector<std::vector<Window>> at_step(static_cast<std::size_t>(g.blocks));
  std::vector<int> done(static_cast<std::size_t>(g.blocks), 0);
  for (const auto& [t_lo, t_hi] : spans(g.T, t_shift, k_block)) {
    const int b_lo = t_lo / k_block, b_hi = (t_hi - 1) / k_block;
    std::vector<std::int32_t> gk;
    for (int b = b_lo; b <= b_hi; ++b)
      for (int s = 0; s < k_globals; ++s) gk.push_back(std::int32_t(g.slot_of(b) + g.block_tokens(b) + s));
    for (const auto& [y_lo, y_hi] : spans(g.H, xy_shift, k_window))
      for (const auto& [x_lo, x_hi] : spans(g.W, xy_shift, k_window)) {
        Window w;
        for (int t = t_lo; t < t_hi; ++t)
          for (int y = y_lo; y < y_hi; ++y)
            for (int x = x_lo; x < x_hi; ++x) w.q.push_back(slot(t, y, x));
        w.k = gk;
        at_step[std::size_t(b_hi)].push_back(std::move(w));
      }
    for (int b = b_lo; b <= b_hi; ++b) done[std::size_t(b)] = std::max(done[std::size_t(b)], b_hi);
  }
  p.steps.assign(std::size_t(g.blocks), Step{});
  p.posts.assign(std::size_t(g.blocks), {});
  for (int b = 0; b < g.blocks; ++b) {
    Step& st = p.steps[std::size_t(b)];
    st.pack_off = int(p.src.size()), st.seg_off = int(p.segs.size());
    p.segs.push_back(0);
    for (const Window& w : at_step[std::size_t(b)]) {
      p.src.insert(p.src.end(), w.q.begin(), w.q.end());
      p.dst.insert(p.dst.end(), w.q.begin(), w.q.end());
      p.src.insert(p.src.end(), w.k.begin(), w.k.end());
      p.dst.insert(p.dst.end(), w.k.size(), -1);
      p.segs.push_back(std::int32_t(int(p.src.size()) - st.pack_off));
    }
    st.pack_rows = int(p.src.size()) - st.pack_off;
    st.segs = int(at_step[std::size_t(b)].size());
    p.posts[std::size_t(done[std::size_t(b)])].push_back(b);
  }
}

}

Arch parse_arch(std::string_view name) {
  if (name.empty() || name == "auto") return Arch::automatic;
  if (name == "stock36" || name == "stock") return Arch::stock36;
  if (name == "crispvae" || name == "crisp") return Arch::crisp;
  throw std::invalid_argument("vae_decoder: wanted auto, stock36 or crispvae, got '" + std::string(name) + "'");
}

const char* arch_name(Arch arch) {
  switch (arch) {
    case Arch::automatic: return "auto";
    case Arch::stock36: return "stock36";
    case Arch::crisp: return "crispvae";
  }
  return "?";
}

bool is_crisp(const Metadata& metadata, const std::vector<std::string>& names) {
  if (const auto it = metadata.find("tela.arch"); it != metadata.end() && it->second == k_arch_tag) return true;
  return has_name(names, "anchor.query") || has_name(names, "blocks.0.attn.to_qkv.weight");
}

Config read_config(const Metadata& metadata, const std::vector<std::string>& names) {
  const bool has_anchor = has_name(names, "anchor.query");
  const int blocks = count_blocks(names);
  Config c;
  c.layers = meta_int(metadata, "tela.num_layers", blocks > 0 ? blocks : 24);
  c.tap_at = meta_int(metadata, "tela.tap_at", c.layers == 24 ? 20 : c.layers / 2);
  c.f_depth = meta_int(metadata, "tela.f_depth", 1);
  if (const auto it = metadata.find("tela.q_dil"); it != metadata.end()) c.q_dil = parse_ints(it->second);
  c.use_anchor = meta_flag(metadata, "tela.use_anchor", has_anchor);
  c.use_detail = meta_flag(metadata, "tela.use_detail", has_name(names, "detail.out_conv.weight"));
  if (c.layers <= 0 || blocks != c.layers)
    throw std::runtime_error("crispvae: metadata says " + std::to_string(c.layers) + " layers, file holds " +
                             std::to_string(blocks) + " blocks");
  if (c.tap_at < 0 || c.tap_at > c.layers) throw std::runtime_error("crispvae: tap_at out of range");
  if (c.q_dil.empty() || c.f_depth <= 0) throw std::runtime_error("crispvae: bad detail head shape in metadata");
  return c;
}

Geometry build_geometry(int T, int H, int W) {
  if (T <= 0 || H <= 0 || W <= 0) throw std::invalid_argument("crispvae: invalid latent shape");
  Geometry g;
  g.T = T, g.H = H, g.W = W, g.HW = H * W;
  g.blocks = (T + k_block - 1) / k_block;
  g.slot_rows = k_block * g.HW + k_globals;
  g.starts.resize(std::size_t(g.blocks) + 1);
  for (int b = 0; b <= g.blocks; ++b) g.starts[std::size_t(b)] = std::min(b * k_block, T) * g.HW + b * k_globals;
  g.rows = g.starts.back();
  build_parity(g, g.parity[0], 0, 0);
  build_parity(g, g.parity[1], k_window / 2, k_time_shift);
  for (const Parity& p : g.parity)
    for (const Step& s : p.steps) g.max_pack_rows = std::max(g.max_pack_rows, s.pack_rows);
  return g;
}

int block_output_frames(int frames) { return frames * 4 - k_trim; }

int output_frames(int T) {
  if (T <= 0) throw std::invalid_argument("crispvae: latent_t must be positive");
  if (T == 1) return 1;
  return T * 4 - k_trim * ((T + k_block - 1) / k_block);
}

}
