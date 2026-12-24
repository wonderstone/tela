#include "models/vae/video/crisp_geometry.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>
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

bool has_prefix(const std::vector<std::string>& names, std::string_view want) {
  return std::any_of(names.begin(), names.end(), [&](const std::string& n) { return strip_prefix(n).starts_with(want); });
}

std::string_view trim(std::string_view s) {
  while (!s.empty() && (s.front() == ' ' || s.front() == '\t')) s.remove_prefix(1);
  while (!s.empty() && (s.back() == ' ' || s.back() == '\t')) s.remove_suffix(1);
  return s;
}

// The whole text must be one base-10 int (surrounding blanks allowed, as Python's int() allows them).
int parse_int(std::string_view raw, std::string_view what) {
  const std::string_view text = trim(raw);
  int v = 0;
  const char* end = text.data() + text.size();
  const auto [ptr, ec] = std::from_chars(text.data(), end, v);
  if (text.empty() || ec != std::errc{} || ptr != end)
    throw std::runtime_error("crispvae: " + std::string(what) + " = '" + std::string(raw) + "' is not an integer");
  return v;
}

std::vector<int> parse_ints(std::string_view csv, std::string_view what) {
  std::vector<int> out;
  std::size_t at = 0;
  for (;;) {
    const std::size_t comma = csv.find(',', at);
    const std::size_t len = comma == std::string_view::npos ? std::string_view::npos : comma - at;
    out.push_back(parse_int(csv.substr(at, len), what));
    if (comma == std::string_view::npos) return out;
    at = comma + 1;
  }
}

// Distinct <prefix><i>.* indices among the tensor names; a non-integer index is a malformed checkpoint.
std::set<int> indices(const std::vector<std::string>& names, std::string_view prefix) {
  std::set<int> ids;
  for (const std::string& raw : names) {
    const std::string_view n = strip_prefix(raw);
    if (!n.starts_with(prefix)) continue;
    const std::string_view rest = n.substr(prefix.size());
    const int id = parse_int(rest.substr(0, rest.find('.')), "index in tensor " + raw);
    if (id < 0) throw std::runtime_error("crispvae: negative index in tensor " + raw);
    ids.insert(id);
  }
  return ids;
}

// The checkpoint must hold exactly <prefix>0 .. <prefix>(want-1).
void expect_indices(const std::vector<std::string>& names, std::string_view prefix, int want, std::string_view source) {
  const std::set<int> ids = indices(names, prefix);
  const bool dense = int(ids.size()) == want && (ids.empty() || (*ids.begin() == 0 && *ids.rbegin() == want - 1));
  if (!dense)
    throw std::runtime_error("crispvae: " + std::string(source) + " declares " + std::to_string(want) + " " +
                             std::string(prefix) + "* entries, checkpoint holds " + std::to_string(ids.size()));
}

std::optional<std::string_view> meta(const Metadata& m, const char* key) {
  const auto it = m.find(key);
  if (it == m.end()) return std::nullopt;
  return std::string_view(it->second);
}

int meta_int(const Metadata& m, const char* key, int fallback) {
  const auto v = meta(m, key);
  return v ? parse_int(*v, key) : fallback;
}

bool meta_flag(const Metadata& m, const char* key, bool fallback) {
  const auto v = meta(m, key);
  if (!v) return fallback;
  const std::string_view t = trim(*v);
  if (t != "0" && t != "1")
    throw std::runtime_error("crispvae: " + std::string(key) + " = '" + std::string(*v) + "' is not 0 or 1");
  return t == "1";
}

bool crisp_tensors(const std::vector<std::string>& names) {
  return has_name(names, "anchor.query") || has_name(names, "blocks.0.attn.to_qkv.weight");
}

constexpr long long k_int_max = std::numeric_limits<std::int32_t>::max();

// v is computed in 64 bits from operands already <= INT32_MAX, so it cannot itself wrap.
long long fit(long long v, const char* what, int T, int H, int W) {
  if (v > k_int_max)
    throw std::invalid_argument("crispvae: latent " + std::to_string(T) + "x" + std::to_string(H) + "x" +
                                std::to_string(W) + " is too large (" + what + " = " + std::to_string(v) +
                                " exceeds the 32-bit index limit)");
  return v;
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

// A tela.arch tag is authoritative: the CrispVAE tag must come with CrispVAE tensors, any other tag must not.
// Untagged files are routed by their tensors alone.
bool is_crisp(const Metadata& metadata, const std::vector<std::string>& names) {
  const bool tensors = crisp_tensors(names);
  const auto tag = meta(metadata, "tela.arch");
  if (!tag) return tensors;
  if (*tag == k_arch_tag) {
    if (!tensors) throw std::runtime_error("crispvae: tela.arch says " + std::string(k_arch_tag) +
                                           " but the checkpoint has no CrispVAE tensors (anchor.query / blocks.*)");
    return true;
  }
  if (tensors)
    throw std::runtime_error("crispvae: tela.arch = '" + std::string(*tag) + "' is not a CrispVAE arch (want " +
                             std::string(k_arch_tag) + ") but the checkpoint holds CrispVAE tensors");
  return false;
}

namespace {

// Declared components must be exactly the ones the file holds, before any weight is allocated.
void expect_components(const Config& c, const std::vector<std::string>& names) {
  const bool anchor_any = has_prefix(names, "anchor.") || has_prefix(names, "tap_gate.") || has_prefix(names, "tap_up.");
  if (c.use_anchor) {
    for (const char* req : {"anchor.query", "anchor.k_proj.weight", "anchor.proj.weight",
                            "tap_gate.0.weight", "tap_up.0.weight", "tap_gate.1.weight", "tap_up.1.weight"})
      if (!has_name(names, req))
        throw std::runtime_error(std::string("crispvae: tela.use_anchor = 1 but the checkpoint is missing ") + req);
  } else if (anchor_any) {
    throw std::runtime_error("crispvae: tela.use_anchor = 0 but the checkpoint holds anchor.* / tap_* tensors");
  }
  const bool detail = has_name(names, "detail.out_conv.weight");
  if (c.use_detail && !detail)
    throw std::runtime_error("crispvae: tela.use_detail = 1 but the checkpoint has no detail.out_conv.weight");
  if (!c.use_detail && has_prefix(names, "detail."))
    throw std::runtime_error("crispvae: tela.use_detail = 0 but the checkpoint holds detail.* tensors");
  if (!c.use_detail) return;
  expect_indices(names, "detail.q_blocks.", int(c.q_dil.size()), "tela.q_dil");
  expect_indices(names, "detail.h_blocks.", 2, "the DetailHead");
  expect_indices(names, "detail.f_blocks.", c.f_depth, "tela.f_depth");
}

}

Config read_config(const Metadata& metadata, const std::vector<std::string>& names) {
  if (const auto tag = meta(metadata, "tela.arch"); tag && *tag != k_arch_tag)
    throw std::runtime_error("crispvae: tela.arch = '" + std::string(*tag) + "' is not " + std::string(k_arch_tag));
  const int blocks = int(indices(names, "blocks.").size());
  Config c;
  c.layers = meta_int(metadata, "tela.num_layers", blocks > 0 ? blocks : 24);
  c.tap_at = meta_int(metadata, "tela.tap_at", c.layers == 24 ? 20 : c.layers / 2);
  c.f_depth = meta_int(metadata, "tela.f_depth", 1);
  if (const auto v = meta(metadata, "tela.q_dil")) c.q_dil = parse_ints(*v, "tela.q_dil");
  c.use_anchor = meta_flag(metadata, "tela.use_anchor", has_name(names, "anchor.query"));
  c.use_detail = meta_flag(metadata, "tela.use_detail", has_name(names, "detail.out_conv.weight"));
  if (c.layers <= 0) throw std::runtime_error("crispvae: tela.num_layers = " + std::to_string(c.layers) + " must be positive");
  expect_indices(names, "blocks.", c.layers, "tela.num_layers");
  if (c.tap_at < 0 || (c.use_anchor ? c.tap_at >= c.layers : c.tap_at > c.layers))
    throw std::runtime_error("crispvae: tela.tap_at = " + std::to_string(c.tap_at) + " outside [0, " +
                             std::to_string(c.use_anchor ? c.layers - 1 : c.layers) + "]");
  if (c.f_depth <= 0) throw std::runtime_error("crispvae: tela.f_depth = " + std::to_string(c.f_depth) + " must be positive");
  for (int d : c.q_dil)
    if (d <= 0) throw std::runtime_error("crispvae: tela.q_dil holds a non-positive dilation " + std::to_string(d));
  expect_components(c, names);
  return c;
}

void check_dims(int T, int H, int W) {
  if (T <= 0 || H <= 0 || W <= 0)
    throw std::invalid_argument("crispvae: invalid latent shape " + std::to_string(T) + "x" + std::to_string(H) + "x" +
                                std::to_string(W));
  const long long hw = fit((long long)H * W, "H*W", T, H, W);
  fit(256 * hw, "output pixels per frame", T, H, W);
  fit(4LL * T, "output frames", T, H, W);
  const long long tokens = fit((long long)T * hw, "T*H*W", T, H, W);
  const long long blocks = (T + k_block - 1) / k_block;
  fit(tokens + blocks * k_globals, "token rows", T, H, W);
  fit(k_ring * (k_block * hw + k_globals), "ring slot rows", T, H, W);
  // Per parity the window tables hold every token once plus, per window, the globals of at most two blocks.
  const long long wins = (blocks + 1) * (H / k_window + 2) * (W / k_window + 2);
  fit(tokens + wins * (2 * k_globals + 1), "window table rows", T, H, W);
}

std::size_t checked_mul(std::size_t a, std::size_t b, const char* what) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a)
    throw std::overflow_error("crispvae: " + std::string(what) + " overflows (" + std::to_string(a) + " x " +
                              std::to_string(b) + ")");
  return a * b;
}

Geometry build_geometry(int T, int H, int W) {
  check_dims(T, H, W);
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
  if (T > k_int_max / 4) throw std::invalid_argument("crispvae: latent_t " + std::to_string(T) + " overflows the frame count");
  if (T == 1) return 1;
  return T * 4 - k_trim * ((T + k_block - 1) / k_block);
}

}
