// CrispVAE host tables against crispvae.py::build_geometry (ring=2): expected numbers below were printed by a direct
// Python port of that function. Also the config/arch detection and the frame count shared with the stock decoder.
#include "check.h"
#include "models/vae/video/crisp_geometry.h"
#include "models/vae/video/vae.h"

#include <cmath>
#include <set>
#include <string>
#include <vector>

using namespace h3::vae;

namespace {

struct Pack {
  int rows, segs;
};

void expect_steps(const crisp::Parity& p, const std::vector<Pack>& want, const std::vector<std::vector<int>>& posts,
                  const std::string& tag) {
  check::require(p.steps.size() == want.size(), tag + ": step count");
  for (std::size_t b = 0; b < want.size(); ++b)
    check::require(p.steps[b].pack_rows == want[b].rows && p.steps[b].segs == want[b].segs,
                   tag + ": step " + std::to_string(b) + " pack " + std::to_string(p.steps[b].pack_rows) + "/" +
                       std::to_string(p.steps[b].segs));
  check::require(p.posts == posts, tag + ": posts");
}

void expect_cover(const crisp::Geometry& g) {
  for (int pi = 0; pi < 2; ++pi) {
    const crisp::Parity& p = g.parity[std::size_t(pi)];
    std::vector<int> seen(static_cast<std::size_t>(g.T) * g.HW, 0);
    for (int b = 0; b < g.blocks; ++b) {
      const crisp::Step& s = p.steps[std::size_t(b)];
      check::require(p.segs[std::size_t(s.seg_off)] == 0 && p.segs[std::size_t(s.seg_off + s.segs)] == s.pack_rows,
                     "segments span the pack");
      for (int r = s.pack_off; r < s.pack_off + s.pack_rows; ++r) {
        const int d = p.dst[std::size_t(r)];
        if (d < 0) continue;
        check::require(d == p.src[std::size_t(r)], "query rows gather and scatter the same slot");
        const int blk_slot = d / g.slot_rows, local = d % g.slot_rows;
        const int blk = (blk_slot == b % 2) ? b : b - 1;
        check::require(local < g.block_tokens(blk), "a query row is a token row");
        ++seen[std::size_t(blk * crisp::k_block * g.HW + local)];
      }
    }
    for (int v : seen) check::require(v == 1, "every token is a query exactly once per parity");
    std::set<int> posted;
    for (const auto& list : p.posts) posted.insert(list.begin(), list.end());
    check::require(int(posted.size()) == g.blocks, "every block is posted once");
  }
}

}

int main() {
  return check::run("vae_crisp_geometry", [] {
    const crisp::Geometry a = crisp::build_geometry(7, 3, 20);
    check::require(a.starts == std::vector<int>{0, 305, 430} && a.rows == 430 && a.slot_rows == 305, "small starts");
    expect_steps(a.parity[0], {{310, 2}, {130, 2}}, {{0}, {1}}, "small p0");
    expect_steps(a.parity[1], {{190, 2}, {260, 2}}, {{}, {0, 1}}, "small p1");
    check::require(a.max_pack_rows == 310, "small max pack");
    {
      const crisp::Parity& p = a.parity[1];
      const crisp::Step& s = p.steps[1];
      const int lo = s.pack_off + p.segs[std::size_t(s.seg_off)], hi = s.pack_off + p.segs[std::size_t(s.seg_off + 1)];
      int queries = 0;
      for (int r = lo; r < hi; ++r) queries += p.dst[std::size_t(r)] >= 0;
      const std::vector<int> tail(p.src.begin() + hi - 10, p.src.begin() + hi);
      check::require(queries == 96 && p.src[std::size_t(lo)] == 180 && p.src[std::size_t(lo + 95)] == 412,
                     "small p1 step1 window 0 queries");
      check::require(tail == std::vector<int>{300, 301, 302, 303, 304, 425, 426, 427, 428, 429},
                     "small p1 step1 window 0 globals of both blocks");
    }
    expect_cover(a);

    const crisp::Geometry g = crisp::build_geometry(47, 44, 80);
    check::require(g.rows == 165490 && g.slot_rows == 17605 && g.blocks == 10 && g.max_pack_rows == 17840, "clip sizes");
    std::vector<Pack> p0(9, Pack{17675, 15});
    p0.push_back({7115, 15});
    std::vector<Pack> p1{{10680, 24}};
    for (int i = 0; i < 8; ++i) p1.push_back({17840, 24});
    p1.push_back({14320, 24});
    expect_steps(g.parity[0], p0, {{0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}}, "clip p0");
    expect_steps(g.parity[1], p1, {{}, {0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8, 9}}, "clip p1");
    expect_cover(g);
    for (int T : {1, 2, 3, 5, 6, 9, 13, 21, 22}) expect_cover(crisp::build_geometry(T, 5, 33));

    auto rope = [&](int axis, int r, int f, int cs) {
      return g.parity[0].rope[(std::size_t(axis * crisp::k_rope_coords + r) * crisp::k_rope_freqs + f) * 2 + cs];
    };
    check::require(std::fabs(rope(0, 0, 0, 0) - 0.3090171f) < 2e-6f && std::fabs(rope(0, 0, 0, 1) - 0.9510565f) < 2e-6f,
                   "rope t axis");
    check::require(std::fabs(rope(1, 15, 1, 0) + 0.985437f) < 2e-6f && std::fabs(rope(2, 15, 2, 1) - 0.9576876f) < 2e-6f,
                   "rope y/x axes");
    check::require(g.parity[1].t_shift == 2 && g.parity[1].xy_shift == 8, "shifted parity");

    for (int T : {1, 2, 5, 6, 7, 21, 22, 47, 48, 121})
      check::require(crisp::output_frames(T) == Decoder::output_frames(T),
                     "crisp and stock frame counts agree at T=" + std::to_string(T));

    const crisp::Metadata meta{{"tela.arch", "h3_perceiver_fast_vae"}, {"tela.num_layers", "24"}, {"tela.tap_at", "20"},
                               {"tela.use_anchor", "1"}, {"tela.use_detail", "1"}};
    std::vector<std::string> names{"anchor.query", "anchor.k_proj.weight", "anchor.proj.weight",
                                   "tap_gate.0.weight", "tap_up.0.weight", "tap_gate.1.weight", "tap_up.1.weight",
                                   "detail.out_conv.weight", "detail.h_blocks.0.conv.weight",
                                   "detail.h_blocks.1.conv.weight", "detail.f_blocks.0.dw.weight"};
    for (int i = 0; i < 4; ++i) names.push_back("detail.q_blocks." + std::to_string(i) + ".conv.weight");
    for (int l = 0; l < 24; ++l) names.push_back("decoder.blocks." + std::to_string(l) + ".attn.to_qkv.weight");
    check::require(crisp::is_crisp(meta, names) && crisp::is_crisp({}, names), "crisp detected by metadata or names");
    check::require(!crisp::is_crisp({}, {"decoder.transformer_blocks.0.attn.to_qkv.weight", "latents_mean"}),
                   "stock 36L is not crisp");
    const crisp::Config c = crisp::read_config(meta, names);
    check::require(c.layers == 24 && c.tap_at == 20 && c.use_anchor && c.use_detail &&
                       c.q_dil == std::vector<int>{1, 1, 2, 4} && c.f_depth == 1,
                   "crisp config");
    check::require(crisp::read_config({}, names).q_dil == std::vector<int>{1, 1, 2, 4}, "untagged config by tensors");
    check::require(!check::error_of([&] { crisp::read_config({{"tela.num_layers", "36"}}, names); }).empty(),
                   "layer count mismatch throws");

    // Blocker 1: a tag and the tensors must agree; metadata parses strictly and must match the saved components.
    auto with = [&](std::string key, std::string value) {
      crisp::Metadata m = meta;
      m[key] = value;
      return m;
    };
    auto rejects = [](const std::string& tag, auto fn) {
      const std::string err = check::error_of(fn);
      check::require(!err.empty(), tag + " must throw");
    };
    rejects("foreign tela.arch with crisp tensors", [&] { crisp::is_crisp(with("tela.arch", "sol_h3_vae"), names); });
    rejects("foreign tela.arch in read_config", [&] { crisp::read_config(with("tela.arch", "sol_h3_vae"), names); });
    rejects("crisp tag without crisp tensors",
            [&] { crisp::is_crisp(meta, {"decoder.transformer_blocks.0.attn.to_qkv.weight"}); });
    check::require(!crisp::is_crisp({{"tela.arch", "sol_h3_vae"}}, {"decoder.transformer_blocks.0.attn.to_qkv.weight"}),
                   "foreign tag without crisp tensors stays stock");
    {
      const std::string err = check::error_of([&] { crisp::read_config(with("tela.use_anchor", "0"), names); });
      check::require(err.find("use_anchor") != std::string::npos, "use_anchor=0 with anchor tensors: " + err);
    }
    {
      const std::string err = check::error_of([&] { crisp::read_config(with("tela.q_dil", "1,1,2"), names); });
      check::require(err.find("q_blocks") != std::string::npos, "truncated q_dil: " + err);
    }
    rejects("use_detail=0 with detail tensors", [&] { crisp::read_config(with("tela.use_detail", "0"), names); });
    rejects("f_depth=2 with one f block", [&] { crisp::read_config(with("tela.f_depth", "2"), names); });
    rejects("num_layers trailing garbage", [&] { crisp::read_config(with("tela.num_layers", "24x"), names); });
    rejects("tap_at empty", [&] { crisp::read_config(with("tela.tap_at", ""), names); });
    rejects("use_anchor not 0/1", [&] { crisp::read_config(with("tela.use_anchor", "yes"), names); });
    rejects("q_dil trailing comma", [&] { crisp::read_config(with("tela.q_dil", "1,1,2,4,"), names); });
    rejects("q_dil garbage", [&] { crisp::read_config(with("tela.q_dil", "1,1,2,4abc"), names); });
    rejects("q_dil zero dilation", [&] { crisp::read_config(with("tela.q_dil", "1,0,2,4"), names); });
    check::require(crisp::read_config(with("tela.q_dil", "1, 1, 2, 4"), names).q_dil == std::vector<int>{1, 1, 2, 4},
                   "q_dil tolerates blanks like Python int()");
    rejects("tap_at == num_layers with anchor enabled", [&] { crisp::read_config(with("tela.tap_at", "24"), names); });
    {
      std::vector<std::string> missing_tap;
      for (const auto& n : names)
        if (n != "tap_up.0.weight") missing_tap.push_back(n);
      rejects("missing tap_up.0.weight with use_anchor=1", [&] { crisp::read_config(meta, missing_tap); });
    }
    {
      std::vector<std::string> gap = names;
      gap.push_back("blocks.30.attn.to_qkv.weight");
      rejects("non-contiguous block ids", [&] { crisp::read_config({}, gap); });
    }

    // Blocker 4: derived sizes are checked in 64 bits before anything narrows to int.
    {
      const std::string err = check::error_of([] { crisp::build_geometry(2, 32768, 65536); });
      check::require(err.find("too large") != std::string::npos, "H*W overflow rejected: " + err);
    }
    rejects("output pixels overflow", [] { crisp::check_dims(1, 4096, 4096); });
    rejects("token count overflow", [] { crisp::check_dims(1 << 20, 64, 64); });
    rejects("output frame overflow", [] { crisp::output_frames(0x7fffffff); });
    rejects("non-positive dims", [] { crisp::check_dims(5, 0, 8); });
    crisp::check_dims(47, 44, 80);
    crisp::check_dims(5, 2048, 2048);
    rejects("size_t multiply overflow", [] { crisp::checked_mul(std::size_t(1) << 40, std::size_t(1) << 40, "t"); });
    check::require(crisp::parse_arch("auto") == crisp::Arch::automatic && crisp::parse_arch("crispvae") == crisp::Arch::crisp &&
                       crisp::parse_arch("stock36") == crisp::Arch::stock36,
                   "arch names");
    check::require(!check::error_of([] { crisp::parse_arch("sol"); }).empty(), "unknown arch throws");
  });
}
