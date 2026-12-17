#include "models/qwen21/cap.h"
#include "models/qwen21/cap_step.cuh"

#include <array>
#include <cstdio>
#include <limits>

namespace {

namespace cap = h3::qwen21_dit::cap;

void check(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

void test_pool() {
  std::vector<std::uint8_t> gray(16 * 48, 0);
  gray[15 * 48 + 15] = 255;
  for (int row = 0; row < 16; ++row)
    std::fill_n(gray.begin() + row * 48 + 16, 16, 128);
  const auto max = cap::pool(gray, 16, 48, 1, 3, cap::Pool::maximum);
  const auto avg = cap::pool(gray, 16, 48, 1, 3, cap::Pool::average);
  check(max == std::vector<float>{1.f, 128.f / 255.f, 0.f}, "stride-16 maximum");
  check(avg == std::vector<float>{1.f / 256, 128.f / 255.f, 0.f}, "stride-16 mean");

  const std::array<std::uint8_t, 9> odd{255, 0, 0, 0, 128, 0, 0, 0, 0};
  const auto a = cap::pool(odd, 3, 3, 2, 2, cap::Pool::average);
  const auto b = cap::pool(odd, 3, 3, 2, 2, cap::Pool::maximum);
  check(a[0] == 383.f / 1020.f && a[3] == 128.f / 1020.f, "overlapping adaptive mean bins");
  check(b[0] == 1.f && b[1] == b[2] && b[2] == b[3] && b[3] == 128.f / 255.f, "adaptive maximum");
}

void test_layout_and_anchor() {
  std::vector<float> hwc(3 * 64);
  for (int i = 0; i < 3 * 64; ++i) hwc[i] = float(i);
  auto nchw = cap::transpose(hwc, 3, 64);
  check(nchw[1] == 64.f && nchw[3] == 1.f, "HWC to NCHW order");
  check(cap::transpose(nchw, 64, 3) == hwc, "latent round trip");

  const std::array mask{1.f, 0.5f, 0.f};
  const std::vector<float> src(nchw.size(), 2.f);
  cap::Options opt;
  opt.beta = 0.5f;
  std::fill(nchw.begin(), nchw.end(), 10.f);
  cap::init_anchor(nchw, src, mask, opt);
  for (int c = 0; c < 64; ++c)
    check(nchw[c * 3] == 6.f && nchw[c * 3 + 1] == 4.f && nchw[c * 3 + 2] == 2.f, "spatial broadcast");
  opt.start_step = opt.steps;
  check(!opt.copy_draft(true), "beta below one requires decode");
  std::fill(nchw.begin(), nchw.end(), 10.f);
  cap::init_anchor(nchw, src, mask, opt);
  check(nchw[0] == 6.f && nchw[1] == 3.f && nchw[2] == 2.f, "explicit zero-step local blend");
  opt.is_local = false;
  check(!opt.copy_draft(false), "global beta below one");
  opt.beta = 1.f;
  check(opt.copy_draft(false), "global identity");
  opt.is_local = true;
  check(!opt.copy_draft(false) && opt.copy_draft(true), "only all-white local identity");
  opt.mode = cap::Mode::code_only;
  opt.start_step = 0;
  opt.beta = 0.f;
  check(opt.copy_draft(false), "code-only ignores sampler controls");
}

void test_flowedit() {
  constexpr float src = 2.f, anchor = 6.f;
  float z = 0.f;
  for (int i = 0; i < 4; ++i) {
    const cap::Step step{1.f - i * 0.25f, 0.75f - i * 0.25f, true, i == 0, true};
    const float eps = float(i + 1);
    if (step.first) z = step.initial(anchor, eps);
    const float ref = step.reference(src, anchor, eps);
    check(ref == anchor + step.sigma * (eps - anchor), "fresh reference must use anchor");
    check(step.target(z + 2.f, ref, anchor) == ref + 2.f, "fresh target displacement");
    z = step.advance(z, src, eps, 1.f, 0.f, -2.f, -2.f);
    check(z == anchor, "equal velocities preserve anchor");
    check(step.advance(z, src, eps, 0.f, 0.f, 2.f, 4.f) == src, "locked FlowEdit background");
    check(step.advance(z, src, eps, 1.f, 0.f, 2.f, 4.f) == 5.5f, "negative dt and velocity sign");
    check(step.advance(z, src, eps, 0.5f, 0.f, 2.f, 4.f) == 3.75f, "soft FlowEdit blend");
  }
}

void test_unified() {
  constexpr float src = 2.f, draft = 10.f, anchor = 6.f, eps = -2.f;
  float inside = 0.f, outside = 0.f;
  for (int i = 0; i < 4; ++i) {
    const cap::Step step{1.f - i * 0.25f, 0.75f - i * 0.25f, false, i == 0, true};
    if (step.first) inside = outside = step.initial(anchor, eps);
    check(step.reference(src, anchor, eps) == src + step.sigma * (eps - src), "unified ref must use src");
    check(step.target(inside, outside, anchor) == inside, "unified target must use state");
    inside = step.advance(inside, src, eps, 1.f, 0.5f, eps - src, eps - draft);
    outside = step.advance(outside, src, eps, 0.f, 1.f, eps - src, eps - draft);
    check(inside == draft + step.next * (eps - draft), "linear velocity toward draft");
    check(outside == src + step.next * (eps - src), "next-sigma background");
  }
  check(inside == draft && outside == src, "unified final latent");
  const cap::Step partial{0.5f, 0.f, false, true, false};
  const float x = partial.initial(anchor, eps);
  check(x == 2.f, "partial start sigma");
  check(partial.advance(x, src, eps, 0.f, 0.5f, 0.f, -2.f) == 4.f, "nonzero correction without local blend");
}

void test_lambda_and_cfg() {
  const std::array mask{1.f, 1.f, 0.5f, 0.f};
  const std::array face{1.f, 0.5f, 0.f, 1.f};
  const auto l = cap::lambda_map(mask, face, 0.f);
  check(l == std::vector<float>{0.36f, 0.18f, 0.5f, 1.f}, "face floor and mask complement");
  check(cap::lambda_map(mask, face, 0.5f)[0] == 0.5f, "face cannot lower lambda");
  check(cap::lambda_map(mask, {}, 0.5f)[2] == 0.75f, "absent face");
  const auto zero = cap::lambda_map(std::array{1.f, 1.f}, {}, 0.f);
  check(!cap::needs_source(cap::Mode::unified_lambda, zero), "skip zero correction");
  check(cap::needs_source(cap::Mode::unified_lambda, l), "keep nonzero correction");
  check(cap::needs_source(cap::Mode::flowedit_fresh, zero), "FlowEdit always needs source");
  cap::Options opt;
  opt.src_cfg = opt.tar_cfg = 1.f;
  check(!opt.needs_cfg() && cap::guide(3.f, 7.f, 1.f) == 3.f, "unguided");
  opt.src_cfg = 0.f;
  check(opt.needs_cfg() && cap::guide(3.f, 7.f, opt.src_cfg) == 7.f, "source-only CFG");
  opt.src_cfg = 1.f;
  opt.tar_cfg = 1.0009765625f;
  check(opt.needs_cfg() && cap::guide(2.f, 1.f, opt.tar_cfg) == 2.0009765625f, "target CFG retains FP32 bits");
}

void test_noise() {
  cap::Options opt;
  opt.seed = 0xffffffffull;
  opt.start_step = 1;
  opt.steps = 3;
  check(cap::fresh_seed(opt.seed, 0) == 1008 && cap::fresh_seed(opt.seed, 1) == 2017, "uint32 wrap");
  const auto fresh = cap::make_noise(opt, 5);
  check(fresh.size() == 10 && cap::make_noise(opt, 5) == fresh, "repeatable fresh noise");
  for (int i = 0; i < 2; ++i) {
    std::mt19937_64 rng(2017 + 1009 * i);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (int j = 0; j < 5; ++j) check(fresh[5 * i + j] == normal(rng), "reset RNG and distribution");
  }
  opt.mode = cap::Mode::unified_lambda;
  opt.seed = 0x100000001ull;
  const auto fixed = cap::make_noise(opt, 5);
  std::mt19937_64 rng(opt.seed);
  std::normal_distribution<float> normal;
  check(fixed.size() == 5 && fixed[0] == normal(rng), "single fixed draw with full seed");
}

void test_validation() {
  auto invalid = [](cap::Options opt) {
    try { opt.validate(); } catch (const std::invalid_argument&) { return true; }
    return false;
  };
  cap::Options opt;
  opt.validate();
  check(invalid({.steps = 0}) && invalid({.start_step = -1}) && invalid({.start_step = 29}), "step bounds");
  check(invalid({.beta = 1.1f}) && invalid({.lam = -0.1f}), "mix bounds");
  check(invalid({.src_cfg = -1.f}) && invalid({.tar_cfg = std::numeric_limits<float>::infinity()}), "CFG bounds");
}

}  // namespace

int main() {
  try {
    test_pool();
    test_layout_and_anchor();
    test_flowedit();
    test_unified();
    test_lambda_and_cfg();
    test_noise();
    test_validation();
    std::puts("qwen21_dit_cap: PASS");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "qwen21_dit_cap: %s\n", e.what());
    return 1;
  }
}
