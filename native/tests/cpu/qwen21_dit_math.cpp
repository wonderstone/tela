#include "models/qwen21/qwen21_dit.h"
#include "models/qwen21/qwen21_lora.h"

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(msg);
}

bool near(float a, float b, float tol = 1e-4f) {
  return std::fabs(a - b) <= tol;
}

void test_sigmas_and_mu() {
  check(near(h3::qwen21_dit::compute_dynamic_mu(16, 16), 0.5f, 1e-5f), "mu@256 != 0.5");
  check(near(h3::qwen21_dit::compute_dynamic_mu(64, 64), 0.6935484f, 1e-4f), "mu@4096 mismatch");
  check(near(h3::qwen21_dit::compute_dynamic_mu(64, 128), 0.9f, 1e-5f), "mu@8192 != 0.9");

  const auto s8 = h3::qwen21_dit::make_sigmas(8, 64, 64, 0.69f);
  check(s8.size() == 9, "s8 size");
  check(near(s8.front(), 1.0f, 1e-6f), "s8[0] != 1.0");
  check(near(s8.back(), 0.0f, 1e-6f), "s8[8] != 0.0");
  for (std::size_t i = 0; i + 1 < s8.size(); ++i) {
    check(s8[i] > s8[i + 1], "s8 not strictly decreasing");
  }
}

void test_timestep_embedding() {
  const auto e0 = h3::qwen21_dit::timestep_embedding_cpu(0.f, 256);
  check(e0.size() == 256, "e0 size");
  for (int i = 0; i < 128; ++i) {
    check(near(e0[static_cast<std::size_t>(i)], 1.f, 1e-6f), "cos(0) != 1");
    check(near(e0[static_cast<std::size_t>(128 + i)], 0.f, 1e-6f), "sin(0) != 0");
  }
  const auto e1 = h3::qwen21_dit::timestep_embedding_cpu(1.f, 256);
  // freq[0] = 1.0 -> arg = 1000.0
  check(near(e1[0], std::cos(1000.f), 1e-4f), "cos(1000) mismatch");
  check(near(e1[128], std::sin(1000.f), 1e-4f), "sin(1000) mismatch");
}

void test_sequence_plan_0ref() {
  const auto plan = h3::qwen21_dit::build_sequence_plan(29, {}, {}, 64, 64);
  check(plan.prefix_len == 29, "0ref prefix_len");
  check(plan.target_len == 4096, "0ref target_len");
  check(plan.total_len == 4125, "0ref total_len");
  check(plan.prefix_segments.size() == 1, "0ref seg count");
  check(plan.prefix_segments[0].start == 0 && plan.prefix_segments[0].end == 29 && plan.prefix_segments[0].is_text,
        "0ref seg0");
  check(plan.rope_cos_sin.size() == 4125ull * 64ull, "0ref rope size");
  // Token 0 has pos (0,0,0) -> cos=1, sin=0 for all 64 pairs
  for (int j = 0; j < 64; ++j) {
    check(near(plan.rope_cos_sin[static_cast<std::size_t>(j)].x, 1.f, 1e-6f), "tok0 cos");
    check(near(plan.rope_cos_sin[static_cast<std::size_t>(j)].y, 0.f, 1e-6f), "tok0 sin");
  }
}

void test_sequence_plan_multiref_parity() {
  // Target 4x4 (even, even), Ref0 3x4 (odd H -> +0.5 parity shift!), Ref1 4x3 (odd W -> +0.5 parity shift!)
  const auto plan = h3::qwen21_dit::build_sequence_plan(20, {{3, 4}, {4, 3}}, {5, 12}, 4, 4);
  // Prefix = txt[0:5] (5) + ref0 (12) + txt[5:12] (7) + ref1 (12) + txt[12:20] (8) = 44
  check(plan.prefix_len == 44, "multiref prefix_len");
  check(plan.target_len == 16, "multiref target_len");
  check(plan.prefix_segments.size() == 5, "multiref seg count");
  check(plan.prefix_segments[0].is_text && plan.prefix_segments[0].start == 0 && plan.prefix_segments[0].end == 5, "seg0");
  check(!plan.prefix_segments[1].is_text && plan.prefix_segments[1].start == 5 && plan.prefix_segments[1].end == 17, "seg1");
  check(plan.prefix_segments[2].is_text && plan.prefix_segments[2].start == 17 && plan.prefix_segments[2].end == 24, "seg2");
  check(!plan.prefix_segments[3].is_text && plan.prefix_segments[3].start == 24 && plan.prefix_segments[3].end == 36, "seg3");
  check(plan.prefix_segments[4].is_text && plan.prefix_segments[4].start == 36 && plan.prefix_segments[4].end == 44, "seg4");

  // Check Ref0 (row=0, col=0) at token index 5:
  // pos = 5, h=3 (h - h/2 = 2, h_parity = +0.5 -> hh = 0 - 2 + 0.5 = -1.5), w=4 (w - w/2 = 2, w_parity = 0 -> ww = -2.0)
  // Axis 0 pair 0 (omega=1.0): angle = 5.0
  // Axis 1 pair 0 (index 8, omega=1.0): angle = -1.5
  // Axis 2 pair 0 (index 36, omega=1.0): angle = -2.0
  const std::size_t base = 5ull * 64ull;
  check(near(plan.rope_cos_sin[base + 0].x, std::cos(5.f), 1e-5f), "ref0 axis0 cos");
  check(near(plan.rope_cos_sin[base + 8].x, std::cos(-1.5f), 1e-5f), "ref0 axis1 cos");
  check(near(plan.rope_cos_sin[base + 8].y, std::sin(-1.5f), 1e-5f), "ref0 axis1 sin");
  check(near(plan.rope_cos_sin[base + 36].x, std::cos(-2.f), 1e-5f), "ref0 axis2 cos");
  check(near(plan.rope_cos_sin[base + 36].y, std::sin(-2.f), 1e-5f), "ref0 axis2 sin");
}

void test_lora_key_mapping() {
  int bi = -1, off = 0;
  h3::qwen21_dit::LoraTarget tgt = h3::qwen21_dit::LoraTarget::to_q;
  bool ia = false, ib = false, ial = false;

  // Unfused gate_layer + proj (qwen21_next_scene_step2500 convention)
  check(h3::qwen21_dit::parse_lora_key("diffusion_model.transformer_blocks.15.img_mlp.gate_layer.lora_A.weight",
                                       bi, tgt, off, ia, ib, ial), "gate_layer parse");
  check(bi == 15 && tgt == h3::qwen21_dit::LoraTarget::gate_up && off == 0 && ia && !ib, "gate_layer fields");

  check(h3::qwen21_dit::parse_lora_key("diffusion_model.transformer_blocks.15.img_mlp.proj.lora_B.weight",
                                       bi, tgt, off, ia, ib, ial), "proj parse");
  check(bi == 15 && tgt == h3::qwen21_dit::LoraTarget::gate_up && off == 12288 && !ia && ib, "proj fields");

  // Fused gate_up (ReVulva convention)
  check(h3::qwen21_dit::parse_lora_key("diffusion_model.transformer_blocks.31.img_mlp.gate_up.lora_A.weight",
                                       bi, tgt, off, ia, ib, ial), "gate_up parse");
  check(bi == 31 && tgt == h3::qwen21_dit::LoraTarget::gate_up && off == 0 && ia, "gate_up fields");

  // Nested PEFT prefix stripping (base_model.model.transformer.*)
  check(h3::qwen21_dit::parse_lora_key("base_model.model.transformer.transformer_blocks.3.attn.to_q.lora_down.weight",
                                       bi, tgt, off, ia, ib, ial), "nested PEFT parse");
  check(bi == 3 && tgt == h3::qwen21_dit::LoraTarget::to_q && off == 0 && ia && !ib, "nested PEFT fields");

  // Unsorted image_slots must throw
  bool threw = false;
  try {
    (void)h3::qwen21_dit::build_sequence_plan(20, {{4, 4}, {4, 4}}, {12, 5}, 4, 4);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  check(threw, "unsorted image_slots did not throw");
}

}  // namespace

int main() {
  test_sigmas_and_mu();
  test_timestep_embedding();
  test_sequence_plan_0ref();
  test_sequence_plan_multiref_parity();
  test_lora_key_mapping();
  std::printf("PASS qwen21_dit_math\n");
  return 0;
}
