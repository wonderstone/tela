// CPU unit tests for orthogonal MiniMax-H3 conditioning:
// first_frame, last_frame, cond_video, cond_audio + sheet + guide + ref_audio composition,
// RoPE coordinates, segment/buffer ordering, center cover-crop, cache invalidation, Stage-2 re-pack,
// Qwen presentation numbering, and CLI/JSON parsing.
#include "check.h"
#include "engine/cache.h"
#include "engine/media.h"
#include "engine/options.h"
#include "engine/pack.h"
#include "engine/stages.h"
#include "models/text/tokenizer.h"
#include "models/text/tokens.h"
#include "models/vae/video/vae.h"
#include "serve.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

using namespace h3;
using check::require;
using layout::Kind;
namespace fs = std::filesystem;

namespace {

void expect_err(const std::function<void()>& fn, std::string_view needle, const std::string& label) {
  const std::string err = check::error_of(fn);
  require(!err.empty(), label + ": expected error, got none");
  require(err.find(needle) != std::string::npos, label + ": expected '" + std::string(needle) + "' in '" + err + "'");
}

void fill_banded_rgb(std::vector<std::uint8_t>& rgb, int w, int h, std::uint8_t border_v, std::uint8_t center_v,
                     bool vertical_bands) {
  rgb.assign(std::size_t(w) * h * 3, border_v);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const bool in_mid = vertical_bands ? (y >= h / 4 && y < 3 * h / 4) : (x >= w / 4 && x < 3 * w / 4);
      if (in_mid) {
        const std::size_t off = (std::size_t(y) * w + x) * 3;
        rgb[off] = rgb[off + 1] = rgb[off + 2] = center_v;
      }
    }
  }
}

void check_center_crop() {
  std::vector<std::uint8_t> tall;
  fill_banded_rgb(tall, 64, 128, 10, 220, true);
  const auto cropped = vae::fit_frames_center_crop(tall.data(), 1, 64, 128, 64, 64);
  require(cropped.size() == std::size_t(64) * 64 * 3, "center crop output size");
  require(cropped[0] > 200 && cropped.back() > 200, "tall -> square center crop drops top/bottom borders");

  std::vector<std::uint8_t> wide;
  fill_banded_rgb(wide, 128, 64, 15, 210, false);
  const auto wcropped = vae::fit_frames_center_crop(wide.data(), 1, 128, 64, 64, 64);
  require(wcropped[0] > 190 && wcropped[(std::size_t(63) * 64 + 63) * 3] > 190,
          "wide -> square center crop drops left/right borders");

  const auto same = vae::fit_frames_center_crop(tall.data(), 1, 64, 128, 64, 128);
  require(same == tall, "center crop identity resize returns exact copy");
}

void check_geometry_and_fail_closed() {
  require(h3_abi_version() == 3u, "C ABI bumped to 3 for extended h3_inputs");
  std::vector<std::uint8_t> ff(std::size_t(128) * 72 * 3, 50);
  std::vector<std::uint8_t> lf(std::size_t(64) * 64 * 3, 80);
  std::vector<std::uint8_t> cv(std::size_t(10) * 64 * 64 * 3, 90);
  std::vector<float> ca(std::size_t(48000) * 2, 0.05f);

  h3_inputs in{};
  in.first_frame = ff.data(), in.first_frame_width = 128, in.first_frame_height = 72;
  in.prompt = "test";
  engine::PackSettings ps;
  const engine::Geometry gf = engine::geometry(in, ps);
  require(gf.frames == 73 && gf.width > gf.height && gf.width % 32 == 0 && gf.height % 32 == 0,
          "first_frame infers landscape canvas and 73 frames");

  // cond_video aligns 10 down to 5 and rejects frame-0 collision with first_frame
  in.width = 64, in.height = 64, in.frames = 22;
  in.cond_video = cv.data(), in.cond_frames = 10, in.cond_width = 64, in.cond_height = 64, in.cond_fps = 24.f;
  expect_err([&] { (void)engine::geometry(in, ps); }, "frame 0", "first_frame + frame-0 cond_video rejected");

  // Negative cond_frame_idx resolves from target frames and rejects overlap with last_frame
  in.first_frame = nullptr, in.first_frame_width = 0, in.first_frame_height = 0;
  in.cond_frame_idx = -5;  // 22 - 5 = 17, covers 17..21
  const engine::Geometry g_tail = engine::geometry(in, ps);
  require(g_tail.cond_video_frames == 5 && g_tail.cond_video_frame_idx == 17, "negative cond_frame_idx resolves from end");

  in.last_frame = lf.data(), in.last_frame_width = 64, in.last_frame_height = 64;
  expect_err([&] { (void)engine::geometry(in, ps); }, "final frame", "cond_video overlapping last_frame rejected");

  // T2I still image rejects temporal/audio hard conditioning
  in.cond_video = nullptr, in.cond_frames = 0, in.cond_width = 0, in.cond_height = 0, in.cond_frame_idx = 0;
  in.frames = 1;
  expect_err([&] { (void)engine::geometry(in, ps); }, "frames >= 5", "frames=1 rejects last_frame");

  // Ultra-short cond_audio (<25 ms) fails closed
  in.frames = 22, in.last_frame = nullptr, in.last_frame_width = 0, in.last_frame_height = 0;
  in.cond_audio = ca.data(), in.cond_audio_samples = 100, in.cond_audio_rate = 48000, in.cond_audio_channels = 2;
  expect_err([&] { (void)engine::geometry(in, ps); }, "25 ms", "short cond_audio rejected");

  // Keyframe count and partial-forced cond_audio continuation helpers
  in.cond_audio_samples = 24000;
  in.first_frame = ff.data(), in.first_frame_width = 128, in.first_frame_height = 72;
  in.last_frame = lf.data(), in.last_frame_width = 64, in.last_frame_height = 64;
  const engine::Geometry g_partial = engine::geometry(in, ps);
  require(g_partial.cond_keyframe_count == 2, "keyframe count is 2 when first_frame and last_frame present");
  require(engine::is_partial_forced_cond_audio(in, g_partial, engine::AudioMode::forced),
          "partial forced cond_audio detected when cond_audio_t < audio_t");
  require(!engine::is_partial_forced_cond_audio(in, g_partial, engine::AudioMode::generate),
          "generate mode is not partial forced");
}

void check_all_8_slots_pack_and_rope() {
  std::vector<std::uint8_t> ff(std::size_t(64) * 64 * 3, 1);
  std::vector<std::uint8_t> lf(std::size_t(64) * 64 * 3, 2);
  std::vector<std::uint8_t> s0(std::size_t(64) * 64 * 3, 3);
  std::vector<std::uint8_t> s1(std::size_t(64) * 64 * 3, 4);
  std::vector<std::uint8_t> guide_rgb(std::size_t(22) * 64 * 64 * 3, 5);
  std::vector<float> ref_pcm(std::size_t(24000) * 2, 0.1f);
  std::vector<float> cond_pcm(std::size_t(12000) * 2, 0.2f);
  std::array<h3_picture, 2> sheets = {{{s0.data(), 64, 64, 0.0}, {s1.data(), 64, 64, 0.0}}};

  h3_inputs in{};
  in.first_frame = ff.data(), in.first_frame_width = 64, in.first_frame_height = 64;
  in.last_frame = lf.data(), in.last_frame_width = 64, in.last_frame_height = 64;
  in.sheets = sheets.data(), in.sheet_count = 2;
  in.guide = guide_rgb.data(), in.guide_frames = 22, in.guide_width = 64, in.guide_height = 64, in.guide_fps = 24.f;
  in.audio = ref_pcm.data(), in.audio_samples = 24000, in.audio_rate = 48000, in.audio_channels = 2;
  in.cond_audio = cond_pcm.data(), in.cond_audio_samples = 12000, in.cond_audio_rate = 48000, in.cond_audio_channels = 2;
  in.prompt = "test";
  in.width = 64, in.height = 64, in.frames = 22, in.seed = 77;

  engine::PackSettings ps;
  ps.audio_mode = engine::AudioMode::generate;
  ps.visual_aug = 1.0f;
  ps.audio_aug = 1.0f;
  ps.knots = {1.f, 0.5f, 0.f};

  const engine::Geometry g = engine::geometry(in, ps);
  require(g.frames == 22 && g.video_t == 7 && g.audio_t == 37 && g.cond_audio_t == 10 && g.reference_t == 20,
          "all-8 geometry checks");

  const int sh_rows = (g.sheet_height / 32) * (g.sheet_width / 32);
  const int tgt_rows = (g.height / 32) * (g.width / 32);
  const int g_t = engine::latent_frames(g.guide_frames);
  const int g_rows = (g.guide_height / 32) * (g.guide_width / 32);

  engine::Encoded enc{};
  enc.prompt.tags.assign(8, 1);
  enc.prompt.states.assign(std::size_t(8) * model::text_dim, __nv_bfloat16(0.f));
  enc.first_frame = engine::CondFrame{
      std::vector<float>(std::size_t(24) * 1 * (g.height / 16) * (g.width / 16), 0.11f), 1, g.height / 16, g.width / 16, 0};
  enc.last_frame = engine::CondFrame{
      std::vector<float>(std::size_t(24) * 1 * (g.height / 16) * (g.width / 16), 0.22f), 1, g.height / 16, g.width / 16, 21};
  enc.sheets.push_back({std::vector<float>(std::size_t(24) * (g.sheet_height / 16) * (g.sheet_width / 16), 0.33f),
                        g.sheet_height / 16, g.sheet_width / 16, {}});
  enc.sheets.push_back({std::vector<float>(std::size_t(24) * (g.sheet_height / 16) * (g.sheet_width / 16), 0.44f),
                        g.sheet_height / 16, g.sheet_width / 16, {}});
  enc.guide = {std::vector<float>(std::size_t(24) * g_t * (g.guide_height / 16) * (g.guide_width / 16), 0.55f), g_t,
               g.guide_height / 16, g.guide_width / 16, {}};
  enc.cond_audio.assign(std::size_t(64) * g.cond_audio_t, 0.66f);
  enc.cond_audio_t = g.cond_audio_t;
  enc.sound.reference_t = g.reference_t;
  enc.sound.reference.assign(std::size_t(64) * g.reference_t, 0.77f);

  const model::Request r = engine::pack(enc, in, ps);
  const Kind want_kinds[] = {Kind::text, Kind::cond, Kind::cond, Kind::cond_audio, Kind::ref_img,
                             Kind::ref_img, Kind::ref_audio, Kind::ref_img, Kind::audio, Kind::video};
  require(r.layout.segments.size() == 10, "exact 10 segments when guide + ref_audio + 2 sheets + ff + lf + cond_audio");
  for (std::size_t i = 0; i < 10; ++i)
    require(r.layout.segments[i].kind == want_kinds[i], "segment order matches phase monotonicity at " + std::to_string(i));

  // Verify RoPE target_cursor and first/last/cond_audio temporal positions
  const double guide_span = (5.0 / 3.0) * 22.0;  // 1+4+4+4+4+1+4 = 22 pixel frames across 7 latents
  const double target_cursor = 8.0 + 2.0 + std::max(double(g.reference_t), guide_span);
  const auto row_t = [&](int logical_seg_idx) {
    const int er = r.layout.engine_row[r.layout.segments[logical_seg_idx].begin];
    return r.layout.positions[std::size_t(er) * 3];
  };
  require(std::abs(row_t(1) - target_cursor) < 1e-9, "first_frame RoPE t == target_cursor");
  require(std::abs(row_t(2) - (target_cursor + (5.0 / 3.0) * 21.0)) < 1e-9,
          "last_frame RoPE t == target_cursor + 5/3 * (frames - 1)");
  require(std::abs(row_t(3) - target_cursor) < 1e-9, "cond_audio RoPE t == target_cursor");
  require(std::abs(row_t(9) - target_cursor) < 1e-9, "target video RoPE t == target_cursor");

  // Verify layout ref_video range covers guide (not 0..0!) when cond + guide + sheet coexist
  require(r.layout.ref_video_end - r.layout.ref_video_begin == g_t * g_rows,
          "ref_video_begin/end covers guide when cond + guide + sheet coexist");

  // Verify cond_video and cond_audio packed strictly in layout.segments order
  const int ff_rows = tgt_rows, lf_rows = tgt_rows;
  const int expected_cv_rows = ff_rows + lf_rows + 2 * sh_rows + g_t * g_rows;
  require(r.cond_video.size() == std::size_t(expected_cv_rows) * 96, "cond_video exact row count");
  require(std::abs(r.cond_video[0] - 0.11f) < 1e-6f, "cond_video slot 0 is first_frame");
  require(std::abs(r.cond_video[std::size_t(ff_rows) * 96] - 0.22f) < 1e-6f, "cond_video slot 1 is last_frame");
  require(std::abs(r.cond_video[std::size_t(ff_rows + lf_rows) * 96] - 0.33f) < 1e-6f, "cond_video slot 2 is sheet 0");
  require(std::abs(r.cond_video[std::size_t(ff_rows + lf_rows + sh_rows) * 96] - 0.44f) < 1e-6f,
          "cond_video slot 3 is sheet 1");
  require(std::abs(r.cond_video[std::size_t(ff_rows + lf_rows + 2 * sh_rows) * 96] - 0.55f) < 1e-6f,
          "cond_video slot 4 is guide");

  require(r.cond_audio.size() == std::size_t(g.cond_audio_t + g.reference_t) * 64, "cond_audio exact row count");
  require(std::abs(r.cond_audio[0] - 0.66f) < 1e-6f, "cond_audio slot 0 is cond_audio");
  require(std::abs(r.cond_audio[std::size_t(g.cond_audio_t) * 64] - 0.77f) < 1e-6f,
          "cond_audio slot 1 is ref_audio");

  // Forced audio using cond_audio alone (no ref audio): prefix masked 0, tail masked 1
  h3_inputs forced_in{};
  forced_in.cond_audio = cond_pcm.data(), forced_in.cond_audio_samples = 12000, forced_in.cond_audio_rate = 48000,
  forced_in.cond_audio_channels = 2;
  forced_in.prompt = "test";
  forced_in.width = 64, forced_in.height = 64, forced_in.frames = 22;
  engine::PackSettings ps_forced = ps;
  ps_forced.audio_mode = engine::AudioMode::forced;
  engine::Encoded forced_enc{};
  forced_enc.prompt = enc.prompt;
  forced_enc.cond_audio.assign(std::size_t(64) * 10, 0.5f);
  forced_enc.cond_audio_t = 10;
  const model::Request r_forced = engine::pack(forced_enc, forced_in, ps_forced);
  require(r_forced.mask_audio.size() == std::size_t(64) * 37, "forced cond_audio sets per-frame mask_audio");
  require(r_forced.mask_audio[0] == 0.f && r_forced.mask_audio[9] == 0.f && r_forced.mask_audio[10] == 1.f,
          "forced cond_audio locks prefix steps 0..9 and leaves tail unmasked");
  require(std::abs(r_forced.clean_audio[0] - 0.5f * r_forced.audio_scale) < 1e-5f,
          "forced cond_audio scales clean_audio by audio_scale");

  // Stage-2 pack_with_geometry re-encodes first_frame/last_frame at Stage-2 resolution and preserves cond_audio
  engine::Geometry g2 = g;
  g2.width = 128, g2.height = 96;
  engine::Encoded enc2 = enc;
  enc2.first_frame = engine::CondFrame{std::vector<float>(std::size_t(24) * 1 * 6 * 8, 0.88f), 1, 6, 8, 0};
  enc2.last_frame = engine::CondFrame{std::vector<float>(std::size_t(24) * 1 * 6 * 8, 0.99f), 1, 6, 8, 21};
  std::vector<float> clean_v2(std::size_t(24) * g2.video_t * 6 * 8, 0.1f);
  std::vector<float> clean_a2(std::size_t(64) * g2.audio_t, 0.2f);
  const model::Request r2 = engine::pack_with_geometry(enc2, g2, in, ps, {.clean_video = clean_v2, .clean_audio = clean_a2});
  require(r2.video_h == 6 && r2.video_w == 8 && std::abs(r2.cond_video[0] - 0.88f) < 1e-6f,
          "Stage-2 preserves Stage-2-resolution cond_video");
  require(r2.cond_audio.size() == r.cond_audio.size(), "Stage-2 preserves cond_audio");

  // Windowed MultiDiffusion fails closed when hard conditioning is present
  const engine::WindowPlan wp = engine::plan_windows(g.video_t, g.audio_t, g.reference_t, 5, 0, 0, g.height / 16, g.width / 16);
  expect_err([&] { (void)engine::pack_windows(enc, in, ps, wp, false); }, "first_frame",
             "pack_windows fails closed on hard conditioning");
}

void check_cache_invalidation() {
  std::vector<std::uint8_t> ff(std::size_t(64) * 64 * 3, 10);
  std::vector<std::uint8_t> lf(std::size_t(64) * 64 * 3, 20);
  std::vector<std::uint8_t> cv(std::size_t(5) * 64 * 64 * 3, 30);
  std::vector<float> ca(std::size_t(24000) * 2, 0.25f);
  std::vector<std::uint8_t> sh(std::size_t(64) * 64 * 3, 40);

  struct Counts { int p = 0, s = 0, cv = 0, ca = 0; } c;
  engine::Encoders enc;
  enc.prompt = [&](const h3_inputs&, const engine::Geometry&) {
    ++c.p;
    return engine::Prompt{std::vector<__nv_bfloat16>(std::size_t(4) * model::text_dim, __nv_bfloat16(0.f)), {1, 1, 1, 1}};
  };
  enc.sheets = [&](const h3_inputs&, const engine::Geometry& g) {
    ++c.s;
    return std::vector<engine::Sheet>{
        {std::vector<float>(std::size_t(24) * (g.sheet_height / 16) * (g.sheet_width / 16), 0.f), g.sheet_height / 16,
         g.sheet_width / 16, {}}};
  };
  enc.cond_video = [&](const h3_inputs&, const engine::Geometry& g) {
    ++c.cv;
    return engine::CondVideoEncoded{
        engine::CondFrame{std::vector<float>(std::size_t(24) * 1 * 4 * 4, 0.1f), 1, 4, 4, 0},
        engine::CondFrame{std::vector<float>(std::size_t(24) * 2 * 4 * 4, 0.2f), 2, 4, 4, 1},
        engine::CondFrame{std::vector<float>(std::size_t(24) * 1 * 4 * 4, 0.3f), 1, 4, 4, g.frames - 1}};
  };
  enc.cond_audio = [&](const h3_inputs&, const engine::Geometry& g) {
    ++c.ca;
    return engine::CondAudioEncoded{std::vector<float>(std::size_t(64) * g.cond_audio_t, 0.4f), g.cond_audio_t};
  };

  engine::Cache cache("id", enc);
  h3_inputs in{};
  in.sheet = sh.data(), in.sheet_width = 64, in.sheet_height = 64;
  in.first_frame = ff.data(), in.first_frame_width = 64, in.first_frame_height = 64;
  in.last_frame = lf.data(), in.last_frame_width = 64, in.last_frame_height = 64;
  in.cond_video = cv.data(), in.cond_frames = 5, in.cond_width = 64, in.cond_height = 64, in.cond_frame_idx = 1;
  in.cond_audio = ca.data(), in.cond_audio_samples = 24000, in.cond_audio_rate = 48000, in.cond_audio_channels = 2;
  in.prompt = "hello";
  in.width = 64, in.height = 64, in.frames = 22;

  const engine::Geometry g = engine::geometry(in, engine::PackSettings{});
  const auto r1 = cache.refresh(in, g);
  require(!r1.is_hit && c.p == 1 && c.s == 1 && c.cv == 1 && c.ca == 1, "cold cache encodes all");
  const auto r2 = cache.refresh(in, g);
  require(r2.is_hit && c.p == 1 && c.s == 1 && c.cv == 1 && c.ca == 1, "warm cache hits all");

  // Change cond_audio -> only cond_audio misses
  ca[0] = 0.99f;
  const auto r3 = cache.refresh(in, g);
  require(!r3.is_hit && c.p == 1 && c.s == 1 && c.cv == 1 && c.ca == 2, "cond_audio change misses only cond_audio");

  // Change cond_video -> only cond_video misses (prompt stays hit)
  cv[0] = 200;
  const auto r4 = cache.refresh(in, g);
  require(!r4.is_hit && c.p == 1 && c.s == 1 && c.cv == 2 && c.ca == 2, "cond_video change misses only cond_video");

  // Change first_frame -> prompt + cond_video miss, sheet + cond_audio stay hit
  ff[0] = 200;
  const auto r5 = cache.refresh(in, g);
  require(!r5.is_hit && c.p == 2 && c.s == 1 && c.cv == 3 && c.ca == 2, "first_frame change invalidates prompt & cond_video");
}

void check_json_and_tokens() {
  const cli::RenderJob job = cli::parse_render_json(
      R"({"refs":["/s.png"],"first_frame":"/ff.png","last_frame":"/lf.png","cond_video":"/cv.mp4","cond_frames":5,"cond_frame_idx":-5,"cond_tail":true,"cond_audio":"/ca.wav","prompt":"hi","out":"/o.mp4"})");
  require(job.first_frame == "/ff.png" && job.last_frame == "/lf.png" && job.cond_video == "/cv.mp4" &&
              job.cond_frames == 5 && job.cond_frame_idx == -5 && job.cond_tail && job.cond_audio == "/ca.wav",
          "serve JSON parses orthogonal conditioning fields");

  expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","cond_frames":5})"); },
             "cond_video", "cond_frames without cond_video rejected");
  expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","cond_tail":true,"cond_video":"/cv.mp4"})"); },
             "cond_frames", "cond_tail without positive cond_frames rejected");
  expect_err([] { (void)cli::parse_render_json(R"({"prompt":"x","out":"/o.mp4","cond_frames":-1,"cond_video":"/cv.mp4"})"); },
             "cond_frames", "negative cond_frames rejected");

  const fs::path tok_dir =
      fs::path(__FILE__).parent_path().parent_path().parent_path() / "assets" / "qwen2-tokenizer";
  if (fs::exists(tok_dir)) {
    const text_encoder::Tokenizer tok(tok_dir);
    const text_encoder::Picture sh{nullptr, 64, 64};
    const text_encoder::Picture kf0{nullptr, 64, 64};
    const text_encoder::Picture kf1{nullptr, 64, 64};
    const text_encoder::Tokens head = text_encoder::present(tok, sh);
    const text_encoder::Clip clip{.prompt = "Action <Picture 1>", .keyframes = {kf0, kf1},
                                    .guide = {text_encoder::Picture{nullptr, 64, 64},
                                              text_encoder::Picture{nullptr, 64, 64}},
                                    .has_soundtrack = true};
    const text_encoder::Tokens tail = text_encoder::present(tok, clip, int(head.ids.size()), head.next, 2);
    // head has 1 sheet span (0); tail has 2 keyframe spans (0,0) + 1 guide span (1)
    require(tail.span_is_video.size() == 3 && tail.span_is_video[0] == 0 && tail.span_is_video[1] == 0 &&
                tail.span_is_video[2] == 1,
            "tokens span_is_video distinguishes keyframe images from video guide spans");
    const auto p2_ids = tok.encode("<Picture 2>: ");
    require(tail.ids.size() >= p2_ids.size() &&
                std::equal(p2_ids.begin(), p2_ids.end(), tail.ids.begin()),
            "keyframe after 1 sheet starts at <Picture 2>");
  }
}

}  // namespace

int main() {
  return check::run("engine_omni_cond", [] {
    check_center_crop();
    check_geometry_and_fail_closed();
    check_all_8_slots_pack_and_rope();
    check_cache_invalidation();
    check_json_and_tokens();
  });
}
