// CPU unit tests for Stage-2 1080p refinement helpers: beta/beta57/native_flow/extend_intermediate_sigmas,
// pack_with_geometry (partial-denoise clean_video & clean_audio), resize_frames_lanczos, and Stage-2 CLI/JSON options.
#include "check.h"
#include "core/os.h"
#include "engine/options.h"
#include "engine/pack.h"
#include "engine/stages.h"
#include "models/vae/video/vae.h"
#include "serve.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

using namespace h3;
using check::require;

namespace {

void expect_err(const std::function<void()>& fn, std::string_view needle, const std::string& label) {
  const std::string err = check::error_of(fn);
  require(!err.empty(), label + ": expected error, got none");
  require(err.find(needle) != std::string::npos, label + ": expected '" + std::string(needle) + "' in '" + err + "'");
}

}  // namespace

int main() {
  return check::run("engine_twostage", [] {
    // 1. Exact ComfyUI BasicScheduler(beta, steps=4, denoise=0.20) on shift=12.0
    {
      const std::vector<float> sigs =
          engine::build_sigmas(model::Sampler::euler, engine::Scheduler::beta, 4, 12.0f, 0.20f);
      const float want[] = {0.62944162f, 0.50376749f, 0.33907652f, 0.14558059f, 0.0f};
      require(sigs.size() == 5, "beta 4-step denoise=0.20 produces 5 sigmas");
      for (std::size_t i = 0; i < 5; ++i)
        require(std::abs(sigs[i] - want[i]) < 2e-5f,
                "beta sigma[" + std::to_string(i) + "] got " + std::to_string(sigs[i]));
    }

    // 2. Stage-1 native_flow 8-step (shift=12.0) + ExtendIntermediateSigmas(steps=1 is no-op; steps=2 cosine interpolates)
    {
      const std::vector<float> nf8 =
          engine::build_sigmas(model::Sampler::euler, engine::Scheduler::native_flow, 8, 12.0f, 1.0f);
      const float want8[] = {1.0f, 0.98823529f, 0.97297299f, 0.95238096f, 0.92307693f, 0.87804878f, 0.8f, 0.63157892f, 0.0f};
      require(nf8.size() == 9, "native_flow 8-step size");
      for (std::size_t i = 0; i < 9; ++i)
        require(std::abs(nf8[i] - want8[i]) < 1e-5f, "native_flow sigma[" + std::to_string(i) + "]");

      const std::vector<float> ext1 = engine::extend_intermediate_sigmas(nf8, {1, 0.65f, 0.f, engine::ExtendSpacing::cosine});
      require(ext1 == nf8, "ExtendIntermediateSigmas(steps=1) must be identity");

      const std::vector<float> ext2 = engine::extend_intermediate_sigmas(nf8, {2, 0.65f, 0.f, engine::ExtendSpacing::cosine});
      require(ext2.size() == 10 && std::abs(ext2[7] - want8[7]) < 1e-5f && ext2[8] > 0.f && ext2[8] < want8[7] && ext2[9] == 0.f,
              "ExtendIntermediateSigmas(steps=2, start=0.65) interpolates final step only");
      const float mid_cos = static_cast<float>(std::sin(3.14159265358979323846 / 4.0) * (0.0 - double(want8[7])) + double(want8[7]));
      require(std::abs(ext2[8] - mid_cos) < 1e-5f, "ExtendIntermediateSigmas cosine formula mismatch");
    }

    // 3. Scheduler validation & fit_megapixels
    {
      expect_err([] { (void)engine::build_sigmas(model::Sampler::euler, engine::Scheduler::beta, 4, 12.0f, 0.0f); },
                 "denoise", "denoise=0 rejected");
      expect_err([] { (void)engine::build_sigmas(model::Sampler::euler, engine::Scheduler::beta, 4, 12.0f, 1.5f); },
                 "denoise", "denoise>1 rejected");
      expect_err([] { (void)engine::build_sigmas(model::Sampler::piflow, engine::Scheduler::native_flow, 4, 12.0f, 0.5f); },
                 "piflow", "piflow partial denoise rejected");
      const std::vector<float> b57 =
          engine::build_sigmas(model::Sampler::euler, engine::Scheduler::beta57, 4, 12.0f, 0.20f);
      require(b57.size() == 5 && b57.front() > 0.f && b57.front() < 1.f && b57.back() == 0.f, "beta57 monotonic tail");

      const auto [w2, h2] = engine::fit_megapixels(16, 9, 2.0, 32);
      require(w2 == 1920 && h2 == 1088, "2.0 MP 16:9 rounds to 1920x1088");
    }

    // 4. pack_with_geometry with clean_video + clean_audio & partial sigma[0] < 1.0
    {
      std::vector<std::uint8_t> sheet_rgb(std::size_t(64) * 64 * 3, 96);
      std::vector<float> audio_pcm(std::size_t(48000) * 2, 0.01f);
      h3_inputs in{};
      in.sheet = sheet_rgb.data(), in.sheet_width = 64, in.sheet_height = 64;
      in.audio = audio_pcm.data(), in.audio_samples = 48000, in.audio_rate = 48000, in.audio_channels = 2;
      in.prompt = "test";
      in.width = 64, in.height = 64, in.frames = 5, in.seed = 6102;

      engine::PackSettings ps1;
      ps1.audio_mode = engine::AudioMode::generate;
      const engine::Geometry g1 = engine::geometry(in, ps1);
      engine::Encoded enc{};
      enc.prompt.tags.assign(4, 1);
      enc.prompt.states.assign(std::size_t(4) * model::text_dim, __nv_bfloat16(0.f));
      enc.sheet = {std::vector<float>(std::size_t(24) * (g1.sheet_height / 16) * (g1.sheet_width / 16), 0.5f),
                   g1.sheet_height / 16, g1.sheet_width / 16, {}};
      enc.sound.reference_t = g1.reference_t;
      enc.sound.reference.assign(std::size_t(32) * 2 * g1.reference_t, 0.2f);

      engine::Geometry g2 = g1;
      g2.width = 128, g2.height = 96;
      engine::PackSettings ps2 = ps1;
      ps2.sampler = model::Sampler::euler;
      ps2.scheduler = engine::Scheduler::beta;
      ps2.denoise = 0.20f;
      ps2.shift_video = 12.0f, ps2.shift_audio = 3.0f;
      ps2.knots = engine::build_sigmas(ps2.sampler, ps2.scheduler, 4, ps2.shift_video, ps2.denoise);

      const std::size_t v_floats = std::size_t(model::latent_channels) * g2.video_t * (g2.height / 16) * (g2.width / 16);
      const std::size_t a_floats = std::size_t(model::audio_in) * model::audio_streams * g2.audio_t;
      std::vector<float> clean_v(v_floats, 0.25f), clean_a(a_floats, -0.5f);

      const model::Request r2 = engine::pack_with_geometry(enc, g2, in, ps2, {.clean_video = clean_v, .clean_audio = clean_a});
      require(r2.video_w == 8 && r2.video_h == 6 && r2.audio_scale == 4.0f, "Stage-2 target geometry & audio_scale");
      require(r2.mask_video.empty() && r2.mask_audio.empty(), "Stage-2 generate keeps video & audio unmasked");
      const float s0 = r2.sigmas.front();
      for (std::size_t i = 0; i < std::min<std::size_t>(v_floats, 256); ++i) {
        const float want = s0 * r2.noise_video[i] + (1.f - s0) * clean_v[i];
        require(std::abs(r2.video[i] - want) < 1e-5f, "Stage-2 noise_scaling video formula");
      }
      for (std::size_t i = 0; i < std::min<std::size_t>(a_floats, 256); ++i) {
        const float want = s0 * r2.noise_audio[i] + (1.f - s0) * (clean_a[i] * r2.audio_scale);
        require(std::abs(r2.audio[i] - want) < 1e-5f, "Stage-2 noise_scaling audio formula (with audio_scale)");
      }
      expect_err([&] {
        std::vector<float> bad_v(10, 0.f);
        (void)engine::pack_with_geometry(enc, g2, in, ps2, {.clean_video = bad_v, .clean_audio = clean_a});
      }, "clean_video", "mismatched clean_video throws");
    }

    // 5. vae::resize_frames_lanczos preserves constant color & exact copy
    {
      const std::vector<std::uint8_t> solid(std::size_t(3) * 32 * 48 * 3, 173);
      const auto same = vae::resize_frames_lanczos(solid.data(), 3, 48, 32, 48, 32);
      require(same == solid, "identity resize_frames_lanczos is exact copy");
      const auto up = vae::resize_frames_lanczos(solid.data(), 3, 48, 32, 96, 64);
      require(up.size() == std::size_t(3) * 64 * 96 * 3, "upscaled size match");
      for (std::uint8_t v : up) require(v == 173, "solid-color Lanczos upscale preserves value");
    }

    // 6. CLI options + reset + serve JSON parsing for Stage 2 & schedulers
    {
      const std::vector<std::string_view> pairs = {
          "scheduler=beta57", "denoise=0.75", "extend_steps=2", "extend_start=0.7", "extend_end=0.1", "extend_spacing=sine",
          "stage2_steps=4", "stage2_denoise=0.20", "stage2_sampler=euler", "stage2_scheduler=beta",
          "stage2_size=1920x1088", "stage2_seed=99", "stage2_shift=12/3", "stage2_cfg=1.0",
          "stage2_spark_warmup=0", "stage2_cooldown_s=30",
      };
      const engine::Options opts = engine::parse(pairs);
      require(opts.pack.scheduler == engine::Scheduler::beta57 && std::abs(opts.pack.denoise - 0.75f) < 1e-6f &&
                  opts.pack.extend_sigmas.steps == 2 && opts.pack.extend_sigmas.spacing == engine::ExtendSpacing::sine,
              "Stage-1 scheduler & extend options");
      require(opts.stage2.steps == 4 && std::abs(opts.stage2.denoise - 0.20f) < 1e-6f &&
                  opts.stage2.sampler == model::Sampler::euler && opts.stage2.scheduler == engine::Scheduler::beta &&
                  opts.stage2.width == 1920 && opts.stage2.height == 1088 && opts.stage2.seed == 99u &&
                  opts.stage2.shift_video == 12.f && opts.stage2.shift_audio == 3.f && opts.stage2.cfg_scale == 1.0f &&
                  opts.stage2.spark_warmup.has_value() && std::abs(*opts.stage2.spark_warmup) < 1e-6f &&
                  std::abs(opts.stage2.cooldown_s - 30.0) < 1e-6,
              "Stage-2 options parsed");

      expect_err([] { const std::vector<std::string_view> bad = {"stage2_spark_warmup=1.5"}; (void)engine::parse(bad); },
                 "[0, 1]", "stage2_spark_warmup>1 rejected");
      expect_err([] { const std::vector<std::string_view> bad = {"stage2_cooldown_s=-1"}; (void)engine::parse(bad); },
                 "[0, 600]", "stage2_cooldown_s<0 rejected");

      const std::vector<std::string_view> reset_pairs = {"reset=on"};
      const engine::Options reset = engine::parse(reset_pairs, opts);
      require(reset.stage2.steps == 0 && !reset.stage2.spark_warmup.has_value() && reset.stage2.cooldown_s == 0.0 &&
                  reset.pack.scheduler == engine::Scheduler::native_flow,
              "reset clears Stage-2");

      const cli::RenderJob job = cli::parse_render_json(
          R"({"prompt":"hi","out":"/o.mp4","scheduler":"native_flow","denoise":1.0,"stage2_steps":4,"stage2_denoise":0.2,"stage2_sampler":"euler","stage2_scheduler":"beta","stage2_size":"1920x1088","stage2_seed":-1,"stage2_spark_warmup":0,"stage2_cooldown_s":45})");
      bool has_s2_steps = false, has_s2_size = false, has_s2_seed = false, has_s2_warmup = false, has_s2_cd = false;
      for (const std::string& o : job.options) {
        if (o == "stage2_steps=4") has_s2_steps = true;
        if (o == "stage2_size=1920x1088") has_s2_size = true;
        if (o.starts_with("stage2_seed=")) has_s2_seed = true;
        if (o == "stage2_spark_warmup=0") has_s2_warmup = true;
        if (o == "stage2_cooldown_s=45") has_s2_cd = true;
      }
      require(has_s2_steps && has_s2_size && has_s2_seed && has_s2_warmup && has_s2_cd,
              "serve JSON forwards Stage-2 fields cleanly");
    }

    // 7. Steppe H3 options + fps + reset + mutual exclusions + serve JSON forwarding
    {
      const std::vector<std::string_view> pairs = {
          "steppe_upscale=on", "steppe-spatial=off", "steppe_temporal=on", "steppe_model=custom_steppe.safetensors",
          "steppe_steps=4", "steppe_hff=0.95", "steppe_guidance=1.5", "steppe_negative_hff=0.1",
          "steppe_shift=1.0", "steppe_noise_scale=0.8", "steppe_seed=777", "steppe_temporal_window=12",
          "steppe_temporal_context=3", "fps=16",
      };
      const engine::Options opts = engine::parse(pairs);
      require(opts.steppe.upscale && !opts.steppe.spatial && opts.steppe.temporal &&
                  opts.steppe.model == "custom_steppe.safetensors" && opts.steppe.steps == 4 &&
                  std::abs(opts.steppe.hff - 0.95f) < 1e-6f && std::abs(opts.steppe.guidance - 1.5f) < 1e-6f &&
                  std::abs(opts.steppe.negative_hff - 0.1f) < 1e-6f &&
                  std::abs(opts.steppe.shift - 1.0f) < 1e-6f &&
                  std::abs(opts.steppe.noise_scale - 0.8f) < 1e-6f && opts.steppe.seed == 777u &&
                  opts.steppe.temporal_window == 12 && opts.steppe.temporal_context == 3 &&
                  std::abs(opts.fps - 16.0) < 1e-9,
              "Steppe & fps options parsed");

      // Null HFF and auto seed/shift/noise_scale
      const std::vector<std::string_view> auto_pairs = {
          "steppe_upscale=on", "steppe_hff=null", "steppe_negative_hff=-1", "steppe_shift=auto",
          "steppe_noise_scale=auto", "steppe_seed=auto",
      };
      const engine::Options auto_opts = engine::parse(auto_pairs, opts);
      require(auto_opts.steppe.hff < 0.0f && auto_opts.steppe.negative_hff < 0.0f &&
                  auto_opts.steppe.shift == 0.0f && auto_opts.steppe.noise_scale < 0.0f &&
                  !auto_opts.steppe.seed.has_value(),
              "Steppe null HFF & auto overrides parsed");

      // Mutual exclusions & bounds
      expect_err([] { const std::vector<std::string_view> bad = {"steppe_upscale=on", "stage2_steps=4"}; (void)engine::parse(bad); },
                 "stage2_steps", "steppe_upscale + stage2_steps rejected");
      expect_err([] { const std::vector<std::string_view> bad = {"steppe_upscale=on", "steppe_spatial=off", "steppe_temporal=off"}; (void)engine::parse(bad); },
                 "steppe_spatial", "spatial=off & temporal=off rejected");
      expect_err([] { const std::vector<std::string_view> bad = {"steppe_hff=1.5"}; (void)engine::parse(bad); },
                 "1", "steppe_hff > 1 rejected");
      expect_err([] { const std::vector<std::string_view> bad = {"steppe_guidance=0"}; (void)engine::parse(bad); },
                 "positive", "steppe_guidance <= 0 rejected");
      expect_err([] { const std::vector<std::string_view> bad = {"steppe_temporal_context=0"}; (void)engine::parse(bad); },
                 "1", "steppe_temporal_context < 1 rejected");
      expect_err([] { const std::vector<std::string_view> bad = {"fps=0"}; (void)engine::parse(bad); },
                 "positive", "fps <= 0 rejected");

      // reset=on clears Steppe & fps
      const std::vector<std::string_view> reset_pairs = {"reset=on"};
      const engine::Options reset = engine::parse(reset_pairs, opts);
      require(!reset.steppe.upscale && reset.steppe.spatial && !reset.steppe.temporal && reset.steppe.model.empty() &&
                  reset.steppe.hff < 0.0f && std::abs(reset.fps - 24.0) < 1e-9,
              "reset clears Steppe and fps");

      // Serve JSON forwarding (JSON null is treated as omitted/default by JsonReader)
      const cli::RenderJob job = cli::parse_render_json(
          R"({"prompt":"hi","out":"/o.mp4","steppe_upscale":true,"steppe_spatial":true,"steppe_temporal":true,"steppe_model":"m.safetensors","steppe_steps":4,"steppe_hff":0.95,"steppe_guidance":1.0,"steppe_negative_hff":"null","steppe_shift":1.0,"steppe_noise_scale":"auto","steppe_seed":-1,"steppe_temporal_window":15,"steppe_temporal_context":2,"fps":24})");
      auto has_opt = [&](std::string_view target) {
        for (const std::string& o : job.options) if (o == target) return true;
        return false;
      };
      std::string joined;
      for (const std::string& o : job.options) {
        if (!joined.empty()) joined += ",";
        joined += o;
      }
      require(has_opt("steppe_upscale=on") && has_opt("steppe_spatial=on") && has_opt("steppe_temporal=on") &&
                  has_opt("steppe_model=m.safetensors") && has_opt("steppe_steps=4") &&
                  has_opt("steppe_hff=0.95") && has_opt("steppe_guidance=1.0") &&
                  has_opt("steppe_negative_hff=null") && has_opt("steppe_shift=1.0") &&
                  has_opt("steppe_noise_scale=auto") && has_opt("steppe_seed=auto") &&
                  has_opt("steppe_temporal_window=15") && has_opt("steppe_temporal_context=2") &&
                  has_opt("fps=24"),
              "serve JSON forwards Steppe and fps fields cleanly: got [" + joined + "]");
      const cli::RenderJob null_neg = cli::parse_render_json(R"({"prompt":"hi","out":"/o.mp4","steppe_negative_hff":null})");
      require(null_neg.options.empty(), "JSON null leaves steppe_negative_hff at default");
    }

    // 8. --request replay preset boundary: parse_options_with_default_preset mirrors engine auto-preset + reset
    {
      namespace fs = std::filesystem;
      const fs::path root = check::scratch("twostage_preset_boundary_" + std::to_string(h3::os::process_id()));
      fs::remove_all(root);
      fs::create_directories(root / "bin");
      fs::create_directories(root / "presets");
      {
        std::ofstream(root / "presets" / "default.txt")
            << "checkpoint=auto.safetensors\nsteppe_upscale=on\nsteppe_spatial=on\nsteppe_temporal=off\n";
      }
      const fs::path custom_preset = root / "custom.txt";
      {
        std::ofstream(custom_preset) << "checkpoint=custom.safetensors\nsteppe_upscale=off\n";
      }
      const fs::path exe_dir = root / "bin";

      // No preset / no checkpoint -> auto-loads default.txt (including steppe_upscale=on)
      const engine::Options auto_loaded = engine::parse_options_with_default_preset({}, exe_dir);
      require(auto_loaded.steppe.upscale && auto_loaded.steppe.spatial && !auto_loaded.steppe.temporal,
              "parse_options_with_default_preset loads default.txt Steppe flags");

      // Explicit checkpoint skips default.txt
      const std::vector<std::string_view> with_ckpt = {"checkpoint=explicit.safetensors"};
      const engine::Options ckpt_only = engine::parse_options_with_default_preset(with_ckpt, exe_dir);
      require(!ckpt_only.steppe.upscale, "explicit checkpoint suppresses auto default.txt");

      // reset=on after custom preset restores default.txt auto-loading when no preset/ckpt follows reset
      const std::string custom_arg = "preset=" + custom_preset.string();
      const std::vector<std::string_view> reset_after_preset = {custom_arg, "reset=on"};
      const engine::Options reset_auto = engine::parse_options_with_default_preset(reset_after_preset, exe_dir);
      require(reset_auto.steppe.upscale && reset_auto.checkpoint == "auto.safetensors",
              "reset=on after custom preset re-enables default.txt");

      fs::remove_all(root);
    }
  });
}
