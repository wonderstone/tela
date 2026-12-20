#include "check.h"
#include "engine/options.h"
#include "serve.h"

#include <initializer_list>
#include <string_view>
#include <utility>
#include <vector>

using namespace h3;
using check::require;
using lms_upscaler::Precision;

namespace {

engine::Options parse_opts(std::initializer_list<std::string_view> pairs, engine::Options base = {}) {
  return engine::parse(pairs, std::move(base));
}

engine::Options parse_json(std::string_view body) {
  const cli::RenderJob job = cli::parse_render_json(body);
  const std::vector<std::string_view> pairs(job.options.begin(), job.options.end());
  return engine::parse(pairs);
}

void rejects(auto&& call, std::string_view field) {
  const std::string error = check::error_of(call);
  require(error.find(field) != std::string::npos,
          "expected rejection mentioning " + std::string(field) + ", got: " + error);
}

}

int main() {
  return check::run("engine_lms_options", [] {
    const engine::Options defaults;
    require(defaults.latent_upscaler.empty() && defaults.latent_upscaler_chunking &&
                defaults.latent_upscaler_precision == Precision::fp16 && defaults.dwd_decode,
            "LMS and DWD defaults");
    require(model::Request{}.dwd_decode, "sampler request defaults to DWD decode");

    const auto options = parse_opts({"stage2-size=1920x1080", "latent-upscaler=h3_upscaler_lms_v0.1.safetensors",
                                "latent-upscaler-chunking=off", "latent-upscaler-precision=bf16", "stage2-steps=1",
                                "dwd-adapter=pi_dwd.safetensors", "dwd-decode=off"});
    require(options.latent_upscaler == "h3_upscaler_lms_v0.1.safetensors" && !options.latent_upscaler_chunking &&
                options.latent_upscaler_precision == Precision::bf16 && options.stage2.steps == 1 &&
                options.stage2.width == 1920 && options.stage2.height == 1080 && !options.dwd_decode &&
                options.dwd_adapter == "pi_dwd.safetensors",
            "Stage-2 uses requested pixels and toggles DWD decode independently of the adapter");
    const auto overrides = parse_opts({"latent_upscaler_precision=auto", "latent_upscaler_chunking=on", "dwd_decode=on"}, options);
    require(overrides.latent_upscaler_precision == Precision::auto_ && overrides.latent_upscaler_chunking &&
                overrides.dwd_decode && overrides.dwd_adapter == options.dwd_adapter,
            "underscore aliases and independent option overrides");
    require(parse_opts({"latent_upscaler=none", "stage2_steps=0", "stage2_size=off"}, options).latent_upscaler.empty(),
            "clear an inherited LMS relay");
    require(parse_opts({"latent_upscaler_precision=fp32"}).latent_upscaler_precision == Precision::fp32,
            "FP32 modes parse");
    require(parse_opts({"latent_upscaler_precision=fp16"}).latent_upscaler_precision == Precision::fp16,
            "explicit FP16 mode parses");

    rejects([] { (void)parse_opts({"latent-upscaler=model.safetensors"}); }, "stage2-steps");
    rejects([] { (void)parse_opts({"latent-upscaler=model.safetensors", "stage2-steps=1", "steppe-upscale=on"}); }, "steppe-upscale");
    rejects([] { (void)parse_opts({"latent-upscaler="}); }, "latent-upscaler");
    rejects([] { (void)parse_opts({"latent-upscaler-precision=int8"}); }, "latent-upscaler-precision");
    rejects([] { (void)parse_opts({"latent-upscaler-chunking=maybe"}); }, "latent-upscaler-chunking");
    rejects([] { (void)parse_opts({"dwd-decode=maybe"}); }, "dwd-decode");
    rejects([] { (void)parse_opts({"stage2-size=1920x1080", "stage2-steps=1"}); }, "multiples of 32");
    rejects([] { (void)parse_opts({"stage2-width=1920", "stage2-height=1080", "stage2-steps=1"}); }, "multiples of 32");

    const auto json = parse_json(
        R"({"prompt":"hi","out":"/o.mp4","stage2_steps":1,"stage2_width":1920,"stage2_height":1080,"latent_upscaler":"checkpoints/lms.safetensors","latent_upscaler_chunking":false,"latent_upscaler_precision":"auto","dwd_adapter":"pi_dwd.safetensors","dwd_decode":"off"})");
    require(json.latent_upscaler == "checkpoints/lms.safetensors" && !json.latent_upscaler_chunking &&
                json.latent_upscaler_precision == Precision::auto_ && !json.dwd_decode &&
                json.dwd_adapter == options.dwd_adapter && json.stage2.steps == 1 &&
                json.stage2.width == 1920 && json.stage2.height == 1080,
            "Serve forwards LMS and DWD settings through the engine parser");
    require(!parse_json(R"({"prompt":"hi","out":"/o.mp4","dwd_decode":false})").dwd_decode,
            "Serve accepts a boolean for DWD decode");
    rejects([] { (void)parse_json(R"({"prompt":"hi","out":"/o.mp4","latent_upscaler":true})"); }, "latent_upscaler");
    rejects([] { (void)parse_json(R"({"prompt":"hi","out":"/o.mp4","latent_upscaler_chunking":1})"); }, "latent_upscaler_chunking");
    rejects([] { (void)parse_json(R"({"prompt":"hi","out":"/o.mp4","latent_upscaler_precision":"int8"})"); }, "latent_upscaler_precision");
    rejects([] { (void)parse_json(R"({"prompt":"hi","out":"/o.mp4","dwd_decode":{}})"); }, "dwd_decode");
    rejects([] { (void)parse_json(R"({"prompt":"hi","out":"/o.mp4","latent_upscaler":"lms.safetensors"})"); }, "stage2-steps");
  });
}
