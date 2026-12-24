// engine::parse on the real default preset and on every key it owns, plus the h3 CLI parser (--ref, --prompt, --size,
// usage and backward compatibility). No CUDA call is made.
#include "check.h"
#include "core/os.h"
#include "core/parse.h"
#include "doctor.h"
#include "engine/options.h"
#include "h3/engine.h" 

#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace engine = h3::engine;
namespace cli = h3::cli;
namespace plan = h3::plan;
namespace lora = h3::lora;
namespace linear = h3::linear;
namespace attn = h3::attn;
namespace gpu = h3::gpu;
using check::require;
namespace fs = std::filesystem;

namespace {

engine::Options parse(std::vector<std::string_view> pairs, engine::Options options = {}) { return engine::parse(pairs, options); }

void expect_rejected(const char* pair, const char* key) {
  const std::string message = check::error_of([&] { parse({pair}); });
  require(message.find(key) != std::string::npos, std::string(pair) + " must throw naming " + key + ", got \"" + message + "\"");
}

// What a preset file with this text makes parse do; the file is written and removed in the test's working folder.
std::string preset_error(const std::string& text) {
  const std::string file = "engine_options_preset.txt";
  std::ofstream(file) << text;
  const std::string message = check::error_of([&] { parse({"preset=" + file}); });
  fs::remove(file);
  return message;
}

struct CliResult {
  int code = -1;
  std::string output;
};

CliResult run_h3(const fs::path& bin, const std::vector<std::string>& args) {
  std::vector<std::string> argv;
  argv.reserve(args.size() + 1);
  argv.push_back(bin.string());
  argv.insert(argv.end(), args.begin(), args.end());
  h3::os::Process proc(argv, false, true, true);
  const std::vector<std::uint8_t> raw = proc.read_all();
  const int code = proc.finish();
  return {code, std::string(raw.begin(), raw.end())};
}

void expect_cli(const fs::path& bin, const std::vector<std::string>& args, const std::vector<std::string>& needles) {
  const CliResult res = run_h3(bin, args);
  require(res.code == 1, "expected exit 1, got " + std::to_string(res.code) + " output: " + res.output);
  for (const std::string& needle : needles)
    require(res.output.find(needle) != std::string::npos, "expected '" + needle + "' in: " + res.output);
}

void write_bmp32(const fs::path& path) {
  std::array<std::uint8_t, 54> hdr = {'B', 'M', 0x36, 0x0C, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0,
                                      40,  0,   0,    0,    32, 0, 0, 0, 32, 0, 0, 0, 1, 0, 24};
  std::vector<std::uint8_t> pixels(32 * 32 * 3, 127);
  std::ofstream out(path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(hdr.data()), hdr.size());
  out.write(reinterpret_cast<const char*>(pixels.data()), pixels.size());
}

}  // namespace

int main() {
  return check::run("engine_options", [] {
    // The default preset gives its values and leaves everything else at the structs' defaults.
    const fs::path preset = fs::path(__FILE__).parent_path() / "../../presets/default.txt";
    const engine::Options base{}, loaded = parse({"preset=" + preset.string()});
    require(loaded.checkpoint == "Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors", "preset checkpoint");
    require(loaded.loras.size() == 1 && loaded.loras[0].path == "pika_h3_flex_ref2va_v1_bf16.safetensors" && loaded.loras[0].strength == 1.f,
            "preset loras, in order");
    require((loaded.pack.knots == std::vector<float>{1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f}), "preset knots");
    require(loaded.attention.variant == plan::Variant::spark, "preset turns Spark on");
    const plan::Settings plan_defaults;
    require(loaded.models == base.models && loaded.device == 0 && loaded.loras[0].apply == lora::Apply::fold &&
                !loaded.overrides.weights && !loaded.overrides.linear &&
                !loaded.overrides.dense && !loaded.overrides.sparse && !loaded.overrides.residency,
            "preset leaves models, device and the overrides alone");
    require(loaded.pack.sampler == base.pack.sampler && loaded.pack.shift_video == base.pack.shift_video &&
                loaded.pack.shift_audio == base.pack.shift_audio && loaded.pack.megapixels == base.pack.megapixels &&
                loaded.pack.guide_megapixels == base.pack.guide_megapixels && !loaded.pack.sheet_megapixels &&
                loaded.attention.warmup == plan_defaults.warmup && loaded.attention.min_rows == plan_defaults.min_rows &&
                loaded.attention.topk == plan_defaults.topk && loaded.attention.tau == plan_defaults.tau &&
                loaded.attention.reuse_blocks == plan_defaults.reuse_blocks,
            "preset leaves the pack and plan settings at their defaults");
    require(base.attention.variant == plan::Variant::dense, "without the preset attention is dense");
    require(base.pack.guide_megapixels == 0.23 && !base.pack.sheet_megapixels, "default guide and sheet megapixels");
    require(base.text_encoder == "qwen3vl_32b_minimax_h3_int8_convrot.safetensors" &&
                base.video_vae == "minimax_h3_video_vae_fp16.safetensors" &&
                base.video_vae_decode == "minimax_h3_video_vae_int8_convrot.safetensors" &&
                base.audio_vae == "minimax_h3_audio_vae_fp32.safetensors" && base.tokenizer.empty() && base.is_cache,
            "default codec filenames and cache=on");
    const engine::Options codecs = parse({"text_encoder=te.safetensors", "video_vae=enc.safetensors",
                                          "video_vae_decode=dec.safetensors", "audio_vae=aud.safetensors",
                                          "tokenizer=/tmp/tok", "cache=off"});
    require(codecs.text_encoder == "te.safetensors" && codecs.video_vae == "enc.safetensors" &&
                codecs.video_vae_decode == "dec.safetensors" && codecs.audio_vae == "aud.safetensors" &&
                codecs.tokenizer == "/tmp/tok" && !codecs.is_cache,
            "codec path overrides and cache=off");
    expect_rejected("text_encoder=", "text_encoder");
    expect_rejected("video_vae=", "video_vae");
    expect_rejected("video_vae_decode=", "video_vae_decode");
    require(base.vae_decoder == "auto" && parse({"vae_decoder=crisp"}).vae_decoder == "crispvae" &&
                parse({"vae-decoder=STOCK36"}).vae_decoder == "stock36" &&
                parse({"vae_decoder=crispvae", "vae_decoder=auto"}).vae_decoder == "auto",
            "vae_decoder auto / stock36 / crispvae");
    expect_rejected("vae_decoder=sol", "vae_decoder");
    expect_rejected("audio_vae=", "audio_vae");
    expect_rejected("tokenizer=", "tokenizer");
    expect_rejected("cache=maybe", "cache");
    require(!parse({"encode_cache=off"}).is_cache && !parse({"encode-cache=0"}).is_cache &&
                parse({"encode_cache=off", "encode-cache=on"}).is_cache &&
                parse({"encode_cache=off", "encode_cache=1"}).is_cache &&
                parse({"encode_cache=off", "encode_cache"}).is_cache,
            "encode_cache / encode-cache toggle on and off");
    expect_rejected("encode_cache=maybe", "encode_cache");
    expect_rejected("encode-cache=nope", "encode-cache");
    require(base.is_vae_encode_int8 && loaded.is_vae_encode_int8 && engine::CodecPaths{}.is_vae_encode_int8,
            "vae_encode_int8 defaults to true (ConvRot INT8)");
    require(!parse({"vae_encode_int8=off"}).is_vae_encode_int8 && !parse({"vae-encode-int8=0"}).is_vae_encode_int8 &&
                !parse({"vae-encode-int8=false"}).is_vae_encode_int8 &&
                parse({"vae_encode_int8=off", "vae_encode_int8"}).is_vae_encode_int8 &&
                parse({"vae_encode_int8=off", "vae-encode-int8"}).is_vae_encode_int8 &&
                parse({"vae_encode_int8=off", "vae_encode_int8=on"}).is_vae_encode_int8 &&
                parse({"vae_encode_int8=off", "vae-encode-int8=1"}).is_vae_encode_int8 &&
                parse({"vae_encode_int8=off", "vae-encode-int8=true"}).is_vae_encode_int8,
            "vae_encode_int8 / vae-encode-int8 toggle off and on");
    expect_rejected("vae_encode_int8=maybe", "vae_encode_int8");
    expect_rejected("vae-encode-int8=nope", "vae-encode-int8");

    // Unified repeatable quant=<part>=<type> (case-insensitive, works in CLI, preset files, and h3_set).
    require(!parse({"quant=vae-enc=fp16"}).is_vae_encode_int8 && !parse({"quant=vae_enc=fp16"}).is_vae_encode_int8 &&
                !parse({"quant=VAE-ENC=FP16"}).is_vae_encode_int8 &&
                parse({"quant=vae-enc=fp16", "quant=vae-enc=int8"}).is_vae_encode_int8 &&
                parse({"quant=vae-enc=fp16", "quant=VAE_ENC=INT8"}).is_vae_encode_int8,
            "quant=vae-enc toggles is_vae_encode_int8");
    const engine::Options q = parse({"quant=dit=bf16", "quant=dense=fp8", "quant=sparse=int8", "quant=vae-enc=fp16",
                                     "quant=vae-dec=int8", "quant=text=int8", "quant=audio=fp32"});
    require(q.overrides.weights == linear::Format::bf16 && q.overrides.dense == attn::Path::mma_fp8 &&
                q.overrides.sparse == attn::Path::mma_int8 && !q.is_vae_encode_int8 && !q.is_vae_decode_int4 &&
                q.video_vae_decode == engine::vae_int8_file,
            "repeatable quant=<part>=<type> sets all targets");
    require(parse({"quant=sparse=fp8", "quant=vae-dec=int4"}).overrides.sparse == attn::Path::mma_fp8 &&
                parse({"quant=vae-dec=int4"}).is_vae_decode_int4 &&
                !parse({"quant=vae-dec=int8"}).is_vae_decode_int4,
            "quant=sparse=fp8 and quant=vae-dec=int4|int8 parse cleanly");
    const engine::Options q2 = parse({"quant=DIT=INT8", "quant=Dense=INT8", "quant=VAE_DEC=INT8"}, q);
    require(q2.overrides.weights == linear::Format::int8 && q2.overrides.dense == attn::Path::mma_int8 &&
                q2.video_vae_decode == engine::vae_int8_file && !q2.is_vae_encode_int8,
            "incremental quant updates (h3_set path) and case-insensitivity");
    require(parse({"quant=dense=f16"}).overrides.dense == attn::Path::mma_int8_f16 &&
                parse({"quant=vae_dec=int4"}).is_vae_decode_int4,
            "quant=dense=f16 and quant=vae_dec=int4");
    require(parse({"quant=dit=int4"}).overrides.weights == linear::Format::int4 &&
                parse({"quant=DIT=INT4"}).overrides.weights == linear::Format::int4 &&
                parse({"quant=dit=w4a8"}).overrides.weights == linear::Format::int4 &&
                parse({"quant=dit=w4a8"}).overrides.linear == linear::Path::w4a8 &&
                parse({"quant=dit=w4a8", "quant=dit=int4"}).overrides.linear == linear::Path::base &&
                parse({"weights=int4"}).overrides.weights == linear::Format::int4 &&
                parse({"w4a4_weights=cal.safetensors"}).w4a4_weights == "cal.safetensors" &&
                parse({"w4a4-weights=cal2.safetensors"}).w4a4_weights == "cal2.safetensors",
            "quant=dit=int4/w4a8, weights=int4, and w4a4_weights parse cleanly");
    for (const char* bad_quant : {"quant=", "quant=on", "quant=dit=", "quant==int8", "quant=dit=int8=extra",
                                  "quant=foo=int8", "quant=vae-enc=fp4", "quant=vae-dec=fp4", "quant=vae-dec=fp16", "quant=dit=fp8",
                                  "quant=dense=fp4", "quant=dense=bf16", "quant=sparse=f16",
                                  "quant=text=fp16", "quant=audio=int8"}) {
      expect_rejected(bad_quant, "quant");
    }
    require(preset_error("quant=vae-enc=fp16\nquant=dense=int8\n").empty(), "quant works in preset files");
    {
      const std::string qfile = "engine_options_quant_preset.txt";
      std::ofstream(qfile) << "quant=vae-enc=fp16\nquant=dense=int8\nquant=vae-dec=int8\n";
      const engine::Options qp = parse({"preset=" + qfile});
      fs::remove(qfile);
      require(!qp.is_vae_encode_int8 && qp.overrides.dense == attn::Path::mma_int8 &&
                  !qp.is_vae_decode_int4 && qp.video_vae_decode == engine::vae_int8_file,
              "quant lines in preset file apply cleanly");
    }
    require(parse({"step_cache=off"}).attention.step_cache == plan::StepCache::off &&
                parse({"step_cache=off"}).attention.reuse_blocks == 0,
            "step_cache=off");
    require(parse({"step-cache=reuse"}).attention.step_cache == plan::StepCache::reuse &&
                parse({"step-cache=reuse"}).attention.reuse_blocks == 30,
            "step-cache=reuse defaults reuse_blocks to 30");
    require(parse({"reuse-blocks=20", "step-cache=reuse"}).attention.reuse_blocks == 20,
            "step-cache=reuse keeps explicit reuse_blocks");
    require(parse({"step-cache=reuse", "step-cache=off"}).attention.reuse_blocks == 0,
            "step-cache=off resets reuse_blocks to 0");
    // quant=text=int4|int8, --ref-tokens full|codec[:drop]|pcrg[:drop[:sigma]], and --lora file[:strength]:ref.
    require(!base.is_text_int4 && parse({"quant=text=int4"}).is_text_int4 && !parse({"quant=text=int4", "quant=text=int8"}).is_text_int4,
            "quant=text=int4|int8 toggles text precision with int8 default");
    require(base.codec_opsd.mode == engine::RefTokensMode::full && !base.codec_opsd.is_enabled, "ref-tokens defaults to full");
    {
      const engine::Options c1 = parse({"ref-tokens=codec:0.5"});
      require(c1.codec_opsd.mode == engine::RefTokensMode::codec && c1.codec_opsd.is_enabled &&
                  c1.codec_opsd.video_drop == 0.5f && c1.codec_opsd.lora.empty(),
              "ref-tokens=codec:0.5 is training-free by default");
      const engine::Options c2 = parse({"ref-tokens=codec:threshold"});
      require(c2.codec_opsd.mode == engine::RefTokensMode::codec && !c2.codec_opsd.video_drop.has_value(),
              "ref-tokens=codec:threshold");
      const engine::Options p1 = parse({"ref-tokens=pcrg"});
      require(p1.codec_opsd.mode == engine::RefTokensMode::pcrg && p1.codec_opsd.is_enabled &&
                  p1.codec_opsd.video_drop == 0.70f && p1.codec_opsd.pcrg_sigma == 0.40f && p1.codec_opsd.lora.empty(),
              "ref-tokens=pcrg defaults drop=0.70 sigma=0.40 training-free");
      const engine::Options p2 = parse({"lora=pika.safetensors:1.0", "lora=opsd.safetensors:0.5:ref", "ref-tokens=pcrg:0.6:0.35"});
      require(p2.loras.size() == 1 && p2.loras[0].path == "pika.safetensors" &&
                  p2.codec_opsd.mode == engine::RefTokensMode::pcrg && p2.codec_opsd.video_drop == 0.6f &&
                  p2.codec_opsd.pcrg_sigma == 0.35f && p2.codec_opsd.lora == "opsd.safetensors" &&
                  p2.codec_opsd.lora_strength == 0.5f,
              "lora ...:ref composes orthogonally with fold/branch loras and ref-tokens=pcrg");
      require(parse({"ref-mask=mask.png"}).codec_opsd.ref_mask == "mask.png" &&
                  parse({"ref-mask=mask.png", "ref-mask=off"}).codec_opsd.ref_mask.empty(),
              "ref-mask sets and clears path");
      const engine::Options pf = parse({"ref-tokens=full"}, p2);
      require(pf.codec_opsd.mode == engine::RefTokensMode::full && !pf.codec_opsd.is_enabled, "ref-tokens=full disables pruning");
    }
    for (const char* bad_rt : {"ref-tokens=", "ref-tokens=bogus", "ref-tokens=full:0.5", "ref-tokens=codec:1.2",
                               "ref-tokens=codec:0", "ref-tokens=pcrg:1.0", "ref-tokens=pcrg:0.7:1.5",
                               "ref-tokens=pcrg:0.7:0.4:extra"}) {
      expect_rejected(bad_rt, "ref-tokens");
    }
    require(parse({"step-cache=tea"}).attention.step_cache == plan::StepCache::tea &&
                parse({"step_cache=taylor"}).attention.step_cache == plan::StepCache::taylor,
            "step-cache=tea and taylor parse cleanly");
    expect_rejected("step-cache=bad", "step-cache");
    require(parse({"qkv-chunk=auto"}).attention.qkv_chunk == -1 &&
                parse({"qkv-chunk=off"}).attention.qkv_chunk == 0 &&
                parse({"qkv-chunk=4096"}).attention.qkv_chunk == 4096,
            "qkv-chunk parses through engine options");
    expect_rejected("qkv-chunk=100", "qkv-chunk");
    expect_rejected("step_cache=on", "step_cache");
    require(base.window_blend == engine::WindowBlend::auto_ &&
                parse({"window-blend=pin"}).window_blend == engine::WindowBlend::pin &&
                parse({"window_blend=average"}).window_blend == engine::WindowBlend::average &&
                parse({"window_blend=auto"}).window_blend == engine::WindowBlend::auto_,
            "window-blend defaults to auto and accepts auto|average|pin");
    expect_rejected("window-blend=bogus", "window-blend");

    // lora: in order, a call replaces the list it was given, and a call with no lora keeps it.
    const engine::Options two = parse({"lora=a", "lora=b:0.5:branch"});
    require(two.loras.size() == 2 && two.loras[0].path == "a" && two.loras[0].strength == 1.f && two.loras[0].apply == lora::Apply::fold &&
                two.loras[1].path == "b" && two.loras[1].strength == 0.5f && two.loras[1].apply == lora::Apply::branch,
            "lora=a lora=b:0.5:branch gives two entries in order");
    require(parse({"lora=c:2"}, two).loras.size() == 1, "a second call with one lora line leaves one");
    require(parse({"device=1"}, two).loras.size() == 2, "a call with no lora line keeps the list");
    require(parse({"preset=" + preset.string(), "lora=c"}).loras.size() == 2, "lora lines after a preset add to its list");

    // Every key lands in its field.
    const engine::Options set = parse({"checkpoint=m.safetensors", "models=/m", "device=1", "weights=bf16", "linear=base",
                                       "dense=mma_fp8", "sparse=mma_int8", "residency=park", "sampler=lcm",
                                       "knots=1,0.5,0", "shift=10/2", "megapixels=0.5", "guide_megapixels=0.4",
                                       "sheet_megapixels=0.75", "spark", "spark-topk=0.1", "spark-tau=2",
                                       "spark-warmup=0.5", "spark-min-rows=100", "reuse-blocks=30"});
    require(set.checkpoint == "m.safetensors" && set.models == "/m" && set.device == 1, "checkpoint, models, device");
    require(set.overrides.weights == linear::Format::bf16 && set.overrides.linear == linear::Path::base &&
                set.overrides.dense == attn::Path::mma_fp8 &&
                set.overrides.sparse == attn::Path::mma_int8 && set.overrides.residency == gpu::Residency::park,
            "dense=mma_fp8 and the other overrides land in their fields");
    require((set.pack.knots == std::vector<float>{1.f, 0.5f, 0.f}) && set.pack.shift_video == 10.f && set.pack.shift_audio == 2.f &&
                set.pack.megapixels == 0.5 && set.pack.guide_megapixels == 0.4 && set.pack.sheet_megapixels == 0.75,
            "knots, shift, megapixels, guide_megapixels, sheet_megapixels");
    require(set.attention.variant == plan::Variant::spark && set.attention.topk == 0.1f && set.attention.tau == 2.f &&
                set.attention.warmup == 0.5f && set.attention.min_rows == 100 && set.attention.reuse_blocks == 30,
            "reuse-blocks=30 and the spark keys land in plan::Settings");
    const engine::Options dashed = parse({"guide-megapixels=0.23", "sheet-megapixels=0.92"});
    require(dashed.pack.guide_megapixels == 0.23 && dashed.pack.sheet_megapixels == 0.92, "dashed ref megapixels keys");

    // Every bad value or unknown key throws naming its key.
    expect_rejected("foo=1", "foo");
    expect_rejected("topk=0", "topk");  // no seam takes the bare name
    expect_rejected("spark-topk=0", "spark-topk");
    expect_rejected("lora=x:abc", "lora");
    expect_rejected("knots=1,2", "knots");
    for (const char* pair : {"lora=", "lora=x:1:merge", "lora=x:1:fold:1", "lora=x:inf", "device=-1", "device=x", "weights=fp8", "linear=fast",
                             "dense=sage", "sparse=sage", "residency=drop", "sampler=ddim", "shift=12",
                             "shift=12/0", "shift=a/3", "megapixels=0", "megapixels=nan",
                             "guide_megapixels=0", "guide_megapixels=-0.5", "guide_megapixels=nan", "guide_megapixels=inf", "guide_megapixels=abc", "guide_megapixels=",
                             "sheet_megapixels=0", "sheet_megapixels=-1", "sheet_megapixels=nan", "sheet_megapixels=inf", "sheet_megapixels=abc", "sheet_megapixels=",
                             "checkpoint=", "models=", "preset="}) {
      const std::string key(pair, std::string_view(pair).find('='));
      expect_rejected(pair, key.c_str());
    }
    for (const char* knots : {"knots=0.5", "knots=1,1,0", "knots=1.5,0", "knots=1,-0.5", "knots=1,,0"}) expect_rejected(knots, "knots");
    require(check::error_of([&] { parse({"foo=1"}); }).find("unknown") != std::string::npos, "an unknown key says so");

    // A preset: a missing file and a bad line are named, comments and blank lines are skipped, a preset cannot name a preset.
    expect_rejected("preset=/no/such/preset.txt", "preset");
    const std::string bad = preset_error("# a comment\n\nlora=a\nknots=1,2\n");
    require(bad.find("engine_options_preset.txt:4") != std::string::npos && bad.find("knots") != std::string::npos,
            "a bad preset line is reported with its file, line and key, got \"" + bad + "\"");
    require(preset_error("preset=x\n").find("preset") != std::string::npos, "a preset cannot name a preset");
    require(preset_error("# only a comment\nlora=a\n").empty(), "comments and blank lines parse");

    // Real h3 CLI tests: usage, --ref, --prompt, --size, errors, and backward compatibility.
#ifdef _WIN32
    const fs::path h3_bin = h3::os::executable_dir() / "h3.exe";
#else
    const fs::path h3_bin = h3::os::executable_dir() / "h3";
#endif
    require(fs::exists(h3_bin), "missing h3 binary at " + h3_bin.string());

    const CliResult help = run_h3(h3_bin, {});
    require(help.code == 1 && help.output.find("--ref <path>[:<size>]") != std::string::npos &&
                help.output.find("--prompt <text|@file>") != std::string::npos &&
                help.output.find("--size <0.92mp|WxH>") != std::string::npos &&
                help.output.find("--frames") != std::string::npos && help.output.find("--seed") != std::string::npos &&
                help.output.find("--quant <part>=<type>") != std::string::npos &&
                help.output.find("-o") != std::string::npos,
            "usage shows clean --ref/--prompt/--size syntax: " + help.output);
    require(help.output.find("--sheet") == std::string::npos && help.output.find("--guide") == std::string::npos &&
                help.output.find("--sheet-megapixels") == std::string::npos && help.output.find("--guide-megapixels") == std::string::npos,
            "usage omits legacy and internal flags: " + help.output);

    expect_cli(h3_bin, {"render", "--ref", "notes.txt", "-o", "out.mp4"}, {"unsupported --ref extension", ".png", ".mp4", ".wav"});
    expect_cli(h3_bin, {"render", "--ref", "noext", "-o", "out.mp4"}, {"unsupported --ref extension"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.jpg", "--ref", "g.mp4", "--prompt", "hi", "-o", "out.mp4"},
               {"no such guide g.mp4"});
    expect_cli(h3_bin,
               {"render", "--ref", "face.PNG:0.5mp", "--ref", "outfit.WebP:0.25mp", "--ref", "bg.jpg:512x512", "--ref",
                "guide.mp4", "--prompt", "<Picture 1> <Picture 2> <Picture 3>", "-o", "out.mp4"},
               {"no such guide guide.mp4"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.png:700x1000", "-o", "out.mp4"}, {"32"});
    expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.png:0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "bad", "-o", "out.mp4"}, {"--size"});
    expect_cli(h3_bin, {"render", "--size", "700x1000", "-o", "out.mp4"}, {"32"});
    expect_cli(h3_bin, {"render", "--size", "0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "-0.5mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--size", "0x512", "-o", "out.mp4"}, {"32"});
    expect_cli(h3_bin, {"render", "--ref", "a.png:700x1000", "-o", "out.mp4"}, {"32"});
    expect_cli(h3_bin, {"render", "--ref", "a.png:0mp", "-o", "out.mp4"}, {"positive"});
    expect_cli(h3_bin, {"render", "--ref", "a.mp4:512x512", "-o", "out.mp4"}, {"<float>mp"});
    expect_cli(h3_bin, {"render", "--ref", "a.wav:0.5mp", "-o", "out.mp4"}, {"audio"});
    expect_cli(h3_bin, {"render", "--prompt", "@/no/such/prompt.txt", "-o", "out.mp4"}, {"cannot read"});

    const fs::path scratch = fs::path("engine_options_cli_" + std::to_string(h3::os::process_id()));
    fs::create_directories(scratch);
    const auto cleanup = [&] { fs::remove_all(scratch); };
    try {
      const fs::path prompt_file = scratch / "prompt.txt";
      std::ofstream(prompt_file) << "Prompt from file\n";
      const fs::path sheet_bmp = scratch / "sheet.bmp";
      write_bmp32(sheet_bmp);
      const fs::path vid_a = scratch / "a.mp4";
      const fs::path vid_b = scratch / "b.webm";
      std::ofstream(vid_a) << "stub";
      std::ofstream(vid_b) << "stub";

      expect_cli(h3_bin,
                 {"render", "--ref", "dir:1/char.JPG:0.92MP", "--ref", "dir:2/dance.MOV", "--prompt",
                  "The woman from <Picture 1> dances like <Video 1>", "--size", "736x1312", "-o", "out.mp4"},
                 {"no such guide dir:2/dance.MOV"});
      expect_cli(h3_bin,
                 {"render", "--ref", "a.png:736x1312", "--ref", "b.mkv:0.23mp", "--ref", "c.m4a", "--prompt",
                  "@" + prompt_file.string(), "--size", "0.5mp", "-o", "out.mp4"},
                 {"no such guide b.mkv"});
      expect_cli(h3_bin, {"render", "--ref", "a.png", "--ref", "b.avi", "--prompt", prompt_file.string(), "-o", "out.mp4"},
                 {"no such guide b.avi"});
      expect_cli(h3_bin,
                 {"render", "--sheet", "a.png", "--guide", "b.mp4", "--audio", "c.wav", "--prompt", "hi",
                  "--width", "736", "--height", "1312", "--megapixels", "0.5", "-o", "out.mp4"},
                 {"no such guide b.mp4"});
      const fs::path sheet2_bmp = scratch / "sheet2.bmp";
      const fs::path sheet3_bmp = scratch / "sheet3.bmp";
      write_bmp32(sheet2_bmp);
      write_bmp32(sheet3_bmp);
      // End-to-end: multi-ref sheets + --encode-cache + --step-cache + --size flow into h3_open before hitting --unknown-opt.
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string() + ":736x1312", "--ref", sheet2_bmp.string() + ":0.25mp",
                  "--ref", sheet3_bmp.string(), "--ref", vid_a.string() + ":0.23mp", "--ref", vid_b.string(),
                  "--prompt", "hi", "--size", "0.5mp", "--encode-cache", "off", "--step-cache", "reuse",
                  "-o", (scratch / "out").string(), "--unknown-opt", "1"},
                 {"unknown option 'unknown_opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--step-cache", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"step_cache"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--encode-cache", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"encode_cache"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "vae-enc=fp16", "--quant", "dense=fp8", "-o", (scratch / "out.mp4").string(),
                  "--unknown-opt", "1"},
                 {"unknown option 'unknown_opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "foo=int8", "-o", (scratch / "out.mp4").string()},
                 {"quant", "unknown part"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--quant", "vae-enc=fp4", "-o", (scratch / "out.mp4").string()},
                 {"quant", "int8 fp16"});

      // Round 8 composable VRAM budget & sliding-window options: unit parse + CLI forwarding.
      {
        const engine::Options d{};
        require(d.vram_budget == 0 && d.window_frames == 0 && d.window_overlap == 0 && !d.is_window_rope_global,
                "Round 8 defaults");
        const engine::Options o8 = parse({"vram_budget=8gb", "window_frames=73", "window_overlap=39", "window_rope=global"});
        require(o8.vram_budget == (std::size_t(8) << 30), "vram_budget=8gb");
        require(o8.window_frames == 73 && o8.window_overlap == 39 && o8.is_window_rope_global, "window options");
        const engine::Options omb = parse({"vram-budget=7230mb", "window-frames=0", "window-overlap=auto", "window-rope=local"}, o8);
        require(omb.vram_budget == (std::size_t(7230) << 20), "vram-budget=7230mb");
        require(omb.window_frames == 0 && omb.window_overlap == 0 && !omb.is_window_rope_global, "window reset to auto/local");
        const engine::Options oauto = parse({"vram_budget=auto"}, omb);
        require(oauto.vram_budget == 0, "vram_budget=auto");
        const engine::Options ofrac = parse({"vram_budget=7.5GiB"});
        require(ofrac.vram_budget == (std::size_t(7680) << 20), "vram_budget=7.5GiB");
        expect_rejected("vram_budget=bogus", "vram_budget");
        expect_rejected("vram_budget=-8gb", "vram_budget");
        expect_rejected("vram_budget=0gb", "vram_budget");
        expect_rejected("window_frames=-1", "window_frames");
        expect_rejected("window_frames=abc", "window_frames");
        expect_rejected("window_overlap=-5", "window_overlap");
        expect_rejected("window_rope=middle", "window_rope");
      }
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--vram-budget", "8gb", "--window-frames", "73", "--window-overlap", "39", "--window-rope", "global",
                  "-o", (scratch / "out.mp4").string(), "--unknown-opt", "1"},
                 {"unknown option 'unknown_opt'"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--vram-budget", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"vram_budget"});
      expect_cli(h3_bin,
                 {"render", "--ref", sheet_bmp.string(), "--ref", vid_a.string(), "--prompt", "hi",
                  "--window-rope", "bogus", "-o", (scratch / "out.mp4").string()},
                 {"window_rope"});
      // Round 10: --cfg, --prompt-neg, --sampler (lcm|euler|piflow), --dwd-adapter, auto-preset, ABI v2, --version, doctor, quantize
      {
        require(h3_abi_version() == 3u, "h3_abi_version == 3");
        require(h3_inputs_bytes() == sizeof(h3_inputs), "h3_inputs_bytes");
        require(h3_outputs_bytes() == sizeof(h3_outputs), "h3_outputs_bytes");
        require(h3_picture_bytes() == sizeof(h3_picture), "h3_picture_bytes");
        require(h3_free_vram(nullptr) == 1, "h3_free_vram(NULL) fails cleanly");

        const engine::Options r10 = parse({"cfg=3.5", "prompt_neg=blurry, deformed", "sampler=euler", "dwd-adapter=pi_dwd.safetensors"});
        require(r10.cfg_scale == 3.5f && r10.prompt_neg == "blurry, deformed" &&
                    r10.sampler_name == "euler" && r10.dwd_adapter == "pi_dwd.safetensors",
                "Round 10 cfg/prompt_neg/sampler/dwd_adapter parse");
        require(parse({"sampler=piflow"}).sampler_name == "piflow", "sampler=piflow");
        require(parse({"sampler=LCM"}).sampler_name == "lcm", "sampler=LCM");
        require(parse({"cfg_scale=0", "dwd_adapter=none"}, r10).cfg_scale == 0.f &&
                    parse({"dwd_adapter=none"}, r10).dwd_adapter.empty(),
                "cfg=0 and dwd_adapter=none clear cleanly");
        expect_rejected("cfg=-0.5", "cfg");
        expect_rejected("cfg=nan", "cfg");
        expect_rejected("sampler=bogus", "sampler");

        // Auto-preset & auto-checkpoint discovery
        const fs::path fake_root = scratch / "auto_root";
        fs::create_directories(fake_root / "bin");
        fs::create_directories(fake_root / "presets");
        std::ofstream(fake_root / "presets/default.txt") << "checkpoint=auto.safetensors\n";
        const fs::path found_preset = engine::find_default_preset(fake_root / "bin");
        require(!found_preset.empty() && found_preset.filename() == "default.txt",
                "find_default_preset resolves ../presets/default.txt from exe dir");

        const fs::path fake_models = scratch / "models";
        fs::create_directories(fake_models / "diffusion_models");
        std::ofstream(fake_models / "diffusion_models/unrelated.safetensors") << "x";
        std::ofstream(fake_models / "diffusion_models/Minimax-h3_v1.3_int8.safetensors") << "x";
        require(engine::find_default_checkpoint(fake_models).filename() == "Minimax-h3_v1.3_int8.safetensors",
                "find_default_checkpoint finds H3 INT8");
        std::ofstream(fake_models / "diffusion_models/minimax-h3-ref2va-w4a4.safetensors") << "x";
        require(engine::find_default_checkpoint(fake_models).filename() == "minimax-h3-ref2va-w4a4.safetensors",
                "find_default_checkpoint prefers self-contained W4A4");

        // Doctor resident block estimator & formatter
        const int r6 = cli::estimate_resident_blocks(6);
        const int r8 = cli::estimate_resident_blocks(8);
        const int r12 = cli::estimate_resident_blocks(12);
        const int r16 = cli::estimate_resident_blocks(16);
        const int r24 = cli::estimate_resident_blocks(24);
        require(r6 >= 0 && r6 < r8 && r8 < r12 && r12 < r16 && r16 == 50 && r24 == 50,
                "resident block tiers monotonic and 50/50 at 16/24 GB");
        cli::DoctorReport dr{};
        dr.cuda_ok = true;
        dr.gpu_name = "RTX 4090";
        dr.cc = 89;
        dr.support_status = "supported";
        dr.vram_free_bytes = 22ull << 30;
        dr.vram_total_bytes = 24ull << 30;
        dr.resident_by_gb = {{{6, r6}, {8, r8}, {12, r12}, {16, r16}, {24, r24}}};
        dr.cache_dir = "/cache/w4a4";
        dr.cache_writable = true;
        dr.cache_keys = {{"e38f4820c0320894", "W4A4", 10ull << 30}};
        const std::string doc_plain = cli::format_doctor_text(dr, false);
        require(doc_plain.find("sfumato - tela doctor") != std::string::npos && doc_plain.find("1 keys (10.0 GB)") != std::string::npos && doc_plain.find('\x1b') == std::string::npos,
                "doctor plain text has no ANSI");
        const std::string doc_col = cli::format_doctor_text(dr, true);
        require(doc_col.find("sfumato \xc2\xb7 tela doctor") != std::string::npos && doc_col.find("238;75;43") == std::string::npos,
                "doctor coloured text is monochrome Sfumato with zero cinnabar");
      }

      // CLI: --version, --help, quantize error checks, 0-ref T2I/T2V allowed by CLI, --cfg/--prompt-neg/--sampler
      {
        const CliResult ver = run_h3(h3_bin, {"--version"});
        require(ver.code == 0 && ver.output.find("sfumato tela 0.3.0 (abi v3)") != std::string::npos,
                "--version output: " + ver.output);
        const CliResult hlp = run_h3(h3_bin, {"--help"});
        require(hlp.code == 0 && hlp.output.find("tela doctor") != std::string::npos &&
                    hlp.output.find("tela quantize") != std::string::npos,
                "--help output: " + hlp.output);
        expect_cli(h3_bin, {"quantize", "-o", "out.safetensors"}, {"--in"});
        expect_cli(h3_bin, {"quantize", "--in", "base.safetensors"}, {"-o"});
        expect_cli(h3_bin, {"render", "--prompt", "a sunset", "--cfg", "3.5", "--prompt-neg", "blurry",
                            "--sampler", "euler", "-o", (scratch / "t2i.png").string(), "--unknown-opt", "1"},
                   {"unknown option 'unknown_opt'"});
        expect_cli(h3_bin, {"render", "--prompt", "a sunset", "--cfg", "-1", "-o", "out.png"}, {"--cfg"});
        // Round 11 CLI & doctor checks: --key=value, parse-time dim/frame checks, usage flags, INT4 tag, is_healthy()
        require(hlp.output.find("dense=bf16") == std::string::npos &&
                    hlp.output.find("--steps") != std::string::npos && hlp.output.find("--shift") != std::string::npos &&
                    hlp.output.find("--width") != std::string::npos && hlp.output.find("--height") != std::string::npos &&
                    hlp.output.find("--knots") != std::string::npos,
                "--help updated flags: " + hlp.output);
        expect_cli(h3_bin, {"render", "--prompt=a sunset", "--cfg=3.5", "--steps=4", "--seed=-1", "--size=0.5mp",
                            "--output=" + (scratch / "eq.png").string(), "--unknown-opt=1"},
                   {"unknown option 'unknown_opt'"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--width=700", "--height=704", "-o", "out.png"}, {"32"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--width=512", "-o", "out.png"}, {"--height"});
        expect_cli(h3_bin, {"render", "--prompt=hi", "--frames=-1", "-o", "out.png"}, {"--frames"});
        expect_cli(h3_bin, {"doctor", "--device"}, {"missing value", "--device"});
        expect_cli(h3_bin, {"doctor", "--models"}, {"missing value", "--models"});
        require(cli::checkpoint_tag("minimax-h3-ref2va-int4.safetensors") == "INT4", "int4 checkpoint tag");
        {
          cli::DoctorReport h{};
          h.cuda_ok = h.ffmpeg_ok = h.ffprobe_ok = true;
          h.models_dir = "/m";
          h.checkpoints = {{"minimax-h3.safetensors", "INT4", 1}};
          h.has_text_encoder = h.has_video_vae_enc = h.has_video_vae_dec = true;
          require(h.is_healthy(), "complete doctor report is healthy");
          h.ffprobe_ok = false;
          require(!h.is_healthy(), "missing ffprobe is unhealthy");
          h.ffprobe_ok = true; h.has_text_encoder = false;
          require(!h.is_healthy(), "missing text_encoder is unhealthy");
          h.has_text_encoder = true; h.has_video_vae_enc = false;
          require(!h.is_healthy(), "missing video_vae_enc is unhealthy");
          h.has_video_vae_enc = true; h.has_video_vae_dec = false;
          require(!h.is_healthy(), "missing video_vae_dec is unhealthy");
        }
      }

      // Round 14: model-dir resolution order (--models > $TELA_MODELS > $H3_MODELS > ~/.tela/models > ~/ComfyUI/models),
      // cache resolution ($TELA_CACHE > $H3_CACHE > ~/.cache/h3), and TELA_/H3_ VRAM budget & preload precedence.
      {
        struct EnvGuard {
          const char* name;
          std::string prev;
          bool had;
          explicit EnvGuard(const char* n) : name(n), prev(h3::os::env_var(n)), had(!prev.empty()) {}
          ~EnvGuard() {
            if (had) h3::os::set_env(name, prev.c_str());
            else h3::os::unset_env(name);
          }
        };
        const fs::path fake_home = scratch / "fake_home";
        fs::create_directories(fake_home);
        EnvGuard g_home("HOME"), g_up("USERPROFILE"), g_tm("TELA_MODELS"), g_hm("H3_MODELS"),
                 g_tc("TELA_CACHE"), g_hc("H3_CACHE"), g_tv("TELA_VRAM_BUDGET"), g_hv("H3_VRAM_BUDGET"),
                 g_tp("TELA_PRELOAD_CODECS"), g_hp("H3_PRELOAD_CODECS");
        h3::os::set_env("HOME", fake_home.string().c_str());
        h3::os::set_env("USERPROFILE", fake_home.string().c_str());
        for (const char* k : {"TELA_MODELS", "H3_MODELS", "TELA_CACHE", "H3_CACHE",
                              "TELA_VRAM_BUDGET", "H3_VRAM_BUDGET", "TELA_PRELOAD_CODECS", "H3_PRELOAD_CODECS"})
          h3::os::unset_env(k);

        // 1. Neither ~/.tela/models nor ~/ComfyUI/models exists -> empty + doctor hints ~/.tela/models layout.
        require(h3::parse::resolve_models_dir().empty(), "empty models dir when none exist");
        const std::string miss_doc = cli::format_doctor_text(cli::DoctorReport{}, false);
        require(miss_doc.find("~/.tela/models") != std::string::npos, "doctor missing-models hints ~/.tela/models: " + miss_doc);

        // 2. Fallback to ~/ComfyUI/models when ~/.tela/models is absent.
        const fs::path comfy = fake_home / "ComfyUI" / "models";
        fs::create_directories(comfy);
        require(h3::parse::resolve_models_dir() == comfy, "fallback to ~/ComfyUI/models");

        // 3. Canonical ~/.tela/models wins over ~/ComfyUI/models.
        const fs::path tela = fake_home / ".tela" / "models";
        fs::create_directories(tela);
        require(h3::parse::resolve_models_dir() == tela, "~/.tela/models beats ~/ComfyUI/models");

        // 4. $H3_MODELS beats ~/.tela/models.
        const fs::path h3_dir = scratch / "env_h3_models";
        h3::os::set_env("H3_MODELS", h3_dir.string().c_str());
        require(h3::parse::resolve_models_dir() == h3_dir, "$H3_MODELS beats ~/.tela/models");

        // 5. $TELA_MODELS beats $H3_MODELS.
        const fs::path tela_dir = scratch / "env_tela_models";
        h3::os::set_env("TELA_MODELS", tela_dir.string().c_str());
        require(h3::parse::resolve_models_dir() == tela_dir, "$TELA_MODELS beats $H3_MODELS");

        // 6. Explicit --models beats $TELA_MODELS.
        const fs::path cli_dir = scratch / "cli_models";
        require(h3::parse::resolve_models_dir(cli_dir) == cli_dir, "--models beats $TELA_MODELS");
        engine::Options opt_cli = parse({"models=" + cli_dir.string()});
        engine::apply_env_defaults(opt_cli);
        require(opt_cli.models == cli_dir, "apply_env_defaults preserves explicit --models");
        engine::Options opt_env = parse({});
        engine::apply_env_defaults(opt_env);
        require(opt_env.models == tela_dir, "apply_env_defaults picks $TELA_MODELS when unset");

        // Cache precedence: $TELA_CACHE > $H3_CACHE > ~/.cache/h3.
        require(h3::parse::default_cache_dir() == fake_home / ".cache" / "h3", "default cache dir is ~/.cache/h3");
        h3::os::set_env("H3_CACHE", "/tmp/h3_cache_test");
        require(h3::parse::default_cache_dir() == fs::path("/tmp/h3_cache_test"), "$H3_CACHE overrides default");
        h3::os::set_env("TELA_CACHE", "/tmp/tela_cache_test");
        require(h3::parse::default_cache_dir() == fs::path("/tmp/tela_cache_test"), "$TELA_CACHE beats $H3_CACHE");

        // VRAM budget & preload_codecs env defaults + explicit CLI override (guards against configure(0, false) clobber).
        h3::os::set_env("H3_VRAM_BUDGET", "8gb");
        h3::os::set_env("H3_PRELOAD_CODECS", "1");
        engine::Options env_h3 = parse({});
        engine::apply_env_defaults(env_h3);
        require(env_h3.vram_budget == (std::size_t(8) << 30) && env_h3.is_preload_codecs,
                "H3_VRAM_BUDGET and H3_PRELOAD_CODECS propagate into Options");

        h3::os::set_env("TELA_VRAM_BUDGET", "12gb");
        h3::os::set_env("TELA_PRELOAD_CODECS", "off");
        engine::Options env_tela = parse({});
        engine::apply_env_defaults(env_tela);
        require(env_tela.vram_budget == (std::size_t(12) << 30) && !env_tela.is_preload_codecs,
                "TELA_VRAM_BUDGET and TELA_PRELOAD_CODECS override H3_*");

        h3::os::set_env("TELA_PRELOAD_CODECS", "on");
        engine::Options cli_override = parse({"vram_budget=auto", "preload_codecs=off"});
        engine::apply_env_defaults(cli_override);
        require(cli_override.vram_budget == 0 && !cli_override.is_preload_codecs,
                "explicit --vram-budget auto and --preload-codecs off beat env vars");
      }
      cleanup();
    } catch (...) {
      cleanup();
      throw;
    }
  });
}
