#include "core/log.h"
#include "core/safetensors.h"
#include "doctor.h"
#include "engine/media.h"
#include "h3/engine.h"
#include "longcat_cli.h"
#include "acestep_cli.h"
#include "music3_cli.h"
#include "yue2_cli.h"
#include "qwen3_tts_cli.h"
#include "preview.h"
#include "serve.h"
#include "soulxsinger_http.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <shellapi.h>
#pragma comment(lib, "shell32.lib")
#endif

namespace fs = std::filesystem;
using namespace h3;

namespace {

struct Cli {
  std::vector<fs::path> guides;
  std::vector<cli::SheetRef> sheets;
  fs::path audio, output;
  fs::path first_frame, last_frame, cond_video, cond_audio;
  int cond_frames = 0, cond_frame_idx = 0;
  bool cond_tail = false;
  std::string prompt, prompt_neg, request;
  bool has_prompt = false;
  float cfg = 0.0f;
  std::uint64_t seed = 0;
  int width = 0, height = 0, frames = 0;
  std::vector<std::string> options;
};

struct QuantizeCli {
  fs::path input, output;
  std::vector<std::string> options;
};

std::string usage_text() {
  return
      "usage: tela render [--ref <path>[:<size>] ...] [--first-frame <img_path>] [--last-frame <img_path>] [--cond-video <mp4_path> [--cond-frames <n>] [--cond-frame-idx <n>] [--cond-tail]] [--cond-audio <wav_path>] --prompt <text|@file> [--prompt-neg <text|@file>] [--cfg <float>] [--sampler <lcm|euler|piflow>] [--scheduler <native_flow|beta|beta57>] [--steps <n>] [--denoise <float>] [--shift <vid/aud>] [--knots <csv>] [--size <0.92mp|WxH> | --width <w> --height <h>] [--stage2-steps <n> [--stage2-size <2.0mp|WxH>] [--stage2-denoise <float>] [--stage2-sampler <euler|...>] [--stage2-scheduler <beta|...>]] [--audio forced|generate|none] [--lora none|file[:s[:fold|branch|ref]]] [--ref-tokens full|codec[:drop]|pcrg[:drop[:sigma]]] [--ref-mask <path>] [--dwd-adapter <path>] [--image-vae auto|off|path] [--frames n] [--seed n|-1] [-o out.mp4|out.png|folder/] [--quant <part>=<type> ...] [--key value ...]\n"
      "       tela render --request request.safetensors -o latent.safetensors [--quant <part>=<type> ...] [--key value ...]\n"
      "       tela serve [--models <dir>] [--checkpoint <file> | --preset <file>] [--port 8765 | --listen 127.0.0.1:8765] [--key value ...]\n"
      "       tela serve --acemusic-flash --acemusic-model-dir <models> [--listen 127.0.0.1:18650] [--lm-f32-resident] [--dit-f32-resident] [--acemusic-allow-root <dir> ...] [--acemusic-max-duration 600] [--acemusic-no-preload]\n"
      "       tela serve --diffrhythm2 --diffrhythm2-model-dir <dr2_tela> [--listen 127.0.0.1:18710] [--diffrhythm2-dtype f32|bf16|f16] [--diffrhythm2-dit <dir>] [--diffrhythm2-vocoder <dir>] [--diffrhythm2-text-encoder <dir>] [--diffrhythm2-allow-root <dir> ...] [--diffrhythm2-max-duration 600] [--diffrhythm2-no-preload]\n"
      "       tela serve --soulxsinger --model-dir <models/soulxsinger> [--listen 127.0.0.1:18690] [--dtype fp32|bf16] [--peer-yields default|<port,...>] [--peer-yield-path /free] [--soulxsinger-allow-root <dir> ...] [--soulxsinger-max-seconds 300] [--soulxsinger-max-prompt-seconds 30] [--soulxsinger-no-preload]\n"
      "       tela serve --songgen --songgen-model-dir <songgen_root> [--songgen-tokenizer-dir <dir>] [--listen 127.0.0.1:18700] [--songgen-dtype bf16|f16|f32] [--songgen-allow-root <dir> ...] [--songgen-max-duration 150] [--songgen-no-preload]\n"
      "       tela doctor [--json] [--device <n>] [--models <dir>]\n"
      "       tela quantize --in <checkpoint> -o <out.safetensors> [--lora ...] [--models <dir>] [--device <n>]\n"
      "       tela --version\n"
      "quant: repeatable --quant <part>=<type> (dit=bf16|int8|int4|w4a8, dense=f16|fp8|int8, sparse=fp8|int8, vae-enc=int8|fp16, vae-dec=int4|int8, text=int8|int4, audio=fp32)\n"
      "output: omit -o (or pass a folder) to auto-name inside $TELA_OUTPUT_DIR (default: ~/tela-output/)\n"
      "vram:  --vram-budget <auto|6gb|8gb|12gb|16gb|24gb|<MiB>mb|<GiB>gb> [--qkv-chunk <auto|off|N>] [--window-frames <0|n>] [--window-overlap <0|n>] [--window-rope local|global] [--window-blend auto|average|pin]\n"
      "hud:   --preview <auto|on|off> (default auto: live monochrome Sfumato preview HUD on TTY stderr)\n"
      "env:   TELA_MODELS (default ~/.tela/models, fallback ~/ComfyUI/models), TELA_CACHE (default ~/.cache/h3), TELA_OUTPUT_DIR (default ~/tela-output), TELA_VRAM_BUDGET, TELA_PRELOAD_CODECS, TELA_PREVIEW_PROTO (legacy H3_* aliases supported)";
}

[[noreturn]] void usage(const std::string& problem) { throw std::runtime_error(problem + "\n" + usage_text()); }

template <class T>
T parse_flag_int(std::string_view flag, std::string_view value) {
  T out = 0;
  if (!cli::read_integer(value, out)) usage("--" + std::string(flag) + " must be a valid integer, got '" + std::string(value) + "'");
  return out;
}

float parse_flag_float(std::string_view flag, std::string_view value) {
  float out = 0.f;
  const auto [stop, ec] = std::from_chars(value.data(), value.data() + value.size(), out);
  if (ec != std::errc{} || stop != value.data() + value.size() || !std::isfinite(out))
    usage("--" + std::string(flag) + " must be a finite number, got '" + std::string(value) + "'");
  return out;
}

struct FlagCursor {
  const std::vector<std::string>& args;
  std::size_t i = 0;
  bool short_o = true;

  bool done() const { return i >= args.size(); }
  bool peek() const { return i < args.size() && !args[i].starts_with("--") && (!short_o || args[i] != "-o"); }
  std::pair<std::string, std::optional<std::string>> next() {
    std::string raw = args[i++];
    if (short_o && raw == "-o") return {"output", std::nullopt};
    if (!raw.starts_with("--") || raw.size() == 2) usage("unexpected " + raw);
    raw.erase(0, 2);
    if (const std::size_t eq = raw.find('='); eq != std::string::npos) return {raw.substr(0, eq), raw.substr(eq + 1)};
    return {std::move(raw), std::nullopt};
  }
  std::string need(std::string_view k, const std::optional<std::string>& eq) {
    if (eq) return *eq;
    if (!peek()) usage("missing value for --" + std::string(k));
    return args[i++];
  }
  std::string opt(const std::optional<std::string>& eq) { return eq ? *eq : (peek() ? args[i++] : std::string("on")); }
};

int requested_preview_mode(const std::vector<std::string>& options) {
  int mode = H3_PREVIEW_AUTO;
  for (const std::string& o : options) {
    if (!o.starts_with("preview=")) continue;
    const std::string v = cli::ascii_lower(o.substr(8));
    mode = v == "auto" ? H3_PREVIEW_AUTO : (v == "off" || v == "0" || v == "false") ? H3_PREVIEW_OFF : H3_PREVIEW_ON;
  }
  return mode;
}

void push_engine_opt(std::vector<std::string>& opts, std::string key, const std::string& value) {
  std::replace(key.begin(), key.end(), '-', '_');
  opts.push_back(key + "=" + value);
}

Cli parse_render(const std::vector<std::string>& args) {
  Cli cli;
  std::vector<fs::path> list;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "ref") {
      const cli::ParsedRef ref = cli::parse_ref_spec(cur.need(key, eq));
      if (ref.kind == cli::RefKind::image) cli.sheets.push_back({ref.path, ref.mp});
      else if (ref.kind == cli::RefKind::video) {
        cli.guides.push_back(ref.path);
        if (!ref.guide_mp_text.empty()) cli.options.push_back("guide_megapixels=" + ref.guide_mp_text);
      } else cli.audio = ref.path;
    } else if (key == "prompt") { cli.prompt = cli::resolve_prompt_text(cur.need(key, eq)); cli.has_prompt = true; }
    else if (key == "prompt-neg" || key == "prompt_neg") cli.prompt_neg = cli::resolve_prompt_text(cur.need(key, eq));
    else if (key == "cfg" || key == "cfg-scale" || key == "cfg_scale") {
      cli.cfg = parse_flag_float(key, cur.need(key, eq));
      if (cli.cfg < 0.f) usage("--cfg must be 0 or more");
    } else if (key == "size") {
      try { cli::apply_size_spec(cur.need(key, eq), cli.width, cli.height, cli.options); }
      catch (const std::exception& e) { usage(e.what()); }
    } else if (key == "guide") cli.guides.push_back(cur.need(key, eq));
    else if (key == "guides") list.push_back(cur.need(key, eq));
    else if (key == "sheet") cli.sheets.push_back({cur.need(key, eq), 0});
    else if (key == "first-frame" || key == "first_frame") cli.first_frame = cur.need(key, eq);
    else if (key == "last-frame" || key == "last_frame") cli.last_frame = cur.need(key, eq);
    else if (key == "cond-video" || key == "cond_video") cli.cond_video = cur.need(key, eq);
    else if (key == "cond-frames" || key == "cond_frames") {
      cli.cond_frames = parse_flag_int<int>(key, cur.need(key, eq));
      if (cli.cond_frames < 0) usage("--cond-frames must be 0 or more");
    } else if (key == "cond-frame-idx" || key == "cond_frame_idx") {
      cli.cond_frame_idx = parse_flag_int<int>(key, cur.need(key, eq));
    } else if (key == "cond-tail" || key == "cond_tail") {
      const std::string v = cli::ascii_lower(cur.opt(eq));
      if (v == "on" || v == "1" || v == "true") cli.cond_tail = true;
      else if (v == "off" || v == "0" || v == "false") cli.cond_tail = false;
      else usage("--cond-tail must be on/off");
    } else if (key == "cond-audio" || key == "cond_audio") cli.cond_audio = cur.need(key, eq);
    else if (key == "audio") {
      const std::string val = cur.need(key, eq);
      if (cli::is_audio_mode_word(val)) cli.options.push_back("audio=" + cli::ascii_lower(val));
      else cli.audio = val;
    } else if (key == "output") cli.output = cur.need(key, eq);
    else if (key == "request") cli.request = cur.need(key, eq);
    else if (key == "seed") {
      const std::string val = cur.need(key, eq);
      cli.seed = (val == "-1" || val == "random") ? cli::random_seed() : parse_flag_int<std::uint64_t>(key, val);
    } else if (key == "width" || key == "height") {
      const int v = parse_flag_int<int>(key, cur.need(key, eq));
      if (v <= 0 || v % 32 != 0) usage("--" + key + " must be a positive multiple of 32");
      (key == "width" ? cli.width : cli.height) = v;
    } else if (key == "frames") {
      cli.frames = parse_flag_int<int>(key, cur.need(key, eq));
      if (cli.frames < 0) usage("--frames must be 0 or more");
    } else push_engine_opt(cli.options, key, cur.opt(eq));
  }
  if (cli.cond_frames > 0 && cli.cond_video.empty()) usage("--cond-frames requires --cond-video");
  if (cli.cond_tail && cli.cond_video.empty()) usage("--cond-tail requires --cond-video");
  if (cli.cond_tail && cli.cond_frames <= 0) usage("--cond-tail requires positive --cond-frames");
  if ((cli.width == 0) != (cli.height == 0)) usage("--width and --height must both be set");
  for (const fs::path& file : list) {
    std::ifstream in(file);
    if (!in) usage("cannot read " + file.string());
    for (std::string line; std::getline(in, line);)
      if (const auto first = line.find_first_not_of(" \t\r"); first != std::string::npos && line[first] != '#')
        cli.guides.push_back(line.substr(first, line.find_last_not_of(" \t\r") - first + 1));
  }
  if (cli.output.empty() && !cli.request.empty()) usage("-o is missing");
  return cli;
}

cli::ServeConfig parse_serve(const std::vector<std::string>& args) {
  cli::ServeConfig cfg;
  bool port_set = false;
  std::string generic_model_dir, generic_dtype, peer_yields;  // --model-dir / --dtype / --peer-yields: soulxsinger's
  for (FlagCursor cur{args, 0, false}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "port") {
      cfg.port = parse_flag_int<int>(key, cur.need(key, eq));
      if (cfg.port <= 0 || cfg.port > 65535) usage("--port must be in 1..65535");
      port_set = true;
    } else if (key == "listen") {
      std::tie(cfg.host, cfg.port) = cli::parse_listen_addr(cur.need(key, eq));
      port_set = true;
    } else if (key == "device") {
      const std::string val = cur.need(key, eq);
      cfg.device = parse_flag_int<int>(key, val);
      cfg.engine_options.push_back("device=" + val);
    } else if (key == "qwen21") {
      cfg.qwen21.enabled = true;
    } else if (key == "qwen21-te") {
      cfg.qwen21.enabled = true;
      cfg.qwen21.te_path = cur.need(key, eq);
    } else if (key == "qwen21-tok") {
      cfg.qwen21.enabled = true;
      cfg.qwen21.tok_dir = cur.need(key, eq);
    } else if (key == "qwen21-vae") {
      cfg.qwen21.enabled = true;
      cfg.qwen21.vae_path = cur.need(key, eq);
    } else if (key == "qwen21-dit") {
      cfg.qwen21.enabled = true;
      cfg.qwen21.dit_path = cur.need(key, eq);
    } else if (key == "qwen21-allow-root") {
      cfg.qwen21.enabled = true;
      cfg.qwen21.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "longcat") {
      cfg.longcat.enabled = true;
    } else if (key == "longcat-model-dir") {
      cfg.longcat.enabled = true;
      cfg.longcat.model_dir = cur.need(key, eq);
    } else if (key == "longcat-vae") {
      cfg.longcat.enabled = true;
      cfg.longcat.vae_path = cur.need(key, eq);
    } else if (key == "longcat-lora-a") {
      cfg.longcat.enabled = true;
      cfg.longcat.lora_a_path = cur.need(key, eq);
    } else if (key == "longcat-lora-b") {
      cfg.longcat.enabled = true;
      cfg.longcat.lora_b_path = cur.need(key, eq);
    } else if (key == "longcat-fold-lora") {
      cfg.longcat.enabled = true;
      cfg.longcat.fold_lora = true;
    } else if (key == "longcat-v16") {
      cfg.longcat.enabled = true;
      cfg.longcat.is_v16 = true;
    } else if (key == "longcat-allow-root") {
      cfg.longcat.enabled = true;
      cfg.longcat.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "qwen3-tts") {
      cfg.qwen3tts.enabled = true;
    } else if (key == "qwen3-tts-model") {
      cfg.qwen3tts.enabled = true;
      cfg.qwen3tts.model_dir = cur.need(key, eq);
    } else if (key == "qwen3-tts-allow-root") {
      cfg.qwen3tts.enabled = true;
      cfg.qwen3tts.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "qwen3-tts-max-seq") {
      cfg.qwen3tts.enabled = true;
      cfg.qwen3tts.max_seq = parse_flag_int<int>(key, cur.need(key, eq));
    } else if (key == "qwen3-tts-tf32") {
      cfg.qwen3tts.enabled = true;
      cfg.qwen3tts.vocoder_tf32 = true;
    } else if (key == "acestep") {
      cfg.acestep.enabled = true;
    } else if (key == "acestep-checkpoints") {
      cfg.acestep.enabled = true;
      cfg.acestep.checkpoints_dir = cur.need(key, eq);
    } else if (key == "acestep-dit") {
      cfg.acestep.enabled = true;
      cfg.acestep.dit_dir = cur.need(key, eq);
    } else if (key == "acestep-lm") {
      cfg.acestep.enabled = true;
      cfg.acestep.lm_dir = cur.need(key, eq);
    } else if (key == "acestep-text-encoder") {
      cfg.acestep.enabled = true;
      cfg.acestep.text_encoder_dir = cur.need(key, eq);
    } else if (key == "acestep-vae") {
      cfg.acestep.enabled = true;
      cfg.acestep.vae_dir = cur.need(key, eq);
    } else if (key == "acestep-allow-root") {
      cfg.acestep.enabled = true;
      cfg.acestep.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "acestep-preload") {
      cfg.acestep.enabled = true;
      cfg.acestep.preload = true;
    } else if (key == "acestep-no-preload") {
      cfg.acestep.enabled = true;
      cfg.acestep.preload = false;
    } else if (key == "music3") {
      cfg.music3.enabled = true;
    } else if (key == "music3-te" || key == "music3-text-encoder") {
      cfg.music3.enabled = true;
      cfg.music3.text_encoder = cur.need(key, eq);
    } else if (key == "music3-dit") {
      cfg.music3.enabled = true;
      cfg.music3.dit = cur.need(key, eq);
    } else if (key == "music3-dav" || key == "music3-vocoder") {
      cfg.music3.enabled = true;
      cfg.music3.vocoder = cur.need(key, eq);
    } else if (key == "music3-max-seq") {
      cfg.music3.enabled = true;
      cfg.music3.max_ar_seq = parse_flag_int<int>(key, cur.need(key, eq));
    } else if (key == "music3-allow-root") {
      cfg.music3.enabled = true;
      cfg.music3.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "music3-preload") {
      cfg.music3.enabled = true;
      cfg.music3.preload = true;
    } else if (key == "music3-no-preload") {
      cfg.music3.enabled = true;
      cfg.music3.preload = false;
    } else if (key == "acemusic-flash" || key == "acemusic") {
      cfg.acemusic.enabled = true;
    } else if (key == "model") {
      const std::string val = cur.need(key, eq);
      if (val == "acemusic-flash") cfg.acemusic.enabled = true;
      else if (val == "diffrhythm2") cfg.diffrhythm2.enabled = true;
      else if (val == "soulxsinger" || val == "soulxsinger-svc") cfg.soulxsinger.enabled = true;
      else if (val == "songgen" || val == "songgen-levo") cfg.songgen.enabled = true;
      else push_engine_opt(cfg.engine_options, key, val);
    } else if (key == "soulxsinger" || key == "soulxsinger-svc") {
      cfg.soulxsinger.enabled = true;
    } else if (key == "soulxsinger-model-dir") {
      cfg.soulxsinger.enabled = true;
      cfg.soulxsinger.model_dir = cur.need(key, eq);
    } else if (key == "model-dir") {
      generic_model_dir = cur.need(key, eq);
    } else if (key == "dtype") {
      generic_dtype = cur.need(key, eq);
    } else if (key == "peer-yields") {
      peer_yields = cur.need(key, eq);
    } else if (key == "peer-yield-path") {
      cfg.soulxsinger.peer_yield_path = cur.need(key, eq);
      if (cfg.soulxsinger.peer_yield_path.empty() || cfg.soulxsinger.peer_yield_path.front() != '/')
        usage("--peer-yield-path must start with '/'");
    } else if (key == "soulxsinger-allow-root") {
      cfg.soulxsinger.enabled = true;
      cfg.soulxsinger.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "soulxsinger-max-seconds") {
      cfg.soulxsinger.enabled = true;
      cfg.soulxsinger.max_target_seconds = parse_flag_float(key, cur.need(key, eq));
    } else if (key == "soulxsinger-max-prompt-seconds") {
      cfg.soulxsinger.enabled = true;
      cfg.soulxsinger.max_prompt_seconds = parse_flag_float(key, cur.need(key, eq));
    } else if (key == "soulxsinger-no-preload") {
      cfg.soulxsinger.enabled = true;
      cfg.soulxsinger.preload = false;
    } else if (key == "acemusic-model-dir") {
      cfg.acemusic.enabled = true;
      cfg.acemusic.model_dir = cur.need(key, eq);
    } else if (key == "acemusic-lm-f32-resident" || key == "lm-f32-resident") {
      cfg.acemusic.lm_f32 = true;
    } else if (key == "acemusic-dit-f32-resident" || key == "dit-f32-resident") {
      cfg.acemusic.dit_f32 = true;
    } else if (key == "acemusic-max-duration") {
      cfg.acemusic.enabled = true;
      cfg.acemusic.max_duration = parse_flag_float(key, cur.need(key, eq));
    } else if (key == "acemusic-allow-root") {
      cfg.acemusic.enabled = true;
      cfg.acemusic.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "acemusic-no-preload") {
      cfg.acemusic.enabled = true;
      cfg.acemusic.preload = false;
    } else if (key == "diffrhythm2") {
      cfg.diffrhythm2.enabled = true;
    } else if (key == "diffrhythm2-model-dir") {
      cfg.diffrhythm2.enabled = true;
      cfg.diffrhythm2.model_dir = cur.need(key, eq);
    } else if (key == "diffrhythm2-dit") {
      cfg.diffrhythm2.enabled = true;
      cfg.diffrhythm2.dit_dir = cur.need(key, eq);
    } else if (key == "diffrhythm2-vocoder") {
      cfg.diffrhythm2.enabled = true;
      cfg.diffrhythm2.vocoder_dir = cur.need(key, eq);
    } else if (key == "diffrhythm2-text-encoder") {
      cfg.diffrhythm2.enabled = true;
      cfg.diffrhythm2.text_encoder_dir = cur.need(key, eq);
    } else if (key == "diffrhythm2-dtype") {
      cfg.diffrhythm2.enabled = true;
      cfg.diffrhythm2.dtype = cur.need(key, eq);
      if (cfg.diffrhythm2.dtype != "f32" && cfg.diffrhythm2.dtype != "bf16" && cfg.diffrhythm2.dtype != "f16")
        usage("--diffrhythm2-dtype must be f32, bf16 or f16");
    } else if (key == "diffrhythm2-max-duration") {
      cfg.diffrhythm2.enabled = true;
      cfg.diffrhythm2.max_duration = parse_flag_float(key, cur.need(key, eq));
    } else if (key == "diffrhythm2-allow-root") {
      cfg.diffrhythm2.enabled = true;
      cfg.diffrhythm2.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "diffrhythm2-no-preload") {
      cfg.diffrhythm2.enabled = true;
      cfg.diffrhythm2.preload = false;
    } else if (key == "songgen") {
      cfg.songgen.enabled = true;
    } else if (key == "songgen-model-dir") {
      cfg.songgen.enabled = true;
      cfg.songgen.model_dir = cur.need(key, eq);
    } else if (key == "songgen-tokenizer-dir") {
      cfg.songgen.enabled = true;
      cfg.songgen.tokenizer_dir = cur.need(key, eq);
    } else if (key == "songgen-dtype") {
      cfg.songgen.enabled = true;
      cfg.songgen.dtype = cur.need(key, eq);
      if (cfg.songgen.dtype != "f32" && cfg.songgen.dtype != "bf16" && cfg.songgen.dtype != "f16")
        usage("--songgen-dtype must be f32, bf16 or f16");
    } else if (key == "songgen-max-duration") {
      cfg.songgen.enabled = true;
      cfg.songgen.max_duration = parse_flag_float(key, cur.need(key, eq));
    } else if (key == "songgen-allow-root") {
      cfg.songgen.enabled = true;
      cfg.songgen.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "songgen-no-preload") {
      cfg.songgen.enabled = true;
      cfg.songgen.preload = false;
    } else if (key == "yue2") {
      cfg.yue2.enabled = true;
    } else if (key == "yue2-model") {
      cfg.yue2.enabled = true;
      cfg.yue2.model_dir = cur.need(key, eq);
    } else if (key == "yue2-vae") {
      cfg.yue2.enabled = true;
      cfg.yue2.vae_dir = cur.need(key, eq);
    } else if (key == "yue2-max-seq") {
      cfg.yue2.enabled = true;
      cfg.yue2.max_seq = parse_flag_int<int>(key, cur.need(key, eq));
    } else if (key == "yue2-allow-root") {
      cfg.yue2.enabled = true;
      cfg.yue2.allowed_roots.push_back(cur.need(key, eq));
    } else if (key == "yue2-preload") {
      cfg.yue2.enabled = true;
      cfg.yue2.preload = true;
    } else if (key == "yue2-no-preload") {
      cfg.yue2.enabled = true;
      cfg.yue2.preload = false;
    } else push_engine_opt(cfg.engine_options, key, cur.opt(eq));
  }
  if (cfg.acemusic.enabled && !port_set) cfg.port = cli::k_acemusic_port;
  if (cfg.acemusic.enabled && cfg.host != "127.0.0.1" && cli::ascii_lower(cfg.host) != "localhost")
    usage("serve --acemusic-flash binds loopback only (127.0.0.1), got '" + cfg.host + "'");
  if (cfg.diffrhythm2.enabled && cfg.acemusic.enabled) usage("serve takes --diffrhythm2 or --acemusic-flash, not both");
  if (cfg.diffrhythm2.enabled && cfg.soulxsinger.enabled) usage("serve takes --diffrhythm2 or --soulxsinger, not both");
  if (cfg.diffrhythm2.enabled && !port_set) cfg.port = cli::k_diffrhythm2_port;
  if (cfg.diffrhythm2.enabled && cfg.host != "127.0.0.1" && cli::ascii_lower(cfg.host) != "localhost")
    usage("serve --diffrhythm2 binds loopback only (127.0.0.1), got '" + cfg.host + "'");
  if (cfg.songgen.enabled && cfg.acemusic.enabled) usage("serve takes --songgen or --acemusic-flash, not both");
  if (cfg.songgen.enabled && cfg.diffrhythm2.enabled) usage("serve takes --songgen or --diffrhythm2, not both");
  if (cfg.songgen.enabled && cfg.soulxsinger.enabled) usage("serve takes --songgen or --soulxsinger, not both");
  if (cfg.songgen.enabled && !port_set) cfg.port = cli::k_songgen_port;
  if (cfg.songgen.enabled && cfg.host != "127.0.0.1" && cli::ascii_lower(cfg.host) != "localhost")
    usage("serve --songgen binds loopback only (127.0.0.1), got '" + cfg.host + "'");
  if (cfg.soulxsinger.enabled) {
    if (!port_set) cfg.port = cli::k_soulxsinger_port;
    if (cfg.host != "127.0.0.1" && cli::ascii_lower(cfg.host) != "localhost")
      usage("serve --soulxsinger binds loopback only (127.0.0.1), got '" + cfg.host + "'");
    if (cfg.soulxsinger.model_dir.empty()) cfg.soulxsinger.model_dir = generic_model_dir;
    if (cfg.soulxsinger.model_dir.empty()) usage("serve --soulxsinger: --model-dir <dir> is required");
    if (!generic_dtype.empty() && !soulxsinger::parse_storage(generic_dtype, cfg.soulxsinger.storage))
      usage("serve --soulxsinger: --dtype must be fp32 or bf16, got '" + generic_dtype + "'");
    try {
      cfg.soulxsinger.peer_ports = cli::soulx::parse_peer_ports(peer_yields, cfg.port);
    } catch (const std::exception& e) {
      usage(std::string("--peer-yields: ") + e.what());
    }
  } else {
    if (!generic_model_dir.empty()) push_engine_opt(cfg.engine_options, "model-dir", generic_model_dir);
    if (!generic_dtype.empty()) push_engine_opt(cfg.engine_options, "dtype", generic_dtype);
    if (!peer_yields.empty()) usage("--peer-yields is only supported by serve --soulxsinger");
  }
  return cfg;
}

QuantizeCli parse_quantize(const std::vector<std::string>& args) {
  QuantizeCli q;
  for (FlagCursor cur{args, 0, true}; !cur.done();) {
    auto [key, eq] = cur.next();
    if (key == "in" || key == "checkpoint") { q.input = cur.need(key, eq); q.options.push_back("checkpoint=" + q.input.string()); }
    else if (key == "output") q.output = cur.need(key, eq);
    else push_engine_opt(q.options, key, cur.opt(eq));
  }
  if (q.input.empty()) usage("quantize: --in <checkpoint> is missing");
  if (q.output.empty()) usage("quantize: -o <out.safetensors> is missing");
  return q;
}

struct Engine {
  h3_engine* handle = nullptr;
  explicit Engine(const std::vector<std::string>& options, h3_progress_fn fn = nullptr, void* ctx = nullptr) {
    std::vector<const char*> pairs;
    pairs.reserve(options.size());
    for (const std::string& o : options) pairs.push_back(o.c_str());
    handle = h3_open_ex(pairs.data(), int(pairs.size()), fn, ctx);
    if (!handle) throw std::runtime_error(h3_error(nullptr));
  }
  ~Engine() { h3_close(handle); }
  Engine(const Engine&) = delete;
  h3_outputs render(const h3_inputs& inputs) const {
    h3_outputs outputs{};
    if (h3_render(handle, &inputs, &outputs)) throw std::runtime_error(h3_error(handle));
    return outputs;
  }
};

struct HudDetachGuard {
  h3_engine* handle = nullptr;
  std::unique_ptr<cli::PreviewHud>& hud;
  ~HudDetachGuard() { finish(); }
  void finish() {
    if (!hud) return;
    if (handle) h3_set_progress(handle, nullptr, nullptr);
    hud->finish();
    hud.reset();
  }
};

h3_outputs render_with_hud(const Engine& engine, const h3_inputs& inputs, const std::string& name,
                           HudDetachGuard& open_guard, bool& had_preview) {
  if (open_guard.hud) {
    had_preview = true;
    open_guard.hud->set_output_name(name);
    const h3_outputs out = engine.render(inputs);
    open_guard.finish();
    return out;
  }
  std::unique_ptr<cli::PreviewHud> clip_hud;
  if (cli::is_preview_enabled(h3_preview_mode(engine.handle), 2)) {
    clip_hud = std::make_unique<cli::PreviewHud>(name);
    h3_set_progress(engine.handle, cli::PreviewHud::callback, clip_hud.get());
  }
  HudDetachGuard clip_guard{engine.handle, clip_hud};
  had_preview = clip_hud != nullptr;
  return engine.render(inputs);
}

void render_request(const Cli& cli) {
  const Safetensors request(cli.request);
  const auto scalar = [&](const char* name) { return *reinterpret_cast<const std::int32_t*>(request.at(name).data); };
  std::unique_ptr<cli::PreviewHud> open_hud;
  if (cli::is_preview_enabled(requested_preview_mode(cli.options), 2))
    open_hud = std::make_unique<cli::PreviewHud>(cli.output.filename().string());
  const Engine engine(cli.options, open_hud ? cli::PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};
  h3_inputs inputs{};
  inputs.request = cli.request.c_str();
  bool had_preview = false;
  const h3_outputs out = render_with_hud(engine, inputs, cli.output.filename().string(), detach, had_preview);
  const std::vector<std::int64_t> shape = {24, scalar("video_t"), scalar("video_h"), scalar("video_w")};
  const TensorView latent{Dtype::f32, shape, reinterpret_cast<const std::byte*>(out.latent), out.latent_floats * sizeof(float)};
  write_safetensors(cli.output, std::vector<std::pair<std::string, TensorView>>{{"video", latent}});
}

std::vector<fs::path> outputs_of(const Cli& cli) {
  const fs::path default_dir = [] {
    if (const std::string env = os::env_var("TELA_OUTPUT_DIR"); !env.empty()) return fs::path(env);
    const fs::path home = os::home_dir();
    return home.empty() ? fs::path("tela-output") : (home / "tela-output");
  }();
  const fs::path out = cli.output.empty() ? default_dir : cli.output;
  if (cli.guides.size() <= 1) {
    const std::string raw = out.string();
    const bool trailing_sep = !raw.empty() && (raw.back() == '/' || raw.back() == '\\');
    if (cli.output.empty() || trailing_sep || fs::is_directory(out) || !out.has_extension()) {
      fs::create_directories(out);
      const std::time_t now = std::time(nullptr);
      std::tm tm_buf{};
#if defined(_WIN32)
      localtime_s(&tm_buf, &now);
#else
      localtime_r(&now, &tm_buf);
#endif
      char buf[32]{};
      std::strftime(buf, sizeof(buf), "%Y%m%d_%H%M%S", &tm_buf);
      return {out / (std::string("tela_") + buf + "_s" + std::to_string(cli.seed) + (cli.frames == 1 ? ".png" : ".mp4"))};
    }
    if (const fs::path parent = out.parent_path(); !parent.empty()) fs::create_directories(parent);
    return {out};
  }
  std::vector<fs::path> files;
  std::set<std::string> stems;
  for (const fs::path& guide : cli.guides) {
    if (!stems.insert(guide.stem().string()).second)
      throw std::runtime_error("two guides are named " + guide.stem().string() + ": a batch names its files after them");
    files.push_back(out / (guide.stem().string() + ".mp4"));
  }
  fs::create_directories(out);
  return files;
}

void render_clips(const Cli& cli) {
  if (!cli.has_prompt || cli.prompt.empty()) usage("--prompt is missing");
  for (const fs::path& g : cli.guides) if (!fs::exists(g)) throw std::runtime_error("no such guide " + g.string());
  for (const cli::SheetRef& s : cli.sheets) if (!fs::exists(s.path)) throw std::runtime_error("no such reference image " + s.path.string());
  if (!cli.audio.empty() && !fs::exists(cli.audio)) throw std::runtime_error("no such audio " + cli.audio.string());
  if (!cli.first_frame.empty() && !fs::exists(cli.first_frame)) throw std::runtime_error("no such first_frame " + cli.first_frame.string());
  if (!cli.last_frame.empty() && !fs::exists(cli.last_frame)) throw std::runtime_error("no such last_frame " + cli.last_frame.string());
  if (!cli.cond_video.empty() && !fs::exists(cli.cond_video)) throw std::runtime_error("no such cond_video " + cli.cond_video.string());
  if (!cli.cond_audio.empty() && !fs::exists(cli.cond_audio)) throw std::runtime_error("no such cond_audio " + cli.cond_audio.string());
  const std::vector<fs::path> files = outputs_of(cli);
  const std::size_t run_count = std::max<std::size_t>(1, cli.guides.size());

  auto clip_limit = [](int frames) {
    if (frames <= 0) return 0;
    int n = std::max(5, frames);
    while (n % 17 != 5) ++n;
    return n;
  };
  const int max_clip_frames = clip_limit(cli.frames);

  struct InitialMedia {
    std::vector<engine::Picture> sheets;
    engine::Pcm sound;
    engine::Clip first_clip;
    engine::Picture first_frame;
    engine::Picture last_frame;
    engine::Clip cond_video;
    engine::Pcm cond_audio;
  };
  auto init_fut = std::async(std::launch::async, [&] {
    InitialMedia m;
    m.sheets.reserve(cli.sheets.size());
    for (const cli::SheetRef& s : cli.sheets) m.sheets.push_back(engine::read_picture(s.path));
    if (!cli.audio.empty()) m.sound = engine::read_pcm(cli.audio);
    if (!cli.guides.empty()) m.first_clip = engine::read_clip(cli.guides[0], max_clip_frames);
    if (!cli.first_frame.empty()) m.first_frame = engine::read_picture(cli.first_frame);
    if (!cli.last_frame.empty()) m.last_frame = engine::read_picture(cli.last_frame);
    if (!cli.cond_video.empty()) {
      const auto snap_cond = [](int n) { return (n < 5) ? 1 : ((n - 5) / 17) * 17 + 5; };
      const int eff_cond = (cli.cond_tail && cli.cond_frames > 0) ? snap_cond(cli.cond_frames) : cli.cond_frames;
      const int cond_limit = eff_cond > 0 ? eff_cond : max_clip_frames;
      m.cond_video = engine::read_clip(cli.cond_video, cond_limit, cli.cond_tail);
      if (eff_cond > 0 && m.cond_video.count < eff_cond)
        throw std::runtime_error("cond_video has only " + std::to_string(m.cond_video.count) + " frames, need " +
                                 std::to_string(eff_cond));
    }
    if (!cli.cond_audio.empty()) m.cond_audio = engine::read_pcm(cli.cond_audio);
    return m;
  });

  std::unique_ptr<cli::PreviewHud> open_hud;
  if (cli::is_preview_enabled(requested_preview_mode(cli.options), 2))
    open_hud = std::make_unique<cli::PreviewHud>(files[0].filename().string());
  const Engine engine(cli.options, open_hud ? cli::PreviewHud::callback : nullptr, open_hud.get());
  HudDetachGuard detach{engine.handle, open_hud};

  InitialMedia init = init_fut.get();
  std::vector<h3_picture> sheet_views;
  sheet_views.reserve(cli.sheets.size());
  for (std::size_t i = 0; i < cli.sheets.size(); ++i)
    sheet_views.push_back({init.sheets[i].rgb.data(), init.sheets[i].width, init.sheets[i].height, cli.sheets[i].mp});

  std::future<void> pending_write;
  std::future<engine::Clip> next_clip_fut;
  auto flush_write = [&] { if (pending_write.valid()) pending_write.get(); };
  try {
    for (std::size_t i = 0; i < run_count; ++i) {
      const auto start = std::chrono::steady_clock::now();
      const engine::Clip clip = (i == 0) ? std::move(init.first_clip) : next_clip_fut.get();
      if (i + 1 < cli.guides.size()) {
        const fs::path next_guide = cli.guides[i + 1];
        next_clip_fut = std::async(std::launch::async, [next_guide, max_clip_frames] {
          return engine::read_clip(next_guide, max_clip_frames);
        });
      }
      const int eff_frames = (cli.frames == 0 && cli::is_image_output_ext(files[i])) ? 1 : cli.frames;
      const h3_inputs inputs = cli::build_inputs(clip, sheet_views, cli.prompt, !cli.audio.empty(), init.sound,
                                                 cli.width, cli.height, eff_frames, cli.seed, cli.prompt_neg, cli.cfg,
                                                 cli.first_frame.empty() ? nullptr : &init.first_frame,
                                                 cli.last_frame.empty() ? nullptr : &init.last_frame,
                                                 cli.cond_video.empty() ? nullptr : &init.cond_video,
                                                 cli.cond_frame_idx,
                                                 cli.cond_audio.empty() ? nullptr : &init.cond_audio);
      bool had_preview = false;
      const h3_outputs out = render_with_hud(engine, inputs, files[i].filename().string(), detach, had_preview);
      flush_write();
      if (files[i].has_parent_path()) fs::create_directories(files[i].parent_path());
      if (i + 1 < run_count) {
        auto owned = std::make_shared<cli::OwnedOutput>(cli::copy_output(out));
        const fs::path dst = files[i];
        pending_write = std::async(std::launch::async, [owned, dst] { cli::write_output_media(owned->view(), dst); });
      } else {
        cli::write_output_media(out, files[i]);
      }
      if (!had_preview) {
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        const std::string guide_str = i < cli.guides.size() ? cli.guides[i].string() : "none";
        log("clip", "i=" + std::to_string(i + 1) + "/" + std::to_string(run_count) + " guide=" + guide_str +
                        " out=" + files[i].string() + " hit=" + std::to_string(out.is_cache_hit) +
                        " encode_ms=" + std::to_string(out.encode_ms) + " sample_ms=" + std::to_string(out.sample_ms) +
                        " decode_ms=" + std::to_string(out.decode_ms) + " s=" + std::to_string(seconds));
      }
    }
    flush_write();
  } catch (...) {
    if (next_clip_fut.valid()) { try { next_clip_fut.wait(); } catch (...) {} }
    if (pending_write.valid()) { try { pending_write.wait(); } catch (...) {} }
    throw;
  }
}

int run_quantize(const QuantizeCli& q) {
  std::vector<const char*> ptrs;
  ptrs.reserve(q.options.size());
  for (const std::string& o : q.options) ptrs.push_back(o.c_str());
  std::unique_ptr<cli::PreviewHud> hud;
  if (cli::is_preview_enabled(requested_preview_mode(q.options), 2))
    hud = std::make_unique<cli::PreviewHud>(q.output.filename().string());
  const std::string out_str = q.output.string();
  const int rc = h3_quantize_checkpoint(ptrs.data(), int(ptrs.size()), out_str.c_str(),
                                        hud ? cli::PreviewHud::callback : nullptr, hud.get());
  if (hud) hud->finish();
  if (rc != 0) throw std::runtime_error(h3_error(nullptr));
  return 0;
}

}

int main(int argc, char** argv) {
  cli::install_cli_signal_handlers();
#ifdef _WIN32
  std::vector<std::string> utf8_args;
  {
    int wargc = 0;
    if (wchar_t** wargv = ::CommandLineToArgvW(::GetCommandLineW(), &wargc)) {
      utf8_args.reserve(static_cast<std::size_t>(wargc));
      for (int k = 0; k < wargc; ++k) {
        const int need = ::WideCharToMultiByte(CP_UTF8, 0, wargv[k], -1, nullptr, 0, nullptr, nullptr);
        std::string s(need > 1 ? static_cast<std::size_t>(need - 1) : 0, '\0');
        if (need > 1) ::WideCharToMultiByte(CP_UTF8, 0, wargv[k], -1, s.data(), need, nullptr, nullptr);
        utf8_args.push_back(std::move(s));
      }
      ::LocalFree(wargv);
    }
  }
  const int eff_argc = utf8_args.empty() ? argc : static_cast<int>(utf8_args.size());
  auto arg_at = [&](int idx) -> std::string { return utf8_args.empty() ? std::string(argv[idx]) : utf8_args[idx]; };
#else
  const int eff_argc = argc;
  auto arg_at = [&](int idx) -> std::string { return std::string(argv[idx]); };
#endif
  try {
    if (eff_argc < 2) usage("the command is `render`, `serve`, `doctor`, or `quantize`");
    const std::string cmd = arg_at(1);
    if (cmd == "--version" || cmd == "-V" || cmd == "version") { std::printf("sfumato tela %s (abi v%u)\n", H3_VERSION, h3_abi_version()); return 0; }
    if (cmd == "--help" || cmd == "-h" || cmd == "help") { std::printf("sfumato tela %s (abi v%u)\n%s\n", H3_VERSION, h3_abi_version(), usage_text().c_str()); return 0; }
    std::vector<std::string> rest;
    rest.reserve(static_cast<std::size_t>(eff_argc - 2));
    for (int k = 2; k < eff_argc; ++k) rest.push_back(arg_at(k));
    if (cmd == "render") { const Cli cli = parse_render(rest); cli.request.empty() ? render_clips(cli) : render_request(cli); return 0; }
    if (cmd == "serve") return cli::run_serve(parse_serve(rest));
    if (cmd == "doctor") return cli::run_doctor(rest);
    if (cmd == "quantize") return run_quantize(parse_quantize(rest));
    if (cmd == "longcat") return cli::run_longcat(rest);
    if (cmd == "qwen3-tts") return cli::run_qwen3_tts(rest);
    if (cmd == "acestep") return cli::run_acestep(rest);
    if (cmd == "music3") return cli::run_music3(rest);
    if (cmd == "yue2") return cli::run_yue2(rest);
    usage("the command is `render`, `serve`, `doctor`, `quantize`, `longcat`, `qwen3-tts`, or `acestep`");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "tela: %s\n", error.what());
    return 1;
  }
}
