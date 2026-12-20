#include "engine/options.h"

#include "core/parse.h"
#include "models/dit/model.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::engine {
namespace {

using parse::ascii_lower;
using parse::fail;
using parse::named;
using parse::number;

template <class T = float>
T positive(std::string_view key, std::string_view value, std::string_view text) {
  const T parsed = number<T>(key, value, text);
  if (parsed <= T(0)) fail(key, value, "must be positive");
  return parsed;
}

std::vector<std::string_view> split(std::string_view text, char separator) {
  std::vector<std::string_view> pieces;
  for (std::size_t from = 0;;) {
    const std::size_t at = text.find(separator, from);
    pieces.push_back(text.substr(from, at == std::string_view::npos ? at : at - from));
    if (at == std::string_view::npos) return pieces;
    from = at + 1;
  }
}

std::string_view trim(std::string_view text) {
  constexpr std::string_view blanks = " \t\r";
  const std::size_t first = text.find_first_not_of(blanks);
  return first == std::string_view::npos ? "" : text.substr(first, text.find_last_not_of(blanks) - first + 1);
}

void set_path(std::filesystem::path& target, std::string_view key, std::string_view value) {
  if (value.empty()) fail(key, value, "is empty");
  target = value;
}

bool parse_toggle(std::string_view key, std::string_view value, bool allow_true_false = true) {
  if (value.empty() || value == "on" || value == "1" || (allow_true_false && value == "true")) return true;
  if (value == "off" || value == "0" || (allow_true_false && value == "false")) return false;
  fail(key, value, "on or off");
}

float parse_drop(std::string_view key, std::string_view value, std::string_view text,
                 const char* err = "drop must be in (0, 1)") {
  const float drop = number<float>(key, value, text);
  if (!(drop > 0.f && drop < 1.f)) fail(key, value, err);
  return drop;
}

struct ParseState {
  bool has_loras = false;
  bool has_ref_lora = false;
  bool has_knots = false;
  bool has_stage2_knots = false;
};

void clear_default_ref_lora(Options& options, const ParseState& state) {
  if (!state.has_ref_lora && options.codec_opsd.lora.filename() == k_default_ref_lora)
    options.codec_opsd.lora.clear();
}

std::size_t parse_vram_budget_bytes(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "0" || low == "off" || low == "none") return 0;
  std::size_t unit = 0;
  std::string_view num;
  if (low.ends_with("gib")) {
    unit = std::size_t(1) << 30;
    num = std::string_view(low).substr(0, low.size() - 3);
  } else if (low.ends_with("gb")) {
    unit = std::size_t(1) << 30;
    num = std::string_view(low).substr(0, low.size() - 2);
  } else if (low.ends_with("mib")) {
    unit = std::size_t(1) << 20;
    num = std::string_view(low).substr(0, low.size() - 3);
  } else if (low.ends_with("mb")) {
    unit = std::size_t(1) << 20;
    num = std::string_view(low).substr(0, low.size() - 2);
  } else {
    fail(key, value, "wanted auto, <MiB>mb, or <GiB>gb (e.g. 8gb, 12gb, 16gb, 7230mb)");
  }
  if (num.empty()) fail(key, value, "missing numeric amount before unit");
  const double amount = positive<double>(key, value, num);
  const double bytes = amount * double(unit);
  if (!(bytes > 0.0 && bytes <= double(std::size_t(1024) << 30)))
    fail(key, value, "budget out of range (must be <= 1024 GiB)");
  return static_cast<std::size_t>(std::llround(bytes));
}

int parse_nonneg_int(std::string_view key, std::string_view value) {
  const std::string low = ascii_lower(value);
  if (low == "auto" || low == "off") return 0;
  const int n = number<int>(key, value, value);
  if (n < 0) fail(key, value, "must be 0 or more");
  return n;
}

std::vector<float> parse_knots(std::string_view key, std::string_view value) {
  std::vector<float> out;
  for (const std::string_view piece : split(value, ',')) out.push_back(number<float>(key, value, piece));
  if (out.size() < 2) fail(key, value, "needs at least 2 values");
  if (out.front() > 1.f || out.back() < 0.f) fail(key, value, "every knot must be in [0, 1]");
  for (std::size_t i = 1; i < out.size(); ++i)
    if (!(out[i] < out[i - 1])) fail(key, value, "knots must strictly decrease");
  return out;
}

void apply_sampler(Options& options, std::string_view key, std::string_view value, const ParseState& state) {
  const std::string low = ascii_lower(value);
  for (const auto& [name, val] : model::sampler_names) {
    if (low == name) {
      if (val != options.pack.sampler && !state.has_knots) options.pack.knots.clear();
      options.pack.sampler = val;
      options.sampler_name = low;
      options.has_explicit_sampler = true;
      return;
    }
  }
  fail(key, value, "must be one of lcm euler piflow");
}

float parse_denoise(std::string_view key, std::string_view value) {
  const float d = number<float>(key, value, value);
  if (!(d > 0.f && d <= 1.f)) fail(key, value, "must be in (0, 1]");
  return d;
}

void parse_shift_pair(std::string_view key, std::string_view value, float& sv, float& sa, bool is_pinned,
                      std::vector<float>& knots) {
  const std::vector<std::string_view> parts = split(value, '/');
  if (parts.size() != 2) fail(key, value, "wanted video/audio");
  const float next_sv = positive(key, value, parts[0]), next_sa = positive(key, value, parts[1]);
  if ((next_sv != sv || next_sa != sa) && !is_pinned) knots.clear();
  sv = next_sv, sa = next_sa;
}

void parse_stage2_size(std::string_view key, std::string_view value, Stage2Options& s2) {
  const std::string low = ascii_lower(trim(value));
  if (low == "off" || low == "auto" || low == "default") {
    s2.width = s2.height = 0;
    s2.megapixels = 0.0;
    return;
  }
  if (low.ends_with("mp")) {
    s2.megapixels = positive<double>(key, value, low.substr(0, low.size() - 2));
    s2.width = s2.height = 0;
    return;
  }
  const std::size_t x = low.find('x');
  if (x != std::string::npos && low.find('x', x + 1) == std::string::npos) {
    const int w = number<int>(key, value, low.substr(0, x));
    const int h = number<int>(key, value, low.substr(x + 1));
    if (w <= 0 || h <= 0) fail(key, value, "dimensions must be positive");
    s2.width = w, s2.height = h, s2.megapixels = 0.0;
    return;
  }
  fail(key, value, "must be <float>mp or <int>x<int>");
}

bool apply_extend_option(ExtendSigmas& ext, std::string_view subkey, std::string_view full_key,
                         std::string_view value, bool is_pinned, std::vector<float>& knots) {
  auto clear_auto = [&] {
    if (!is_pinned) knots.clear();
  };
  if (subkey == "extend_steps" || subkey == "extend-steps") {
    const int n = number<int>(full_key, value, value);
    if (n < 1) fail(full_key, value, "must be 1 or more");
    if (n != ext.steps) clear_auto();
    ext.steps = n;
  } else if (subkey == "extend_start" || subkey == "extend-start") {
    const float v = number<float>(full_key, value, value);
    if (v != -1.f && v < 0.f) fail(full_key, value, "must be -1 or >= 0");
    if (v != ext.start_at_sigma) clear_auto();
    ext.start_at_sigma = v;
  } else if (subkey == "extend_end" || subkey == "extend-end") {
    const float v = number<float>(full_key, value, value);
    if (v < 0.f) fail(full_key, value, "must be >= 0");
    if (v != ext.end_at_sigma) clear_auto();
    ext.end_at_sigma = v;
  } else if (subkey == "extend_spacing" || subkey == "extend-spacing") {
    const ExtendSpacing sp = named(full_key, value, extend_spacing_names, ascii_lower(value));
    if (sp != ext.spacing) clear_auto();
    ext.spacing = sp;
  } else {
    return false;
  }
  return true;
}

bool apply_stage2_option(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  Stage2Options& s2 = options.stage2;
  std::string norm_k(key);
  std::replace(norm_k.begin(), norm_k.end(), '-', '_');
  if (!std::string_view(norm_k).starts_with("stage2_")) return false;
  const std::string_view sub = std::string_view(norm_k).substr(7);

  if (sub == "steps") {
    const int n = number<int>(key, value, value);
    if (n < 0) fail(key, value, "must be 0 or more");
    s2.steps = n;
    s2.knots.clear(), state.has_stage2_knots = false, s2.has_explicit_knots = (n > 0);
  } else if (sub == "denoise") {
    const float d = parse_denoise(key, value);
    if (d != s2.denoise && !state.has_stage2_knots) s2.knots.clear();
    s2.denoise = d;
  } else if (sub == "sampler") {
    const model::Sampler sp = named(key, value, model::sampler_names, ascii_lower(value));
    if (sp != s2.sampler && !state.has_stage2_knots) s2.knots.clear();
    s2.sampler = sp;
  } else if (sub == "scheduler") {
    const Scheduler sc = named(key, value, scheduler_names, ascii_lower(value));
    if (sc != s2.scheduler && !state.has_stage2_knots) s2.knots.clear();
    s2.scheduler = sc;
  } else if (sub == "size") {
    parse_stage2_size(key, value, s2);
  } else if (sub == "width" || sub == "height") {
    const int v = number<int>(key, value, value);
    if (v < 0) fail(key, value, "must be 0 or a positive dimension");
    (sub == "width" ? s2.width : s2.height) = v;
    if (v > 0) s2.megapixels = 0.0;
  } else if (sub == "megapixels") {
    s2.megapixels = positive<double>(key, value, value);
    s2.width = s2.height = 0;
  } else if (sub == "seed") {
    const std::string low = ascii_lower(value);
    if (low == "auto" || low == "-1" || low == "random") s2.seed.reset();
    else s2.seed = number<std::uint64_t>(key, value, value);
  } else if (sub == "shift") {
    float sv = s2.shift_video.value_or(options.pack.shift_video);
    float sa = s2.shift_audio.value_or(options.pack.shift_audio);
    parse_shift_pair(key, value, sv, sa, state.has_stage2_knots, s2.knots);
    s2.shift_video = sv, s2.shift_audio = sa;
  } else if (sub == "cfg" || sub == "cfg_scale") {
    const float cfg = number<float>(key, value, value);
    if (cfg < 0.f) fail(key, value, "must be 0 or more");
    s2.cfg_scale = cfg;
  } else if (sub == "spark_warmup") {
    const float w = number<float>(key, value, value);
    if (!std::isfinite(w) || w < 0.f || w > 1.f) fail(key, value, "must be in [0, 1]");
    s2.spark_warmup = w;
  } else if (sub == "cooldown_s" || sub == "cooldown") {
    const double sec = number<double>(key, value, value);
    if (!std::isfinite(sec) || sec < 0.0 || sec > 600.0) fail(key, value, "must be in [0, 600]");
    s2.cooldown_s = sec;
  } else if (sub == "knots") {
    s2.knots = parse_knots(key, value);
    s2.steps = int(s2.knots.size()) - 1;
    state.has_stage2_knots = true, s2.has_explicit_knots = true;
  } else if (!apply_extend_option(s2.extend_sigmas, sub, key, value, state.has_stage2_knots, s2.knots)) {
    return false;
  }
  return true;
}

bool apply_steppe_option(Options& options, std::string_view key, std::string_view value) {
  std::string norm_k(key);
  std::replace(norm_k.begin(), norm_k.end(), '-', '_');
  if (!std::string_view(norm_k).starts_with("steppe_")) return false;
  const std::string_view sub = std::string_view(norm_k).substr(7);
  SteppeOptions& st = options.steppe;

  auto parse_hff = [&](std::string_view vtext) -> float {
    const std::string low = ascii_lower(vtext);
    if (low == "null" || low == "none" || low == "off") return -1.0f;
    const float v = number<float>(key, value, vtext);
    if (v > 1.0f) fail(key, value, "must be in [0, 1] or null/-1");
    return v < 0.0f ? -1.0f : v;
  };

  if (sub == "upscale") {
    st.upscale = parse_toggle(key, value);
  } else if (sub == "spatial") {
    st.spatial = parse_toggle(key, value);
  } else if (sub == "temporal") {
    st.temporal = parse_toggle(key, value);
  } else if (sub == "model") {
    const std::string low = ascii_lower(value);
    if (low == "auto" || low == "default" || low == "none") st.model.clear();
    else set_path(st.model, key, value);
  } else if (sub == "steps") {
    const int n = number<int>(key, value, value);
    if (n < 0) fail(key, value, "must be 0 or more");
    st.steps = n;
  } else if (sub == "hff") {
    st.hff = parse_hff(value);
  } else if (sub == "guidance") {
    st.guidance = positive<float>(key, value, value);
  } else if (sub == "negative_hff") {
    st.negative_hff = parse_hff(value);
  } else if (sub == "shift") {
    const std::string low = ascii_lower(value);
    if (low == "auto" || low == "default") st.shift = 0.0f;
    else {
      const float v = number<float>(key, value, value);
      if (v < 0.0f) fail(key, value, "must be 0 or more");
      st.shift = v;
    }
  } else if (sub == "noise_scale") {
    const std::string low = ascii_lower(value);
    if (low == "auto" || low == "default") st.noise_scale = -1.0f;
    else {
      const float v = number<float>(key, value, value);
      st.noise_scale = v < 0.0f ? -1.0f : v;
    }
  } else if (sub == "seed") {
    const std::string low = ascii_lower(value);
    if (low == "auto" || low == "same" || low == "inherit" || low == "-1") st.seed.reset();
    else st.seed = number<std::uint64_t>(key, value, value);
  } else if (sub == "temporal_window") {
    const int n = number<int>(key, value, value);
    if (n < 0) fail(key, value, "must be 0 or more");
    st.temporal_window = n;
  } else if (sub == "temporal_context") {
    const int n = number<int>(key, value, value);
    if (n < 1) fail(key, value, "must be 1 or more");
    st.temporal_context = n;
  } else {
    return false;
  }
  return true;
}

void apply_pair(Options& options, std::string_view pair, ParseState& state);

void read_preset(Options& options, std::string_view value, ParseState& state) {
  std::ifstream file{std::string(value)};
  if (!file) fail("preset", value, "cannot read the file");
  const bool saved_has_knots = state.has_knots;
  std::string text;
  for (int line = 1; std::getline(file, text); ++line) {
    const std::string_view pair = trim(text);
    if (pair.empty() || pair.front() == '#') continue;
    try {
      if (pair.substr(0, pair.find('=')) == "preset") fail("preset", value, "a preset cannot name a preset");
      apply_pair(options, pair, state);
    } catch (const std::runtime_error& error) {
      throw std::runtime_error(std::string(value) + ":" + std::to_string(line) + ": " + error.what());
    }
  }
  state.has_knots = saved_has_knots;
}

void apply_quant(Options& options, std::string_view value) {
  const std::size_t eq = value.find('=');
  if (eq == std::string_view::npos || eq == 0 || eq + 1 == value.size() || value.find('=', eq + 1) != std::string_view::npos)
    fail("quant", value, "wanted <part>=<type> (parts: dit, dense, sparse, vae-enc, vae-dec, text, audio)");
  const std::string part = ascii_lower(value.substr(0, eq)), type = ascii_lower(value.substr(eq + 1));

  if (part == "dit") {
    if (type == "bf16") { options.overrides.weights = linear::Format::bf16; options.overrides.linear = linear::Path::base; }
    else if (type == "int8") { options.overrides.weights = linear::Format::int8; options.overrides.linear = linear::Path::base; }
    else if (type == "int4" || type == "w4a4") { options.overrides.weights = linear::Format::int4; options.overrides.linear = linear::Path::base; }
    else if (type == "w4a8") { options.overrides.weights = linear::Format::int4; options.overrides.linear = linear::Path::w4a8; }
    else fail("quant", value, "dit must be one of bf16 int8 int4 w4a8");
  } else if (part == "dense") {
    if (type == "f16") options.overrides.dense = attn::Path::mma_int8_f16;
    else if (type == "fp8") options.overrides.dense = attn::Path::mma_fp8;
    else if (type == "int8") options.overrides.dense = attn::Path::mma_int8;
    else fail("quant", value, "dense must be one of f16 fp8 int8");
  } else if (part == "sparse") {
    if (type == "int8") options.overrides.sparse = attn::Path::mma_int8;
    else if (type == "fp8") options.overrides.sparse = attn::Path::mma_fp8;
    else fail("quant", value, "sparse must be one of fp8 int8");
  } else if (part == "vae-enc" || part == "vae_enc") {
    if (type == "int8" || type == "fp16") options.is_vae_encode_int8 = (type == "int8");
    else fail("quant", value, "vae-enc must be one of int8 fp16");
  } else if (part == "vae-dec" || part == "vae_dec") {
    if (type == "int4" || type == "int8") { options.video_vae_decode = vae_int8_file; options.is_vae_decode_int4 = (type == "int4"); }
    else fail("quant", value, "vae-dec must be one of int4 int8");
  } else if (part == "text") {
    if (type == "int8" || type == "int4") options.is_text_int4 = (type == "int4");
    else fail("quant", value, "text must be one of int8 int4");
  } else if (part == "audio") {
    if (type != "fp32") fail("quant", value, "audio must be one of fp32");
  } else {
    fail("quant", value, "unknown part '" + part + "' (must be one of dit dense sparse vae-enc vae-dec text audio)");
  }
}

void apply_ref_tokens(Options& options, std::string_view key, std::string_view value, const ParseState& state) {
  if (value.empty()) fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  const std::vector<std::string_view> parts = split(value, ':');
  const std::string mode = ascii_lower(parts[0]);
  auto& co = options.codec_opsd;
  if (mode == "full" || mode == "off") {
    if (parts.size() > 1) fail(key, value, "full takes no parameters");
    co.mode = RefTokensMode::full, co.is_enabled = false, co.video_drop.reset();
  } else if (mode == "codec") {
    if (parts.size() > 2) fail(key, value, "wanted codec[:drop|threshold]");
    co.mode = RefTokensMode::codec, co.is_enabled = true;
    if (parts.size() == 1 || parts[1].empty()) co.video_drop = 0.70f;
    else if (ascii_lower(parts[1]) == "threshold") co.video_drop.reset();
    else co.video_drop = parse_drop(key, value, parts[1]);
    clear_default_ref_lora(options, state);
  } else if (mode == "pcrg") {
    if (parts.size() > 3) fail(key, value, "wanted pcrg[:drop[:sigma]]");
    co.mode = RefTokensMode::pcrg, co.is_enabled = true, co.video_drop = 0.70f, co.pcrg_sigma = 0.40f;
    if (parts.size() >= 2 && !parts[1].empty()) co.video_drop = parse_drop(key, value, parts[1]);
    if (parts.size() == 3 && !parts[2].empty()) {
      const float sigma = number<float>(key, value, parts[2]);
      if (!(sigma >= 0.f && sigma <= 1.f)) fail(key, value, "sigma must be in [0, 1]");
      co.pcrg_sigma = sigma;
    }
    clear_default_ref_lora(options, state);
  } else {
    fail(key, value, "wanted full, codec[:drop], or pcrg[:drop[:sigma]]");
  }
}

void apply_codec_opsd(Options& options, std::string_view key, std::string_view value) {
  auto& co = options.codec_opsd;
  if (value == "off" || value == "false" || value == "0") {
    co.mode = RefTokensMode::full, co.is_enabled = false, co.video_drop.reset();
  } else if (value.empty() || value == "on" || value == "true") {
    co.mode = RefTokensMode::codec, co.is_enabled = true, co.video_drop = 0.70f;
  } else if (value == "threshold") {
    co.mode = RefTokensMode::codec, co.is_enabled = true, co.video_drop.reset();
  } else {
    co.video_drop = parse_drop(key, value, value, "wanted off, on, threshold, or a drop fraction in (0, 1)");
    co.mode = RefTokensMode::codec, co.is_enabled = true;
  }
}

void apply_lora(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (value == "none" || value == "off") {
    options.loras.clear();
    options.codec_opsd.lora.clear();
    state.has_loras = state.has_ref_lora = true;
    return;
  }
  const std::vector<std::string_view> parts = split(value, ':');
  if (parts[0].empty() || parts.size() > 3) fail(key, value, "wanted file[:strength[:fold|branch|ref]]");
  const float strength = (parts.size() > 1 && !parts[1].empty()) ? number<float>(key, value, parts[1]) : 1.f;
  if (parts.size() > 2 && ascii_lower(parts[2]) == "ref") {
    options.codec_opsd.lora = std::filesystem::path(parts[0]);
    options.codec_opsd.lora_strength = strength;
    state.has_ref_lora = true;
    return;
  }
  lora::File file{.path = std::filesystem::path(parts[0]), .strength = strength};
  if (parts.size() > 2) file.apply = named(key, value, lora::apply_names, parts[2]);
  if (!state.has_loras) options.loras.clear();
  state.has_loras = true;
  options.loras.push_back(file);
}

bool apply_model_option(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (key == "preset") { read_preset(options, value, state); return true; }
  if (key == "checkpoint") {
    const std::filesystem::path prev = options.checkpoint;
    set_path(options.checkpoint, key, value);
    if (options.checkpoint != prev && !state.has_knots) options.pack.knots.clear();
  } else if (key == "models") set_path(options.models, key, value);
  else if (key == "text_encoder" || key == "text-encoder") set_path(options.text_encoder, key, value);
  else if (key == "video_vae" || key == "video-vae") set_path(options.video_vae, key, value);
  else if (key == "video_vae_decode" || key == "video-vae-decode") { set_path(options.video_vae_decode, key, value); options.is_vae_decode_int4 = false; }
  else if (key == "image_vae" || key == "image-vae") {
    const std::string low = ascii_lower(value);
    if (low == "off" || low == "none" || low == "0" || low == "false") options.image_vae.clear();
    else if (low.empty() || low == "auto") options.image_vae = "auto";
    else set_path(options.image_vae, key, value);
    options.has_explicit_image_vae = true;
  } else if (key == "audio_vae" || key == "audio-vae") set_path(options.audio_vae, key, value);
  else if (key == "tokenizer") set_path(options.tokenizer, key, value);
  else if (key == "w4a4_weights" || key == "w4a4-weights") set_path(options.w4a4_weights, key, value);
  else if (key == "lora") apply_lora(options, key, value, state);
  else if (key == "dwd_adapter" || key == "dwd-adapter") {
    if (value == "off" || value == "none") options.dwd_adapter.clear();
    else set_path(options.dwd_adapter, key, value);
  } else if (key == "dwd_decode" || key == "dwd-decode") {
    options.dwd_decode = parse_toggle(key, value);
  } else if (key == "latent_upscaler" || key == "latent-upscaler") {
    if (value == "off" || value == "none") options.latent_upscaler.clear();
    else set_path(options.latent_upscaler, key, value);
  } else if (key == "latent_upscaler_chunking" || key == "latent-upscaler-chunking") {
    options.latent_upscaler_chunking = parse_toggle(key, value);
  } else if (key == "latent_upscaler_precision" || key == "latent-upscaler-precision") {
    using lms_upscaler::Precision;
    constexpr std::pair<std::string_view, Precision> names[] = {
        {"auto", Precision::auto_}, {"fp16", Precision::fp16}, {"bf16", Precision::bf16}, {"fp32", Precision::fp32}};
    options.latent_upscaler_precision = named(key, value, names, ascii_lower(value));
  } else return false;
  return true;
}

bool apply_memory_option(Options& options, std::string_view key, std::string_view value) {
  if (key == "device") {
    options.device = number<int>(key, value, value);
    if (options.device < 0) fail(key, value, "must be 0 or more");
  } else if (key == "encode_cache" || key == "encode-cache" || key == "cache") {
    options.is_cache = parse_toggle(key, value, false);
  } else if (key == "vae_encode_int8" || key == "vae-encode-int8") {
    options.is_vae_encode_int8 = parse_toggle(key, value);
  } else if (key == "preload_codecs" || key == "preload-codecs") {
    options.is_preload_codecs = parse_toggle(key, value);
    options.has_explicit_preload_codecs = true;
  } else if (key == "vram_budget" || key == "vram-budget") {
    options.vram_budget = parse_vram_budget_bytes(key, value);
    options.has_explicit_vram_budget = true;
  } else if (key == "window_frames" || key == "window-frames") {
    options.window_frames = parse_nonneg_int(key, value);
  } else if (key == "window_overlap" || key == "window-overlap") {
    options.window_overlap = parse_nonneg_int(key, value);
  } else if (key == "window_rope" || key == "window-rope") {
    const std::string mode = ascii_lower(value);
    if (mode == "local") options.is_window_rope_global = false;
    else if (mode == "global") options.is_window_rope_global = true;
    else fail(key, value, "wanted local or global");
  } else if (key == "window_blend" || key == "window-blend") {
    const std::string mode = ascii_lower(value);
    if (mode == "auto") options.window_blend = WindowBlend::auto_;
    else if (mode == "average") options.window_blend = WindowBlend::average;
    else if (mode == "pin") options.window_blend = WindowBlend::pin;
    else fail(key, value, "wanted auto, average, or pin");
  } else if (key == "preview") {
    const std::string mode = ascii_lower(value);
    if (mode == "auto") options.preview = PreviewMode::auto_;
    else if (mode.empty() || mode == "on" || mode == "1" || mode == "true") options.preview = PreviewMode::on;
    else if (mode == "off" || mode == "0" || mode == "false") options.preview = PreviewMode::off;
    else fail(key, value, "wanted auto, on, or off");
  } else if (key == "residency") {
    options.overrides.residency = named(key, value, gpu::residency_names);
  } else return false;
  return true;
}

bool apply_sampling_option(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (key == "cfg" || key == "cfg_scale" || key == "cfg-scale") {
    const float cfg = number<float>(key, value, value);
    if (cfg < 0.f) fail(key, value, "must be 0 or more");
    options.cfg_scale = cfg, options.has_explicit_cfg = true;
  } else if (key == "prompt_neg" || key == "prompt-neg") {
    options.prompt_neg = std::string(value);
  } else if (key == "audio") {
    const std::string mode = ascii_lower(value);
    if (mode == "forced") options.pack.audio_mode = AudioMode::forced;
    else if (mode == "generate") options.pack.audio_mode = AudioMode::generate;
    else if (mode == "none") options.pack.audio_mode = AudioMode::none;
    else fail(key, value, "wanted forced, generate, or none");
    options.has_explicit_audio_mode = true;
  } else if (key == "quant") apply_quant(options, value);
  else if (key == "weights") options.overrides.weights = named(key, value, linear::format_names);
  else if (key == "linear") options.overrides.linear = named(key, value, linear::path_names);
  else if (key == "dense" || key == "sparse") {
    (key == "dense" ? options.overrides.dense : options.overrides.sparse) = named(key, value, attn::path_names);
  } else if (key == "sampler") apply_sampler(options, key, value, state);
  else if (key == "scheduler") {
    const Scheduler sc = named(key, value, scheduler_names, ascii_lower(value));
    if (sc != options.pack.scheduler && !state.has_knots) options.pack.knots.clear();
    options.pack.scheduler = sc;
  } else if (key == "denoise") {
    const float d = parse_denoise(key, value);
    if (d != options.pack.denoise && !state.has_knots) options.pack.knots.clear();
    options.pack.denoise = d;
  } else if (apply_extend_option(options.pack.extend_sigmas, key, key, value, state.has_knots, options.pack.knots)) {
  } else if (apply_stage2_option(options, key, value, state)) {
  } else if (key == "steps") {
    options.steps = number<int>(key, value, value);
    if (options.steps < 1) fail(key, value, "must be 1 or more");
    options.pack.knots.clear(), state.has_knots = false, options.has_explicit_knots = true;
  } else if (key == "knots") {
    options.pack.knots = parse_knots(key, value);
    options.steps = 0, state.has_knots = true, options.has_explicit_knots = true;
  } else if (key == "shift") {
    parse_shift_pair(key, value, options.pack.shift_video, options.pack.shift_audio, state.has_knots,
                     options.pack.knots);
  } else if (key == "megapixels") { options.pack.megapixels = positive<double>(key, value, value); options.has_explicit_megapixels = true; }
  else if (key == "guide_megapixels" || key == "guide-megapixels") options.pack.guide_megapixels = positive<double>(key, value, value);
  else if (key == "sheet_megapixels" || key == "sheet-megapixels") options.pack.sheet_megapixels = positive<double>(key, value, value);
  else if (key == "ref_tokens" || key == "ref-tokens") apply_ref_tokens(options, key, value, state);
  else if (key == "ref_mask" || key == "ref-mask") {
    if (value == "off" || value == "none") options.codec_opsd.ref_mask.clear();
    else set_path(options.codec_opsd.ref_mask, key, value);
  } else if (key == "codec_opsd" || key == "codec-opsd") apply_codec_opsd(options, key, value);
  else if (key == "codec_opsd_lora" || key == "codec-opsd-lora") {
    state.has_ref_lora = true;
    if (value == "off" || value == "none") options.codec_opsd.lora.clear();
    else set_path(options.codec_opsd.lora, key, value);
  } else if (key == "codec_opsd_vlm" || key == "codec-opsd-vlm") {
    options.codec_opsd.is_vlm_drop = parse_toggle(key, value);
  } else if (key == "codec_opsd_strength" || key == "codec-opsd-strength") {
    options.codec_opsd.lora_strength = number<float>(key, value, value);
  } else if (key == "fps") {
    const double f = positive<double>(key, value, value);
    if (!std::isfinite(f)) fail(key, value, "must be finite");
    options.fps = f;
  } else return false;
  return true;
}

void apply(Options& options, std::string_view key, std::string_view value, ParseState& state) {
  if (key == "reset") {
    if (value.empty() || value == "on" || value == "1" || value == "true") options = Options{}, state = {};
    else fail(key, value, "on");
    return;
  }
  if (apply_model_option(options, key, value, state) ||
      apply_memory_option(options, key, value) ||
      apply_sampling_option(options, key, value, state) ||
      apply_stage2_option(options, key, value, state) ||
      apply_steppe_option(options, key, value) ||
      plan::set(options.attention, key, value))
    return;
  throw std::runtime_error("unknown option '" + std::string(key) + "'");
}

void apply_pair(Options& options, std::string_view pair, ParseState& state) {
  const std::size_t equals = pair.find('=');
  apply(options, pair.substr(0, equals), equals == std::string_view::npos ? "" : pair.substr(equals + 1), state);
}

}

std::filesystem::path find_default_preset(const std::filesystem::path& exe_dir) {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates;
  if (!exe_dir.empty()) {
    candidates.push_back(exe_dir / "../presets/default.txt");
    candidates.push_back(exe_dir / "presets/default.txt");
    candidates.push_back(exe_dir / "../../presets/default.txt");
    candidates.push_back(exe_dir / "../../native/presets/default.txt");
  }
  candidates.push_back(fs::path("native/presets/default.txt"));
  candidates.push_back(fs::path("presets/default.txt"));
#ifdef H3_ASSETS_DIR
  candidates.push_back(fs::path(H3_ASSETS_DIR) / "../presets/default.txt");
#endif
  for (const fs::path& p : candidates) {
    std::error_code ec;
    if (fs::is_regular_file(p, ec)) return fs::weakly_canonical(p, ec);
  }
  return {};
}

std::filesystem::path find_default_checkpoint(const std::filesystem::path& models_dir) {
  namespace fs = std::filesystem;
  if (models_dir.empty()) return {};
  const fs::path dir = models_dir / "diffusion_models";
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return {};
  std::vector<fs::path> w4a4, others;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    std::error_code f_ec;
    if (!fs::is_regular_file(entry.path(), f_ec)) continue;
    const std::string name = ascii_lower(entry.path().filename().string());
    if (!name.ends_with(".safetensors")) continue;
    if (name.find("minimax") == std::string::npos || name.find("h3") == std::string::npos) continue;
    if (name.find("w4a4") != std::string::npos || name.find("int4") != std::string::npos) w4a4.push_back(entry.path());
    else others.push_back(entry.path());
  }
  std::sort(w4a4.begin(), w4a4.end());
  std::sort(others.begin(), others.end());
  if (!w4a4.empty()) return w4a4.front();
  if (!others.empty()) return others.front();
  return {};
}

std::filesystem::path find_default_image_vae(const std::filesystem::path& models_dir) {
  namespace fs = std::filesystem;
  if (models_dir.empty()) return {};
  const fs::path dir = models_dir / "vae";
  std::error_code ec;
  for (const std::string_view name : {ostris_image_vae_file, minimax_image_vae_file}) {
    const fs::path cand = dir / name;
    if (fs::is_regular_file(cand, ec)) return cand;
  }
  return {};
}

void apply_env_defaults(Options& options) {
  options.models = parse::resolve_models_dir(options.models);
  if (!options.has_explicit_vram_budget) options.vram_budget = parse::default_vram_budget_bytes();
  if (!options.has_explicit_preload_codecs) options.is_preload_codecs = parse::default_preload_codecs();
}

Options parse(std::span<const std::string_view> pairs, Options options) {
  ParseState state;
  for (const std::string_view pair : pairs) apply_pair(options, pair, state);
  if (!options.latent_upscaler.empty()) {
    if (options.steppe.upscale)
      throw std::runtime_error("--latent-upscaler cannot be combined with --steppe-upscale");
    if (options.stage2.steps <= 0)
      throw std::runtime_error("--latent-upscaler requires --stage2-steps > 0");
  } else if (options.stage2.width % 32 != 0 || options.stage2.height % 32 != 0) {
    throw std::runtime_error("Stage-2 dimensions must be positive multiples of 32");
  }
  if (options.steppe.upscale && options.stage2.steps > 0)
    throw std::runtime_error("steppe: cannot combine steppe_upscale with stage2_steps");
  if (options.steppe.upscale && !options.steppe.spatial && !options.steppe.temporal)
    throw std::runtime_error("steppe: at least one of steppe_spatial or steppe_temporal must be on");
  return options;
}

Options parse_options_with_default_preset(std::span<const std::string_view> pairs,
                                          const std::filesystem::path& exe_dir,
                                          const Options& base) {
  std::size_t scan_from = 0;
  bool has_reset = false;
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    if (pairs[i].substr(0, pairs[i].find('=')) == "reset") {
      has_reset = true;
      scan_from = i + 1;
    }
  }
  bool has_preset_or_ckpt = (!has_reset && !base.checkpoint.empty());
  for (std::size_t i = scan_from; !has_preset_or_ckpt && i < pairs.size(); ++i) {
    const std::string_view k = pairs[i].substr(0, pairs[i].find('='));
    if (k == "preset" || k == "checkpoint") has_preset_or_ckpt = true;
  }
  std::string auto_preset;
  if (!has_preset_or_ckpt) {
    if (const std::filesystem::path p = find_default_preset(exe_dir); !p.empty())
      auto_preset = "preset=" + p.string();
  }
  std::vector<std::string_view> view;
  view.reserve(pairs.size() + 1);
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    if (i == scan_from && !auto_preset.empty()) view.emplace_back(auto_preset);
    view.emplace_back(pairs[i]);
  }
  if (scan_from == pairs.size() && !auto_preset.empty()) view.emplace_back(auto_preset);
  return parse(view, base);
}

void apply_pdd_defaults(Options& options, int pdd_steps, std::span<const float> pdd_sigmas, bool has_audio) {
  if (!has_audio && !options.has_explicit_audio_mode) options.pack.audio_mode = AudioMode::none;
  if (pdd_steps <= 1) return;
  if (!options.has_explicit_knots && options.steps == 0 && !pdd_sigmas.empty()) {
    options.pack.knots.assign(pdd_sigmas.begin(), pdd_sigmas.end());
    if (!options.has_explicit_sampler) {
      options.pack.sampler = model::Sampler::euler;
      options.sampler_name = "euler";
    }
  }
  if (!options.has_explicit_cfg) options.cfg_scale = 1.0f;
  if (!options.has_explicit_audio_mode) options.pack.audio_mode = AudioMode::none;
  if (!options.has_explicit_image_vae && (options.image_vae.empty() || options.image_vae == "auto")) {
    options.image_vae = find_default_image_vae(options.models);
  }
  options.pack.is_image_model = !has_audio;
  if (!has_audio && !options.has_explicit_megapixels) options.pack.megapixels = 16.0;
}

}
