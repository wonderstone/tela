// Pure-CPU (zero-CUDA, macOS + Linux + Windows buildable) unit tests for Tencent SongGeneration (LeVo)
// natural-language text-to-music frontend:
//   1. /generate JSON request parsing (style/caption/description, lyrics, instrumental, duration_s, output_mode,
//      backwards-compatible vocal_codes/bgm_codes and conditions_path, fail-closed guards).
//   2. Qwen2-7B base BPE tokenizer + SongGeneration added structure tokens (zero collision with Qwen2.5/3 IDs).
//   3. Tokenizer discovery (explicit dir, <model_dir>/tokenizer, <model_dir>/prompt_encoder, fail-closed error).
//   4. TextConditioner exact embedding lookup math against F32 / BF16 / F16 safetensors (v1 and v2), structure span
//      embeddings, null prompt_audio EOT + padding rows, CFG uncond rows, instrumental '.' conditioning, and
//      fail-closed validation on missing conditioner tensors.
#include "h3/songgen_conditioner.h"
#include "models/text/tokenizer.h"
#include "songgen_service.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace sg = h3::cli::sg;
using nlohmann::json;

namespace {

void require(bool ok, const std::string& msg) {
  if (!ok) throw std::runtime_error(msg);
}

std::string error_of(auto&& fn) {
  try {
    fn();
  } catch (const std::exception& e) {
    return e.what();
  }
  return {};
}

void expect_err(auto&& fn, const std::string& needle, const std::string& label) {
  const std::string err = error_of(fn);
  require(!err.empty(), label + ": expected error");
  require(err.find(needle) != std::string::npos, label + ": expected '" + needle + "' in '" + err + "'");
}

fs::path repo_root() {
  return fs::weakly_canonical(fs::path(__FILE__)).parent_path().parent_path().parent_path().parent_path();
}

std::uint16_t f32_to_bf16(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, 4);
  return static_cast<std::uint16_t>(bits >> 16);
}

std::uint16_t f32_to_f16(float x) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 15;
  const std::uint32_t mant = (bits >> 13) & 0x03FFu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
  return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | mant);
}

struct TensorSpec {
  std::string name;
  std::string dtype;  // "F32", "BF16", "F16"
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

TensorSpec make_tensor(std::string name, const std::string& dtype, std::vector<std::int64_t> shape,
                       const std::vector<float>& vals) {
  TensorSpec t;
  t.name = std::move(name);
  t.dtype = dtype;
  t.shape = std::move(shape);
  if (dtype == "F32") {
    t.bytes.resize(vals.size() * 4);
    std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
  } else if (dtype == "BF16") {
    t.bytes.resize(vals.size() * 2);
    for (std::size_t i = 0; i < vals.size(); ++i) {
      const std::uint16_t h = f32_to_bf16(vals[i]);
      std::memcpy(t.bytes.data() + i * 2, &h, 2);
    }
  } else if (dtype == "F16") {
    t.bytes.resize(vals.size() * 2);
    for (std::size_t i = 0; i < vals.size(); ++i) {
      const std::uint16_t h = f32_to_f16(vals[i]);
      std::memcpy(t.bytes.data() + i * 2, &h, 2);
    }
  } else {
    throw std::runtime_error("unsupported test dtype: " + dtype);
  }
  return t;
}

void write_safetensors_cpu(const fs::path& path, const std::vector<TensorSpec>& specs) {
  nlohmann::ordered_json header = nlohmann::ordered_json::object();
  std::size_t off = 0;
  for (const TensorSpec& s : specs) {
    header[s.name] = {{"dtype", s.dtype}, {"shape", s.shape}, {"data_offsets", {off, off + s.bytes.size()}}};
    off += s.bytes.size();
  }
  const std::string hdr = header.dump();
  const std::uint64_t hdr_len = hdr.size();
  std::ofstream out(path, std::ios::binary);
  require(bool(out), "cannot write " + path.string());
  out.write(reinterpret_cast<const char*>(&hdr_len), 8);
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (const TensorSpec& s : specs)
    out.write(reinterpret_cast<const char*>(s.bytes.data()), static_cast<std::streamsize>(s.bytes.size()));
  require(bool(out), "failed writing " + path.string());
}

// Deterministic, BF16/F16-exact row generator: row `r` of table `tag` has exact 1/8-quantized floats.
float synth_val(int tag, int row, int col) {
  const int bucket = ((row * 31 + tag * 17 + col * 7) % 63) - 31;
  return static_cast<float>(bucket) * 0.125f;
}

std::vector<float> synth_table(int tag, int rows, int dim) {
  std::vector<float> v(static_cast<std::size_t>(rows) * static_cast<std::size_t>(dim));
  for (int r = 0; r < rows; ++r)
    for (int c = 0; c < dim; ++c)
      v[static_cast<std::size_t>(r) * static_cast<std::size_t>(dim) + static_cast<std::size_t>(c)] =
          synth_val(tag, r, c);
  return v;
}

void write_synth_lm(const fs::path& lm_dir, const std::string& dtype, bool v2, bool drop_struct = false) {
  fs::create_directories(lm_dir);
  constexpr int dim = 8;
  constexpr int desc_vocab = 151659;
  const int type_vocab = v2 ? 151652 : 151646;
  constexpr int struct_rows = 200;
  constexpr int code_size = 32;  // compact codebook for fast CPU tests; pad_code = 33
  constexpr int pad_vocab = code_size + 2;

  json cfg = {
      {"format", "tela.songgen.lm/1"},
      {"dim", dim},
      {"num_heads", 2},
      {"code_depth", 3},
      {"code_size", code_size},
      {"vocab_in", pad_vocab},
      {"vocab_out", code_size + 1},
      {"special_token", pad_vocab - 1},
      {"eos_token", code_size},
      {"rope_theta", 10000.0},
      {"rope_theta_sub", 10000.0},
      {"rms_norm_eps", 1e-5},
      {"delays", {0, 1, 1}},
      {"track_codebooks", {1, 2}},
      {"frame_rate", 25},
      {"prompt_len", 10.0},
      {"conditioner_max_len", {{"description", 16}, {"prompt_audio", 6}, {"type_info", 8}}},
  };
  {
    std::ofstream f(lm_dir / "config.json");
    f << cfg.dump(2);
  }

  std::vector<TensorSpec> specs;
  specs.push_back(make_tensor("cond.description.output_proj.weight", dtype, {desc_vocab, dim},
                              synth_table(1, desc_vocab, dim)));
  if (!drop_struct)
    specs.push_back(make_tensor("cond.description.structure_emb.weight", dtype, {struct_rows, dim},
                                synth_table(2, struct_rows, dim)));
  specs.push_back(
      make_tensor("cond.type_info.output_proj.weight", dtype, {type_vocab, dim}, synth_table(3, type_vocab, dim)));
  specs.push_back(make_tensor("cond.prompt_audio.EOT_emb", dtype, {1, dim}, synth_table(4, 1, dim)));
  specs.push_back(make_tensor("cond.prompt_audio.layer2_EOT_emb", dtype, {1, dim}, synth_table(5, 1, dim)));
  specs.push_back(make_tensor("cond.prompt_audio.emb.0.weight", dtype, {pad_vocab, dim}, synth_table(6, pad_vocab, dim)));
  specs.push_back(make_tensor("cond.prompt_audio.emb.1.weight", dtype, {pad_vocab, dim}, synth_table(7, pad_vocab, dim)));
  specs.push_back(make_tensor("cond.prompt_audio.emb.2.weight", dtype, {pad_vocab, dim}, synth_table(8, pad_vocab, dim)));
  write_safetensors_cpu(lm_dir / "model.safetensors", specs);
}

void test_request_parsing(const fs::path& tmp) {
  sg::Limits lim;
  lim.max_duration_s = 60.0;
  lim.allowed_roots = {tmp.string()};

  // style + lyrics + duration_s + output_mode + steps + seed + output_path
  const json full = {{"style", "dreamy synthwave, warm analog bass"},
                     {"lyrics", "[intro-short] ; [verse] neon rain falls ; [outro-short]"},
                     {"duration_s", 18.0},
                     {"output_mode", "mixed"},
                     {"steps", 12},
                     {"seed", 1234},
                     {"output_path", (tmp / "wave.wav").string()}};
  const sg::Request r = sg::parse_request(full, lim);
  require(r.source == sg::Source::text && r.style == "dreamy synthwave, warm analog bass" &&
              r.lyrics == "[intro-short] ; [verse] neon rain falls ; [outro-short]" && !r.instrumental &&
              r.frames == 450 && r.steps == 12 && r.seed == 1234 && r.mode == sg::Mode::mixed,
          "full text request");

  // caption alias + instrumental: true + empty lyrics
  const json inst = {{"caption", "cinematic cello solo"},
                     {"lyrics", ""},
                     {"instrumental", true},
                     {"duration_s", 12.0},
                     {"output_mode", "bgm"},
                     {"response_format", "base64"}};
  const sg::Request ri = sg::parse_request(inst, lim);
  require(ri.source == sg::Source::text && ri.style == "cinematic cello solo" && ri.instrumental &&
              ri.mode == sg::Mode::bgm && ri.frames == 300 && ri.base64,
          "caption + instrumental request");

  // description alias + default output_mode == mixed
  const json desc = {{"description", "acoustic folk guitar"}, {"response_format", "base64"}};
  const sg::Request rd = sg::parse_request(desc, lim);
  require(rd.source == sg::Source::text && rd.style == "acoustic folk guitar" && rd.mode == sg::Mode::mixed &&
              rd.frames == 60 * 25,
          "description alias defaults");

  // Backwards compatibility: raw vocal_codes + bgm_codes
  const json codes = {{"vocal_codes", {1, 2, 3, 4}},
                      {"bgm_codes", {10, 20, 30, 40}},
                      {"response_format", "base64"}};
  const sg::Request rc = sg::parse_request(codes, lim);
  require(rc.source == sg::Source::codes && rc.frames == 4 && rc.vocal[3] == 4 && rc.bgm[3] == 40,
          "backwards-compatible codes request");

  // Backwards compatibility: precomputed conditions_path
  const json cond = {{"conditions_path", (tmp / "c.safetensors").string()}, {"response_format", "base64"}};
  const sg::Request rcond = sg::parse_request(cond, lim);
  require(rcond.source == sg::Source::conditions, "backwards-compatible conditions_path");

  // Fail-closed guards
  expect_err([&] { sg::parse_request({{"style", "pop"}, {"duration_s", 61.0}, {"response_format", "base64"}}, lim); },
             "'duration_s' must be in", "duration past --songgen-max-duration");
  expect_err([&] { sg::parse_request({{"style", "pop"}, {"caption", "rock"}, {"response_format", "base64"}}, lim); },
             "not both", "conflicting style aliases");
  expect_err([&] {
    sg::parse_request({{"style", "pop"}, {"lyrics", "[verse] hi"}, {"instrumental", true}, {"response_format", "base64"}},
                      lim);
  }, "'instrumental': true cannot be combined with non-empty", "instrumental with non-empty lyrics");
  expect_err([&] {
    sg::parse_request({{"style", "pop"}, {"instrumental", true}, {"output_mode", "vocal"}, {"response_format", "base64"}},
                      lim);
  }, "output_mode", "instrumental with vocal output_mode");
  expect_err([&] { sg::parse_request({{"style", "pop"}, {"vocal_codes", {1}}, {"bgm_codes", {1}}, {"response_format", "base64"}}, lim); },
             "only one source", "mixing text and codes");
  expect_err([&] { sg::parse_request({{"instrumental", true}, {"response_format", "base64"}}, lim); },
             "non-empty", "instrumental without style");
  expect_err([&] { sg::parse_request({{"prompt_audio_path", (tmp / "p.wav").string()}, {"response_format", "base64"}}, lim); },
             "prompt-audio encoder", "prompt_audio still rejected");

  sg::Limits missing_tok = lim;
  missing_tok.text_frontend_ready = false;
  missing_tok.text_frontend_error = "Qwen2 BPE tokenizer files missing (expected vocab.json + merges.txt or tokenizer.json)";
  expect_err([&] { sg::parse_request(full, missing_tok); }, "vocab.json + merges.txt or tokenizer.json",
             "fail closed when tokenizer missing");
  // Codes still work even when tokenizer is missing.
  require(sg::parse_request(codes, missing_tok).source == sg::Source::codes, "codes work without tokenizer");
}

void test_tokenizer_and_discovery(const fs::path& tmp, const fs::path& asset_tok) {
  require(h3::songgen::has_tokenizer_files(asset_tok), "bundled qwen2-tokenizer has vocab.json + merges.txt");

  // SongGeneration structure tokens must land on 151646..151658 without colliding with Qwen2.5/3 tokens.
  const std::vector<std::pair<std::string_view, std::int32_t>> added = {
      {"<|endoftext|>", 151643}, {"<|im_start|>", 151644}, {"<|im_end|>", 151645},
      {"[verse]", 151646},       {"[chorus]", 151647},     {"[intro-short]", 151649},
      {"[outro-short]", 151652}, {"[silence]", 151658},
  };
  const h3::text_encoder::Tokenizer tok = h3::text_encoder::Tokenizer::from_base_bpe(asset_tok, added);
  require(tok.token_to_id("<|im_start|>") == 151644 && tok.token_to_id("[verse]") == 151646 &&
              tok.token_to_id("[silence]") == 151658 && !tok.token_to_id("<think>").has_value(),
          "exact Qwen2-7B + SongGeneration special token IDs");
  const std::vector<std::int32_t> ids = tok.encode("<|im_start|>[intro-short] ; [verse] 你好世界.hello ; [outro-short]");
  require(ids.size() >= 6 && ids[0] == 151644 && ids[1] == 151649 && ids.back() == 151652,
          "bilingual lyrics + structure tokens");
  require(std::find(ids.begin(), ids.end(), 151646) != ids.end(), "[verse] emitted as single special token 151646");

  // Discovery order: explicit dir -> <root>/tokenizer -> <root>/prompt_encoder; missing fails closed naming files.
  const fs::path fake_root = tmp / "model_root";
  const fs::path empty_dir = tmp / "empty_tok";
  fs::create_directories(fake_root / "prompt_encoder");
  fs::create_directories(empty_dir);
  expect_err([&] { h3::songgen::find_tokenizer_dir(fake_root, empty_dir); },
             "vocab.json + merges.txt or tokenizer.json", "invalid explicit tokenizer dir");
#ifndef H3_ASSETS_DIR
  expect_err([&] { h3::songgen::find_tokenizer_dir(fake_root); },
             "vocab.json + merges.txt or tokenizer.json", "missing tokenizer fails closed naming expected files");
#endif

  // Minimal valid tokenizer.json in <root>/prompt_encoder is discovered and loadable.
  const json mini_tok = {
      {"model", {{"type", "BPE"}, {"vocab", {{"a", 0}, {"b", 1}, {".", 13}}}, {"merges", json::array()}}},
      {"added_tokens", json::array()},
  };
  {
    std::ofstream f(fake_root / "prompt_encoder" / "tokenizer.json");
    f << mini_tok.dump();
  }
  require(h3::songgen::find_tokenizer_dir(fake_root) == fake_root / "prompt_encoder",
          "discovers tokenizer.json inside prompt_encoder/");
  const std::vector<std::pair<std::string_view, std::int32_t>> mini_added = {{"<|im_start|>", 151644}};
  const h3::text_encoder::Tokenizer mini =
      h3::text_encoder::Tokenizer::from_base_bpe(fake_root / "prompt_encoder", mini_added);
  require(mini.encode("<|im_start|>ab.") == std::vector<std::int32_t>({151644, 0, 1, 13}),
          "from_base_bpe loads tokenizer.json");

  // <root>/tokenizer takes precedence over <root>/prompt_encoder when present.
  fs::create_directories(fake_root / "tokenizer");
  {
    std::ofstream f(fake_root / "tokenizer" / "tokenizer.json");
    f << mini_tok.dump();
  }
  require(h3::songgen::find_tokenizer_dir(fake_root) == fake_root / "tokenizer",
          "tokenizer/ preferred over prompt_encoder/");
}

void verify_v1_conditioner(const fs::path& tmp, const fs::path& asset_tok, const std::string& dtype) {
  const fs::path lm_dir = tmp / ("lm_v1_" + dtype);
  write_synth_lm(lm_dir, dtype, false);

  h3::songgen::TextConditioner cond;
  cond.load(lm_dir, asset_tok);
  require(cond.loaded() && !cond.info().is_v2 && cond.info().total_rows() == 16 + 6 + 8,
          "v1 conditioner loaded (" + dtype + ")");

  // Build reference tokenizers to verify exact per-row embedding values.
  const std::vector<std::pair<std::string_view, std::int32_t>> desc_added = {
      {"<|endoftext|>", 151643}, {"<|im_start|>", 151644},  {"<|im_end|>", 151645},    {"[verse]", 151646},
      {"[chorus]", 151647},      {"[bridge]", 151648},      {"[intro-short]", 151649}, {"[intro-medium]", 151650},
      {"[intro-long]", 151651},  {"[outro-short]", 151652}, {"[outro-medium]", 151653}, {"[outro-long]", 151654},
      {"[inst-short]", 151655},  {"[inst-medium]", 151656}, {"[inst-long]", 151657},   {"[silence]", 151658},
  };
  const std::vector<std::pair<std::string_view, std::int32_t>> type_added = {
      {"<|endoftext|>", 151643}, {"<|im_start|>", 151644}, {"<|im_end|>", 151645},
  };
  const h3::text_encoder::Tokenizer desc_tok = h3::text_encoder::Tokenizer::from_base_bpe(asset_tok, desc_added);
  const h3::text_encoder::Tokenizer type_tok = h3::text_encoder::Tokenizer::from_base_bpe(asset_tok, type_added);

  const std::string lyrics = "[intro-short] ; [verse] hi";
  const std::string style = "Female, POP";
  const h3::songgen::ConditionRows rows = cond.encode({style, lyrics, false, false}, true);
  require(rows.rows == 30 && rows.dim == 8 && rows.banned_mixed.empty(), "row count and dim");
  require(rows.cond_prefix.size() == 30 * 8 && rows.cond_track.size() == 30 * 8 &&
              rows.uncond_prefix.size() == 30 * 8 && rows.uncond_track.size() == 30 * 8,
          "output buffer sizes");

  // Oracle for description block (rows 0..15)
  const std::vector<std::int32_t> d_ids = desc_tok.encode("<|im_start|>" + lyrics);
  std::vector<int> s_idx(d_ids.size(), 0);
  int cur_s = 0;
  for (std::size_t i = 0; i < d_ids.size(); ++i) {
    if (d_ids[i] >= 151646 && d_ids[i] <= 151658) cur_s = d_ids[i] - 151645;
    s_idx[i] = cur_s;
  }
  require(s_idx[0] == 0 && s_idx[1] == 4 && s_idx.back() == 1, "structure span indices [0, intro-short=4, verse=1]");
  for (int t = 0; t < 16; ++t) {
    const int tok = t < static_cast<int>(d_ids.size()) ? d_ids[static_cast<std::size_t>(t)] : 151643;
    const int st = t < static_cast<int>(s_idx.size()) ? s_idx[static_cast<std::size_t>(t)] : 0;
    const int utok = t == 0 ? 151644 : 151643;
    for (int c = 0; c < 8; ++c) {
      const std::size_t off = static_cast<std::size_t>(t) * 8 + static_cast<std::size_t>(c);
      const float want_c = synth_val(1, tok, c) + synth_val(2, st, c);
      const float want_u = synth_val(1, utok, c) + synth_val(2, 0, c);
      require(std::fabs(rows.cond_prefix[off] - want_c) < 1e-6f && std::fabs(rows.cond_track[off] - want_c) < 1e-6f,
              "description cond mismatch at row " + std::to_string(t) + " (" + dtype + ")");
      require(std::fabs(rows.uncond_prefix[off] - want_u) < 1e-6f && std::fabs(rows.uncond_track[off] - want_u) < 1e-6f,
              "description uncond mismatch at row " + std::to_string(t));
    }
  }

  // Oracle for prompt_audio null block (rows 16..21): EOT + 5 pad_code (33) rows; primary != track!
  for (int r = 0; r < 6; ++r) {
    for (int c = 0; c < 8; ++c) {
      const std::size_t off = static_cast<std::size_t>(16 + r) * 8 + static_cast<std::size_t>(c);
      const float want_p = r == 0 ? synth_val(4, 0, c) : synth_val(6, 33, c);
      const float want_t = r == 0 ? synth_val(5, 0, c) : (synth_val(7, 33, c) + synth_val(8, 33, c));
      require(std::fabs(rows.cond_prefix[off] - want_p) < 1e-6f &&
                  std::fabs(rows.uncond_prefix[off] - want_p) < 1e-6f,
              "prompt_audio primary mismatch at row " + std::to_string(r));
      require(std::fabs(rows.cond_track[off] - want_t) < 1e-6f && std::fabs(rows.uncond_track[off] - want_t) < 1e-6f,
              "prompt_audio track mismatch at row " + std::to_string(r));
    }
  }

  // Oracle for type_info block (rows 22..29): lowercased style "female, pop"
  const std::vector<std::int32_t> t_ids = type_tok.encode("<|im_start|>female, pop");
  for (int t = 0; t < 8; ++t) {
    const int tok = t < static_cast<int>(t_ids.size()) ? t_ids[static_cast<std::size_t>(t)] : 151643;
    const int utok = t == 0 ? 151644 : 151643;
    for (int c = 0; c < 8; ++c) {
      const std::size_t off = static_cast<std::size_t>(22 + t) * 8 + static_cast<std::size_t>(c);
      const float want_c = synth_val(3, tok, c);
      const float want_u = synth_val(3, utok, c);
      require(std::fabs(rows.cond_prefix[off] - want_c) < 1e-6f && std::fabs(rows.cond_track[off] - want_c) < 1e-6f,
              "type_info cond mismatch at row " + std::to_string(t));
      require(std::fabs(rows.uncond_prefix[off] - want_u) < 1e-6f && std::fabs(rows.uncond_track[off] - want_u) < 1e-6f,
              "type_info uncond mismatch at row " + std::to_string(t));
    }
  }

  // Instrumental request uses '.' for description (ID 13, struct_idx = 0) and skips uncond when with_uncond == false.
  const h3::songgen::ConditionRows inst = cond.encode({"Ambient Jazz", "", true, false}, false);
  require(inst.uncond_prefix.empty() && inst.uncond_track.empty() && inst.desc_tokens == 2,
          "instrumental no-cfg encodes <|im_start|>.");
  for (int c = 0; c < 8; ++c) {
    const float want_dot = synth_val(1, 13, c) + synth_val(2, 0, c);
    require(std::fabs(inst.cond_prefix[8 + static_cast<std::size_t>(c)] - want_dot) < 1e-6f,
            "instrumental row 1 is '.' token (13)");
  }

  cond.release();
  require(!cond.loaded(), "release clears loaded state");
  expect_err([&] { cond.encode({"pop", "", true, false}); }, "not loaded", "encode after release fails closed");
}

void verify_v2_and_fail_closed(const fs::path& tmp, const fs::path& asset_tok) {
  const fs::path lm_v2 = tmp / "lm_v2";
  write_synth_lm(lm_v2, "BF16", true);
  h3::songgen::TextConditioner cond;
  cond.load(lm_v2, asset_tok);
  require(cond.info().is_v2, "v2 auto-detected from type_info vocab 151652");
  const h3::songgen::ConditionRows rows = cond.encode({"piano", "", true, true}, true);
  // Row 22 is <|im_start|> (151644); row 23 is [Musicality-very-high] (151646) in cond, [Musicality-very-low] (151650) in uncond.
  for (int c = 0; c < 8; ++c) {
    const std::size_t off = 23 * 8 + static_cast<std::size_t>(c);
    require(std::fabs(rows.cond_prefix[off] - synth_val(3, 151646, c)) < 1e-6f, "v2 cond [Musicality-very-high]");
    require(std::fabs(rows.uncond_prefix[off] - synth_val(3, 151650, c)) < 1e-6f, "v2 uncond [Musicality-very-low]");
  }

  // Missing required conditioner tensor fails closed naming the exact tensor.
  const fs::path broken_lm = tmp / "lm_broken";
  write_synth_lm(broken_lm, "F32", false, true);
  h3::songgen::TextConditioner bad;
  expect_err([&] { bad.load(broken_lm, asset_tok); }, "cond.description.structure_emb.weight",
             "missing structure_emb fails closed");
}

}  // namespace

int main() {
  try {
    const fs::path asset_tok = repo_root() / "native" / "assets" / "qwen2-tokenizer";
    const fs::path tmp = fs::temp_directory_path() / "tela_songgen_text_frontend_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    test_request_parsing(tmp);
    test_tokenizer_and_discovery(tmp, asset_tok);
    for (const std::string& dtype : {"F32", "BF16", "F16"}) verify_v1_conditioner(tmp, asset_tok, dtype);
    verify_v2_and_fail_closed(tmp, asset_tok);
    fs::remove_all(tmp);
    std::printf("PASS songgen_text_frontend\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL songgen_text_frontend: %s\n", e.what());
    return 1;
  }
}
