// Pure-CPU (zero-CUDA, macOS + Linux + Windows buildable) unit tests for Tencent SongGeneration (LeVo)
// natural-language text-to-music frontend:
//   1. /generate JSON request parsing (style/caption/description, lyrics, instrumental, duration_s, output_mode,
//      backwards-compatible vocal_codes/bgm_codes and conditions_path, BGM+lyrics rejection, fail-closed guards).
//   2. Qwen2-7B base BPE tokenizer + SongGeneration added structure tokens, plus fail-closed validation of both
//      vocab.json+merges.txt and tokenizer.json against Qwen2-7B base vocab size, anchor IDs, and merge ranks.
//   3. Deterministic tokenizer discovery via explicit candidate lists (works identically with or without H3_ASSETS_DIR).
//   4. TextConditioner exact embedding lookup math against F32 / BF16 / F16 safetensors (v1 and v2), structure span
//      embeddings, null prompt_audio EOT + padding rows, CFG uncond rows, instrumental + BGM '.' normalization, and
//      fail-closed validation on missing conditioner tensors.
//   5. Decoupled TextFrontend + Service lifecycle: explicit missing/invalid --songgen-tokenizer-dir and files
//      disappearing before lazy load keep legacy codes/conditions working, return HTTP 400 (std::invalid_argument,
//      never HTTP 500) naming expected files and searched paths, and report identical frontend.text in /health.
#include "h3/songgen_conditioner.h"
#include "models/text/tokenizer.h"
#include "songgen_service.h"
#include "songgen_text_frontend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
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

void expect_http_400(auto&& fn, const std::string& needle, const std::string& label) {
  bool saw_invalid_arg = false;
  std::string err;
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    saw_invalid_arg = true;
    err = e.what();
  } catch (const std::exception& e) {
    throw std::runtime_error(label + ": expected std::invalid_argument (HTTP 400), got other exception: " + e.what());
  }
  require(saw_invalid_arg, label + ": expected std::invalid_argument (HTTP 400)");
  require(err.find(needle) != std::string::npos, label + ": expected '" + needle + "' in '" + err + "'");
}

fs::path repo_root() {
  return fs::weakly_canonical(fs::path(__FILE__)).parent_path().parent_path().parent_path().parent_path();
}

fs::path make_unique_tmp_dir(const char* prefix) {
  const auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  std::random_device rd;
  const std::uint64_t salt = (static_cast<std::uint64_t>(rd()) << 32) ^ static_cast<std::uint64_t>(rd());
  const fs::path dir =
      fs::temp_directory_path() / (std::string(prefix) + "_" + std::to_string(tick) + "_" + std::to_string(salt));
  fs::create_directories(dir);
  return dir;
}

std::string read_all_bytes(const fs::path& p) {
  std::ifstream in(p, std::ios::binary | std::ios::ate);
  require(bool(in), "cannot open " + p.string());
  const auto sz = in.tellg();
  std::string buf(static_cast<std::size_t>(std::max<std::streamoff>(sz, 0)), '\0');
  in.seekg(0);
  if (sz > 0) require(bool(in.read(buf.data(), sz)), "failed reading " + p.string());
  return buf;
}

void write_all_bytes(const fs::path& p, const std::string& data) {
  std::ofstream out(p, std::ios::binary);
  require(bool(out), "cannot write " + p.string());
  out.write(data.data(), static_cast<std::streamsize>(data.size()));
  require(bool(out), "failed writing " + p.string());
}

// Fast streaming assembly of a genuine Qwen2-7B tokenizer.json from bundled vocab.json + merges.txt.
void write_qwen2_tokenizer_json(const fs::path& dst_file, const fs::path& asset_tok, std::int32_t eot_id = 151643,
                                bool swap_first_merges = false) {
  const std::string vocab_raw = read_all_bytes(asset_tok / "vocab.json");
  const std::string merges_raw = read_all_bytes(asset_tok / "merges.txt");
  std::vector<std::string> merges;
  merges.reserve(152000);
  std::size_t pos = 0;
  while (pos < merges_raw.size()) {
    std::size_t nl = merges_raw.find('\n', pos);
    if (nl == std::string::npos) nl = merges_raw.size();
    std::string line = merges_raw.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') line.pop_back();
    pos = nl + 1;
    if (line.empty() || (merges.empty() && line.starts_with("#version:"))) continue;
    merges.push_back(std::move(line));
  }
  require(merges.size() == 151387, "expected 151387 bundled merges");
  if (swap_first_merges) std::swap(merges[0], merges[1]);

  std::ofstream out(dst_file, std::ios::binary);
  require(bool(out), "cannot create " + dst_file.string());
  out << "{\"added_tokens\":["
      << "{\"id\":" << eot_id << ",\"content\":\"<|endoftext|>\",\"special\":true},"
      << "{\"id\":151644,\"content\":\"<|im_start|>\",\"special\":true},"
      << "{\"id\":151645,\"content\":\"<|im_end|>\",\"special\":true}"
      << "],\"model\":{\"type\":\"BPE\",\"vocab\":";
  out.write(vocab_raw.data(), static_cast<std::streamsize>(vocab_raw.size()));
  out << ",\"merges\":[";
  for (std::size_t i = 0; i < merges.size(); ++i) {
    if (i) out << ',';
    out << json(merges[i]).dump();
  }
  out << "]}}";
  require(bool(out), "failed writing " + dst_file.string());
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

  // bgm without lyrics is valid
  const json bgm_ok = {{"style", "ambient piano"}, {"output_mode", "bgm"}, {"response_format", "base64"}};
  const sg::Request rb = sg::parse_request(bgm_ok, lim);
  require(rb.source == sg::Source::text && rb.mode == sg::Mode::bgm && rb.lyrics.empty(), "bgm without lyrics");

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

  // Fail-closed guards (all HTTP 400 std::invalid_argument)
  expect_http_400([&] { sg::parse_request({{"style", "pop"}, {"duration_s", 61.0}, {"response_format", "base64"}}, lim); },
                  "'duration_s' must be in", "duration past --songgen-max-duration");
  expect_http_400([&] { sg::parse_request({{"style", "pop"}, {"caption", "rock"}, {"response_format", "base64"}}, lim); },
                  "not both", "conflicting style aliases");
  expect_http_400([&] {
    sg::parse_request({{"style", "pop"}, {"lyrics", "[verse] hi"}, {"instrumental", true}, {"response_format", "base64"}},
                      lim);
  }, "'instrumental': true cannot be combined with non-empty", "instrumental with non-empty lyrics");
  expect_http_400([&] {
    sg::parse_request({{"style", "pop"}, {"lyrics", "[verse] hi"}, {"output_mode", "bgm"}, {"response_format", "base64"}},
                      lim);
  }, "\"bgm\" cannot be combined with non-empty", "bgm mode with non-empty lyrics");
  expect_http_400([&] {
    sg::parse_request({{"style", "pop"}, {"instrumental", true}, {"output_mode", "vocal"}, {"response_format", "base64"}},
                      lim);
  }, "output_mode", "instrumental with vocal output_mode");
  expect_http_400([&] {
    sg::parse_request({{"style", "pop"}, {"vocal_codes", {1}}, {"bgm_codes", {1}}, {"response_format", "base64"}}, lim);
  }, "only one source", "mixing text and codes");
  expect_http_400([&] { sg::parse_request({{"instrumental", true}, {"response_format", "base64"}}, lim); },
                  "non-empty", "instrumental without style");
  expect_http_400([&] {
    sg::parse_request({{"prompt_audio_path", (tmp / "p.wav").string()}, {"response_format", "base64"}}, lim);
  }, "prompt-audio encoder", "prompt_audio still rejected");

  sg::Limits missing_tok = lim;
  missing_tok.text_frontend_ready = false;
  missing_tok.text_frontend_error = "Qwen2 BPE tokenizer files missing (expected vocab.json + merges.txt or tokenizer.json)";
  expect_http_400([&] { sg::parse_request(full, missing_tok); }, "vocab.json + merges.txt or tokenizer.json",
                  "fail closed when tokenizer missing");
  // Codes still work even when tokenizer is missing.
  require(sg::parse_request(codes, missing_tok).source == sg::Source::codes, "codes work without tokenizer");
}

void test_tokenizer_validation_and_discovery(const fs::path& tmp, const fs::path& asset_tok) {
  require(h3::songgen::has_tokenizer_files(asset_tok), "bundled qwen2-tokenizer has vocab.json + merges.txt");
  h3::songgen::validate_tokenizer_dir(asset_tok);

  // SongGeneration structure tokens must land on 151646..151658 without colliding with Qwen2.5/3 tokens.
  const std::vector<std::pair<std::string_view, std::int32_t>> added = {
      {"<|endoftext|>", 151643}, {"<|im_start|>", 151644}, {"<|im_end|>", 151645},
      {"[verse]", 151646},       {"[chorus]", 151647},     {"[intro-short]", 151649},
      {"[outro-short]", 151652}, {"[silence]", 151658},
  };
  const h3::text_encoder::Tokenizer tok = h3::text_encoder::Tokenizer::from_base_bpe(asset_tok, added);
  require(tok.token_to_id("<|endoftext|>") == 151643 && tok.token_to_id("<|im_start|>") == 151644 &&
              tok.token_to_id("a") == 64 && tok.token_to_id("0") == 15 && tok.token_to_id("[verse]") == 151646 &&
              tok.token_to_id("[silence]") == 151658 && !tok.token_to_id("<think>").has_value(),
          "exact Qwen2-7B + SongGeneration special token IDs");
  const std::string sample_text = "<|im_start|>[intro-short] ; [verse] 你好世界.hello ; [outro-short]";
  const std::vector<std::int32_t> ids = tok.encode(sample_text);
  require(ids.size() >= 6 && ids[0] == 151644 && ids[1] == 151649 && ids.back() == 151652,
          "bilingual lyrics + structure tokens");
  require(std::find(ids.begin(), ids.end(), 151646) != ids.end(), "[verse] emitted as single special token 151646");

  // Deterministic empty/missing candidate search (works identically even when h3_songgen has -DH3_ASSETS_DIR).
  const fs::path fake_root = tmp / "model_root";
  const fs::path empty_dir = tmp / "empty_tok";
  fs::create_directories(fake_root / "prompt_encoder");
  fs::create_directories(empty_dir);
  expect_err([&] { h3::songgen::find_tokenizer_dir(fake_root, empty_dir); },
             "vocab.json + merges.txt or tokenizer.json", "invalid explicit tokenizer dir");
  expect_err([&] { h3::songgen::find_tokenizer_dir(fake_root, empty_dir); }, empty_dir.string(),
             "explicit missing tokenizer names searched path");
  const std::array<fs::path, 2> missing_cands = {fake_root / "tokenizer", fake_root / "prompt_encoder"};
  expect_err([&] { h3::songgen::find_tokenizer_dir(std::span<const fs::path>(missing_cands)); },
             "vocab.json + merges.txt or tokenizer.json", "empty candidate search fails closed naming expected files");
  expect_err([&] { h3::songgen::find_tokenizer_dir(std::span<const fs::path>(missing_cands)); },
             (fake_root / "prompt_encoder").string(), "empty candidate search names searched paths");

  // Negative tests: wrong/corrupt tokenizers MUST be rejected fail-closed (both layouts).
  // 1) Toy tokenizer.json mapping a -> 0 (not Qwen2-7B): rejected by from_base_bpe AND find_tokenizer_dir.
  const fs::path toy_dir = tmp / "toy_tok";
  fs::create_directories(toy_dir);
  const json toy_tok = {
      {"model", {{"type", "BPE"}, {"vocab", {{"a", 0}, {"b", 1}, {".", 13}}}, {"merges", json::array()}}},
      {"added_tokens", json::array()},
  };
  write_all_bytes(toy_dir / "tokenizer.json", toy_tok.dump());
  expect_err([&] { h3::text_encoder::Tokenizer::from_base_bpe(toy_dir, added); }, "expected base vocab size 151643",
             "toy tokenizer.json rejected by from_base_bpe");
  const std::array<fs::path, 1> toy_cands = {toy_dir};
  expect_err([&] { h3::songgen::find_tokenizer_dir(std::span<const fs::path>(toy_cands)); }, "invalid Qwen2-7B BPE",
             "toy tokenizer.json rejected by discovery");

  // 2) Full-size vocab.json with tampered anchor (a -> 65, b -> 64): rejected fail-closed.
  const fs::path bad_vocab_dir = tmp / "bad_vocab_tok";
  fs::create_directories(bad_vocab_dir);
  {
    json bad_v = json::parse(read_all_bytes(asset_tok / "vocab.json"));
    bad_v["a"] = 65;
    bad_v["b"] = 64;
    write_all_bytes(bad_vocab_dir / "vocab.json", bad_v.dump());
    fs::copy_file(asset_tok / "merges.txt", bad_vocab_dir / "merges.txt", fs::copy_options::overwrite_existing);
  }
  expect_err([&] { h3::text_encoder::Tokenizer::from_base_bpe(bad_vocab_dir, added); }, "vocab anchor 'a'",
             "tampered vocab.json anchor rejected");

  // 3) Full-size merges.txt with swapped merge ranks (rank 0 <-> rank 1): rejected fail-closed.
  const fs::path bad_merges_dir = tmp / "bad_merges_tok";
  fs::create_directories(bad_merges_dir);
  {
    fs::copy_file(asset_tok / "vocab.json", bad_merges_dir / "vocab.json", fs::copy_options::overwrite_existing);
    const std::string raw = read_all_bytes(asset_tok / "merges.txt");
    std::vector<std::string> lines;
    std::size_t pos = 0;
    while (pos < raw.size()) {
      std::size_t nl = raw.find('\n', pos);
      if (nl == std::string::npos) nl = raw.size();
      lines.push_back(raw.substr(pos, nl - pos));
      pos = nl + 1;
    }
    const std::size_t first = (!lines.empty() && lines[0].starts_with("#version:")) ? 1 : 0;
    require(first + 1 < lines.size(), "merges has at least 2 entries");
    std::swap(lines[first], lines[first + 1]);
    std::string rebuilt;
    rebuilt.reserve(raw.size());
    for (const std::string& l : lines) {
      rebuilt += l;
      rebuilt.push_back('\n');
    }
    write_all_bytes(bad_merges_dir / "merges.txt", rebuilt);
  }
  expect_err([&] { h3::text_encoder::Tokenizer::from_base_bpe(bad_merges_dir, added); }, "merge anchor rank 0",
             "swapped merges.txt ranks rejected");

  // 4) Full-size tokenizer.json with wrong <|endoftext|> ID (50256 instead of 151643): rejected fail-closed.
  const fs::path bad_eot_dir = tmp / "bad_eot_tok";
  fs::create_directories(bad_eot_dir);
  write_qwen2_tokenizer_json(bad_eot_dir / "tokenizer.json", asset_tok, 50256, false);
  expect_err([&] { h3::text_encoder::Tokenizer::from_base_bpe(bad_eot_dir, added); }, "<|endoftext|>",
             "tokenizer.json with wrong <|endoftext|> ID rejected");

  // 5) Full-size tokenizer.json with swapped merge ranks: rejected fail-closed.
  const fs::path bad_json_merges_dir = tmp / "bad_json_merges_tok";
  fs::create_directories(bad_json_merges_dir);
  write_qwen2_tokenizer_json(bad_json_merges_dir / "tokenizer.json", asset_tok, 151643, true);
  expect_err([&] { h3::text_encoder::Tokenizer::from_base_bpe(bad_json_merges_dir, added); }, "merge anchor rank 0",
             "tokenizer.json with swapped merge ranks rejected");

  // Valid full Qwen2-7B tokenizer.json in <root>/prompt_encoder is discovered, validated, and matches vocab.json+merges.txt.
  write_qwen2_tokenizer_json(fake_root / "prompt_encoder" / "tokenizer.json", asset_tok);
  const std::array<fs::path, 2> root_cands = {fake_root / "tokenizer", fake_root / "prompt_encoder"};
  require(h3::songgen::find_tokenizer_dir(std::span<const fs::path>(root_cands)) == fake_root / "prompt_encoder",
          "discovers valid Qwen2-7B tokenizer.json inside prompt_encoder/");
  const h3::text_encoder::Tokenizer from_json =
      h3::text_encoder::Tokenizer::from_base_bpe(fake_root / "prompt_encoder", added);
  require(from_json.encode(sample_text) == ids, "tokenizer.json produces identical token IDs to vocab.json+merges.txt");

  // <root>/tokenizer takes precedence over <root>/prompt_encoder when present.
  fs::create_directories(fake_root / "tokenizer");
  fs::copy_file(fake_root / "prompt_encoder" / "tokenizer.json", fake_root / "tokenizer" / "tokenizer.json",
                fs::copy_options::overwrite_existing);
  require(h3::songgen::find_tokenizer_dir(std::span<const fs::path>(root_cands)) == fake_root / "tokenizer",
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

  // Oracle for type_info block (rows 22..29): lowercased, punctuated v1 style.
  const std::vector<std::int32_t> t_ids = type_tok.encode("<|im_start|>female, pop.");
  require(rows.type_tokens == static_cast<int>(t_ids.size()), "v1 style includes a terminal period");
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

  const h3::songgen::ConditionRows inst = cond.encode({"Ambient Jazz", "", true, false}, false);
  require(inst.uncond_prefix.empty() && inst.uncond_track.empty() && inst.desc_tokens == 2,
          "v1 instrumental no-cfg encodes <|im_start|>.");
  for (int c = 0; c < 8; ++c) {
    const float want_period = synth_val(1, 13, c) + synth_val(2, 0, c);
    require(std::fabs(inst.cond_prefix[8 + static_cast<std::size_t>(c)] - want_period) < 1e-6f,
            "v1 instrumental row 1 is the '.' token with structure index 0");
  }

  const h3::songgen::ConditionRows bgm = cond.encode({"Ambient Jazz", "[verse] ignored lyric", false, true}, false);
  require(bgm.desc_tokens == inst.desc_tokens && bgm.cond_prefix == inst.cond_prefix && bgm.cond_track == inst.cond_track,
          "v1 bgm_mode description/type_info rows match v1 instrumental rows");

  const h3::songgen::ConditionRows style_only = cond.encode({"Ambient Jazz.  ", "", false, false}, false);
  require(style_only.desc_tokens == inst.desc_tokens && style_only.cond_prefix == inst.cond_prefix &&
              style_only.cond_track == inst.cond_track,
          "v1 style-only uses '.' for lyrics and preserves the style's terminal period");

  for (char punctuation : {'!', '?'}) {
    const h3::songgen::ConditionRows punctuated = cond.encode({style + punctuation, lyrics, false, false}, false);
    const auto ids = type_tok.encode(std::string("<|im_start|>female, pop") + punctuation);
    require(punctuated.type_tokens == static_cast<int>(ids.size()), "v1 preserves existing sentence punctuation");
    const std::size_t off = (22 + ids.size() - 1) * 8;
    for (int c = 0; c < 8; ++c) {
      require(std::fabs(punctuated.cond_prefix[off + c] - synth_val(3, ids.back(), c)) < 1e-6f,
              "v1 type_info ends with the existing punctuation token");
    }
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
  const h3::songgen::ConditionRows rows = cond.encode({"piano", "[verse] ignored", false, true}, true);
  require(rows.desc_tokens == 2, "v2 bgm_mode normalizes description to <|im_start|>.");
  // Row 0 = <|im_start|> (151644), Row 1 = '.' (13), Row 2 = <|endoftext|> (151643), all struct_idx = 0.
  for (int c = 0; c < 8; ++c) {
    require(std::fabs(rows.cond_prefix[static_cast<std::size_t>(c)] - (synth_val(1, 151644, c) + synth_val(2, 0, c))) <
                1e-6f,
            "v2 bgm_mode row 0 is <|im_start|>");
    require(std::fabs(rows.cond_prefix[8 + static_cast<std::size_t>(c)] - (synth_val(1, 13, c) + synth_val(2, 0, c))) <
                1e-6f,
            "v2 bgm_mode row 1 is '.' token (13)");
    require(std::fabs(rows.cond_prefix[16 + static_cast<std::size_t>(c)] -
                      (synth_val(1, 151643, c) + synth_val(2, 0, c))) < 1e-6f,
            "v2 bgm_mode row 2 is pad token (151643)");
  }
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

// Mirrors GpuBackend's decoupled text-frontend + legacy-model lifecycle on CPU.
class CpuDecoupledBackend final : public sg::Backend {
 public:
  CpuDecoupledBackend(fs::path model_root, fs::path explicit_tok)
      : text_frontend_(std::move(model_root), std::move(explicit_tok)) {}

  void load() override {
    if (core_loaded_) return;
    core_loaded_ = true;
    ++core_loads;
    text_frontend_.try_load();
  }

  void release() override {
    text_frontend_.release();
    core_loaded_ = false;
  }

  sg::Song render(const sg::Request& r) override {
    if (r.source == sg::Source::text) {
      const h3::songgen::TextPrompt tp{r.style, r.lyrics, r.instrumental, r.mode == sg::Mode::bgm};
      (void)text_frontend_.encode_or_reject(tp, r.cfg != 1.0);
    }
    sg::Song s;
    s.frames = r.frames;
    s.stems.push_back({"mixed", std::vector<float>(9600, 0.1f)});
    return s;
  }

  sg::Limits limits(const fs::path& allowed_root) {
    sg::Limits lim;
    lim.allowed_roots = {allowed_root.string()};
    text_frontend_.apply_to_limits(lim);
    return lim;
  }

  json health() {
    json j = json::object();
    text_frontend_.fill_health(j);
    return j;
  }

  int core_loads = 0;

 private:
  sg::TextFrontend text_frontend_;
  bool core_loaded_ = false;
};

void test_decoupled_frontend_lifecycle(const fs::path& tmp, const fs::path& asset_tok) {
  const fs::path model_root = tmp / "decoupled_model";
  write_synth_lm(model_root / "lm", "BF16", false);

  const json codes_req = {{"vocal_codes", {1, 2, 3}}, {"bgm_codes", {4, 5, 6}}, {"response_format", "base64"}};
  const json cond_req = {{"conditions_path", (tmp / "c.safetensors").string()}, {"response_format", "base64"}};
  const json text_req = {{"style", "dreamy synthwave"}, {"instrumental", true}, {"response_format", "base64"}};

  // 1) Explicit missing --songgen-tokenizer-dir: startup succeeds, legacy works, text is HTTP 400, /health matches.
  {
    const fs::path missing_dir = tmp / "explicit_missing_tok";
    CpuDecoupledBackend be(model_root, missing_dir);
    sg::Service svc(be);

    const json h = be.health();
    require(!h["frontend"]["text"].get<bool>(), "explicit missing dir: /health frontend.text == false");
    const std::string health_err = h["frontend"]["text_error"].get<std::string>();
    require(health_err.find("vocab.json + merges.txt or tokenizer.json") != std::string::npos &&
                health_err.find(missing_dir.string()) != std::string::npos,
            "explicit missing dir: /health text_error names files and searched path");

    // Legacy codes & conditions_path requests work cleanly.
    const sg::Request rc = sg::parse_request(codes_req, be.limits(tmp));
    require(svc.render(rc).song.frames == 3 && be.core_loads == 1, "legacy codes render succeeds without tokenizer");
    const sg::Request rcond = sg::parse_request(cond_req, be.limits(tmp));
    require(svc.render(rcond).song.frames > 0, "legacy conditions_path render succeeds without tokenizer");

    // Text request returns HTTP 400 (std::invalid_argument) with the exact same availability error.
    expect_http_400([&] { sg::parse_request(text_req, be.limits(tmp)); }, "vocab.json + merges.txt or tokenizer.json",
                    "explicit missing dir: text request fails with HTTP 400");
    expect_http_400([&] { sg::parse_request(text_req, be.limits(tmp)); }, missing_dir.string(),
                    "explicit missing dir: text 400 names searched path");
  }

  // 2) Tokenizer present at startup, then files disappear BEFORE lazy load (both direct & race after parse_request).
  {
    const fs::path ephemeral_tok = tmp / "ephemeral_tok";
    fs::create_directories(ephemeral_tok);
    fs::copy_file(asset_tok / "vocab.json", ephemeral_tok / "vocab.json", fs::copy_options::overwrite_existing);
    fs::copy_file(asset_tok / "merges.txt", ephemeral_tok / "merges.txt", fs::copy_options::overwrite_existing);

    CpuDecoupledBackend be(model_root, ephemeral_tok);
    sg::Service svc(be);
    require(be.health()["frontend"]["text"].get<bool>(), "ephemeral tok ready at startup");

    // Simulate a text request parsed just BEFORE files disappear, then files vanish before lazy load!
    const sg::Request parsed_text = sg::parse_request(text_req, be.limits(tmp));
    fs::remove(ephemeral_tok / "vocab.json");
    fs::remove(ephemeral_tok / "merges.txt");

    // Render triggers lazy load: core model loads cleanly, text render throws HTTP 400 (never HTTP 500)!
    expect_http_400([&] { svc.render(parsed_text); }, "vocab.json + merges.txt or tokenizer.json",
                    "vanished tokenizer before lazy load returns HTTP 400 (not 500)");
    expect_http_400([&] { svc.render(parsed_text); }, ephemeral_tok.string(),
                    "vanished tokenizer HTTP 400 names searched path");

    // Service stayed ready (core model loaded), /health now matches frontend.text == false, and legacy still works!
    require(svc.phase() == sg::Phase::ready && be.core_loads == 1, "core model remains resident after text 400");
    const json h = be.health();
    require(!h["frontend"]["text"].get<bool>() &&
                h["frontend"]["text_error"].get<std::string>().find("vocab.json + merges.txt or tokenizer.json") !=
                    std::string::npos,
            "/health reflects vanished tokenizer");
    const sg::Request rc = sg::parse_request(codes_req, be.limits(tmp));
    require(svc.render(rc).song.frames == 3, "legacy codes still work after tokenizer vanishes");
  }

  // 3) Tokenizer files deleted while unloaded: /health detects immediately even before any /generate call.
  {
    const fs::path ephemeral_tok2 = tmp / "ephemeral_tok2";
    fs::create_directories(ephemeral_tok2);
    fs::copy_file(asset_tok / "vocab.json", ephemeral_tok2 / "vocab.json", fs::copy_options::overwrite_existing);
    fs::copy_file(asset_tok / "merges.txt", ephemeral_tok2 / "merges.txt", fs::copy_options::overwrite_existing);

    CpuDecoupledBackend be(model_root, ephemeral_tok2);
    require(be.health()["frontend"]["text"].get<bool>(), "ephemeral tok2 ready before deletion");
    fs::remove(ephemeral_tok2 / "vocab.json");
    const json h = be.health();
    require(!h["frontend"]["text"].get<bool>(), "/health immediately detects deleted tokenizer before lazy load");
    expect_http_400([&] { sg::parse_request(text_req, be.limits(tmp)); }, ephemeral_tok2.string(),
                    "subsequent text request fails closed at parse_request with HTTP 400");
  }
}

}  // namespace

int main() {
  const fs::path tmp = make_unique_tmp_dir("tela_songgen_text_frontend_test");
  try {
    const fs::path asset_tok = repo_root() / "native" / "assets" / "qwen2-tokenizer";
    test_request_parsing(tmp);
    test_tokenizer_validation_and_discovery(tmp, asset_tok);
    for (const std::string& dtype : {"F32", "BF16", "F16"}) verify_v1_conditioner(tmp, asset_tok, dtype);
    verify_v2_and_fail_closed(tmp, asset_tok);
    test_decoupled_frontend_lifecycle(tmp, asset_tok);
    fs::remove_all(tmp);
    std::printf("PASS songgen_text_frontend\n");
    return 0;
  } catch (const std::exception& e) {
    std::error_code ec;
    fs::remove_all(tmp, ec);
    std::fprintf(stderr, "FAIL songgen_text_frontend: %s\n", e.what());
    return 1;
  }
}
