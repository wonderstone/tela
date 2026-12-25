// Pure-CPU (zero CUDA) unit tests for DiffRhythm 2 natural-language text frontend:
//   - /generate natural-language request parsing (style/caption/description, lyrics, instrumental, backwards-compat cond_path)
//   - Fail-closed missing/invalid text_encoder & lyric G2P behavior (naming OpenMuQ/MuQ-MuLan-large & ASLP-lab/DiffRhythm2)
//   - Conditioning shape/range/norm validation
//   - Real native SentencePiece Unigram + XLM-RoBERTa + MuQ-MuLan TextTransformer forward pass vs independent FP64 oracle
//   - Real lyric structure tag (STRUCT_INFO 500..512) + converted g2p vocab/lexicon encoding
// Builds and passes on macOS CPU (`clang++ -std=c++20`) as well as CUDA CMake (`test_diffrhythm2_text_frontend`).
#include "diffrhythm2_service.h"
#include "h3/diffrhythm2_text_encoder.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace dr2 = h3::cli::dr2;
namespace model = h3::diffrhythm2;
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
  return "";
}

void expect_err(auto&& fn, const std::string& needle, const std::string& label) {
  const std::string err = error_of(fn);
  require(!err.empty(), label + ": expected an error");
  require(err.find(needle) != std::string::npos, label + ": expected '" + needle + "' in '" + err + "'");
}

struct StEntry {
  std::string name, dtype;
  std::vector<std::int64_t> shape;
  std::vector<std::uint8_t> bytes;
};

std::uint16_t f32_to_f16(float v) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &v, 4);
  const std::uint32_t sign = (bits >> 16) & 0x8000u;
  const std::uint32_t exp = (bits >> 23) & 0xffu;
  const std::uint32_t mant = bits & 0x7fffffu;
  if (exp == 0xffu) return std::uint16_t(sign | 0x7c00u | (mant ? 0x0200u : 0u));
  const std::uint32_t abs = bits & 0x7fffffffu;
  if (abs < 0x38800000u) return std::uint16_t(sign);
  std::uint32_t out = (abs >> 13) - (112u << 10);
  if ((abs & 0x1fffu) > 0x1000u) ++out;
  return std::uint16_t(sign | out);
}

std::vector<std::uint8_t> pack_floats(const std::vector<float>& v, bool as_f16) {
  if (!as_f16) {
    std::vector<std::uint8_t> out(v.size() * 4);
    std::memcpy(out.data(), v.data(), out.size());
    return out;
  }
  std::vector<std::uint8_t> out(v.size() * 2);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::uint16_t h = f32_to_f16(v[i]);
    std::memcpy(out.data() + i * 2, &h, 2);
  }
  return out;
}

void write_safetensors(const fs::path& path, const std::vector<StEntry>& entries) {
  json hdr = json::object();
  std::vector<std::uint8_t> data;
  for (const StEntry& e : entries) {
    hdr[e.name] = {{"dtype", e.dtype}, {"shape", e.shape}, {"data_offsets", {data.size(), data.size() + e.bytes.size()}}};
    data.insert(data.end(), e.bytes.begin(), e.bytes.end());
  }
  const std::string hdr_str = hdr.dump();
  const std::uint64_t n = hdr_str.size();
  std::ofstream out(path, std::ios::binary);
  require(bool(out), "cannot write " + path.string());
  out.write(reinterpret_cast<const char*>(&n), 8);
  out.write(hdr_str.data(), static_cast<std::streamsize>(hdr_str.size()));
  out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

// Deterministic small pseudo-random float generator for building tiny real checkpoints.
std::vector<float> det_vec(std::size_t n, std::uint32_t seed, float scale = 0.25f) {
  std::vector<float> out(n);
  std::uint64_t s = seed + 0x9e3779b97f4a7c15ull;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 6364136223846793005ull + 1442695040888963407ull;
    const double u = double((s >> 33) & 0x7fffffffu) / double(0x7fffffffu);
    out[i] = float((2.0 * u - 1.0) * double(scale));
  }
  return out;
}

// Builds a complete, schema-valid tiny MuQ-MuLan text_encoder directory (real XLM-RoBERTa 1L + MuQ-MuLan 1L -> 512-d).
struct TinyWeights {
  int vocab = 16, rh = 8, r_heads = 2, r_inter = 16, max_pos = 16, md = 8, m_heads = 2, m_dh = 4, m_ff = 8, dim_latent = 512;
  std::vector<float> word_emb, pos_emb, type_emb, emb_ln_w, emb_ln_b;
  std::vector<float> rq_w, rq_b, rk_w, rk_b, rv_w, rv_b, ro_w, ro_b, raln_w, raln_b;
  std::vector<float> ri_w, ri_b, rf_w, rf_b, rfln_w, rfln_b;
  std::vector<float> maln_w, mq_w, mkv_w, mq_s, mk_s, mo_w, mfln_w, mw1_w, mw2_w, mnorm_w, to_lat_w;
};

TinyWeights make_tiny_text_encoder(const fs::path& dir, bool as_f16, bool with_lyrics, bool poison_pos_nan = false,
                                   bool poison_word_inf = false) {
  fs::create_directories(dir);
  TinyWeights w;
  const std::string dt = as_f16 ? "F16" : "F32";
  w.word_emb = det_vec(std::size_t(w.vocab) * w.rh, 1, 0.5f);
  w.pos_emb = det_vec(std::size_t(w.max_pos) * w.rh, 2, 0.2f);
  if (poison_pos_nan) w.pos_emb[3] = std::numeric_limits<float>::quiet_NaN();
  if (poison_word_inf) w.word_emb[5] = std::numeric_limits<float>::infinity();
  w.type_emb = det_vec(std::size_t(w.rh), 3, 0.1f);
  w.emb_ln_w = std::vector<float>(std::size_t(w.rh), 1.0f);
  w.emb_ln_b = det_vec(std::size_t(w.rh), 4, 0.05f);

  w.rq_w = det_vec(std::size_t(w.rh) * w.rh, 10);
  w.rq_b = det_vec(std::size_t(w.rh), 11, 0.05f);
  w.rk_w = det_vec(std::size_t(w.rh) * w.rh, 12);
  w.rk_b = det_vec(std::size_t(w.rh), 13, 0.05f);
  w.rv_w = det_vec(std::size_t(w.rh) * w.rh, 14);
  w.rv_b = det_vec(std::size_t(w.rh), 15, 0.05f);
  w.ro_w = det_vec(std::size_t(w.rh) * w.rh, 16);
  w.ro_b = det_vec(std::size_t(w.rh), 17, 0.05f);
  w.raln_w = std::vector<float>(std::size_t(w.rh), 1.0f);
  w.raln_b = det_vec(std::size_t(w.rh), 18, 0.05f);
  w.ri_w = det_vec(std::size_t(w.r_inter) * w.rh, 19);
  w.ri_b = det_vec(std::size_t(w.r_inter), 20, 0.05f);
  w.rf_w = det_vec(std::size_t(w.rh) * w.r_inter, 21);
  w.rf_b = det_vec(std::size_t(w.rh), 22, 0.05f);
  w.rfln_w = std::vector<float>(std::size_t(w.rh), 1.0f);
  w.rfln_b = det_vec(std::size_t(w.rh), 23, 0.05f);

  const int inner = w.m_heads * w.m_dh;
  w.maln_w = std::vector<float>(std::size_t(w.md), 1.0f);
  w.mq_w = det_vec(std::size_t(inner) * w.md, 30);
  w.mkv_w = det_vec(std::size_t(2 * inner) * w.md, 31);
  w.mq_s = std::vector<float>(std::size_t(w.m_dh), 1.25f);
  w.mk_s = std::vector<float>(std::size_t(w.m_dh), 0.75f);
  w.mo_w = det_vec(std::size_t(w.md) * inner, 32);
  w.mfln_w = std::vector<float>(std::size_t(w.md), 1.0f);
  w.mw1_w = det_vec(std::size_t(2 * w.m_ff) * w.md, 33);
  w.mw2_w = det_vec(std::size_t(w.md) * w.m_ff, 34);
  w.mnorm_w = std::vector<float>(std::size_t(w.md), 1.0f);
  w.to_lat_w = det_vec(std::size_t(w.dim_latent) * w.md, 35, 0.3f);

  std::vector<StEntry> entries = {
      {"roberta.embeddings.word_embeddings.weight", dt, {w.vocab, w.rh}, pack_floats(w.word_emb, as_f16)},
      {"roberta.embeddings.position_embeddings.weight", dt, {w.max_pos, w.rh}, pack_floats(w.pos_emb, as_f16)},
      {"roberta.embeddings.token_type_embeddings.weight", dt, {1, w.rh}, pack_floats(w.type_emb, as_f16)},
      {"roberta.embeddings.LayerNorm.weight", dt, {w.rh}, pack_floats(w.emb_ln_w, as_f16)},
      {"roberta.embeddings.LayerNorm.bias", dt, {w.rh}, pack_floats(w.emb_ln_b, as_f16)},
      {"roberta.encoder.layer.0.attention.self.query.weight", dt, {w.rh, w.rh}, pack_floats(w.rq_w, as_f16)},
      {"roberta.encoder.layer.0.attention.self.query.bias", dt, {w.rh}, pack_floats(w.rq_b, as_f16)},
      {"roberta.encoder.layer.0.attention.self.key.weight", dt, {w.rh, w.rh}, pack_floats(w.rk_w, as_f16)},
      {"roberta.encoder.layer.0.attention.self.key.bias", dt, {w.rh}, pack_floats(w.rk_b, as_f16)},
      {"roberta.encoder.layer.0.attention.self.value.weight", dt, {w.rh, w.rh}, pack_floats(w.rv_w, as_f16)},
      {"roberta.encoder.layer.0.attention.self.value.bias", dt, {w.rh}, pack_floats(w.rv_b, as_f16)},
      {"roberta.encoder.layer.0.attention.output.dense.weight", dt, {w.rh, w.rh}, pack_floats(w.ro_w, as_f16)},
      {"roberta.encoder.layer.0.attention.output.dense.bias", dt, {w.rh}, pack_floats(w.ro_b, as_f16)},
      {"roberta.encoder.layer.0.attention.output.LayerNorm.weight", dt, {w.rh}, pack_floats(w.raln_w, as_f16)},
      {"roberta.encoder.layer.0.attention.output.LayerNorm.bias", dt, {w.rh}, pack_floats(w.raln_b, as_f16)},
      {"roberta.encoder.layer.0.intermediate.dense.weight", dt, {w.r_inter, w.rh}, pack_floats(w.ri_w, as_f16)},
      {"roberta.encoder.layer.0.intermediate.dense.bias", dt, {w.r_inter}, pack_floats(w.ri_b, as_f16)},
      {"roberta.encoder.layer.0.output.dense.weight", dt, {w.rh, w.r_inter}, pack_floats(w.rf_w, as_f16)},
      {"roberta.encoder.layer.0.output.dense.bias", dt, {w.rh}, pack_floats(w.rf_b, as_f16)},
      {"roberta.encoder.layer.0.output.LayerNorm.weight", dt, {w.rh}, pack_floats(w.rfln_w, as_f16)},
      {"roberta.encoder.layer.0.output.LayerNorm.bias", dt, {w.rh}, pack_floats(w.rfln_b, as_f16)},
      {"mulan.layers.0.attn.norm.weight", dt, {w.md}, pack_floats(w.maln_w, as_f16)},
      {"mulan.layers.0.attn.to_q.weight", dt, {inner, w.md}, pack_floats(w.mq_w, as_f16)},
      {"mulan.layers.0.attn.to_kv.weight", dt, {2 * inner, w.md}, pack_floats(w.mkv_w, as_f16)},
      {"mulan.layers.0.attn.q_scale", dt, {w.m_dh}, pack_floats(w.mq_s, as_f16)},
      {"mulan.layers.0.attn.k_scale", dt, {w.m_dh}, pack_floats(w.mk_s, as_f16)},
      {"mulan.layers.0.attn.to_out.weight", dt, {w.md, inner}, pack_floats(w.mo_w, as_f16)},
      {"mulan.layers.0.ff.norm.weight", dt, {w.md}, pack_floats(w.mfln_w, as_f16)},
      {"mulan.layers.0.ff.w1.weight", dt, {2 * w.m_ff, w.md}, pack_floats(w.mw1_w, as_f16)},
      {"mulan.layers.0.ff.w2.weight", dt, {w.md, w.m_ff}, pack_floats(w.mw2_w, as_f16)},
      {"mulan.norm.weight", dt, {w.md}, pack_floats(w.mnorm_w, as_f16)},
      {"mulan.to_latents.weight", dt, {w.dim_latent, w.md}, pack_floats(w.to_lat_w, as_f16)},
  };
  write_safetensors(dir / "weights.safetensors", entries);

  const json cfg = {
      {"format", model::k_text_encoder_format},
      {"dim_latent", w.dim_latent},
      {"roberta",
       {{"vocab_size", w.vocab},
        {"hidden_size", w.rh},
        {"num_hidden_layers", 1},
        {"num_attention_heads", w.r_heads},
        {"intermediate_size", w.r_inter},
        {"max_position_embeddings", w.max_pos},
        {"type_vocab_size", 1},
        {"pad_token_id", 1},
        {"bos_token_id", 0},
        {"eos_token_id", 2},
        {"unk_token_id", 3},
        {"layer_norm_eps", 1e-5}}},
      {"mulan",
       {{"dim", w.md},
        {"tf_depth", 1},
        {"heads", w.m_heads},
        {"dim_head", w.m_dh},
        {"ff_hidden", w.m_ff},
        {"max_seq_len", 32},
        {"has_pre_proj", false},
        {"has_cls_token", false},
        {"has_pos_emb", false},
        {"has_final_norm", true},
        {"qk_norm", true},
        {"attn_scale", 10.0},
        {"ff_activation", "geglu"},
        {"pooling", "mean"},
        {"l2_norm", true},
        {"layer_norm_eps", 1e-5}}},
  };
  std::ofstream(dir / "config.json") << cfg.dump(2);

  // SentencePiece Unigram tokenizer with EN + ZH pieces + XLM-RoBERTa normalizer/pre_tokenizer pipeline.
  const std::string ms = "\xE2\x96\x81";
  const json tok = {
      {"normalizer",
       {{"type", "Sequence"},
        {"normalizers",
         json::array({{{"type", "Replace"}, {"pattern", {{"String", "``"}}}, {"content", "\""}},
                      {{"type", "Replace"}, {"pattern", {{"Regex", " {2,}"}}}, {"content", " "}},
                      {{"type", "Strip"}, {"strip_left", true}, {"strip_right", true}}})}}},
      {"pre_tokenizer", {{"type", "Metaspace"}, {"replacement", ms}, {"prepend_scheme", "always"}, {"split", true}}},
      {"model",
       {{"type", "Unigram"},
        {"unk_id", 3},
        {"vocab",
         json::array({json::array({"<s>", 0.0}),
                      json::array({"<pad>", 0.0}),
                      json::array({"</s>", 0.0}),
                      json::array({"<unk>", 0.0}),
                      json::array({ms + "indie", -1.0}),
                      json::array({ms + "pop", -1.2}),
                      json::array({ms + "rock", -1.5}),
                      json::array({ms, -3.0}),
                      json::array({"\xE6\xB8\xA9", -1.1}),
                      json::array({"\xE6\x9A\x96", -1.1}),
                      json::array({"\xE6\xB8\xA9\xE6\x9A\x96", -0.5}),
                      json::array({"a", -4.0}),
                      json::array({ms + "warm", -0.9}),
                      json::array({ms + "piano", -0.9}),
                      json::array({"\xE6\x98\x8E\xE4\xBA\xAE", -0.6}),
                      json::array({ms + "\"", -2.5})})}}},
  };
  std::ofstream(dir / "tokenizer.json") << tok.dump(2);

  if (with_lyrics) {
    // Upstream ASLP-lab/DiffRhythm2 vocab.json maps "_" -> raw 4 -> shifted token ID 5.
    const json vocab = {{"_", 4},  {"HH", 10}, {"EH", 11}, {"L", 12},  {"OW", 13}, {"W", 14}, {"ER", 15},
                        {"D", 16}, {"w", 20},  {"en", 21}, {"n", 22},  {"uan", 23}, {"a", 24}};
    std::ofstream(dir / "lyric_vocab.json") << vocab.dump(2);
    // Shifted phone ids (raw + 1), matching upstream CNENTokenizer.encode().
    const json lex = {
        {"word_separator_id", 5},
        {"words", {{"hello", {11, 12, 13, 14}}, {"world", {15, 16, 13, 17}}}},
        {"chars", {{"\xE6\xB8\xA9", {21, 22}}, {"\xE6\x9A\x96", {23, 24}}}},
        {"graphemes", {{"a", {25}}}},
    };
    std::ofstream(dir / "lyric_lexicon.json") << lex.dump(2);
  }
  return w;
}

// Independent FP64 mathematical oracle for TinyWeights on a token sequence.
std::vector<double> fp64_oracle(const TinyWeights& w, const std::vector<std::int32_t>& ids) {
  const int seq = int(ids.size());
  const int rh = w.rh;
  auto ln = [](const std::vector<double>& x, int rows, int d, const std::vector<float>& gw, const std::vector<float>* gb,
               double eps) {
    std::vector<double> y(x.size(), 0.0);
    for (int r = 0; r < rows; ++r) {
      double m = 0.0;
      for (int c = 0; c < d; ++c) m += x[std::size_t(r) * d + c];
      m /= double(d);
      double v = 0.0;
      for (int c = 0; c < d; ++c) v += (x[std::size_t(r) * d + c] - m) * (x[std::size_t(r) * d + c] - m);
      const double inv = 1.0 / std::sqrt(v / double(d) + eps);
      for (int c = 0; c < d; ++c)
        y[std::size_t(r) * d + c] =
            (x[std::size_t(r) * d + c] - m) * inv * double(gw[std::size_t(c)]) + (gb ? double((*gb)[std::size_t(c)]) : 0.0);
    }
    return y;
  };
  auto lin = [](const std::vector<double>& x, int rows, int out, int in, const std::vector<float>& wt,
                const std::vector<float>* b) {
    std::vector<double> y(std::size_t(rows) * out, 0.0);
    for (int r = 0; r < rows; ++r)
      for (int o = 0; o < out; ++o) {
        double acc = b ? double((*b)[std::size_t(o)]) : 0.0;
        for (int i = 0; i < in; ++i) acc += x[std::size_t(r) * in + i] * double(wt[std::size_t(o) * in + i]);
        y[std::size_t(r) * out + o] = acc;
      }
    return y;
  };
  auto gelu = [](double z) { return 0.5 * z * (1.0 + std::erf(z / std::sqrt(2.0))); };

  std::vector<double> x(std::size_t(seq) * rh, 0.0);
  for (int i = 0; i < seq; ++i)
    for (int c = 0; c < rh; ++c)
      x[std::size_t(i) * rh + c] = double(w.word_emb[std::size_t(ids[std::size_t(i)]) * rh + c]) +
                                   double(w.pos_emb[std::size_t(2 + i) * rh + c]) + double(w.type_emb[std::size_t(c)]);
  x = ln(x, seq, rh, w.emb_ln_w, &w.emb_ln_b, 1e-5);

  auto q = lin(x, seq, rh, rh, w.rq_w, &w.rq_b);
  auto k = lin(x, seq, rh, rh, w.rk_w, &w.rk_b);
  auto v = lin(x, seq, rh, rh, w.rv_w, &w.rv_b);
  const int hd = rh / w.r_heads;
  std::vector<double> ctx(std::size_t(seq) * rh, 0.0);
  for (int h = 0; h < w.r_heads; ++h)
    for (int i = 0; i < seq; ++i) {
      std::vector<double> sc(static_cast<std::size_t>(seq), 0.0);
      double mx = -1e300;
      for (int j = 0; j < seq; ++j) {
        double dot = 0.0;
        for (int d = 0; d < hd; ++d) dot += q[std::size_t(i) * rh + h * hd + d] * k[std::size_t(j) * rh + h * hd + d];
        sc[std::size_t(j)] = dot / std::sqrt(double(hd));
        mx = std::max(mx, sc[std::size_t(j)]);
      }
      double sum = 0.0;
      for (double& s : sc) { s = std::exp(s - mx); sum += s; }
      for (int d = 0; d < hd; ++d) {
        double acc = 0.0;
        for (int j = 0; j < seq; ++j) acc += (sc[std::size_t(j)] / sum) * v[std::size_t(j) * rh + h * hd + d];
        ctx[std::size_t(i) * rh + h * hd + d] = acc;
      }
    }
  auto ao = lin(ctx, seq, rh, rh, w.ro_w, &w.ro_b);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] += ao[i];
  x = ln(x, seq, rh, w.raln_w, &w.raln_b, 1e-5);

  auto inter = lin(x, seq, w.r_inter, rh, w.ri_w, &w.ri_b);
  for (double& z : inter) z = gelu(z);
  auto fo = lin(inter, seq, rh, w.r_inter, w.rf_w, &w.rf_b);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] += fo[i];
  x = ln(x, seq, rh, w.rfln_w, &w.rfln_b, 1e-5);

  // MuQ-MuLan 1L: Pre-LN QK-L2Norm Attention + GEGLU FF + Final LN + Mean pool + Linear + L2Norm.
  const int inner = w.m_heads * w.m_dh;
  auto xn = ln(x, seq, w.md, w.maln_w, nullptr, 1e-5);
  auto mq = lin(xn, seq, inner, w.md, w.mq_w, nullptr);
  auto mkv = lin(xn, seq, 2 * inner, w.md, w.mkv_w, nullptr);
  std::vector<double> mk(std::size_t(seq) * inner), mv(std::size_t(seq) * inner);
  for (int i = 0; i < seq; ++i)
    for (int c = 0; c < inner; ++c) {
      mk[std::size_t(i) * inner + c] = mkv[std::size_t(i) * 2 * inner + c];
      mv[std::size_t(i) * inner + c] = mkv[std::size_t(i) * 2 * inner + inner + c];
    }
  for (int i = 0; i < seq; ++i)
    for (int h = 0; h < w.m_heads; ++h) {
      double qsq = 0.0, ksq = 0.0;
      for (int d = 0; d < w.m_dh; ++d) {
        qsq += mq[std::size_t(i) * inner + h * w.m_dh + d] * mq[std::size_t(i) * inner + h * w.m_dh + d];
        ksq += mk[std::size_t(i) * inner + h * w.m_dh + d] * mk[std::size_t(i) * inner + h * w.m_dh + d];
      }
      for (int d = 0; d < w.m_dh; ++d) {
        mq[std::size_t(i) * inner + h * w.m_dh + d] =
            mq[std::size_t(i) * inner + h * w.m_dh + d] / std::sqrt(qsq) * double(w.mq_s[std::size_t(d)]);
        mk[std::size_t(i) * inner + h * w.m_dh + d] =
            mk[std::size_t(i) * inner + h * w.m_dh + d] / std::sqrt(ksq) * double(w.mk_s[std::size_t(d)]);
      }
    }
  std::vector<double> mctx(std::size_t(seq) * inner, 0.0);
  for (int h = 0; h < w.m_heads; ++h)
    for (int i = 0; i < seq; ++i) {
      std::vector<double> sc(static_cast<std::size_t>(seq), 0.0);
      double mx = -1e300;
      for (int j = 0; j < seq; ++j) {
        double dot = 0.0;
        for (int d = 0; d < w.m_dh; ++d) dot += mq[std::size_t(i) * inner + h * w.m_dh + d] * mk[std::size_t(j) * inner + h * w.m_dh + d];
        sc[std::size_t(j)] = dot * 10.0;
        mx = std::max(mx, sc[std::size_t(j)]);
      }
      double sum = 0.0;
      for (double& s : sc) { s = std::exp(s - mx); sum += s; }
      for (int d = 0; d < w.m_dh; ++d) {
        double acc = 0.0;
        for (int j = 0; j < seq; ++j) acc += (sc[std::size_t(j)] / sum) * mv[std::size_t(j) * inner + h * w.m_dh + d];
        mctx[std::size_t(i) * inner + h * w.m_dh + d] = acc;
      }
    }
  auto mo = lin(mctx, seq, w.md, inner, w.mo_w, nullptr);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] += mo[i];

  auto fn = ln(x, seq, w.md, w.mfln_w, nullptr, 1e-5);
  auto ff1 = lin(fn, seq, 2 * w.m_ff, w.md, w.mw1_w, nullptr);
  std::vector<double> ffa(std::size_t(seq) * w.m_ff);
  for (int i = 0; i < seq; ++i)
    for (int c = 0; c < w.m_ff; ++c)
      ffa[std::size_t(i) * w.m_ff + c] =
          ff1[std::size_t(i) * 2 * w.m_ff + c] * gelu(ff1[std::size_t(i) * 2 * w.m_ff + w.m_ff + c]);
  auto ff2 = lin(ffa, seq, w.md, w.m_ff, w.mw2_w, nullptr);
  for (std::size_t i = 0; i < x.size(); ++i) x[i] += ff2[i];

  x = ln(x, seq, w.md, w.mnorm_w, nullptr, 1e-5);
  std::vector<double> pooled(std::size_t(w.md), 0.0);
  for (int i = 0; i < seq; ++i)
    for (int c = 0; c < w.md; ++c) pooled[std::size_t(c)] += x[std::size_t(i) * w.md + c] / double(seq);
  auto lat = lin(pooled, 1, w.dim_latent, w.md, w.to_lat_w, nullptr);
  double sq = 0.0;
  for (double z : lat) sq += z * z;
  const double inv = 1.0 / std::sqrt(sq);
  for (double& z : lat) z *= inv;
  return lat;
}

void check_parse_natural_language(const fs::path& tmp) {
  const fs::path out = tmp / "song.wav";
  dr2::Limits lim;
  lim.text_encoder_ready = true;
  lim.lyric_g2p_ready = true;

  for (const char* key : {"style", "caption", "description", "style_text", "style_prompt", "prompt"}) {
    json body = {{key, "upbeat indie pop, acoustic guitar"},
                 {"lyrics", "[verse]\nhello world"},
                 {"duration_s", 30.0},
                 {"steps", 20},
                 {"seed", 42},
                 {"output_path", out.string()}};
    const dr2::Request r = dr2::parse_request(body, lim);
    require(r.source == dr2::CondSource::text, std::string(key) + ": source=text");
    require(r.style_text == "upbeat indie pop, acoustic guitar", std::string(key) + ": style_text");
    require(r.lyrics == "[verse]\nhello world" && !r.instrumental, std::string(key) + ": lyrics + !instrumental");
    require(r.max_frames == 150 && r.steps == 20 && r.seed == 42, std::string(key) + ": params");
  }

  // Instrumental with omitted lyrics or empty lyrics.
  for (const json& body : {json{{"style", "ambient synth"}, {"instrumental", true}, {"output_path", out.string()}},
                           json{{"caption", "ambient synth"},
                                {"lyrics", "   \n "},
                                {"instrumental", true},
                                {"output_path", out.string()}},
                           json{{"description", "ambient synth"}, {"output_path", out.string()}}}) {
    const dr2::Request r = dr2::parse_request(body, lim);
    require(r.source == dr2::CondSource::text && r.style_text == "ambient synth", "instrumental/optional lyrics");
  }

  // Instrumental with non-empty lyrics must be rejected (never silently dropped).
  expect_err(
      [&] {
        dr2::parse_request({{"style", "pop"}, {"lyrics", "[verse]\nhello"}, {"instrumental", true}, {"output_path", out.string()}},
                           lim);
      },
      "must be empty or omitted", "instrumental + lyrics");

  // Conflicting style aliases rejected.
  expect_err(
      [&] { dr2::parse_request({{"style", "pop"}, {"caption", "rock"}, {"output_path", out.string()}}, lim); },
      "send only one style description field", "style + caption conflict");

  // Non-string style gives helpful error pointing to style_emb.
  expect_err(
      [&] { dr2::parse_request({{"style", json::array({0.1, 0.2})}, {"output_path", out.string()}}, lim); },
      "use 'style_emb'", "non-string style");

  // Empty style rejected.
  expect_err([&] { dr2::parse_request({{"style", "   "}, {"output_path", out.string()}}, lim); }, "non-empty",
             "whitespace style");

  // Mixing natural-language fields with cond_path or token_ids/style_emb rejected.
  expect_err(
      [&] {
        dr2::parse_request(
            {{"style", "pop"}, {"cond_path", (tmp / "c.safetensors").string()}, {"output_path", out.string()}}, lim);
      },
      "cannot be combined", "style + cond_path");
  expect_err(
      [&] {
        dr2::parse_request({{"instrumental", true},
                            {"cond_path", (tmp / "c.safetensors").string()},
                            {"output_path", out.string()}},
                           lim);
      },
      "cannot be combined", "instrumental + cond_path");
  expect_err(
      [&] { dr2::parse_request({{"style_audio", "/tmp/ref.wav"}, {"output_path", out.string()}}, lim); },
      "audio style reference", "style_audio rejected");

  // Backwards-compatible cond_path works even when text_encoder is NOT installed.
  dr2::Limits no_te;
  const dr2::Request rc = dr2::parse_request(
      {{"cond_path", (tmp / "ref.safetensors").string()}, {"duration_s", 10.0}, {"output_path", out.string()}}, no_te);
  require(rc.source == dr2::CondSource::cond_path && !rc.cond_path.empty() && rc.max_frames == 50,
          "backwards-compat cond_path");
}

void check_fail_closed_missing_encoder(const fs::path& tmp) {
  const fs::path out = tmp / "song.wav";
  // 1. Default Limits has text_encoder_ready=false -> fails closed naming HF repos & converter script.
  dr2::Limits def;
  const std::string err = error_of([&] {
    dr2::parse_request({{"style", "warm lo-fi jazz"}, {"instrumental", true}, {"output_path", out.string()}}, def);
  });
  require(err.find("OpenMuQ/MuQ-MuLan-large") != std::string::npos, "missing encoder mentions OpenMuQ/MuQ-MuLan-large");
  require(err.find("ASLP-lab/DiffRhythm2") != std::string::npos, "missing encoder mentions ASLP-lab/DiffRhythm2");
  require(err.find("convert_diffrhythm2_text_encoder.py") != std::string::npos,
          "missing encoder mentions converter command");

  // 2. probe_text_encoder on missing directory.
  const model::TextFrontendStatus s_missing = model::probe_text_encoder(tmp / "nonexistent_te", 512);
  require(!s_missing.ready && !s_missing.lyric_g2p_ready, "nonexistent dir not ready");
  require(s_missing.error.find("OpenMuQ/MuQ-MuLan-large") != std::string::npos, "probe error names MuQ-MuLan");
  require(s_missing.error.find("convert_diffrhythm2_text_encoder.py") != std::string::npos,
          "probe error names converter");

  // 3. probe_text_encoder on wrong dim_latent (256 != 512) fails closed.
  const fs::path bad_dim = tmp / "bad_dim_te";
  make_tiny_text_encoder(bad_dim, false, false);
  const model::TextFrontendStatus s_bad_dim = model::probe_text_encoder(bad_dim, 256);
  require(!s_bad_dim.ready && s_bad_dim.error.find("does not match DiT cond_dim 256") != std::string::npos,
          "dim_latent mismatch rejected");

  // 4. probe_text_encoder on truncated safetensors fails closed.
  const fs::path bad_st = tmp / "bad_st_te";
  make_tiny_text_encoder(bad_st, false, false);
  std::ofstream(bad_st / "weights.safetensors", std::ios::binary) << "bad";
  const model::TextFrontendStatus s_bad_st = model::probe_text_encoder(bad_st, 512);
  require(!s_bad_st.ready, "corrupt weights.safetensors fails closed");

  // 5. TextEncoder::load() throws actionable error when missing.
  model::TextEncoder te;
  expect_err([&] { te.load(tmp / "nonexistent_te", 512); }, "OpenMuQ/MuQ-MuLan-large", "load missing dir");

  // 6. Sung lyrics without lyric_g2p fail closed, while instrumental & structure-tag-only pass!
  dr2::Limits style_only;
  style_only.text_encoder_ready = true;
  style_only.lyric_g2p_ready = false;
  style_only.lyric_g2p_error = model::missing_lyric_g2p_error(tmp / "te", "missing lyric tables");
  dr2::parse_request({{"caption", "piano solo"}, {"instrumental", true}, {"output_path", out.string()}}, style_only);
  dr2::parse_request({{"caption", "piano solo"}, {"lyrics", "[intro]\n[inst]\n[outro]"}, {"output_path", out.string()}},
                     style_only);
  expect_err(
      [&] {
        dr2::parse_request({{"caption", "pop song"}, {"lyrics", "[verse]\nhello world"}, {"output_path", out.string()}},
                           style_only);
      },
      "ASLP-lab/DiffRhythm2", "sung lyrics without lyric_g2p fails closed");
}

void check_conditioning_validation() {
  dr2::Limits lim;
  std::vector<std::int32_t> ok_ids = {500, 511, 506, 511};
  std::vector<float> ok_style(512, 0.0f);
  ok_style[0] = 1.0f;
  dr2::check_conditioning(ok_ids, ok_style, lim, true);

  std::vector<float> short_style(511, 1.0f);
  expect_err([&] { dr2::check_conditioning(ok_ids, short_style, lim, true); }, "expected 512", "short style");
  std::vector<float> zero_style(512, 0.0f);
  expect_err([&] { dr2::check_conditioning(ok_ids, zero_style, lim, true); }, "zero-norm", "zero-norm style");
  std::vector<float> nan_style(512, 0.0f);
  nan_style[7] = std::numeric_limits<float>::quiet_NaN();
  expect_err([&] { dr2::check_conditioning(ok_ids, nan_style, lim, true); }, "non-finite", "NaN style");
  std::vector<std::int32_t> bad_id = {500, 1001};
  expect_err([&] { dr2::check_conditioning(bad_id, ok_style, lim, true); }, "outside [0, 1000]", "token id > 1000");
}

void check_native_text_encoder_and_lyrics_e2e(const fs::path& tmp) {
  const fs::path dir_f32 = tmp / "te_f32";
  const TinyWeights w = make_tiny_text_encoder(dir_f32, false, true);
  const model::TextFrontendStatus st = model::probe_text_encoder(dir_f32, 512);
  require(st.ready && st.lyric_g2p_ready,
          "probe tiny F32 text_encoder + lyric_g2p (err=" + st.error + "; g2p=" + st.lyric_g2p_error + ")");

  model::TextEncoder te;
  te.load(dir_f32, 512);
  require(te.loaded() && te.lyric_g2p_loaded() && te.weights_bytes() > 0, "TextEncoder loaded");

  // 1. Unigram SentencePiece tokenization (EN + ZH + Unicode whitespace + normalizer rules).
  const std::vector<std::int32_t> tok_en = te.tokenize_style("indie pop");
  require(tok_en == std::vector<std::int32_t>({0, 4, 5, 2}), "EN SentencePiece tokenization");
  const std::vector<std::int32_t> tok_zh = te.tokenize_style("indie \xE6\xB8\xA9\xE6\x9A\x96");
  // "▁indie" (4), "▁" (7), "温暖" (10, preferred over 温+暖 because -0.5 > -1.1 + -1.1)
  require(tok_zh == std::vector<std::int32_t>({0, 4, 7, 10, 2}), "ZH+EN Viterbi Unigram tokenization");

  // Unicode whitespace parity: NBSP (\u00a0), EN QUAD (\u2000), EM SPACE (\u2003), IDEOGRAPHIC SPACE (\u3000).
  const std::vector<std::int32_t> tok_warm_space = te.tokenize_style("warm piano");
  require(tok_warm_space == std::vector<std::int32_t>({0, 12, 13, 2}), "warm piano baseline");
  require(te.tokenize_style("warm\xC2\xA0piano") == tok_warm_space, "warm\\u00a0piano matches warm piano");
  require(te.tokenize_style("warm\xE2\x80\x80piano") == tok_warm_space, "warm\\u2000piano matches warm piano");
  require(te.tokenize_style("warm\xE2\x80\x83\xE3\x80\x80piano") == tok_warm_space,
          "warm\\u2003\\u3000piano matches warm piano");
  require(te.tokenize_style("\xC2\xA0warm\xC2\xA0piano\xE3\x80\x80") == tok_warm_space,
          "leading/trailing Unicode spaces trimmed");
  const std::vector<std::int32_t> tok_mixed = te.tokenize_style("warm \xE6\xB8\xA9\xE6\x9A\x96\xE6\x98\x8E\xE4\xBA\xAE piano");
  require(tok_mixed == std::vector<std::int32_t>({0, 12, 7, 10, 14, 13, 2}), "EN+ZH mixed prompt tokenization");
  require(te.tokenize_style("warm\xC2\xA0\xE6\xB8\xA9\xE6\x9A\x96\xE6\x98\x8E\xE4\xBA\xAE\xE3\x80\x80piano") == tok_mixed,
          "EN+ZH mixed prompt with NBSP & ideographic space");
  // Exported normalizer Replace ("``" -> "\"") must take effect before Metaspace/Viterbi.
  require(te.tokenize_style("`` warm") == std::vector<std::int32_t>({0, 15, 12, 2}),
          "exported normalizer Replace rule applied");

  // 2. Real forward pass vs independent FP64 oracle.
  const std::vector<float> emb_en = te.encode_style("indie pop");
  const std::vector<float> emb_en_2 = te.encode_style("indie pop");
  require(emb_en == emb_en_2, "encode_style is deterministic");
  require(emb_en.size() == 512, "style dim == 512");
  double norm_sq = 0.0;
  for (float v : emb_en) {
    require(std::isfinite(v), "finite style value");
    norm_sq += double(v) * double(v);
  }
  require(std::abs(std::sqrt(norm_sq) - 1.0) < 1e-5, "unit L2 norm");

  const std::vector<double> ref_en = fp64_oracle(w, tok_en);
  double max_err = 0.0;
  for (std::size_t i = 0; i < 512; ++i) max_err = std::max(max_err, std::abs(double(emb_en[i]) - ref_en[i]));
  require(max_err < 1e-5, "F32 forward matches FP64 oracle (max_err=" + std::to_string(max_err) + ")");

  const std::vector<float> emb_zh = te.encode_style("indie \xE6\xB8\xA9\xE6\x9A\x96");
  double cos_sim = 0.0;
  for (std::size_t i = 0; i < 512; ++i) cos_sim += double(emb_en[i]) * double(emb_zh[i]);
  require(cos_sim < 0.999, "distinct prompts yield distinct embeddings");

  // 3. F16 checkpoint loads and agrees closely with F32.
  const fs::path dir_f16 = tmp / "te_f16";
  make_tiny_text_encoder(dir_f16, true, false);
  model::TextEncoder te16;
  te16.load(dir_f16, 512);
  require(te16.loaded() && !te16.lyric_g2p_loaded(), "F16 text_encoder without lyric tables");
  const std::vector<float> emb_f16 = te16.encode_style("indie pop");
  double cos16 = 0.0;
  for (std::size_t i = 0; i < 512; ++i) cos16 += double(emb_en[i]) * double(emb_f16[i]);
  require(cos16 > 0.999, "F16 checkpoint cosine similarity > 0.999 vs F32 (got " + std::to_string(cos16) + ")");

  // 4. Lyric encoding: upstream '_' word separator (shifted token ID 5) preserved on multiword EN and mixed EN+ZH lines.
  require(te.encode_lyrics("", true) == std::vector<std::int32_t>({500, 511, 506, 511}), "instrumental ids");
  require(te.encode_lyrics("[intro]\n[inst]\n[outro]", false) ==
              std::vector<std::int32_t>({500, 511, 502, 511, 506, 511, 505, 511}),
          "structure-tag lyrics prepend [start][stop]");
  require(te.encode_lyrics("hello", false) == std::vector<std::int32_t>({500, 511, 11, 12, 13, 14, 511}),
          "single word emits no stray separator");
  require(te.encode_lyrics("[verse]\nhello world", false) ==
              std::vector<std::int32_t>({500, 511, 503, 511, 11, 12, 13, 14, 5, 15, 16, 13, 17, 511}),
          "multiword EN emits word separator id 5");
  require(te.encode_lyrics("[verse]\nhello\xC2\xA0world", false) ==
              std::vector<std::int32_t>({500, 511, 503, 511, 11, 12, 13, 14, 5, 15, 16, 13, 17, 511}),
          "multiword EN with NBSP emits word separator id 5");
  require(te.encode_lyrics("[verse]\nHello, world!\n[chorus]\n\xE6\xB8\xA9\xE6\x9A\x96", false) ==
              std::vector<std::int32_t>(
                  {500, 511, 503, 511, 11, 12, 13, 14, 5, 15, 16, 13, 17, 511, 504, 511, 21, 22, 23, 24, 511}),
          "EN+ZH sung lyrics preserve '_' separator id 5 between words and omit inside contiguous ZH");
  require(te.encode_lyrics("[verse]\nhello \xE6\xB8\xA9\xE6\x9A\x96 world", false) ==
              std::vector<std::int32_t>(
                  {500, 511, 503, 511, 11, 12, 13, 14, 5, 21, 22, 23, 24, 5, 15, 16, 13, 17, 511}),
          "mixed EN+ZH line emits '_' separator id 5 at both word boundaries");
  require(te.encode_lyrics("[verse]\nhello\xE6\xB8\xA9\xE6\x9A\x96", false) ==
              std::vector<std::int32_t>({500, 511, 503, 511, 11, 12, 13, 14, 5, 21, 22, 23, 24, 511}),
          "EN->ZH script boundary emits '_' separator id 5");
  expect_err([&] { te16.encode_lyrics("[verse]\nhello", false); }, "ASLP-lab/DiffRhythm2",
             "sung lyrics fail closed when lyric tables absent");
  expect_err([&] { te.encode_lyrics("[unknown_tag]", false); }, "unrecognized lyric structure tag",
             "unknown structure tag fails closed");

  // 5. Full dr2::Service integration using a real dr2::TextFrontend-backed CPU backend.
  class CpuTextBackend final : public dr2::Backend {
   public:
    explicit CpuTextBackend(fs::path dir) { frontend_.probe(std::move(dir), 512); }
    dr2::Limits limits() const {
      dr2::Limits lim;
      frontend_.apply_to(lim);
      return lim;
    }
    void load() override { frontend_.try_load_isolated(512); }
    void release() override { frontend_.release(); }
    dr2::Clip render(const dr2::Request& r) override {
      const dr2::Limits lim = limits();
      std::vector<std::int32_t> ids = r.token_ids;
      std::vector<float> style = r.style;
      if (r.source == dr2::CondSource::cond_path) {
        dr2::read_cond(r.cond_path, lim, ids, style);
      } else if (r.source == dr2::CondSource::text) {
        frontend_.encode(r, lim, ids, style);
      }
      dr2::check_conditioning(ids, style, lim, r.source == dr2::CondSource::text);
      last_ids = ids;
      last_style = style;
      dr2::Clip c;
      c.interleaved.assign(4800, 0.1f);
      return c;
    }
    std::vector<std::int32_t> last_ids;
    std::vector<float> last_style;

   private:
    dr2::TextFrontend frontend_;
  };

  CpuTextBackend be(dir_f32);
  dr2::Service svc(be);
  const dr2::Request req = dr2::parse_request(
      {{"caption", "indie pop"}, {"lyrics", "[verse]\nhello world"}, {"duration_s", 12.0}, {"response_format", "base64"}},
      be.limits());
  svc.render(req);
  require(be.last_style == emb_en, "Service wired real TextEncoder style embedding");
  require(be.last_ids == std::vector<std::int32_t>({500, 511, 503, 511, 11, 12, 13, 14, 5, 15, 16, 13, 17, 511}),
          "Service wired real lyric token ids with word separator 5");

  // 6. Blocker 2 negative test: valid safetensors header + NaN/Inf tensor values must report text_encoder_ready=false,
  //    return HTTP 400 (std::invalid_argument, never HTTP 500) on natural-language /generate, and keep cond_path working.
  auto http_status = [](auto&& fn, std::string& err_out) -> int {
    try {
      fn();
      return 200;
    } catch (const nlohmann::json::exception& e) {
      err_out = e.what();
      return 400;
    } catch (const std::invalid_argument& e) {
      err_out = e.what();
      return 400;
    } catch (const std::exception& e) {
      err_out = e.what();
      return 500;
    }
  };

  const fs::path cond_file = tmp / "valid_cond.safetensors";
  {
    const std::vector<std::int32_t> tids = {500, 511, 506, 511};
    std::vector<std::uint8_t> tid_bytes(tids.size() * sizeof(std::int32_t));
    std::memcpy(tid_bytes.data(), tids.data(), tid_bytes.size());
    std::vector<float> st_vec(512, 0.0f);
    st_vec[0] = 1.0f;
    write_safetensors(cond_file,
                      {{"text_ids", "I32", {4}, tid_bytes}, {"style", "F32", {512}, pack_floats(st_vec, false)}});
  }

  for (const bool test_word_inf : {false, true}) {
    const fs::path corrupt_dir = tmp / (test_word_inf ? "corrupt_word_inf" : "corrupt_pos_nan");
    make_tiny_text_encoder(corrupt_dir, test_word_inf, true, !test_word_inf, test_word_inf);

    // Startup probe rejects corrupt tensor data before advertising readiness.
    const model::TextFrontendStatus bad_st = model::probe_text_encoder(corrupt_dir, 512);
    require(!bad_st.ready && bad_st.error.find("non-finite") != std::string::npos,
            "corrupt tensor fails probe with non-finite detail");
    require(bad_st.error.find("convert_diffrhythm2_text_encoder.py") != std::string::npos,
            "corrupt tensor error includes actionable conversion command");

    CpuTextBackend corrupt_be(corrupt_dir);
    dr2::Service corrupt_svc(corrupt_be);
    // Preload must succeed cleanly (DiT/vocoder isolated from corrupt text_encoder).
    corrupt_svc.load();
    const json health_fe = dr2::frontend_json(corrupt_be.limits());
    require(!health_fe["text_encoder_ready"].get<bool>() && !health_fe["style"].get<bool>() &&
                health_fe["cond_path"].get<bool>(),
            "/health reports text_encoder_ready=false while cond_path=true");

    // Natural-language /generate returns HTTP 400 (std::invalid_argument), never 500.
    std::string nl_err;
    const int nl_code = http_status(
        [&] {
          const dr2::Request r = dr2::parse_request(
              {{"style", "warm piano"}, {"instrumental", true}, {"response_format", "base64"}}, corrupt_be.limits());
          corrupt_svc.render(r);
        },
        nl_err);
    require(nl_code == 400 && nl_err.find("convert_diffrhythm2_text_encoder.py") != std::string::npos,
            "natural-language /generate on corrupt weights returns HTTP 400 with conversion error (got " +
                std::to_string(nl_code) + ": " + nl_err + ")");

    // Precomputed cond_path /generate still succeeds (HTTP 200).
    std::string cond_err;
    const int cond_code = http_status(
        [&] {
          const dr2::Request r = dr2::parse_request(
              {{"cond_path", cond_file.string()}, {"duration_s", 10.0}, {"response_format", "base64"}},
              corrupt_be.limits());
          corrupt_svc.render(r);
        },
        cond_err);
    require(cond_code == 200, "cond_path /generate succeeds despite corrupt text_encoder (" + cond_err + ")");
  }

  // Late corruption after startup probe (lazy load path): must isolate load failure, flip /health to false, return 400.
  const fs::path late_dir = tmp / "late_corrupt_te";
  make_tiny_text_encoder(late_dir, false, true, false, false);
  CpuTextBackend late_be(late_dir);
  dr2::Service late_svc(late_be);
  require(dr2::frontend_json(late_be.limits())["text_encoder_ready"].get<bool>(), "late_dir initially probes ready");
  // Parse a natural-language request BEFORE corrupting weights on disk to hit the lazy-load render() isolation path.
  const dr2::Request late_nl_req = dr2::parse_request(
      {{"style", "warm piano"}, {"instrumental", true}, {"response_format", "base64"}}, late_be.limits());
  make_tiny_text_encoder(late_dir, false, true, true, false);  // inject NaN in position_embeddings before lazy load
  std::string late_err;
  const int late_code = http_status([&] { late_svc.render(late_nl_req); }, late_err);
  require(late_code == 400 && late_err.find("non-finite") != std::string::npos &&
              late_err.find("convert_diffrhythm2_text_encoder.py") != std::string::npos,
          "lazy-load corrupt text_encoder returns HTTP 400 (got " + std::to_string(late_code) + ": " + late_err + ")");
  require(!dr2::frontend_json(late_be.limits())["text_encoder_ready"].get<bool>(),
          "/health flips text_encoder_ready to false after isolated lazy-load failure");
  const dr2::Request late_cond_req = dr2::parse_request(
      {{"cond_path", cond_file.string()}, {"duration_s", 10.0}, {"response_format", "base64"}}, late_be.limits());
  late_svc.render(late_cond_req);
}

}  // namespace

int main() {
  try {
    const fs::path tmp = fs::temp_directory_path() / "tela_diffrhythm2_text_frontend_test";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    check_parse_natural_language(tmp);
    check_fail_closed_missing_encoder(tmp);
    check_conditioning_validation();
    check_native_text_encoder_and_lyrics_e2e(tmp);
    fs::remove_all(tmp);
    std::printf("diffrhythm2_text_frontend ok\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "diffrhythm2_text_frontend FAILED: %s\n", e.what());
    return 1;
  }
}
