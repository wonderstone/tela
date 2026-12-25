#include "models/drama3/gguf_q4km.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

template <typename Store, typename = void>
struct has_desc_read_fp32 : std::false_type {};
template <typename Store>
struct has_desc_read_fp32<
    Store, std::void_t<decltype(std::declval<const Store&>().read_tensor_fp32(
               std::declval<const h3::drama3::TensorDesc&>(), std::declval<float*>(),
               std::declval<std::size_t>()))>> : std::true_type {};

template <typename Store, typename = void>
struct has_desc_read_fp16 : std::false_type {};
template <typename Store>
struct has_desc_read_fp16<
    Store, std::void_t<decltype(std::declval<const Store&>().read_tensor_fp16(
               std::declval<const h3::drama3::TensorDesc&>(), std::declval<std::uint16_t*>(),
               std::declval<std::size_t>()))>> : std::true_type {};

static_assert(!has_desc_read_fp32<h3::drama3::Drama3WeightStore>::value,
              "raw TensorDesc read_tensor_fp32 overload must be disabled");
static_assert(!has_desc_read_fp16<h3::drama3::Drama3WeightStore>::value,
              "raw TensorDesc read_tensor_fp16 overload must be disabled");

using namespace h3::drama3;

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("TEST FAILED: " + msg);
}

template <class Fn>
void require_throws(Fn&& fn, const std::string& label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::exception&) {
    threw = true;
  }
  require(threw, "expected exception for: " + label);
}

void push_u8(std::vector<std::byte>& buf, std::uint8_t v) { buf.push_back(static_cast<std::byte>(v)); }

template <class T>
void push_pod(std::vector<std::byte>& buf, T v) {
  const auto* p = reinterpret_cast<const std::byte*>(&v);
  buf.insert(buf.end(), p, p + sizeof(T));
}

void push_str(std::vector<std::byte>& buf, std::string_view s) {
  push_pod<std::uint64_t>(buf, static_cast<std::uint64_t>(s.size()));
  const auto* p = reinterpret_cast<const std::byte*>(s.data());
  buf.insert(buf.end(), p, p + s.size());
}

void align_buf(std::vector<std::byte>& buf, std::size_t align) {
  while (buf.size() % align != 0u) buf.push_back(std::byte{0});
}

std::uint16_t f32_to_bf16_bits(float f) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &f, 4);
  return static_cast<std::uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

struct SynthTensor {
  std::string name;
  std::vector<std::uint64_t> ggml_dims;
  std::uint32_t raw_type = 0;
  std::vector<std::byte> payload;
};

struct SynthKv {
  std::string key;
  std::uint32_t vtype = 0;
  std::vector<std::byte> value_bytes;
};

SynthKv make_kv_string(std::string key, std::string_view val) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::string), {}};
  push_str(kv.value_bytes, val);
  return kv;
}

SynthKv make_kv_u32(std::string key, std::uint32_t val) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::uint32), {}};
  push_pod<std::uint32_t>(kv.value_bytes, val);
  return kv;
}

SynthKv make_kv_i32(std::string key, std::int32_t val) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::int32), {}};
  push_pod<std::int32_t>(kv.value_bytes, val);
  return kv;
}

SynthKv make_kv_f32(std::string key, float val) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::float32), {}};
  push_pod<float>(kv.value_bytes, val);
  return kv;
}

SynthKv make_kv_bool(std::string key, std::uint8_t val) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::boolean), {}};
  push_u8(kv.value_bytes, val);
  return kv;
}

SynthKv make_kv_str_array(std::string key, const std::vector<std::string>& items) {
  SynthKv kv{std::move(key), static_cast<std::uint32_t>(MetadataType::array), {}};
  push_pod<std::uint32_t>(kv.value_bytes, static_cast<std::uint32_t>(MetadataType::string));
  push_pod<std::uint64_t>(kv.value_bytes, static_cast<std::uint64_t>(items.size()));
  for (const auto& s : items) push_str(kv.value_bytes, s);
  return kv;
}

std::vector<std::byte> build_gguf_v3(const std::vector<SynthKv>& kvs, const std::vector<SynthTensor>& tensors,
                                     std::size_t alignment = 32u, std::uint32_t magic = k_gguf_magic,
                                     std::uint32_t version = k_gguf_version_v3) {
  std::vector<std::byte> buf;
  push_pod<std::uint32_t>(buf, magic);
  push_pod<std::uint32_t>(buf, version);
  push_pod<std::uint64_t>(buf, static_cast<std::uint64_t>(tensors.size()));
  push_pod<std::uint64_t>(buf, static_cast<std::uint64_t>(kvs.size()));

  for (const auto& kv : kvs) {
    push_str(buf, kv.key);
    push_pod<std::uint32_t>(buf, kv.vtype);
    buf.insert(buf.end(), kv.value_bytes.begin(), kv.value_bytes.end());
  }

  std::uint64_t offset = 0;
  for (const auto& t : tensors) {
    push_str(buf, t.name);
    push_pod<std::uint32_t>(buf, static_cast<std::uint32_t>(t.ggml_dims.size()));
    for (std::uint64_t d : t.ggml_dims) push_pod<std::uint64_t>(buf, d);
    push_pod<std::uint32_t>(buf, t.raw_type);
    push_pod<std::uint64_t>(buf, offset);
    const std::uint64_t sz = static_cast<std::uint64_t>(t.payload.size());
    offset += ((sz + alignment - 1u) / alignment) * alignment;
  }

  align_buf(buf, alignment);
  for (const auto& t : tensors) {
    buf.insert(buf.end(), t.payload.begin(), t.payload.end());
    align_buf(buf, alignment);
  }
  return buf;
}

BlockQ4K make_known_q4_k_block(float d, float dmin, const std::uint8_t scales[8], const std::uint8_t mins[8],
                               int pattern_seed, std::vector<float>& expected_out) {
  BlockQ4K blk{};
  blk.d = fp32_to_fp16(d);
  blk.dmin = fp32_to_fp16(dmin);
  pack_scales_mins_k4(scales, mins, blk.scales);

  const float d_eff = fp16_to_fp32(blk.d);
  const float dmin_eff = fp16_to_fp32(blk.dmin);
  expected_out.assign(k_qk_k, 0.0f);

  for (int g = 0; g < 4; ++g) {
    const float d1 = d_eff * static_cast<float>(scales[2 * g + 0]);
    const float dm1 = dmin_eff * static_cast<float>(mins[2 * g + 0]);
    const float d2 = d_eff * static_cast<float>(scales[2 * g + 1]);
    const float dm2 = dmin_eff * static_cast<float>(mins[2 * g + 1]);
    for (int l = 0; l < 32; ++l) {
      const std::uint8_t q_lo = static_cast<std::uint8_t>((pattern_seed * 7 + g * 5 + l * 3) & 0x0Fu);
      const std::uint8_t q_hi = static_cast<std::uint8_t>((pattern_seed * 11 + g * 9 + l * 5 + 1) & 0x0Fu);
      blk.qs[g * 32 + l] = static_cast<std::uint8_t>(q_lo | (q_hi << 4));
      expected_out[g * 64 + l] = d1 * static_cast<float>(q_lo) - dm1;
      expected_out[g * 64 + 32 + l] = d2 * static_cast<float>(q_hi) - dm2;
    }
  }
  return blk;
}

void test_fp16_bf16_conversions() {
  const float samples[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, 0.125f, 65504.0f, -65504.0f, 6.103515625e-5f,
                           5.9604644775e-8f};
  for (float s : samples) {
    const std::uint16_t h = fp32_to_fp16(s);
    const float rt = fp16_to_fp32(h);
    require(std::fabs(rt - s) <= 1e-7f, "fp16 exact round-trip mismatch");
    require(std::signbit(rt) == std::signbit(s), "fp16 signbit mismatch");
  }
  require(std::isinf(fp16_to_fp32(fp32_to_fp16(1e10f))), "fp16 overflow should be +inf");
  require(std::isnan(fp16_to_fp32(fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()))), "fp16 NaN mismatch");
  require(std::fabs(bf16_to_fp32(f32_to_bf16_bits(-3.5f)) - (-3.5f)) < 1e-6f, "bf16 conversion mismatch");
}

void test_q4_k_scale_min_packing_and_dequant() {
  // Exercise full 6-bit range [0..63] across all 8 sub-blocks, including high-2-bit split for j = 4..7.
  for (int base = 0; base < 64; base += 7) {
    std::uint8_t sc_in[8];
    std::uint8_t mn_in[8];
    for (int j = 0; j < 8; ++j) {
      sc_in[j] = static_cast<std::uint8_t>((base + j * 9) & 63u);
      mn_in[j] = static_cast<std::uint8_t>((63 - base + j * 11) & 63u);
    }
    std::uint8_t packed[k_q4_k_scales_bytes]{};
    pack_scales_mins_k4(sc_in, mn_in, packed);
    for (int j = 0; j < 8; ++j) {
      std::uint8_t sc_out = 0, mn_out = 0;
      unpack_scale_min_k4(j, packed, sc_out, mn_out);
      require(sc_out == sc_in[j], "Q4_K scale unpack mismatch at j=" + std::to_string(j));
      require(mn_out == mn_in[j], "Q4_K min unpack mismatch at j=" + std::to_string(j));
    }
  }

  const std::uint8_t scales[8] = {1, 17, 33, 63, 21, 45, 52, 61};
  const std::uint8_t mins[8] = {0, 12, 29, 58, 19, 37, 48, 63};
  std::vector<float> expected;
  const BlockQ4K blk = make_known_q4_k_block(0.125f, 0.0625f, scales, mins, 3, expected);

  std::vector<float> got_f32(k_qk_k);
  dequant_q4_k_to_fp32(&blk, 1, got_f32.data());
  for (int i = 0; i < k_qk_k; ++i) {
    require(std::fabs(got_f32[i] - expected[i]) < 1e-6f, "Q4_K fp32 mismatch at index " + std::to_string(i));
  }

  std::vector<std::uint16_t> got_f16(k_qk_k);
  dequant_q4_k_to_fp16(&blk, 1, got_f16.data());
  for (int i = 0; i < k_qk_k; ++i) {
    const std::uint16_t want_bits = fp32_to_fp16(expected[i]);
    require(got_f16[i] == want_bits, "Q4_K fp16 mismatch at index " + std::to_string(i));
  }
}

void test_q6_k_and_matvec() {
  BlockQ6K q6{};
  std::memset(q6.ql, 0x35, sizeof(q6.ql));  // low4=5, hi4=3
  std::memset(q6.qh, 0xE4, sizeof(q6.qh));  // bits: 00, 01, 10, 11 -> q1=+0, q2=+16, q3=+32, q4=+48
  for (int i = 0; i < k_q6_k_scales_count; ++i) q6.scales[i] = static_cast<std::int8_t>(i - 7);
  q6.d = fp32_to_fp16(0.25f);

  std::vector<float> out6(k_qk_k);
  dequant_q6_k_to_fp32(&q6, 1, out6.data());
  // At n=0, l=0 (is=0): q1=(5|0)-32=-27, sc[0]=-7; q2=(5|16)-32=-11, sc[2]=-5; q3=(3|32)-32=3, sc[4]=-3; q4=(3|48)-32=19, sc[6]=-1
  require(std::fabs(out6[0] - (0.25f * (-7.f) * (-27.f))) < 1e-5f, "Q6_K q1 mismatch");
  require(std::fabs(out6[32] - (0.25f * (-5.f) * (-11.f))) < 1e-5f, "Q6_K q2 mismatch");
  require(std::fabs(out6[64] - (0.25f * (-3.f) * (3.f))) < 1e-5f, "Q6_K q3 mismatch");
  require(std::fabs(out6[96] - (0.25f * (-1.f) * (19.f))) < 1e-5f, "Q6_K q4 mismatch");

  // Q4_K matvec [4, 512] * x[512] vs FP64 oracle.
  constexpr int k_rows = 4;
  constexpr int k_cols = 512;
  std::vector<BlockQ4K> w_blocks(static_cast<std::size_t>(k_rows) * (k_cols / k_qk_k));
  std::vector<float> w_dense(static_cast<std::size_t>(k_rows) * k_cols);
  for (int r = 0; r < k_rows; ++r) {
    for (int b = 0; b < k_cols / k_qk_k; ++b) {
      std::uint8_t sc[8], mn[8];
      for (int j = 0; j < 8; ++j) {
        sc[j] = static_cast<std::uint8_t>((r * 5 + b * 13 + j * 7 + 3) & 63u);
        mn[j] = static_cast<std::uint8_t>((r * 3 + b * 11 + j * 5 + 1) & 63u);
      }
      std::vector<float> blk_ref;
      const std::size_t idx = static_cast<std::size_t>(r * 2 + b);
      w_blocks[idx] = make_known_q4_k_block(0.03125f, 0.015625f, sc, mn, r * 17 + b * 3, blk_ref);
      std::memcpy(w_dense.data() + idx * k_qk_k, blk_ref.data(), k_qk_k * sizeof(float));
    }
  }
  std::vector<float> x(k_cols);
  for (int c = 0; c < k_cols; ++c) x[c] = std::sin(static_cast<float>(c) * 0.07f);

  std::vector<float> y(k_rows, 0.0f);
  matvec_q4_k_fp32(w_blocks.data(), x.data(), y.data(), k_rows, k_cols);
  for (int r = 0; r < k_rows; ++r) {
    double ref = 0.0;
    for (int c = 0; c < k_cols; ++c) ref += static_cast<double>(w_dense[r * k_cols + c]) * static_cast<double>(x[c]);
    require(std::fabs(y[r] - static_cast<float>(ref)) < 1e-3f, "Q4_K matvec mismatch at row " + std::to_string(r));
  }
}

void test_synthetic_gguf_v3_and_weight_store() {
  constexpr std::size_t k_align = 64u;
  constexpr int k_experts = 4;
  constexpr int k_rows = 2;
  constexpr int k_cols = 512;

  std::vector<std::byte> exp_payload;
  exp_payload.reserve(static_cast<std::size_t>(k_experts * k_rows * (k_cols / k_qk_k)) * sizeof(BlockQ4K));
  std::vector<std::vector<float>> expert_expected(k_experts);

  for (int e = 0; e < k_experts; ++e) {
    expert_expected[e].reserve(static_cast<std::size_t>(k_rows * k_cols));
    for (int r = 0; r < k_rows; ++r) {
      for (int b = 0; b < k_cols / k_qk_k; ++b) {
        std::uint8_t sc[8], mn[8];
        for (int j = 0; j < 8; ++j) {
          sc[j] = static_cast<std::uint8_t>((e * 11 + r * 5 + b * 3 + j * 7 + 1) & 63u);
          mn[j] = static_cast<std::uint8_t>((e * 7 + r * 3 + b * 9 + j * 4 + 2) & 63u);
        }
        std::vector<float> blk_ref;
        const BlockQ4K blk = make_known_q4_k_block(0.0625f, 0.03125f, sc, mn, e * 31 + r * 7 + b, blk_ref);
        const auto* raw = reinterpret_cast<const std::byte*>(&blk);
        exp_payload.insert(exp_payload.end(), raw, raw + sizeof(BlockQ4K));
        expert_expected[e].insert(expert_expected[e].end(), blk_ref.begin(), blk_ref.end());
      }
    }
  }

  // Q6_K tensor [2, 256] (ggml [256, 2])
  std::vector<std::byte> q6_payload;
  for (int r = 0; r < 2; ++r) {
    BlockQ6K q6{};
    std::memset(q6.ql, r == 0 ? 0x21 : 0x42, sizeof(q6.ql));
    std::memset(q6.qh, 0x00, sizeof(q6.qh));
    std::memset(q6.scales, r == 0 ? 2 : 3, sizeof(q6.scales));
    q6.d = fp32_to_fp16(0.5f);
    const auto* raw = reinterpret_cast<const std::byte*>(&q6);
    q6_payload.insert(q6_payload.end(), raw, raw + sizeof(BlockQ6K));
  }

  // F16 norm [8]
  std::vector<std::byte> f16_payload;
  for (int i = 0; i < 8; ++i) push_pod<std::uint16_t>(f16_payload, fp32_to_fp16(1.0f + 0.25f * static_cast<float>(i)));

  // BF16 router [4, 8] (ggml [8, 4])
  std::vector<std::byte> bf16_payload;
  for (int i = 0; i < 32; ++i) push_pod<std::uint16_t>(bf16_payload, f32_to_bf16_bits(-1.0f + 0.125f * static_cast<float>(i)));

  // F32 scalar/vector [4]
  std::vector<std::byte> f32_payload;
  for (int i = 0; i < 4; ++i) push_pod<float>(f32_payload, 0.5f * static_cast<float>(i + 1));

  const std::vector<SynthKv> kvs = {
      make_kv_string("general.architecture", "fish_drama3"),
      make_kv_u32("general.alignment", static_cast<std::uint32_t>(k_align)),
      make_kv_u32("drama3.expert_count", 256u),
      make_kv_i32("drama3.codebook_count", 10),
      make_kv_f32("drama3.rms_norm_eps", 1e-5f),
      make_kv_bool("drama3.moe_norm_topk", 1u),
      make_kv_str_array("tokenizer.ggml.tokens", {"<bos>", "<eos>", "<sem0>"}),
  };

  const std::vector<SynthTensor> tensors = {
      {"blk.0.ffn_gate_exps.weight", {k_cols, k_rows, k_experts}, static_cast<std::uint32_t>(TensorType::q4_k), exp_payload},
      {"output.weight", {256u, 2u}, static_cast<std::uint32_t>(TensorType::q6_k), q6_payload},
      {"blk.0.attn_norm.weight", {8u}, static_cast<std::uint32_t>(TensorType::f16), f16_payload},
      {"blk.0.ffn_gate_inp.weight", {8u, 4u}, static_cast<std::uint32_t>(TensorType::bf16), bf16_payload},
      {"blk.0.scale", {4u}, static_cast<std::uint32_t>(TensorType::f32), f32_payload},
  };

  const std::vector<std::byte> gguf_bytes = build_gguf_v3(kvs, tensors, k_align);

  const std::filesystem::path tmp_path =
      std::filesystem::temp_directory_path() / "tela_test_drama3_gguf_q4km_synth.gguf";
  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    require(out.good(), "failed to open temp GGUF path");
    out.write(reinterpret_cast<const char*>(gguf_bytes.data()), static_cast<std::streamsize>(gguf_bytes.size()));
    require(out.good(), "failed to write temp GGUF file");
  }

  try {
    const Drama3WeightStore store = Drama3WeightStore::open(tmp_path);
    require(store.version() == 3u, "version must be 3");
    require(store.alignment_bytes() == k_align, "alignment mismatch");
    require(store.tensor_count() == 5u, "tensor_count mismatch");
    require(store.metadata_string("general.architecture") == std::optional<std::string>("fish_drama3"),
            "architecture metadata mismatch");
    require(store.metadata_u64("drama3.expert_count") == std::optional<std::uint64_t>(256u),
            "expert_count metadata mismatch");
    require(store.metadata_i64("drama3.codebook_count") == std::optional<std::int64_t>(10),
            "codebook_count metadata mismatch");
    require(store.metadata_bool("drama3.moe_norm_topk") == std::optional<bool>(true),
            "moe_norm_topk bool metadata mismatch");
    const MetadataValue* tok_arr = store.find_metadata("tokenizer.ggml.tokens");
    require(tok_arr && tok_arr->type == MetadataType::array && tok_arr->array_count == 3u,
            "string array metadata mismatch");

    require(store.find_tensor("does.not.exist") == nullptr, "missing tensor must return nullptr");
    const TensorDesc* exp_desc = store.find_tensor("blk.0.ffn_gate_exps.weight");
    require(exp_desc != nullptr, "expected expert tensor");
    require(exp_desc->shape.size() == 3u && exp_desc->shape[0] == k_experts && exp_desc->shape[1] == k_rows &&
                exp_desc->shape[2] == k_cols,
            "expert tensor row-major shape mismatch");

    // Verify full Q4_K tensor read and per-expert slices.
    const std::vector<float> all_exp = store.read_tensor_fp32("blk.0.ffn_gate_exps.weight");
    require(all_exp.size() == static_cast<std::size_t>(k_experts * k_rows * k_cols), "full expert read size mismatch");

    for (int e = 0; e < k_experts; ++e) {
      const ExpertRawSlice raw = store.find_expert_raw_slice("blk.0.ffn_gate_exps.weight", e);
      require(raw.rows == k_rows && raw.cols == k_cols && raw.type == TensorType::q4_k &&
                  raw.size_bytes == static_cast<std::size_t>(k_rows * (k_cols / k_qk_k)) * sizeof(BlockQ4K),
              "expert raw slice metadata mismatch");

      const std::vector<float> got_e = store.read_expert_slice("blk.0.ffn_gate_exps.weight", e);
      require(got_e.size() == expert_expected[e].size(), "expert slice fp32 size mismatch");
      for (std::size_t i = 0; i < got_e.size(); ++i) {
        require(std::fabs(got_e[i] - expert_expected[e][i]) < 1e-6f, "expert slice fp32 value mismatch");
        require(std::fabs(all_exp[static_cast<std::size_t>(e) * got_e.size() + i] - got_e[i]) < 1e-6f,
                "full read vs expert slice mismatch");
      }

      const std::vector<std::uint16_t> got_e16 = store.read_expert_slice_fp16("blk.0.ffn_gate_exps.weight", e);
      require(got_e16.size() == got_e.size(), "expert slice fp16 size mismatch");
      require(got_e16[0] == fp32_to_fp16(got_e[0]), "expert slice fp16 value mismatch");
    }

    // Verify Q6_K, F16, BF16, F32 reads.
    const std::vector<float> q6_vals = store.read_tensor_fp32("output.weight");
    require(q6_vals.size() == 512u, "Q6_K read size mismatch");
    require(std::fabs(q6_vals[0] - (0.5f * 2.f * (-31.f))) < 1e-5f, "Q6_K row 0 mismatch");
    require(std::fabs(q6_vals[256] - (0.5f * 3.f * (-30.f))) < 1e-5f, "Q6_K row 1 mismatch");

    const std::vector<float> f16_vals = store.read_tensor_fp32("blk.0.attn_norm.weight");
    require(f16_vals.size() == 8u && std::fabs(f16_vals[3] - 1.75f) < 1e-5f, "F16 read mismatch");

    const std::vector<float> bf16_vals = store.read_tensor_fp32("blk.0.ffn_gate_inp.weight");
    require(bf16_vals.size() == 32u && std::fabs(bf16_vals[8] - 0.0f) < 1e-5f, "BF16 read mismatch");

    const std::vector<float> f32_vals = store.read_tensor_fp32("blk.0.scale");
    require(f32_vals.size() == 4u && std::fabs(f32_vals[3] - 2.0f) < 1e-6f, "F32 read mismatch");

    // Verify safe name-based buffer overloads (raw TensorDesc overloads are deleted).
    std::vector<float> f32_buf(4u, 0.0f);
    store.read_tensor_fp32("blk.0.scale", f32_buf.data(), f32_buf.size());
    require(f32_buf == f32_vals, "name-based read_tensor_fp32 buffer overload mismatch");
    require_throws([&] { store.read_tensor_fp32("blk.0.scale", f32_buf.data(), 3u); },
                   "name-based read_tensor_fp32 size mismatch");

    std::vector<std::uint16_t> f16_buf(8u, 0u);
    store.read_tensor_fp16("blk.0.attn_norm.weight", f16_buf.data(), f16_buf.size());
    require(f16_buf == store.read_tensor_fp16("blk.0.attn_norm.weight"),
            "name-based read_tensor_fp16 buffer overload mismatch");
    require_throws([&] { store.read_tensor_fp16("blk.0.attn_norm.weight", f16_buf.data(), 7u); },
                   "name-based read_tensor_fp16 size mismatch");

    // Verify bounds checks on expert slicing.
    require_throws([&] { (void)store.read_expert_slice("blk.0.ffn_gate_exps.weight", -1); }, "negative expert index");
    require_throws([&] { (void)store.read_expert_slice("blk.0.ffn_gate_exps.weight", k_experts); },
                   "expert index == num_experts");
    require_throws([&] { (void)store.read_expert_slice("blk.0.attn_norm.weight", 0); }, "1D tensor expert slice");

    // Also verify from_buffer matches mmap path.
    const Drama3WeightStore mem_store = Drama3WeightStore::from_buffer(gguf_bytes);
    require(mem_store.read_expert_slice("blk.0.ffn_gate_exps.weight", 2) == expert_expected[2],
            "from_buffer expert slice mismatch");
  } catch (...) {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    throw;
  }
  std::error_code ec;
  std::filesystem::remove(tmp_path, ec);
}

void test_malformed_headers_fail_closed() {
  // 1. Empty / truncated (< 24 bytes)
  require_throws([] { (void)Drama3WeightStore::from_buffer({}); }, "empty buffer");
  require_throws([] { (void)Drama3WeightStore::from_buffer(std::vector<std::byte>(12, std::byte{0})); },
                 "12-byte truncated header");

  // 2. Bad magic
  {
    auto bad = build_gguf_v3({}, {}, 32u, 0x4C4D4747u, 3u);
    require_throws([&] { (void)Drama3WeightStore::from_buffer(bad); }, "bad magic GGML");
  }

  // 3. Unsupported version (v2 and v4)
  {
    auto v2 = build_gguf_v3({}, {}, 32u, k_gguf_magic, 2u);
    auto v4 = build_gguf_v3({}, {}, 32u, k_gguf_magic, 4u);
    require_throws([&] { (void)Drama3WeightStore::from_buffer(v2); }, "version 2");
    require_throws([&] { (void)Drama3WeightStore::from_buffer(v4); }, "version 4");
  }

  // 4. Implausible tensor_count / kv_count on tiny buffer
  {
    std::vector<std::byte> buf;
    push_pod<std::uint32_t>(buf, k_gguf_magic);
    push_pod<std::uint32_t>(buf, 3u);
    push_pod<std::uint64_t>(buf, 500000u);
    push_pod<std::uint64_t>(buf, 0u);
    require_throws([&] { (void)Drama3WeightStore::from_buffer(buf); }, "tensor_count exceeds file size");
  }

  // 5. Unknown metadata type
  {
    SynthKv bad_kv{"bad.key", 99u, {std::byte{0}, std::byte{0}, std::byte{0}, std::byte{0}}};
    auto buf = build_gguf_v3({bad_kv}, {});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(buf); }, "unknown metadata type 99");
  }

  // 6. Invalid bool byte (2)
  {
    auto buf = build_gguf_v3({make_kv_bool("flag", 2u)}, {});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(buf); }, "invalid bool metadata byte 2");
  }

  // 7. Invalid non-power-of-two general.alignment (48 and 0)
  {
    auto a48 = build_gguf_v3({make_kv_u32("general.alignment", 48u)}, {});
    auto a0 = build_gguf_v3({make_kv_u32("general.alignment", 0u)}, {});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(a48); }, "alignment 48");
    require_throws([&] { (void)Drama3WeightStore::from_buffer(a0); }, "alignment 0");
  }

  // 8. Duplicate metadata key and duplicate tensor name
  {
    auto dup_kv = build_gguf_v3({make_kv_u32("k", 1u), make_kv_u32("k", 2u)}, {});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(dup_kv); }, "duplicate metadata key");

    std::vector<std::byte> f32_one(4, std::byte{0});
    auto dup_t = build_gguf_v3({}, {{"w", {1u}, static_cast<std::uint32_t>(TensorType::f32), f32_one},
                                    {"w", {1u}, static_cast<std::uint32_t>(TensorType::f32), f32_one}});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(dup_t); }, "duplicate tensor name");
  }

  // 9. Overflow tensor dims ({1<<32, 1<<32})
  {
    auto ovf = build_gguf_v3({}, {{"big.w", {1ULL << 32, 1ULL << 32}, static_cast<std::uint32_t>(TensorType::f32), {}}});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(ovf); }, "dimension overflow");
  }

  // 10. Zero dimension and invalid rank (9)
  {
    auto zdim = build_gguf_v3({}, {{"zero.w", {256u, 0u}, static_cast<std::uint32_t>(TensorType::f32), {}}});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(zdim); }, "zero dimension");

    auto rank9 = build_gguf_v3({}, {{"r9.w", {1, 1, 1, 1, 1, 1, 1, 1, 1}, static_cast<std::uint32_t>(TensorType::f32), {}}});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(rank9); }, "rank > 8");
  }

  // 11. Q4_K inner dim not divisible by 256
  {
    auto bad_q4 = build_gguf_v3({}, {{"bad.q4", {128u, 2u}, static_cast<std::uint32_t>(TensorType::q4_k),
                                      std::vector<std::byte>(288, std::byte{0})}});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(bad_q4); }, "unaligned Q4_K inner dim");
  }

  // 12. Unsupported tensor type
  {
    auto bad_type = build_gguf_v3({}, {{"bad.t", {16u}, 999u, std::vector<std::byte>(64, std::byte{0})}});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(bad_type); }, "unsupported tensor type 999");
  }

  // 13. Truncated tensor payload (file ends before tensor bytes finish)
  {
    auto trunc = build_gguf_v3({}, {{"blk.w", {256u}, static_cast<std::uint32_t>(TensorType::q4_k),
                                     std::vector<std::byte>(sizeof(BlockQ4K), std::byte{0})}});
    trunc.resize(trunc.size() - 32u);
    require_throws([&] { (void)Drama3WeightStore::from_buffer(trunc); }, "truncated tensor payload");
  }

  // 14. Misaligned tensor offset (offset = 1 with alignment = 32)
  {
    std::vector<std::byte> buf;
    push_pod<std::uint32_t>(buf, k_gguf_magic);
    push_pod<std::uint32_t>(buf, 3u);
    push_pod<std::uint64_t>(buf, 1u);
    push_pod<std::uint64_t>(buf, 0u);
    push_str(buf, "misaligned.w");
    push_pod<std::uint32_t>(buf, 1u);
    push_pod<std::uint64_t>(buf, 4u);
    push_pod<std::uint32_t>(buf, static_cast<std::uint32_t>(TensorType::f32));
    push_pod<std::uint64_t>(buf, 1u);  // unaligned offset
    align_buf(buf, 32u);
    buf.resize(buf.size() + 64u, std::byte{0});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(buf); }, "misaligned tensor offset");
  }

  // 15. Excessive array nesting depth (> 8)
  {
    SynthKv deep{"deep.arr", static_cast<std::uint32_t>(MetadataType::array), {}};
    for (int d = 0; d < 10; ++d) {
      push_pod<std::uint32_t>(deep.value_bytes, static_cast<std::uint32_t>(MetadataType::array));
      push_pod<std::uint64_t>(deep.value_bytes, 1u);
    }
    push_pod<std::uint32_t>(deep.value_bytes, static_cast<std::uint32_t>(MetadataType::uint8));
    push_pod<std::uint64_t>(deep.value_bytes, 1u);
    push_u8(deep.value_bytes, 7u);
    auto buf = build_gguf_v3({deep}, {});
    require_throws([&] { (void)Drama3WeightStore::from_buffer(buf); }, "array nesting depth > 8");
  }
}

}  // namespace

int main() {
  try {
    test_fp16_bf16_conversions();
    test_q4_k_scale_min_packing_and_dequant();
    test_q6_k_and_matvec();
    test_synthetic_gguf_v3_and_weight_store();
    test_malformed_headers_fail_closed();
    std::printf("test_drama3_gguf_q4km: ALL PASSED\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_drama3_gguf_q4km ERROR: %s\n", e.what());
    return 1;
  }
}
