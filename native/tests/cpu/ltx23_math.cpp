#include "check.h"
#include "core/safetensors.h"
#include "models/ltx23/ltx23_config.h"
#include "models/ltx23/ltx23_lora.h"
#include "models/ltx23/ltx23_ops.cuh"
#include "models/ltx23/ltx23_pipeline.h"
#include "models/ltx23/ltx23_tokenizer.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void append_varint(std::vector<std::byte>& buf, std::uint64_t v) {
  do {
    std::uint8_t b = static_cast<std::uint8_t>(v & 0x7Fu);
    v >>= 7;
    if (v != 0) b |= 0x80u;
    buf.push_back(std::byte(b));
  } while (v != 0);
}

void append_bytes_field(std::vector<std::byte>& buf, std::uint32_t field, const std::string& val) {
  append_varint(buf, (std::uint64_t(field) << 3) | 2u);
  append_varint(buf, val.size());
  for (char c : val) buf.push_back(std::byte(static_cast<unsigned char>(c)));
}

void append_float_field(std::vector<std::byte>& buf, std::uint32_t field, float val) {
  append_varint(buf, (std::uint64_t(field) << 3) | 5u);
  std::uint8_t b[4];
  std::memcpy(b, &val, 4);
  for (int i = 0; i < 4; ++i) buf.push_back(std::byte(b[i]));
}

void append_piece(std::vector<std::byte>& model_proto, const std::string& piece, float score, std::uint32_t type) {
  std::vector<std::byte> sub;
  append_bytes_field(sub, 1, piece);
  append_float_field(sub, 2, score);
  if (type != 1u) {
    append_varint(sub, (std::uint64_t(3) << 3) | 0u);
    append_varint(sub, type);
  }
  append_varint(model_proto, (std::uint64_t(1) << 3) | 2u);
  append_varint(model_proto, sub.size());
  model_proto.insert(model_proto.end(), sub.begin(), sub.end());
}

void write_u64_le(std::ofstream& out, std::uint64_t v) {
  std::uint8_t b[8];
  for (int i = 0; i < 8; ++i) b[i] = static_cast<std::uint8_t>((v >> (8 * i)) & 0xFFu);
  out.write(reinterpret_cast<const char*>(b), 8);
}

void write_minimal_safetensors(const fs::path& path, const std::string& metadata_json,
                               const std::vector<std::tuple<std::string, std::vector<std::int64_t>, std::vector<float>>>& tensors) {
  std::string hdr = "{";
  if (!metadata_json.empty()) {
    hdr += "\"__metadata__\":" + metadata_json;
    if (!tensors.empty()) hdr += ",";
  }
  std::size_t off = 0;
  for (std::size_t i = 0; i < tensors.size(); ++i) {
    const auto& [name, shape, vals] = tensors[i];
    if (i > 0) hdr += ",";
    const std::size_t bytes = vals.size() * sizeof(float);
    hdr += "\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[";
    for (std::size_t s = 0; s < shape.size(); ++s) {
      if (s > 0) hdr += ",";
      hdr += std::to_string(shape[s]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
    off += bytes;
  }
  hdr += "}";

  std::ofstream out(path, std::ios::binary);
  check::require(bool(out), "failed opening synthetic safetensors " + path.string());
  write_u64_le(out, hdr.size());
  out.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
  for (const auto& [name, shape, vals] : tensors) {
    (void)name;
    (void)shape;
    out.write(reinterpret_cast<const char*>(vals.data()), static_cast<std::streamsize>(vals.size() * sizeof(float)));
  }
}

}  // namespace

int main() {
  return check::run("ltx23_math", [] {
    using namespace h3::ltx23;

    // 1. Default LTX-2.3 config + scheduler sigmas + audio frame math.
    const Ltx23ModelConfig cfg = default_ltx23_config();
    check::require(cfg.dit.num_layers == 48, "expected 48 DiT layers");
    check::require(cfg.dit.video_dim == 4096 && cfg.dit.audio_dim == 2048, "unexpected video/audio dim");
    check::require(cfg.video_vae.decoder_blocks.size() == 9, "expected 9 video decoder block specs");

    const std::vector<float> s1 = distilled_stage1_sigmas();
    check::require(s1.size() == 9 && std::fabs(s1.front() - 1.0f) < 1e-6f && s1.back() == 0.0f,
                   "stage1 distilled sigmas mismatch");
    const std::vector<float> s2 = distilled_stage2_sigmas();
    check::require(s2.size() == 4 && std::fabs(s2[0] - 0.85f) < 1e-6f && s2[3] == 0.0f,
                   "stage2 distilled sigmas mismatch");

    const std::vector<float> sched = compute_ltxv_sigmas(20, 4096);
    check::require(sched.size() == 21 && sched.front() > 0.99f && sched.back() == 0.0f, "LTXVScheduler range error");
    for (std::size_t i = 0; i + 1 < sched.size(); ++i) {
      check::require(sched[i] > sched[i + 1], "LTXVScheduler must be strictly decreasing");
    }

    // 121 frames @ 24 fps -> 5.04167 s -> round(5.04167 * 16000 / 160 / 4) = 126 audio latent steps
    const int a_frames = audio_latent_frames_for_video(121, 24.0f);
    check::require(a_frames == 126, "expected 126 audio latent frames for 121f@24fps, got " + std::to_string(a_frames));

    // 2. Chat template & synthetic Gemma-3 SentencePiece BPE test.
    const std::string formatted = format_gemma3_prompt("A cat walks");
    check::require(formatted.find("<start_of_turn>user") != std::string::npos &&
                       formatted.find("<start_of_turn>model") != std::string::npos,
                   "chat template formatting mismatch");

    std::vector<std::byte> proto;
    append_piece(proto, "<pad>", 0.0f, 3);
    append_piece(proto, "<eos>", 0.0f, 3);
    append_piece(proto, "<bos>", 0.0f, 3);
    append_piece(proto, "<unk>", 0.0f, 2);
    append_piece(proto, "<start_of_turn>", 0.0f, 4);
    append_piece(proto, "<end_of_turn>", 0.0f, 4);
    append_piece(proto, "<0x41>", 0.0f, 6);
    append_piece(proto, "\xE2\x96\x81", -1.0f, 1);         // '▁'
    append_piece(proto, "c", -2.0f, 1);
    append_piece(proto, "a", -2.0f, 1);
    append_piece(proto, "t", -2.0f, 1);
    append_piece(proto, "ca", -0.5f, 1);
    append_piece(proto, "cat", -0.1f, 1);
    Gemma3Config gcfg;
    gcfg.min_tokens = 16;
    const Gemma3Tokenizer tok = Gemma3Tokenizer::from_model_bytes(proto, gcfg);
    const TokenizedPrompt tp = tok.encode_prompt("<start_of_turn>cat A", false, {}, 16);
    check::require(tp.ids.size() == 16 && tp.attention_mask.size() == 16, "padded sequence length mismatch");
    check::require(tp.valid_tokens == 5, "expected <bos>, <start_of_turn>, cat, ▁, <0x41>, got valid=" + std::to_string(tp.valid_tokens));
    check::require(tp.attention_mask[10] == 0 && tp.attention_mask[11] == 1, "left-pad mask alignment mismatch");
    check::require(tp.ids[11] == 2 && tp.ids[12] == 4 && tp.ids[15] == 6, "tokenized ids mismatch");

    // 3. Synthetic Float64 RoPE math check.
    const double cs[3] = {0.5, 16.0, 16.0};
    const double max_p[3] = {20.0, 2048.0, 2048.0};
    const ops::RopeTables rtbl = ops::build_ltx_rope(3, 1, cs, nullptr, max_p, 128, 10000.0, true, false);
    check::require(rtbl.tokens == 1 && rtbl.half_dim == 64, "RoPE table dims mismatch");
    // Padding slots at start of half_dim must be identity (cos=1, sin=0).
    check::require(std::fabs(__bfloat162float(rtbl.cos_half[0]) - 1.0f) < 1e-3f &&
                       std::fabs(__bfloat162float(rtbl.sin_half[0])) < 1e-3f,
                   "RoPE front pad must be cos=1 sin=0");

    // 4. LoRA Kohya underscore + IC-LoRA metadata parsing test.
    const fs::path lora_path = check::scratch("ltx23_synth_lora.safetensors");
    std::error_code ec;
    fs::remove(lora_path, ec);
    const std::string meta = "{\"reference_downscale_factor\":\"2\",\"lora_alpha\":\"32\"}";
    write_minimal_safetensors(
        lora_path, meta,
        {
            {"lora_unet_transformer_blocks_0_audio_to_video_attn_to_q.lora_down.weight", {4, 16}, std::vector<float>(64, 0.5f)},
            {"lora_unet_transformer_blocks_0_audio_to_video_attn_to_q.lora_up.weight", {8, 4}, std::vector<float>(32, 0.25f)},
            {"diffusion_model.transformer_blocks.1.ff.net.0.proj.lora_A.weight", {2, 8}, std::vector<float>(16, 1.0f)},
            {"diffusion_model.transformer_blocks.1.ff.net.0.proj.lora_B.weight", {32, 2}, std::vector<float>(64, 1.0f)},
            {"diffusion_model.transformer_blocks.1.ff.net.0.proj.alpha", {1}, std::vector<float>{8.0f}},
        });
    LoraHostStack lstack;
    LoraSpec lspec{lora_path, 0.75f};
    lstack.load({&lspec, 1}, 48);
    check::require(lstack.matched_tensor_count() == 2, "expected 2 normalized LoRA tensors");
    check::require(lstack.reference_downscale_factor() == 2, "expected IC-LoRA downscale=2");
    fs::remove(lora_path, ec);

    // 5. Exhaustive FP8 E4M3FN host decoder check (especially subnormals).
    check::require(std::fabs(h3::f8_e4m3_to_f32(0x00u)) == 0.0f, "FP8 +0 mismatch");
    check::require(std::fabs(h3::f8_e4m3_to_f32(0x01u) - std::ldexp(1.0f, -9)) < 1e-12f,
                   "FP8 smallest positive subnormal must be 2^-9");
    check::require(std::fabs(h3::f8_e4m3_to_f32(0x81u) + std::ldexp(1.0f, -9)) < 1e-12f,
                   "FP8 smallest negative subnormal must be -2^-9");
    check::require(std::fabs(h3::f8_e4m3_to_f32(0x07u) - 7.0f * std::ldexp(1.0f, -9)) < 1e-12f,
                   "FP8 0x07 subnormal mismatch");
    check::require(std::fabs(h3::f8_e4m3_to_f32(0x08u) - std::ldexp(1.0f, -6)) < 1e-12f,
                   "FP8 smallest normal 2^-6 mismatch");
    check::require(std::fabs(h3::f8_e4m3_to_f32(0x7Eu) - 448.0f) < 1e-6f, "FP8 max finite 448 mismatch");
    check::require(std::isnan(h3::f8_e4m3_to_f32(0x7Fu)) && std::isnan(h3::f8_e4m3_to_f32(0xFFu)),
                   "FP8 NaN bits mismatch");

    // 6. Guide coordinates, signed frame normalization, half-rate Stage 1 mapping, and PCM conformance.
    check::require(normalize_frame_index(0, 49) == 0 && normalize_frame_index(-1, 49) == 48 &&
                       normalize_frame_index(-9, 49) == 40,
                   "signed frame normalization mismatch");
    check::require(pixel_frame_to_causal_latent_index(-1, 49) == 6 &&
                       pixel_frame_to_causal_latent_index(-9, 49) == 5 &&
                       pixel_frame_to_causal_latent_index(12, 49) == 2 &&
                       pixel_frame_to_causal_latent_index(0, 49) == 0,
                   "signed causal latent frame index mismatch");
    check::require(map_frame_index_to_stage1(24, 49, 25) == 12 && map_frame_index_to_stage1(-1, 49, 25) == 24 &&
                       map_frame_index_to_stage1(-17, 49, 25) == 16,
                   "half-rate Stage-1 mapping mismatch");
    // Preserving tail-anchoring across positive Stage-1 index remapping (-17 -> +16 in 25f):
    const int s1_idx = map_frame_index_to_stage1(-17, 49, 25);
    const int s1_inplace = compute_inplace_guide_start_latent(s1_idx, true, true, 2, 25, 4);
    check::require(s1_inplace == 1, "Stage-1 tail-anchored multi-frame guide must start at 1 (not 2)");
    const int s1_addguide = compute_add_guide_frame_offset(s1_idx, true, 25, 16);
    check::require(s1_addguide == 1, "Stage-1 tail-anchored AddGuide offset must start at 1 (not 16)");

    std::vector<double> ct, ch, cw, et, eh, ew;
    build_video_coords(2, 1, 1, 9, 1, 24.0f, false, ct, ch, cw, et, eh, ew);
    check::require(ct.size() == 2 && std::fabs(ct[0] * 24.0 - 9.0) < 1e-6 &&
                       std::fabs(et[0] * 24.0 - 17.0) < 1e-6 && std::fabs(ct[1] * 24.0 - 17.0) < 1e-6 &&
                       std::fabs(et[1] * 24.0 - 25.0) < 1e-6,
                   "AddGuide dropped-causal-warmup 8-frame spans mismatch");

    h3::audio_codec::AudioBuffer ab;
    ab.sample_rate = 48000;
    ab.channels = 2;
    ab.frames = 10;
    ab.planar.assign(20, 0.25f);
    const auto padded = conform_and_interleave_pcm(ab, 15);
    check::require(padded.size() == 30 && std::fabs(padded[19] - 0.25f) < 1e-6f && padded[20] == 0.0f &&
                       padded[29] == 0.0f,
                   "PCM conformance padding mismatch");
    const auto trimmed = conform_and_interleave_pcm(ab, 4);
    check::require(trimmed.size() == 8 && std::fabs(trimmed[7] - 0.25f) < 1e-6f, "PCM conformance trim mismatch");

    // Zero-step manual_sigmas & mismatched frame/container validation must fail closed.
    Ltx23GenerateRequest bad_req;
    bad_req.prompt = "test";
    bad_req.width = 512;
    bad_req.height = 320;
    bad_req.frames = 17;
    bad_req.sampler.manual_sigmas = {1.0f};
    bool caught_sigma = false;
    try {
      Ltx23Pipeline::validate_request(bad_req, "out.mp4");
    } catch (const std::invalid_argument&) {
      caught_sigma = true;
    }
    check::require(caught_sigma, "single-element manual_sigmas must be rejected");

    Ltx23GenerateRequest bad_cont;
    bad_cont.prompt = "test";
    bad_cont.width = 512;
    bad_cont.height = 320;
    bad_cont.frames = 1;
    bool caught_cont = false;
    try {
      Ltx23Pipeline::validate_request(bad_cont, "out.mp4");
    } catch (const std::invalid_argument&) {
      caught_cont = true;
    }
    check::require(caught_cont, "1-frame .mp4 container must be rejected");

    // FPS < 1.0 and >201 manual_sigmas must fail closed.
    Ltx23GenerateRequest bad_fps = bad_req;
    bad_fps.sampler.manual_sigmas.clear();
    bad_fps.fps = 0.25f;
    bool caught_fps = false;
    try {
      Ltx23Pipeline::validate_request(bad_fps, "out.mp4");
    } catch (const std::invalid_argument&) {
      caught_fps = true;
    }
    check::require(caught_fps, "fps < 1.0 must be rejected");

    Ltx23GenerateRequest too_many_sigmas = bad_req;
    too_many_sigmas.sampler.manual_sigmas.assign(202, 0.5f);
    too_many_sigmas.sampler.manual_sigmas.back() = 0.0f;
    bool caught_ms_cap = false;
    try {
      Ltx23Pipeline::validate_request(too_many_sigmas, "out.mp4");
    } catch (const std::invalid_argument&) {
      caught_ms_cap = true;
    }
    check::require(caught_ms_cap, "manual_sigmas exceeding 201 entries must be rejected");

    // Combined target + appended guide tokens exceeding 65536 must fail closed before allocation (#3).
    Ltx23GenerateRequest huge_guides = bad_req;
    huge_guides.sampler.manual_sigmas.clear();
    huge_guides.width = 1024;
    huge_guides.height = 1024;
    huge_guides.frames = 121;  // 16 * 32 * 32 = 16384 base tokens
    for (int i = 0; i < 4; ++i) {
      GuideSpec g;
      g.media_path = "guide.mp4";
      g.strength = 1.0f;
      g.inplace = false;
      g.max_frames = 121;  // 16384 each -> 16384 + 4*16384 = 81920 > 65536
      huge_guides.guides.push_back(g);
    }
    bool caught_guide_budget = false;
    try {
      Ltx23Pipeline::validate_request(huge_guides, "out.mp4");
    } catch (const std::invalid_argument&) {
      caught_guide_budget = true;
    }
    check::require(caught_guide_budget, "combined target + guide tokens > 65536 must be rejected");

    // Stage-specific preflight (#3): valid 2-stage 1280x768 241f with 2 guides passes (stage1=22320, stage2=29760).
    Ltx23GenerateRequest valid_2s = bad_req;
    valid_2s.sampler.manual_sigmas.clear();
    valid_2s.width = 1280;
    valid_2s.height = 768;
    valid_2s.frames = 241;
    valid_2s.two_stage_upsample = true;
    valid_2s.upsample_spatial = true;
    for (int i = 0; i < 2; ++i) {
      GuideSpec g;
      g.media_path = "guide.mp4";
      g.strength = 1.0f;
      g.inplace = false;
      g.max_frames = 0;  // Full Stage-1 length (241f -> 31*12*20 = 7440 each; 7440 + 2*7440 = 22320 <= 65536)
      valid_2s.guides.push_back(g);
    }
    Ltx23Pipeline::validate_request(valid_2s, "out.mp4");

    // max_frames=0 oversized single-stage guide must be caught by preflight before allocation (#3).
    Ltx23GenerateRequest huge_zero_max = bad_req;
    huge_zero_max.sampler.manual_sigmas.clear();
    huge_zero_max.width = 1024;
    huge_zero_max.height = 1024;
    huge_zero_max.frames = 257;  // 33 * 32 * 32 = 33792 base
    {
      GuideSpec g;
      g.media_path = "guide.mp4";
      g.strength = 1.0f;
      g.inplace = false;
      g.max_frames = 0;  // 33792 -> combined 67584 > 65536
      huge_zero_max.guides.push_back(g);
    }
    bool caught_zero_max = false;
    try {
      Ltx23Pipeline::validate_request(huge_zero_max, "out.mp4");
    } catch (const std::invalid_argument&) {
      caught_zero_max = true;
    }
    check::require(caught_zero_max, "max_frames=0 guide exceeding combined 65536 budget must be rejected");
  });
}
