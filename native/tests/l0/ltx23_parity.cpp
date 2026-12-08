#include "check.h"
#include "core/safetensors.h"
#include "models/ltx23/ltx23_pipeline.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct Metrics {
  double max_abs = 0.0;
  double rel_l2 = 0.0;
  double cosine = 0.0;
};

Metrics compare_arrays(const float* got, const float* ref, std::size_t got_n, std::size_t ref_n, const char* what) {
  if (got_n == 0 || ref_n == 0) {
    throw std::runtime_error(std::string("empty comparison array for ") + what);
  }
  if (got_n != ref_n) {
    throw std::runtime_error(std::string("size mismatch for ") + what + ": got " + std::to_string(got_n) +
                             " vs ref " + std::to_string(ref_n));
  }
  double dot = 0.0, ng = 0.0, nr = 0.0, err2 = 0.0, max_a = 0.0;
  for (std::size_t i = 0; i < ref_n; ++i) {
    const double g = got[i];
    const double r = ref[i];
    if (!std::isfinite(g) || !std::isfinite(r)) {
      throw std::runtime_error(std::string("non-finite value in ") + what);
    }
    const double d = g - r;
    max_a = std::max(max_a, std::abs(d));
    err2 += d * d;
    dot += g * r;
    ng += g * g;
    nr += r * r;
  }
  if (nr == 0.0 || ng == 0.0) {
    throw std::runtime_error(std::string("zero-norm vector in ") + what);
  }
  Metrics m;
  m.max_abs = max_a;
  m.rel_l2 = std::sqrt(err2 / nr);
  m.cosine = dot / std::sqrt(ng * nr);
  return m;
}

std::size_t sf_numel(const h3::TensorView& tv) {
  std::size_t n = 1;
  for (std::int64_t d : tv.shape) n *= static_cast<std::size_t>(d);
  return n;
}

std::vector<float> read_sf_f32(const h3::Safetensors& sf, const std::string& key) {
  const auto& tv = sf.at(key);
  const std::size_t n = sf_numel(tv);
  std::vector<float> out(n);
  h3::read_into(sf, key, out.data(), n);
  return out;
}

std::vector<std::int64_t> read_sf_i64(const h3::Safetensors& sf, const std::string& key) {
  const auto& tv = sf.at(key);
  const std::size_t n = sf_numel(tv);
  std::vector<std::int64_t> out(n);
  if (tv.dtype == h3::Dtype::i64) {
    std::memcpy(out.data(), tv.data, n * sizeof(std::int64_t));
  } else if (tv.dtype == h3::Dtype::i32) {
    std::vector<std::int32_t> tmp(n);
    std::memcpy(tmp.data(), tv.data, n * sizeof(std::int32_t));
    for (std::size_t i = 0; i < n; ++i) out[i] = tmp[i];
  } else {
    throw std::runtime_error("unexpected dtype for i64 tensor: " + key);
  }
  return out;
}

std::vector<std::uint8_t> read_sf_u8(const h3::Safetensors& sf, const std::string& key) {
  const auto& tv = sf.at(key);
  const std::size_t n = sf_numel(tv);
  check::require(tv.dtype == h3::Dtype::u8, "expected u8 tensor: " + key);
  std::vector<std::uint8_t> out(n);
  std::memcpy(out.data(), tv.data, n);
  return out;
}

std::vector<double> read_sf_f64(const h3::Safetensors& sf, const std::string& key) {
  const auto& tv = sf.at(key);
  const std::size_t n = sf_numel(tv);
  std::vector<double> out(n);
  if (tv.dtype == h3::Dtype::f64) {
    std::memcpy(out.data(), tv.data, n * sizeof(double));
  } else {
    const auto tmp = read_sf_f32(sf, key);
    for (std::size_t i = 0; i < n; ++i) out[i] = tmp[i];
  }
  return out;
}

std::vector<float> bf16_to_vec_f32(const std::vector<__nv_bfloat16>& src) {
  std::vector<float> out(src.size());
  for (std::size_t i = 0; i < src.size(); ++i) out[i] = __bfloat162float(src[i]);
  return out;
}

}  // namespace

int main() {
  return check::run("ltx23_parity", [] {
    using namespace h3::ltx23;

    const std::string parity_env = h3::os::env_var("LTX23_PARITY_DIR");
    if (parity_env.empty()) {
      throw check::Skip{"LTX23_PARITY_DIR not set"};
    }
    const fs::path parity_dir(parity_env);
    const fs::path ref_st_path = parity_dir / "ltx23_parity_ref.safetensors";
    if (!fs::exists(ref_st_path)) {
      throw check::Skip{"missing parity fixture " + ref_st_path.string()};
    }

    const h3::Safetensors ref(ref_st_path);
    const auto& meta = ref.metadata();
    auto req_meta = [&](const char* k) -> fs::path {
      const auto it = meta.find(k);
      if (it == meta.end() || it->second.empty()) return {};
      return fs::path(it->second);
    };

    const fs::path ckpt_fp8 = req_meta("ckpt_fp8");
    const fs::path gemma_path = req_meta("gemma_path");
    const fs::path sp_up_path = req_meta("spatial_up_path");
    const fs::path tm_up_path = req_meta("temporal_up_path");
    const fs::path distilled_lora_path = req_meta("distilled_lora_path");
    const std::string prompt = meta.count("prompt") ? meta.at("prompt") : std::string("A golden retriever running on a sunlit beach.");
    if (ckpt_fp8.empty() || gemma_path.empty()) {
      throw check::Skip{"parity metadata lacks checkpoint paths"};
    }

    const Ltx23ModelConfig cfg = parse_ltx23_config_json(h3::Safetensors(ckpt_fp8).metadata().at("config"));
    cudaStream_t stream = nullptr;
    std::vector<std::string> failures;
    auto expect = [&](bool cond, const std::string& msg) {
      if (!cond) failures.push_back(msg);
    };

    const std::string only = h3::os::env_var("LTX23_PARITY_ONLY");
    if (!only.empty() && only != "te" && only != "vae" && only != "audio" && only != "upsampler" && only != "dit") {
      throw std::invalid_argument("unknown LTX23_PARITY_ONLY selector: '" + only + "'");
    }
    auto want = [&](const char* sec) -> bool { return only.empty() || only == sec; };
    int comparisons_run = 0;

    // 1. Tokenizer + Gemma-3 12B + DualLinearProjection + Embeddings1DConnector parity.
    if (want("te")) {
      check::require(ref.has("ctx_video") && ref.has("ctx_audio") && ref.has("token_ids") &&
                         ref.has("proj_video") && ref.has("proj_audio"),
                     "parity fixture lacks required te tensors");
      Gemma3TextEncoder te;
      te.load(gemma_path, ckpt_fp8, {}, cfg);

      {
        const auto ref_ids = read_sf_i64(ref, "token_ids");
        const TokenizedPrompt got_tok = te.tokenizer().encode_prompt(prompt, true, {}, cfg.gemma.min_tokens);
        expect(!got_tok.ids.empty() && got_tok.ids.size() == ref_ids.size(), "token_ids length mismatch");
        bool tok_ok = (got_tok.ids.size() == ref_ids.size());
        for (std::size_t i = 0; i < std::min(ref_ids.size(), got_tok.ids.size()); ++i) {
          if (got_tok.ids[i] != ref_ids[i]) {
            expect(false, "token mismatch at " + std::to_string(i) + ": got " + std::to_string(got_tok.ids[i]) +
                              " ref " + std::to_string(ref_ids[i]));
            tok_ok = false;
            break;
          }
        }
        if (tok_ok) {
          std::printf("[parity] tokenizer: EXACT MATCH (%zu tokens, valid=%d)\n", got_tok.ids.size(),
                      got_tok.valid_tokens);
        }
        ++comparisons_run;
      }

      {
        const TokenizedPrompt tok = te.tokenizer().encode_prompt(prompt, true, {}, cfg.gemma.min_tokens);
        std::vector<float> pv, pa;
        te.debug_forward_hidden_and_proj(tok.ids, tok.attention_mask, pv, pa, stream);
        const auto ref_pv = read_sf_f32(ref, "proj_video");
        const auto ref_pa = read_sf_f32(ref, "proj_audio");
        const Metrics mpv = compare_arrays(pv.data(), ref_pv.data(), pv.size(), ref_pv.size(), "proj_video");
        const Metrics mpa = compare_arrays(pa.data(), ref_pa.data(), pa.size(), ref_pa.size(), "proj_audio");
        std::printf("[parity] gemma3+proj video: cos=%.6f rel_l2=%.5f max=%.5f\n", mpv.cosine, mpv.rel_l2,
                    mpv.max_abs);
        std::printf("[parity] gemma3+proj audio: cos=%.6f rel_l2=%.5f max=%.5f\n", mpa.cosine, mpa.rel_l2,
                    mpa.max_abs);
        expect(mpv.cosine > 0.995 && mpv.rel_l2 < 0.08, "gemma3 proj_video drift too high");
        expect(mpa.cosine > 0.995 && mpa.rel_l2 < 0.08, "gemma3 proj_audio drift too high");
        ++comparisons_run;
      }

      const EncodedPrompt ep = te.encode(prompt, true, stream);
      const auto fv = bf16_to_vec_f32(ep.video_context_bf16);
      const auto fa = bf16_to_vec_f32(ep.audio_context_bf16);
      const auto ref_cv = read_sf_f32(ref, "ctx_video");
      const auto ref_ca = read_sf_f32(ref, "ctx_audio");
      const Metrics mcv = compare_arrays(fv.data(), ref_cv.data(), fv.size(), ref_cv.size(), "ctx_video");
      const Metrics mca = compare_arrays(fa.data(), ref_ca.data(), fa.size(), ref_ca.size(), "ctx_audio");
      std::printf("[parity] connector video: cos=%.6f rel_l2=%.5f max=%.5f\n", mcv.cosine, mcv.rel_l2, mcv.max_abs);
      std::printf("[parity] connector audio: cos=%.6f rel_l2=%.5f max=%.5f\n", mca.cosine, mca.rel_l2, mca.max_abs);
      expect(mcv.cosine > 0.995 && mcv.rel_l2 < 0.08, "connector video drift too high");
      expect(mca.cosine > 0.995 && mca.rel_l2 < 0.08, "connector audio drift too high");
      ++comparisons_run;
      te.release_all();
    }

    // 2. VideoVAE encode + decode parity.
    if (want("vae")) {
      check::require(ref.has("vae_in_rgb_u8") && ref.has("vae_enc_lat") && ref.has("vae_dec_rgb_f32"),
                     "parity fixture lacks vae tensors");
      VideoVae vae;
      vae.load(ckpt_fp8, cfg.video_vae);
      const auto& tv_in = ref.at("vae_in_rgb_u8");
      const int tp = static_cast<int>(tv_in.shape[0]);
      const int hp = static_cast<int>(tv_in.shape[1]);
      const int wp = static_cast<int>(tv_in.shape[2]);
      const auto in_u8 = read_sf_u8(ref, "vae_in_rgb_u8");

      const VideoLatent got_lat = vae.encode(in_u8.data(), tp, hp, wp, stream);
      const auto ref_lat = read_sf_f32(ref, "vae_enc_lat");
      const Metrics ml =
          compare_arrays(got_lat.data.data(), ref_lat.data(), got_lat.data.size(), ref_lat.size(), "vae_enc_lat");
      std::printf("[parity] video_vae encode: cos=%.6f rel_l2=%.5f max=%.5f\n", ml.cosine, ml.rel_l2, ml.max_abs);
      expect(ml.cosine > 0.998 && ml.rel_l2 < 0.05, "video_vae encode drift");

      VideoLatent ref_l;
      ref_l.channels = 128;
      ref_l.t = (tp - 1) / 8 + 1;
      ref_l.h = hp / 32;
      ref_l.w = wp / 32;
      ref_l.data = ref_lat;
      const std::vector<std::uint8_t> dec_u8 = vae.decode(ref_l, stream);
      std::vector<float> dec_f(dec_u8.size());
      for (std::size_t i = 0; i < dec_u8.size(); ++i) dec_f[i] = static_cast<float>(dec_u8[i]) * (2.0f / 255.0f) - 1.0f;
      const auto ref_dec = read_sf_f32(ref, "vae_dec_rgb_f32");
      const Metrics md =
          compare_arrays(dec_f.data(), ref_dec.data(), dec_f.size(), ref_dec.size(), "vae_dec_rgb_f32");
      std::printf("[parity] video_vae decode: cos=%.6f rel_l2=%.5f max=%.5f\n", md.cosine, md.rel_l2, md.max_abs);
      expect(md.cosine > 0.998 && md.rel_l2 < 0.05, "video_vae decode drift");
      ++comparisons_run;
    }

    // 3. AudioVAE + VocoderWithBWE parity.
    if (want("audio")) {
      check::require(ref.has("audio_lat_in") && ref.has("audio_pcm_48k"), "parity fixture lacks audio tensors");
      AudioVaeVocoder av;
      av.load(ckpt_fp8, cfg.audio_vae, cfg.vocoder);
      const auto& tv_a = ref.at("audio_lat_in");
      AudioLatent alat;
      alat.channels = 128;
      alat.t = static_cast<int>(tv_a.shape[1]);
      alat.data = read_sf_f32(ref, "audio_lat_in");
      const auto pcm = av.decode(alat, stream);
      const auto ref_pcm = read_sf_f32(ref, "audio_pcm_48k");
      const Metrics ma =
          compare_arrays(pcm.planar.data(), ref_pcm.data(), pcm.planar.size(), ref_pcm.size(), "audio_pcm_48k");
      std::printf("[parity] audio_vae+vocoder+bwe: cos=%.6f rel_l2=%.5f max=%.5f (len %zu vs %zu)\n", ma.cosine,
                  ma.rel_l2, ma.max_abs, pcm.planar.size(), ref_pcm.size());
      expect(ma.cosine > 0.995 && ma.rel_l2 < 0.08, "audio_vae+vocoder+bwe drift");
      ++comparisons_run;
    }

    // 4. LatentUpsampler Spatial & Temporal parity.
    if (want("upsampler")) {
      check::require(!sp_up_path.empty() && !tm_up_path.empty() && ref.has("up_sp_in") && ref.has("up_sp_out") &&
                         ref.has("up_tm_in") && ref.has("up_tm_out"),
                     "parity fixture lacks upsampler paths or tensors");
      VideoVae vae;
      vae.load(ckpt_fp8, cfg.video_vae);
      LatentUpsampler sp;
      sp.load(sp_up_path, UpsamplerKind::spatial);
      const auto& tv = ref.at("up_sp_in");
      VideoLatent lin{read_sf_f32(ref, "up_sp_in"), 128, static_cast<int>(tv.shape[1]), static_cast<int>(tv.shape[2]),
                      static_cast<int>(tv.shape[3])};
      const VideoLatent lout = sp.upsample(lin, vae.mean(), vae.std_dev(), stream);
      const auto ref_out = read_sf_f32(ref, "up_sp_out");
      const Metrics msp = compare_arrays(lout.data.data(), ref_out.data(), lout.data.size(), ref_out.size(), "up_sp_out");
      std::printf("[parity] spatial_upsampler: cos=%.6f rel_l2=%.5f max=%.5f\n", msp.cosine, msp.rel_l2, msp.max_abs);
      expect(msp.cosine > 0.998 && msp.rel_l2 < 0.05, "spatial upsampler drift");

      LatentUpsampler tm;
      tm.load(tm_up_path, UpsamplerKind::temporal);
      const auto& tv_tm = ref.at("up_tm_in");
      VideoLatent lin_tm{read_sf_f32(ref, "up_tm_in"), 128, static_cast<int>(tv_tm.shape[1]),
                         static_cast<int>(tv_tm.shape[2]), static_cast<int>(tv_tm.shape[3])};
      const VideoLatent lout_tm = tm.upsample(lin_tm, vae.mean(), vae.std_dev(), stream);
      const auto ref_out_tm = read_sf_f32(ref, "up_tm_out");
      const Metrics mtm =
          compare_arrays(lout_tm.data.data(), ref_out_tm.data(), lout_tm.data.size(), ref_out_tm.size(), "up_tm_out");
      std::printf("[parity] temporal_upsampler: cos=%.6f rel_l2=%.5f max=%.5f\n", mtm.cosine, mtm.rel_l2,
                  mtm.max_abs);
      expect(mtm.cosine > 0.998 && mtm.rel_l2 < 0.05, "temporal upsampler drift");
      ++comparisons_run;
    }

    // 5. 1-step Joint AV DiT Forward parity (+ optional Distilled LoRA).
    if (want("dit")) {
      check::require(ref.has("dit_v_in") && ref.has("dit_a_in") && ref.has("dit_v_out") && ref.has("dit_a_out"),
                     "parity fixture lacks dit tensors");
      AvDitModel dit;
      dit.load(ckpt_fp8, cfg, DitPrecision::fp8);
      const auto vin = read_sf_f32(ref, "dit_v_in");
      const auto ain = read_sf_f32(ref, "dit_a_in");
      const auto vcs = read_sf_f64(ref, "dit_v_cs");
      const auto vce = read_sf_f64(ref, "dit_v_ce");
      const auto acs = read_sf_f64(ref, "dit_a_cs");
      const auto ace = read_sf_f64(ref, "dit_a_ce");
      const auto vts = read_sf_f32(ref, "dit_v_ts");
      const auto ats = read_sf_f32(ref, "dit_a_ts");

      const auto cv_f32 = read_sf_f32(ref, "ctx_video");
      const auto ca_f32 = read_sf_f32(ref, "ctx_audio");
      std::vector<__nv_bfloat16> cv_bf(cv_f32.size()), ca_bf(ca_f32.size());
      for (std::size_t i = 0; i < cv_f32.size(); ++i) cv_bf[i] = __float2bfloat16_rn(cv_f32[i]);
      for (std::size_t i = 0; i < ca_f32.size(); ++i) ca_bf[i] = __float2bfloat16_rn(ca_f32[i]);

      DitForwardInput fi;
      fi.video_latents_f32 = vin.data();
      fi.video_coords_start = vcs.data();
      fi.video_coords_end = vce.data();
      fi.video_timesteps = vts.data();
      fi.v_tokens = static_cast<int>(vts.size());
      fi.video_context_bf16 = cv_bf.data();
      fi.v_context_len = static_cast<int>(cv_bf.size() / cfg.dit.video_dim);
      fi.audio_latents_f32 = ain.data();
      fi.audio_coords_start = acs.data();
      fi.audio_coords_end = ace.data();
      fi.audio_timesteps = ats.data();
      fi.a_tokens = static_cast<int>(ats.size());
      fi.audio_context_bf16 = ca_bf.data();
      fi.a_context_len = static_cast<int>(ca_bf.size() / cfg.dit.audio_dim);

      const DitForwardOutput dout = dit.forward(fi, nullptr, stream);
      const auto ref_vo = read_sf_f32(ref, "dit_v_out");
      const auto ref_ao = read_sf_f32(ref, "dit_a_out");
      const Metrics mv =
          compare_arrays(dout.video_vel_f32.data(), ref_vo.data(), dout.video_vel_f32.size(), ref_vo.size(), "dit_v_out");
      const Metrics ma =
          compare_arrays(dout.audio_vel_f32.data(), ref_ao.data(), dout.audio_vel_f32.size(), ref_ao.size(), "dit_a_out");
      std::printf("[parity] dit 1-step video (res=%d, stream=%d): cos=%.6f rel_l2=%.5f max=%.5f\n",
                  dit.resident_block_count(), dit.streamed_block_count(), mv.cosine, mv.rel_l2, mv.max_abs);
      std::printf("[parity] dit 1-step audio: cos=%.6f rel_l2=%.5f max=%.5f\n", ma.cosine, ma.rel_l2, ma.max_abs);
      expect(mv.cosine > 0.995 && mv.rel_l2 < 0.08, "dit video velocity drift");
      expect(ma.cosine > 0.995 && ma.rel_l2 < 0.08, "dit audio velocity drift");
      ++comparisons_run;

      check::require(ref.has("dit_v_ts_cond") && ref.has("dit_v_out_cond") && ref.has("dit_a_out_cond") &&
                         !distilled_lora_path.empty() && ref.has("dit_v_out_lora") && ref.has("dit_a_out_lora") &&
                         ref.has("dit_v_out_lora_clean") && ref.has("dit_a_out_lora_clean"),
                     "parity fixture lacks required dit_cond or dit+lora tensors");
      {
        const auto vts_cond = read_sf_f32(ref, "dit_v_ts_cond");
        DitForwardInput fi_cond = fi;
        fi_cond.video_timesteps = vts_cond.data();
        const DitForwardOutput cout = dit.forward(fi_cond, nullptr, stream);
        const auto ref_cv = read_sf_f32(ref, "dit_v_out_cond");
        const auto ref_ca = read_sf_f32(ref, "dit_a_out_cond");
        const Metrics mcv = compare_arrays(cout.video_vel_f32.data(), ref_cv.data(), cout.video_vel_f32.size(),
                                           ref_cv.size(), "dit_v_out_cond");
        const Metrics mca = compare_arrays(cout.audio_vel_f32.data(), ref_ca.data(), cout.audio_vel_f32.size(),
                                           ref_ca.size(), "dit_a_out_cond");
        std::printf("[parity] dit_cond 1-step video: cos=%.6f rel_l2=%.5f max=%.5f\n",
                    mcv.cosine, mcv.rel_l2, mcv.max_abs);
        std::printf("[parity] dit_cond 1-step audio: cos=%.6f rel_l2=%.5f max=%.5f\n",
                    mca.cosine, mca.rel_l2, mca.max_abs);
        expect(mcv.cosine > 0.995 && mcv.rel_l2 < 0.08, "dit_cond video velocity drift");
        expect(mca.cosine > 0.995 && mca.rel_l2 < 0.08, "dit_cond audio velocity drift");
        ++comparisons_run;
      }

      {
        LoraHostStack lh;
        LoraSpec ls{distilled_lora_path, 0.8f};
        lh.load({&ls, 1}, cfg.dit.num_layers);
        LoraDeviceStack ld;
        ld.upload(lh, stream);
        const DitForwardOutput lout = dit.forward(fi, &ld, stream);
        const auto ref_lvo = read_sf_f32(ref, "dit_v_out_lora");
        const auto ref_lao = read_sf_f32(ref, "dit_a_out_lora");
        const Metrics mlv = compare_arrays(lout.video_vel_f32.data(), ref_lvo.data(), lout.video_vel_f32.size(),
                                           ref_lvo.size(), "dit_v_out_lora");
        const Metrics mla = compare_arrays(lout.audio_vel_f32.data(), ref_lao.data(), lout.audio_vel_f32.size(),
                                           ref_lao.size(), "dit_a_out_lora");
        std::printf("[parity] dit+lora 1-step video vs comfy-stochastic (%d tensors): cos=%.6f rel_l2=%.5f\n",
                    lh.matched_tensor_count(), mlv.cosine, mlv.rel_l2);
        std::printf("[parity] dit+lora 1-step audio vs comfy-stochastic: cos=%.6f rel_l2=%.5f\n",
                    mla.cosine, mla.rel_l2);
        const auto ref_lvo_c = read_sf_f32(ref, "dit_v_out_lora_clean");
        const auto ref_lao_c = read_sf_f32(ref, "dit_a_out_lora_clean");
        const Metrics mlvc = compare_arrays(lout.video_vel_f32.data(), ref_lvo_c.data(), lout.video_vel_f32.size(),
                                            ref_lvo_c.size(), "dit_v_out_lora_clean");
        const Metrics mlac = compare_arrays(lout.audio_vel_f32.data(), ref_lao_c.data(), lout.audio_vel_f32.size(),
                                            ref_lao_c.size(), "dit_a_out_lora_clean");
        std::printf("[parity] dit+lora 1-step video vs clean-bf16: cos=%.6f rel_l2=%.5f\n", mlvc.cosine, mlvc.rel_l2);
        std::printf("[parity] dit+lora 1-step audio vs clean-bf16: cos=%.6f rel_l2=%.5f\n", mlac.cosine, mlac.rel_l2);
        expect(mlv.cosine > 0.85 && mlvc.cosine > 0.95 && mlvc.rel_l2 < 0.30, "dit+lora video drift");
        expect(mla.cosine > 0.99 && mla.rel_l2 < 0.12 && mlac.cosine > 0.995 && mlac.rel_l2 < 0.08,
               "dit+lora audio drift");
        ++comparisons_run;
      }
    }
    check::require(comparisons_run > 0, "no parity comparisons executed");
    check::require(failures.empty(), failures.empty() ? "" : failures.front() + " (total " + std::to_string(failures.size()) + " failed)");
  });
}
