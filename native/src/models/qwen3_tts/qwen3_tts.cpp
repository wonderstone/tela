#include "models/qwen3_tts/qwen3_tts.h"

#include "core/bump.h"
#include "core/check.h"
#include "models/qwen3_tts/ops.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace h3::qwen3_tts {

Qwen3TTS::~Qwen3TTS() {
  unload();
}

void Qwen3TTS::load(const std::filesystem::path& model_dir, const LoadOptions& opts) {
  unload();
  opts_ = opts;
  model_dir_ = model_dir;

  CUDA_CHECK(cudaStreamCreate(&stream_));
  tokenizer_ = std::make_unique<h3::text_encoder::Tokenizer>(model_dir, /*add_h3_extras=*/false);
  weights_.load(model_dir, stream_, opts_.load_encoders);
  talker_.init(weights_, opts_.max_seq, stream_);
  vocoder_.init(weights_, opts_.vocoder_max_window, stream_);
  vocoder_.set_use_tf32(opts_.vocoder_tf32);
  if (weights_.has_speaker_encoder) {
    speaker_enc_.init(weights_.cfg.speaker_encoder.enc_dim);
  }
  if (weights_.has_speech_encoder) {
    speech_enc_.init(720000);
  }
  init_buffers();
  loaded_ = true;
}

void Qwen3TTS::init_buffers() {
  const int H = weights_.cfg.talker.hidden_size;
  const int max_slots = 1024;
  Bump b = Bump::measure();
  b.alloc<__nv_bfloat16>(std::size_t(max_slots) * H);
  b.alloc<__nv_bfloat16>(std::size_t(max_slots) * H);
  b.alloc<__nv_bfloat16>(std::size_t(3) * H);
  b.alloc<__nv_bfloat16>(std::size_t(max_slots) * H);
  b.alloc<__nv_bfloat16>(H);
  b.alloc<std::int32_t>(std::size_t(max_slots) * weights_.cfg.talker.num_code_groups);
  prompt_arena_.resize(b.bytes());

  Bump p = Bump::over(prompt_arena_.at(0), prompt_arena_.capacity());
  prefill_dev_ = p.alloc<__nv_bfloat16>(std::size_t(max_slots) * H);
  trailing_dev_ = p.alloc<__nv_bfloat16>(std::size_t(max_slots) * H);
  tts_special_dev_ = p.alloc<__nv_bfloat16>(std::size_t(3) * H);
  tmp_proj_dev_ = p.alloc<__nv_bfloat16>(std::size_t(max_slots) * H);
  ext_spk_dev_ = p.alloc<__nv_bfloat16>(H);
  ref_codes_dev_ = p.alloc<std::int32_t>(std::size_t(max_slots) * weights_.cfg.talker.num_code_groups);
}

void Qwen3TTS::unload() {
  loaded_ = false;
  clone_cache_.clear();
  prompt_arena_.release();
  speech_enc_.release();
  speaker_enc_.release();
  vocoder_.release();
  talker_.release();
  weights_.unload();
  tokenizer_.reset();
  if (stream_ != nullptr) {
    cudaStreamDestroy(stream_);
    stream_ = nullptr;
  }
}

const ClonePromptCacheEntry* Qwen3TTS::resolve_clone_features(
    const GenerateRequest& req, ClonePromptCacheEntry& scratch) {
  if (weights_.cfg.type != ModelType::base) return nullptr;
  const bool want_icl = !req.x_vector_only_mode && !req.ref_text.empty();

  // Case 1: Caller passed precomputed features directly.
  if (req.speaker_embedding != nullptr) {
    const int H = weights_.cfg.talker.hidden_size;
    scratch.spk_emb.assign(req.speaker_embedding, req.speaker_embedding + H);
    if (want_icl && req.ref_codes != nullptr && req.ref_frames > 0) {
      const int n = req.ref_frames * weights_.cfg.talker.num_code_groups;
      scratch.ref_codes.assign(req.ref_codes, req.ref_codes + n);
      scratch.ref_frames = req.ref_frames;
    }
    return &scratch;
  }

  // Case 2: Reference WAV on disk (cache by path + size + mtime + icl mode + pad ms).
  if (!req.ref_audio_path.empty()) {
    std::error_code ec;
    const auto sz = std::filesystem::file_size(req.ref_audio_path, ec);
    const auto mt = std::filesystem::last_write_time(req.ref_audio_path, ec).time_since_epoch().count();
    const int pad_ms = want_icl ? std::clamp(req.icl_min_trailing_silence_ms, 0, 5000) : 0;
    const std::string key = req.ref_audio_path.string() + "|" + std::to_string(sz) + "|" +
                            std::to_string(mt) + "|" + (want_icl ? "1" : "0") + "|" + std::to_string(pad_ms);
    if (const auto it = clone_cache_.find(key); it != clone_cache_.end()) {
      return &it->second;
    }
    const int sr = weights_.cfg.speaker_encoder.sample_rate;
    const auto wav = read_wav_resampled_f32(req.ref_audio_path, sr);
    ClonePromptCacheEntry entry;
    entry.spk_emb = speaker_enc_.encode_wav(weights_, wav.data(), static_cast<int>(wav.size()), stream_);
    if (want_icl) {
      const auto icl_wav = ensure_icl_trailing_silence(wav.data(), static_cast<int>(wav.size()), sr, pad_ms);
      entry.ref_codes = speech_enc_.encode_wav(weights_, icl_wav.data(), static_cast<int>(icl_wav.size()),
                                               entry.ref_frames, stream_);
    }
    if (clone_cache_.size() >= 16) clone_cache_.clear();
    auto [ins_it, _] = clone_cache_.emplace(key, std::move(entry));
    return &ins_it->second;
  }

  // Case 3: In-memory 24 kHz mono PCM reference.
  if (req.ref_wav_24k != nullptr && req.ref_wav_samples > 0) {
    scratch.spk_emb = speaker_enc_.encode_wav(weights_, req.ref_wav_24k, req.ref_wav_samples, stream_);
    if (want_icl) {
      const int sr = weights_.cfg.speaker_encoder.sample_rate;
      const int pad_ms = std::clamp(req.icl_min_trailing_silence_ms, 0, 5000);
      const auto icl_wav = ensure_icl_trailing_silence(req.ref_wav_24k, req.ref_wav_samples, sr, pad_ms);
      scratch.ref_codes = speech_enc_.encode_wav(weights_, icl_wav.data(), static_cast<int>(icl_wav.size()),
                                                 scratch.ref_frames, stream_);
    }
    return &scratch;
  }

  return nullptr;
}

const ClonePromptCacheEntry* Qwen3TTS::prepare_prefill(const GenerateRequest& req,
                                                       ClonePromptCacheEntry& clone_scratch,
                                                       int& out_prefill_len, int& out_trailing_len) {
  const auto& cfg = weights_.cfg;
  const auto& tc = cfg.talker;
  const int H = tc.hidden_size;

  const ClonePromptCacheEntry* clone_feat = resolve_clone_features(req, clone_scratch);
  const bool icl_mode = (clone_feat != nullptr && !req.x_vector_only_mode &&
                         !req.ref_text.empty() && clone_feat->ref_frames > 0);
  if (cfg.type == ModelType::base && !req.x_vector_only_mode && !req.ref_audio_path.empty() && req.ref_text.empty()) {
    throw std::invalid_argument("qwen3_tts: Base ICL VoiceClone requires ref_text unless x_vector_only_mode=true");
  }

  const std::string assistant_str = "<|im_start|>assistant\n" + req.text + "<|im_end|>\n<|im_start|>assistant\n";
  const auto input_ids = tokenizer_->encode(assistant_str);
  if (input_ids.size() < 8) {
    throw std::invalid_argument("qwen3_tts: encoded assistant text unexpectedly short");
  }

  int pre_pos = 0;

  // 1. Optional instruct prompt (<|im_start|>user\n{instruct}<|im_end|>\n); ignored by 0.6B CustomVoice & Base.
  if (!req.instruct.empty() && cfg.type != ModelType::base &&
      !(cfg.size == ModelSize::b0_6 && cfg.type == ModelType::custom_voice)) {
    const std::string inst_str = "<|im_start|>user\n" + req.instruct + "<|im_end|>\n";
    const auto inst_ids = tokenizer_->encode(inst_str);
    if (pre_pos + static_cast<int>(inst_ids.size()) + 16 > 1024) {
      throw std::invalid_argument("qwen3_tts: instruct length exceeds 1024 prefill slots");
    }
    talker_.project_text_tokens(weights_, inst_ids, prefill_dev_ + std::size_t(pre_pos) * H, stream_);
    pre_pos += static_cast<int>(inst_ids.size());
  }

  // 2. Role tokens: first 3 tokens (<|im_start|> assistant \n)
  std::vector<std::int32_t> role_ids(input_ids.begin(), input_ids.begin() + 3);
  talker_.project_text_tokens(weights_, role_ids, prefill_dev_ + std::size_t(pre_pos) * H, stream_);
  pre_pos += 3;

  // 3. Special text tokens (tts_bos, tts_eos, tts_pad)
  std::vector<std::int32_t> special_ids{cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id};
  talker_.project_text_tokens(weights_, special_ids, tts_special_dev_, stream_);
  const __nv_bfloat16* tts_bos = tts_special_dev_ + 0 * H;
  const __nv_bfloat16* tts_eos = tts_special_dev_ + 1 * H;
  const __nv_bfloat16* tts_pad = tts_special_dev_ + 2 * H;

  // 4. Codec prefix tokens + optional speaker embedding
  std::string eff_speaker;
  if (cfg.type == ModelType::custom_voice) {
    eff_speaker = req.speaker.empty() ? std::string("Vivian") : req.speaker;
  }
  const int lang_id = resolve_language_id(cfg, req.language, eff_speaker);
  std::vector<int> codec_prefix;
  if (lang_id < 0) {
    codec_prefix = {tc.codec_nothink_id, tc.codec_think_bos_id, tc.codec_think_eos_id};
  } else {
    codec_prefix = {tc.codec_think_id, tc.codec_think_bos_id, lang_id, tc.codec_think_eos_id};
  }

  bool has_speaker = false;
  bool use_ext_spk = false;
  int spk_id = -1;
  if (clone_feat != nullptr && !clone_feat->spk_emb.empty()) {
    has_speaker = true;
    use_ext_spk = true;
    std::vector<__nv_bfloat16> spk_bf16(H);
    for (int i = 0; i < H; ++i) spk_bf16[i] = __float2bfloat16_rn(clone_feat->spk_emb[i]);
    CUDA_CHECK(cudaMemcpyAsync(ext_spk_dev_, spk_bf16.data(), std::size_t(H) * sizeof(__nv_bfloat16),
                               cudaMemcpyHostToDevice, stream_));
    gpu::sync_setup(stream_);
  } else if (!eff_speaker.empty()) {
    spk_id = resolve_speaker_id(cfg, eff_speaker);
    if (spk_id >= 0) has_speaker = true;
  }

  const int spk_slot_index = has_speaker ? static_cast<int>(codec_prefix.size()) : -1;
  if (has_speaker) codec_prefix.push_back(-1);
  codec_prefix.push_back(tc.codec_pad_id);
  codec_prefix.push_back(tc.codec_bos_id);

  // Add tts_pad*(len-2) + tts_bos onto codec_prefix[:-1]
  const int prefix_embed_count = static_cast<int>(codec_prefix.size()) - 1;
  for (int i = 0; i < prefix_embed_count; ++i) {
    __nv_bfloat16* dst = prefill_dev_ + std::size_t(pre_pos) * H;
    const __nv_bfloat16* text_src = (i == prefix_embed_count - 1) ? tts_bos : tts_pad;
    const __nv_bfloat16* codec_src = nullptr;
    if (i == spk_slot_index && use_ext_spk) {
      codec_src = ext_spk_dev_;
    } else {
      const int cid = (i == spk_slot_index) ? spk_id : codec_prefix[i];
      codec_src = weights_.talker_codec_emb + std::size_t(cid) * H;
    }
    CUDA_CHECK(cudaMemcpyAsync(dst, text_src, std::size_t(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    ops::bf16_add_inplace(dst, codec_src, H, stream_);
    ++pre_pos;
  }

  // 5. Text body (+ optional ICL reference codes & ref_text)
  std::vector<std::int32_t> body_ids(input_ids.begin() + 3, input_ids.end() - 5);
  const __nv_bfloat16* codec_pad_emb = weights_.talker_codec_emb + std::size_t(tc.codec_pad_id) * H;
  const __nv_bfloat16* codec_bos_emb = weights_.talker_codec_emb + std::size_t(tc.codec_bos_id) * H;

  if (icl_mode) {
    const std::string ref_str = "<|im_start|>assistant\n" + req.ref_text + "<|im_end|>\n";
    const auto ref_tok = tokenizer_->encode(ref_str);
    if (ref_tok.size() < 5) throw std::invalid_argument("qwen3_tts: ref_text unexpectedly short");

    std::vector<std::int32_t> all_text_ids(ref_tok.begin() + 3, ref_tok.end() - 2);
    all_text_ids.insert(all_text_ids.end(), body_ids.begin(), body_ids.end());
    const int n_txt = static_cast<int>(all_text_ids.size());
    const int text_lens = n_txt + 1;  // + tts_eos
    if (text_lens > 1024) {
      throw std::invalid_argument("qwen3_tts: ICL text length exceeds 1024 slots");
    }
    if (n_txt > 0) {
      talker_.project_text_tokens(weights_, all_text_ids, tmp_proj_dev_, stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(tmp_proj_dev_ + std::size_t(n_txt) * H, tts_eos,
                               std::size_t(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));

    // Build codec_embed = [codec_bos, sum_groups(ref_codes)] in trailing_dev_ temporarily or prefill offset
    const int rframes = clone_feat->ref_frames;
    const int codec_lens = rframes + 1;
    if (pre_pos + text_lens + codec_lens > 1024) {
      throw std::invalid_argument("qwen3_tts: ICL prefill length exceeds 1024 slots");
    }

    if (req.non_streaming_mode) {
      CUDA_CHECK(cudaMemcpyAsync(prefill_dev_ + std::size_t(pre_pos) * H, tmp_proj_dev_,
                                 std::size_t(text_lens) * H * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
      for (int i = 0; i < text_lens; ++i) {
        ops::bf16_add_inplace(prefill_dev_ + std::size_t(pre_pos + i) * H, codec_pad_emb, H, stream_);
      }
      pre_pos += text_lens;

      __nv_bfloat16* icl_c = prefill_dev_ + std::size_t(pre_pos) * H;
      CUDA_CHECK(cudaMemcpyAsync(icl_c, codec_bos_emb, std::size_t(H) * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(ref_codes_dev_, clone_feat->ref_codes.data(),
                                 clone_feat->ref_codes.size() * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream_));
      ops::lookup_codec_rows_sum(weights_.talker_codec_emb, weights_.cp_codec_embs_dev,
                                 ref_codes_dev_, rframes, tc.num_code_groups, H, icl_c + H, stream_);
      for (int i = 0; i < codec_lens; ++i) {
        ops::bf16_add_inplace(icl_c + std::size_t(i) * H, tts_pad, H, stream_);
      }
      pre_pos += codec_lens;

      CUDA_CHECK(cudaMemcpyAsync(trailing_dev_, tts_pad, std::size_t(H) * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
      out_trailing_len = 1;
    } else {
      __nv_bfloat16* icl_c = prefill_dev_ + std::size_t(pre_pos) * H;
      CUDA_CHECK(cudaMemcpyAsync(icl_c, codec_bos_emb, std::size_t(H) * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
      CUDA_CHECK(cudaMemcpyAsync(ref_codes_dev_, clone_feat->ref_codes.data(),
                                 clone_feat->ref_codes.size() * sizeof(std::int32_t),
                                 cudaMemcpyHostToDevice, stream_));
      ops::lookup_codec_rows_sum(weights_.talker_codec_emb, weights_.cp_codec_embs_dev,
                                 ref_codes_dev_, rframes, tc.num_code_groups, H, icl_c + H, stream_);
      const int overlap = std::min(text_lens, codec_lens);
      ops::bf16_add_inplace(icl_c, tmp_proj_dev_, std::size_t(overlap) * H, stream_);
      for (int i = overlap; i < codec_lens; ++i) {
        ops::bf16_add_inplace(icl_c + std::size_t(i) * H, tts_pad, H, stream_);
      }
      pre_pos += codec_lens;
      if (text_lens > codec_lens) {
        out_trailing_len = text_lens - codec_lens;
        CUDA_CHECK(cudaMemcpyAsync(trailing_dev_, tmp_proj_dev_ + std::size_t(codec_lens) * H,
                                   std::size_t(out_trailing_len) * H * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream_));
      } else {
        CUDA_CHECK(cudaMemcpyAsync(trailing_dev_, tts_pad, std::size_t(H) * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream_));
        out_trailing_len = 1;
      }
    }
  } else if (req.non_streaming_mode) {
    if (pre_pos + static_cast<int>(body_ids.size()) + 2 > 1024) {
      throw std::invalid_argument("qwen3_tts: prefill text length exceeds 1024 slots");
    }
    if (!body_ids.empty()) {
      talker_.project_text_tokens(weights_, body_ids, prefill_dev_ + std::size_t(pre_pos) * H, stream_);
    }
    CUDA_CHECK(cudaMemcpyAsync(prefill_dev_ + std::size_t(pre_pos + body_ids.size()) * H, tts_eos,
                               std::size_t(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    const int n_pad_rows = static_cast<int>(body_ids.size()) + 1;
    for (int i = 0; i < n_pad_rows; ++i) {
      ops::bf16_add_inplace(prefill_dev_ + std::size_t(pre_pos + i) * H, codec_pad_emb, H, stream_);
    }
    pre_pos += n_pad_rows;

    __nv_bfloat16* bos_dst = prefill_dev_ + std::size_t(pre_pos) * H;
    CUDA_CHECK(cudaMemcpyAsync(bos_dst, tts_pad, std::size_t(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
    ops::bf16_add_inplace(bos_dst, codec_bos_emb, H, stream_);
    ++pre_pos;

    CUDA_CHECK(cudaMemcpyAsync(trailing_dev_, tts_pad, std::size_t(H) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream_));
    out_trailing_len = 1;
  } else {
    if (static_cast<int>(body_ids.size()) + 1 > 1024 || pre_pos + 1 > 1024) {
      throw std::invalid_argument("qwen3_tts: streaming text length exceeds 1024 slots");
    }
    if (!body_ids.empty()) {
      talker_.project_text_tokens(weights_, body_ids, tmp_proj_dev_, stream_);
      CUDA_CHECK(cudaMemcpyAsync(tmp_proj_dev_ + std::size_t(body_ids.size()) * H, tts_eos,
                                 std::size_t(H) * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream_));
      __nv_bfloat16* first_dst = prefill_dev_ + std::size_t(pre_pos) * H;
      CUDA_CHECK(cudaMemcpyAsync(first_dst, tmp_proj_dev_, std::size_t(H) * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
      ops::bf16_add_inplace(first_dst, codec_bos_emb, H, stream_);
      ++pre_pos;
      out_trailing_len = static_cast<int>(body_ids.size());
      CUDA_CHECK(cudaMemcpyAsync(trailing_dev_, tmp_proj_dev_ + H,
                                 std::size_t(out_trailing_len) * H * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
    } else {
      __nv_bfloat16* first_dst = prefill_dev_ + std::size_t(pre_pos) * H;
      CUDA_CHECK(cudaMemcpyAsync(first_dst, tts_eos, std::size_t(H) * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
      ops::bf16_add_inplace(first_dst, codec_bos_emb, H, stream_);
      ++pre_pos;
      CUDA_CHECK(cudaMemcpyAsync(trailing_dev_, tts_pad, std::size_t(H) * sizeof(__nv_bfloat16),
                                 cudaMemcpyDeviceToDevice, stream_));
      out_trailing_len = 1;
    }
  }

  out_prefill_len = pre_pos;
  return clone_feat;
}

GenerateResult Qwen3TTS::synthesize(const GenerateRequest& req,
                                    std::vector<float>* out_first_logits,
                                    std::vector<float>* out_first_cp_logits) {
  if (!loaded_) throw std::runtime_error("qwen3_tts: model not loaded");
  const auto t0 = std::chrono::steady_clock::now();

  int prefill_len = 0;
  int trailing_len = 0;
  ClonePromptCacheEntry clone_scratch;
  const ClonePromptCacheEntry* clone_feat = prepare_prefill(req, clone_scratch, prefill_len, trailing_len);
  const bool icl_vocoder_ctx = (clone_feat != nullptr && !req.x_vector_only_mode &&
                                !req.ref_text.empty() && clone_feat->ref_frames > 0);

  SamplingOptions s = req.sampling;
  if (req.greedy) {
    s.do_sample = false;
    s.subtalker_dosample = false;
  }

  const int H = weights_.cfg.talker.hidden_size;
  const __nv_bfloat16* tts_pad = tts_special_dev_ + 2 * H;
  TalkerResult tr = talker_.generate(weights_, prefill_dev_, prefill_len, trailing_dev_, trailing_len,
                                     tts_pad, s, stream_, nullptr, out_first_logits, out_first_cp_logits);

  GenerateResult out;
  out.codes = std::move(tr.codes);
  out.frames = tr.frames;
  out.prefill_ms = tr.prefill_ms;
  out.decode_ms = tr.decode_ms;
  out.sample_rate = weights_.cfg.vocoder.output_sample_rate;
  if (out.frames > 0) {
    if (icl_vocoder_ctx) {
      const int n_groups = weights_.cfg.talker.num_code_groups;
      const int max_ctx = std::max(25, weights_.cfg.vocoder.sliding_window);
      const int keep_ref = std::min(clone_feat->ref_frames, max_ctx);
      const int ref_off = clone_feat->ref_frames - keep_ref;
      std::vector<std::int32_t> dec_codes;
      dec_codes.reserve(std::size_t(keep_ref + out.frames) * n_groups);
      dec_codes.insert(dec_codes.end(),
                       clone_feat->ref_codes.begin() + std::size_t(ref_off) * n_groups,
                       clone_feat->ref_codes.end());
      dec_codes.insert(dec_codes.end(), out.codes.begin(), out.codes.end());
      out.wav = vocoder_.decode_chunked(weights_, dec_codes.data(), keep_ref + out.frames, stream_,
                                        /*trim_nonzero_c0=*/false, &out.vocoder_ms, /*prefix_frames=*/keep_ref);
    } else {
      out.wav = vocoder_.decode_chunked(weights_, out.codes.data(), out.frames, stream_,
                                        /*trim_nonzero_c0=*/false, &out.vocoder_ms);
    }
  }
  const auto t1 = std::chrono::steady_clock::now();
  out.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return out;
}

GenerateResult Qwen3TTS::synthesize_streaming(
    const GenerateRequest& req,
    const std::function<bool(const float* samples, int count, bool is_final)>& on_chunk,
    int first_chunk_frames,
    int step_chunk_frames) {
  if (!loaded_) throw std::runtime_error("qwen3_tts: model not loaded");
  const int max_win = std::max(16, opts_.vocoder_max_window);
  if (first_chunk_frames < 1 || first_chunk_frames > max_win ||
      step_chunk_frames < 1 || step_chunk_frames > max_win) {
    throw std::invalid_argument("qwen3_tts: streaming chunk frames must be within [1, " + std::to_string(max_win) + "]");
  }
  const auto t0 = std::chrono::steady_clock::now();

  int prefill_len = 0;
  int trailing_len = 0;
  ClonePromptCacheEntry clone_scratch;
  const ClonePromptCacheEntry* clone_feat = prepare_prefill(req, clone_scratch, prefill_len, trailing_len);
  const bool icl_vocoder_ctx = (clone_feat != nullptr && !req.x_vector_only_mode &&
                                !req.ref_text.empty() && clone_feat->ref_frames > 0);

  SamplingOptions s = req.sampling;
  if (req.greedy) {
    s.do_sample = false;
    s.subtalker_dosample = false;
  }

  const int H = weights_.cfg.talker.hidden_size;
  const int n_groups = weights_.cfg.talker.num_code_groups;
  const int up_rate = weights_.cfg.vocoder.decode_upsample_rate;
  const int left_ctx = 25;
  const __nv_bfloat16* tts_pad = tts_special_dev_ + 2 * H;

  std::vector<std::int32_t> stream_codes;
  std::vector<float> full_wav;
  int ref_prefix = 0;
  if (icl_vocoder_ctx) {
    const int max_init_ctx = std::min(std::max(left_ctx, weights_.cfg.vocoder.sliding_window),
                                      std::max(1, max_win - std::max(2, first_chunk_frames)));
    ref_prefix = std::min(clone_feat->ref_frames, max_init_ctx);
    const int ref_off = clone_feat->ref_frames - ref_prefix;
    stream_codes.insert(stream_codes.end(),
                        clone_feat->ref_codes.begin() + std::size_t(ref_off) * n_groups,
                        clone_feat->ref_codes.end());
  }
  int emitted_frames = ref_prefix;
  int next_trigger = ref_prefix + std::max(2, first_chunk_frames);
  double voc_ms_total = 0.0;

  bool aborted = false;
  auto flush_range = [&](int total_now, int holdback_frames, bool is_final) -> bool {
    const int emit_to = total_now - holdback_frames;
    if (emit_to <= emitted_frames && !is_final) return true;
    if (emit_to <= emitted_frames && is_final) {
      if (on_chunk && !on_chunk(nullptr, 0, true)) aborted = true;
      return !aborted;
    }

    const auto c0 = std::chrono::steady_clock::now();
    const int max_ctx_now = std::max(0, max_win - (total_now - emitted_frames));
    const int desired_ctx = (ref_prefix > 0 && emitted_frames == ref_prefix) ? ref_prefix : left_ctx;
    const int ctx = std::min({desired_ctx, emitted_frames, max_ctx_now});
    const int win_start = emitted_frames - ctx;
    const int win_frames = total_now - win_start;
    std::vector<float> win_wav = vocoder_.decode_window(
        weights_, stream_codes.data() + std::size_t(win_start) * n_groups, win_frames, stream_, nullptr);
    const auto c1 = std::chrono::steady_clock::now();
    voc_ms_total += std::chrono::duration<double, std::milli>(c1 - c0).count();

    const int skip = ctx * up_rate;
    int take = is_final ? std::max(0, static_cast<int>(win_wav.size()) - skip)
                        : std::max(0, (emit_to - emitted_frames) * up_rate);
    take = std::min(take, std::max(0, static_cast<int>(win_wav.size()) - skip));
    if (take > 0) {
      full_wav.insert(full_wav.end(), win_wav.begin() + skip, win_wav.begin() + skip + take);
      if (on_chunk && !on_chunk(win_wav.data() + skip, take, is_final)) aborted = true;
    } else if (is_final && on_chunk && !on_chunk(nullptr, 0, true)) {
      aborted = true;
    }
    emitted_frames = emit_to;
    return !aborted;
  };

  TalkerResult tr = talker_.generate(
      weights_, prefill_dev_, prefill_len, trailing_dev_, trailing_len, tts_pad, s, stream_,
      [&](int frame_idx, const std::int32_t* frame_codes) -> bool {
        stream_codes.insert(stream_codes.end(), frame_codes, frame_codes + n_groups);
        const int total_now = ref_prefix + frame_idx + 1;
        if (total_now >= next_trigger) {
          if (!flush_range(total_now, /*holdback_frames=*/1, /*is_final=*/false)) return false;
          next_trigger = total_now + std::max(4, step_chunk_frames);
        }
        return !aborted;
      });

  if (!aborted) {
    if (ref_prefix + tr.frames > emitted_frames) {
      flush_range(ref_prefix + tr.frames, /*holdback_frames=*/0, /*is_final=*/true);
    } else if (on_chunk) {
      on_chunk(nullptr, 0, true);
    }
  }

  GenerateResult out;
  out.codes = std::move(tr.codes);
  out.frames = tr.frames;
  out.wav = std::move(full_wav);
  out.sample_rate = weights_.cfg.vocoder.output_sample_rate;
  out.prefill_ms = tr.prefill_ms;
  out.decode_ms = tr.decode_ms;
  out.vocoder_ms = voc_ms_total;
  const auto t1 = std::chrono::steady_clock::now();
  out.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return out;
}

void write_wav_pcm16(const std::filesystem::path& path, const float* samples, std::size_t count, int sample_rate) {
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("qwen3_tts: cannot open wav output " + path.string());

  const std::uint32_t data_bytes = static_cast<std::uint32_t>(count * sizeof(std::int16_t));
  const std::uint32_t riff_size = 36 + data_bytes;
  const std::uint16_t audio_format = 1;
  const std::uint16_t num_channels = 1;
  const std::uint32_t sr = static_cast<std::uint32_t>(sample_rate);
  const std::uint32_t byte_rate = sr * num_channels * sizeof(std::int16_t);
  const std::uint16_t block_align = num_channels * sizeof(std::int16_t);
  const std::uint16_t bits_per_sample = 16;
  const std::uint32_t fmt_size = 16;

  out.write("RIFF", 4);
  out.write(reinterpret_cast<const char*>(&riff_size), 4);
  out.write("WAVEfmt ", 8);
  out.write(reinterpret_cast<const char*>(&fmt_size), 4);
  out.write(reinterpret_cast<const char*>(&audio_format), 2);
  out.write(reinterpret_cast<const char*>(&num_channels), 2);
  out.write(reinterpret_cast<const char*>(&sr), 4);
  out.write(reinterpret_cast<const char*>(&byte_rate), 4);
  out.write(reinterpret_cast<const char*>(&block_align), 2);
  out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
  out.write("data", 4);
  out.write(reinterpret_cast<const char*>(&data_bytes), 4);

  std::vector<std::int16_t> pcm(count);
  for (std::size_t i = 0; i < count; ++i) {
    const float v = std::clamp(samples[i], -1.0f, 1.0f);
    pcm[i] = static_cast<std::int16_t>(std::lround(v * 32767.0f));
  }
  out.write(reinterpret_cast<const char*>(pcm.data()), data_bytes);
  if (!out) throw std::runtime_error("qwen3_tts: failed writing wav " + path.string());
}

std::vector<float> ensure_icl_trailing_silence(const float* wav, int num_samples, int sample_rate,
                                               int min_silence_ms) {
  if (wav == nullptr || num_samples <= 0) return {};
  std::vector<float> out(wav, wav + num_samples);
  if (sample_rate <= 0 || min_silence_ms <= 0) return out;

  const int clamped_ms = std::min(min_silence_ms, 5000);
  const int target_silent = static_cast<int>(std::llround(double(sample_rate) * double(clamped_ms) / 1000.0));
  if (target_silent <= 0) return out;

  // -45 dBFS threshold: catches speech/breath tails while treating clean digital/mic floor as silence.
  constexpr float kSilenceThresh = 0.005623413f;
  int trailing_silent = 0;
  for (int i = num_samples - 1; i >= 0 && trailing_silent < target_silent; --i) {
    if (std::fabs(wav[i]) <= kSilenceThresh) {
      ++trailing_silent;
    } else {
      break;
    }
  }
  if (trailing_silent >= target_silent) return out;

  // If the clip ends mid-waveform with zero silence, apply a short 5ms fade-out before zeros to prevent a click.
  if (trailing_silent == 0) {
    const int fade = std::min(num_samples, std::max(1, sample_rate / 200));
    for (int i = 0; i < fade; ++i) {
      const float gain = float(fade - 1 - i) / float(fade);
      out[num_samples - fade + i] *= gain;
    }
  }
  out.resize(std::size_t(num_samples) + std::size_t(target_silent - trailing_silent), 0.0f);
  return out;
}

}  // namespace h3::qwen3_tts
