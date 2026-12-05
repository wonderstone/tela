#pragma once

#include "core/heap.h"
#include "core/safetensors.h"
#include "models/qwen3_tts/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace h3::qwen3_tts {

struct TalkerLayerW {
  __nv_bfloat16* input_norm = nullptr;
  __nv_bfloat16* post_attn_norm = nullptr;
  __nv_bfloat16* qkv = nullptr;      // [(q_heads + 2*kv_heads)*head_dim, hidden]
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  __nv_bfloat16* o_proj = nullptr;
  __nv_bfloat16* gate_up = nullptr;  // [2*inter, hidden]
  __nv_bfloat16* down_proj = nullptr;
};

struct CodePredictorLayerW {
  __nv_bfloat16* input_norm = nullptr;
  __nv_bfloat16* post_attn_norm = nullptr;
  __nv_bfloat16* qkv = nullptr;
  __nv_bfloat16* q_norm = nullptr;
  __nv_bfloat16* k_norm = nullptr;
  __nv_bfloat16* o_proj = nullptr;
  __nv_bfloat16* gate_up = nullptr;
  __nv_bfloat16* down_proj = nullptr;
};

struct Conv1dF32 {
  float* weight = nullptr;  // [out_c, in_c * k]
  float* bias = nullptr;    // [out_c] or nullptr
  int out_c = 0;
  int in_c = 0;
  int kernel_size = 1;
  int dilation = 1;
};

struct TransConv1dF32 {
  float* weight = nullptr;  // [in_c, out_c * k]
  float* bias = nullptr;    // [out_c]
  int in_c = 0;
  int out_c = 0;
  int kernel_size = 1;
  int stride = 1;
  int left_pad = 0;
};

struct SnakeBetaF32 {
  float* exp_alpha = nullptr;     // [channels]
  float* inv_exp_beta = nullptr;  // [channels]
  int channels = 0;
};

struct PreTfLayerF32 {
  float* input_norm = nullptr;
  float* post_norm = nullptr;
  float* qkv = nullptr;        // [q_dim + 2*kv_dim, hidden]
  float* o_proj = nullptr;     // [hidden, q_dim]
  float* attn_scale = nullptr; // [hidden]
  float* gate_up = nullptr;    // [2*inter, hidden]
  float* down_proj = nullptr;  // [hidden, inter]
  float* mlp_scale = nullptr;  // [hidden]
};

struct ConvNeXtBlockF32 {
  Conv1dF32 dwconv;
  float* norm_w = nullptr;
  float* norm_b = nullptr;
  float* pw1_w = nullptr;
  float* pw1_b = nullptr;
  float* pw2_w = nullptr;
  float* pw2_b = nullptr;
  float* gamma = nullptr;
};

struct VocoderResUnitF32 {
  SnakeBetaF32 act1;
  Conv1dF32 conv1;
  SnakeBetaF32 act2;
  Conv1dF32 conv2;
};

struct VocoderDecBlockF32 {
  SnakeBetaF32 act;
  TransConv1dF32 transconv;
  std::vector<VocoderResUnitF32> units;
};

struct VocoderWeights {
  float* rvq_first_cb = nullptr;   // [2048, 256]
  float* rvq_first_proj = nullptr; // [512, 256]
  float* rvq_rest_cb = nullptr;    // [15, 2048, 256]
  float* rvq_rest_proj = nullptr;  // [512, 256]

  Conv1dF32 pre_conv;
  float* pre_tf_in_w = nullptr;
  float* pre_tf_in_b = nullptr;
  std::vector<PreTfLayerF32> pre_tf_layers;
  float* pre_tf_norm = nullptr;
  float* pre_tf_out_w = nullptr;
  float* pre_tf_out_b = nullptr;

  std::vector<TransConv1dF32> up_trans;
  std::vector<ConvNeXtBlockF32> up_convnext;

  Conv1dF32 dec_in;
  std::vector<VocoderDecBlockF32> dec_blocks;
  SnakeBetaF32 dec_out_act;
  Conv1dF32 dec_out_conv;
};

struct Res2NetWeights {
  std::vector<Conv1dF32> convs;  // 7 x [64, 64, 3]
};

struct SeRes2NetWeights {
  Conv1dF32 tdnn1;
  Res2NetWeights res2net;
  Conv1dF32 tdnn2;
  Conv1dF32 se_conv1;
  Conv1dF32 se_conv2;
};

struct SpeakerEncoderWeights {
  Conv1dF32 block0;                     // [512, 128, 5]
  std::vector<SeRes2NetWeights> se_res2;  // 3 blocks (dilations 2, 3, 4)
  Conv1dF32 mfa;                        // [1536, 1536, 1]
  Conv1dF32 asp_tdnn;                   // [128, 4608, 1]
  Conv1dF32 asp_conv;                   // [1536, 128, 1]
  Conv1dF32 fc;                         // [enc_dim, 3072, 1]
};

struct MimiEncResStage {
  Conv1dF32 res_conv1;
  Conv1dF32 res_conv2;
  Conv1dF32 down_conv;
  int stride = 1;
};

struct MimiEncTfLayer {
  float* input_norm_w = nullptr;
  float* input_norm_b = nullptr;
  float* post_norm_w = nullptr;
  float* post_norm_b = nullptr;
  float* qkv = nullptr;         // [3*512, 512]
  float* o_proj = nullptr;      // [512, 512]
  float* attn_scale = nullptr;  // [512]
  float* fc1 = nullptr;         // [2048, 512]
  float* fc2 = nullptr;         // [512, 2048]
  float* mlp_scale = nullptr;   // [512]
};

struct SpeechEncoderWeights {
  Conv1dF32 stem;                        // layers.0: [64, 1, 7]
  std::vector<MimiEncResStage> stages;   // 4 SEANet encoder stages (strides 4, 5, 6, 8)
  Conv1dF32 final_conv;                  // layers.14: [512, 1024, 3]
  std::vector<MimiEncTfLayer> tf_layers; // 8 transformer layers
  Conv1dF32 downsample;                  // [512, 512, 4], stride=2, replicate pad

  float* sem_in_proj = nullptr;          // [256, 512]
  float* sem_cb = nullptr;               // [2048, 256]
  float* sem_norm2 = nullptr;            // [2048]

  float* ac_in_proj = nullptr;           // [256, 512]
  std::vector<float*> ac_cbs;            // 15 x [2048, 256]
  std::vector<float*> ac_norm2s;         // 15 x [2048]
};

struct Weights {
  ModelConfig cfg;
  std::unique_ptr<Safetensors> model_sf;
  Heap heap;

  // Talker
  const __nv_bfloat16* text_emb_host = nullptr;  // mmap view [text_vocab_size, text_hidden_size]
  __nv_bfloat16* text_proj_fc1_w = nullptr;
  __nv_bfloat16* text_proj_fc1_b = nullptr;
  __nv_bfloat16* text_proj_fc2_w = nullptr;
  __nv_bfloat16* text_proj_fc2_b = nullptr;

  __nv_bfloat16* talker_codec_emb = nullptr;
  __nv_bfloat16* talker_norm = nullptr;
  __nv_bfloat16* talker_codec_head = nullptr;
  std::vector<TalkerLayerW> talker_layers;

  // CodePredictor
  bool has_mtp_proj = false;
  __nv_bfloat16* mtp_w = nullptr;
  __nv_bfloat16* mtp_b = nullptr;
  std::vector<__nv_bfloat16*> cp_codec_embs;      // 15 x [2048, talker_hidden]
  const __nv_bfloat16* const* cp_codec_embs_dev = nullptr;  // device pointer array [15]
  std::vector<__nv_bfloat16*> cp_lm_heads;        // 15 x [2048, cp_hidden]
  std::vector<CodePredictorLayerW> cp_layers;
  __nv_bfloat16* cp_norm = nullptr;

  VocoderWeights vocoder;
  bool has_speaker_encoder = false;
  SpeakerEncoderWeights speaker_encoder;
  bool has_speech_encoder = false;
  SpeechEncoderWeights speech_encoder;

  bool loaded = false;
  void load(const std::filesystem::path& model_dir, cudaStream_t stream, bool load_encoders = true);
  void unload();
};

}  // namespace h3::qwen3_tts
