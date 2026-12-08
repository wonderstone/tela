#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace h3::ltx23 {

struct Gemma3Config {
  int vocab_size = 262208;
  int hidden_size = 3840;
  int intermediate_size = 15360;
  int num_layers = 48;
  int num_heads = 16;
  int num_kv_heads = 8;
  int head_dim = 256;
  float rms_norm_eps = 1e-6f;
  bool rms_norm_add = true;
  int sliding_window = 1024;
  int global_attn_period = 6;  // every 6th layer (index % 6 == 5) uses global attention + rope_theta[0]
  double rope_theta_global = 1000000.0;
  double rope_scale_global = 8.0;
  double rope_theta_local = 10000.0;
  double rope_scale_local = 1.0;
  int min_tokens = 1024;
  std::int32_t pad_id = 0;
  std::int32_t eos_id = 1;
  std::int32_t bos_id = 2;
  std::int32_t unk_id = 3;
  std::int32_t start_of_turn_id = 105;
  std::int32_t end_of_turn_id = 106;
  std::int32_t image_soft_token_id = 262144;
};

struct ConnectorConfig {
  int in_layers = 49;            // embed + 48 transformer layers
  int gemma_hidden = 3840;
  int video_dim = 4096;          // 32 heads * 128 head_dim
  int video_heads = 32;
  int video_head_dim = 128;
  int audio_dim = 2048;          // 32 heads * 64 head_dim
  int audio_heads = 32;
  int audio_head_dim = 64;
  int num_layers = 8;
  int num_registers = 128;
  int min_seq = 1024;
  double rope_theta = 10000.0;
  int max_pos = 4096;
  bool gated_attention = true;
  bool double_precision_rope = true;
  bool split_rope = true;
  bool norm_output = true;
};

struct VaeBlockSpec {
  std::string kind;  // res_x, res_x_y, compress_space, compress_time, compress_all, compress_*_res
  int num_layers = 1;
  int multiplier = 1;
  bool residual = false;
  bool inject_noise = false;
};

struct VideoVaeConfig {
  int latent_channels = 128;
  int patch_size = 4;
  int encoder_base_channels = 128;
  int decoder_base_channels = 128;
  bool causal_decoder = false;
  bool timestep_conditioning = false;
  float decode_noise_scale = 0.025f;
  float decode_timestep = 0.05f;
  std::string norm_layer = "pixel_norm";
  std::string spatial_padding_mode = "zeros";
  std::vector<VaeBlockSpec> encoder_blocks;
  std::vector<VaeBlockSpec> decoder_blocks;
};

struct AudioVaeConfig {
  int sample_rate = 16000;
  int mel_bins = 64;
  int hop_length = 160;
  int n_fft = 1024;
  int z_channels = 8;
  int latent_freq_bins = 16;  // mel_bins / 4
  int base_ch = 128;
  std::vector<int> ch_mult = {1, 2, 4};
  int num_res_blocks = 2;
  bool causal_height = true;
};

struct VocoderStageConfig {
  int in_channels = 128;
  int upsample_initial_channel = 1536;
  std::vector<int> upsample_rates = {5, 2, 2, 2, 2, 2};
  std::vector<int> upsample_kernel_sizes = {11, 4, 4, 4, 4, 4};
  std::vector<int> resblock_kernel_sizes = {3, 7, 11};
  std::vector<std::vector<int>> resblock_dilation_sizes = {{1, 3, 5}, {1, 3, 5}, {1, 3, 5}};
  bool stereo = true;
  bool snakebeta = true;
  bool use_bias_at_final = false;
  bool apply_final_activation = true;
  bool use_tanh_at_final = false;
};

struct VocoderConfig {
  VocoderStageConfig base;
  VocoderStageConfig bwe;
  bool has_bwe = true;
  int input_sample_rate = 16000;
  int output_sample_rate = 48000;
  int bwe_hop_length = 80;
  int bwe_n_fft = 512;
  int bwe_num_mels = 64;
};

struct LatentUpsamplerConfig {
  int in_channels = 128;
  int mid_channels = 1024;
  int num_blocks_per_stage = 4;
  int dims = 3;
  bool spatial_upsample = true;
  bool temporal_upsample = false;
  float spatial_scale = 2.0f;
  bool rational_resampler = false;
};

struct DitConfig {
  int in_channels = 128;
  int audio_in_channels = 128;
  int audio_channels = 8;
  int audio_freq_bins = 16;
  int video_dim = 4096;
  int video_heads = 32;
  int video_head_dim = 128;
  int audio_dim = 2048;
  int audio_heads = 32;
  int audio_head_dim = 64;
  int cross_attention_dim = 4096;
  int audio_cross_attention_dim = 2048;
  int num_layers = 48;
  float norm_eps = 1e-6f;
  double rope_theta = 10000.0;
  double video_max_pos[3] = {20.0, 2048.0, 2048.0};
  double audio_max_pos = 20.0;
  int time_scale_t = 8;
  int time_scale_h = 32;
  int time_scale_w = 32;
  int audio_sample_rate = 16000;
  int audio_hop_length = 160;
  int audio_downsample = 4;
  float timestep_scale_multiplier = 1000.0f;
  float av_ca_timestep_scale_multiplier = 1000.0f;
  bool gated_attention = true;
  bool cross_attention_adaln = true;
  bool caption_proj_before_connector = true;
  bool use_middle_indices_grid = true;
  bool split_rope = true;
  bool double_precision_rope = true;
  bool audio_ff_bias = true;
  bool video_ff_bias = true;
};

struct Ltx23ModelConfig {
  Gemma3Config gemma;
  ConnectorConfig connector;
  VideoVaeConfig video_vae;
  AudioVaeConfig audio_vae;
  VocoderConfig vocoder;
  DitConfig dit;
};

struct LoraSpec {
  std::filesystem::path path;
  float strength = 1.0f;
};

struct GuideSpec {
  std::filesystem::path media_path;  // image or video clip
  std::filesystem::path mask_path;   // optional grayscale spatial attention mask
  int frame_idx = 0;                 // pixel frame index (<0 counts from end)
  float strength = 1.0f;
  bool inplace = false;              // true -> LTXVImgToVideoInplace on base grid, false -> AddGuide
  bool from_tail = false;            // true with video -> sample trailing frames
  int max_frames = 0;                // 0 = all (for image=1)
  int crf = 0;                       // optional H264 preprocessing CRF matching LTXVPreprocess (0=off)
  int downscale_factor = 0;          // 0 = auto from loaded IC-LoRA metadata, >=1 explicit
  bool end_anchored = false;         // preserves <0 end-anchoring across positive Stage-1 index remapping
};

struct SamplerSpec {
  int steps = 20;
  bool distilled = false;
  std::vector<float> manual_sigmas;
  float max_shift = 2.05f;
  float base_shift = 0.95f;
  bool stretch = true;
  float terminal = 0.1f;
  float video_cfg = 3.0f;
  float audio_cfg = 7.0f;
  float stg_scale = 0.0f;
  std::vector<int> stg_blocks = {29};
  float modality_scale = 1.0f;  // >1.0 runs severed A2V/V2A contrast pass (default 3.0 in full dev AV)
  float eta = 0.0f;             // >0 enables Euler ancestral noise injection
  std::uint64_t seed = 42;
};

// Default LTX-2.3 configs grounded in ltx-2.3-22b-dev checkpoint metadata.
Ltx23ModelConfig default_ltx23_config();
Ltx23ModelConfig parse_ltx23_config_json(std::string_view json_text);
LatentUpsamplerConfig parse_upsampler_config_json(std::string_view json_text);

// Token-count-shifted rectified-flow sigma schedule (ComfyUI LTXVScheduler parity).
std::vector<float> compute_ltxv_sigmas(int steps, int latent_tokens, float max_shift = 2.05f,
                                       float base_shift = 0.95f, bool stretch = true,
                                       float terminal = 0.1f);
std::vector<float> distilled_stage1_sigmas();
std::vector<float> distilled_stage2_sigmas();

// Number of audio latent steps matching ComfyUI LTXVEmptyLatentAudio.
int audio_latent_frames_for_video(int video_frames, float fps, int sample_rate = 16000,
                                  int hop_length = 160, int downsample = 4);

// Build Gemma-3 LTX-2.3 conversation prompt unless caller already supplied <start_of_turn>.
std::string format_gemma3_prompt(std::string_view user_prompt, std::string_view system_prompt = {});

}  // namespace h3::ltx23
